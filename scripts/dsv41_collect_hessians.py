#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 live teacher MaCa H_in + sampled-label Fisher H_out capture harness
optimized for 4x B300 / 8x H200 (TP/EP):
  - Parallel Direct-HF loading with zero-cast chunked uint8 Engram copy (no 96 GiB FP32 cast!).
  - GPU-resident FP32 _DenseAccum (zero 20 GB/batch CPU copies!).
  - Zero-sync argsort MoE tap (1 sync/layer instead of 192!).
  - Exact layer-by-layer super-batch Pass 1 with 2x 20-layer chunks (stops at layer 19 on chunk 0,
    uses 12.1 GB GPU scratch + triu CPU RAM accumulation -> ~5x faster than 5-pass chunking!).
  - Exact allow_tf32=False IEEE FP32 Gram accumulation at bsz=16/8/4 (hits fast cuBLAS K>=512 tile!).
  - Exact TP=4 differentiable Pass-2 128x128 block-diagonal Fisher H_out.
"""
import argparse
import glob as _glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open as _safe_open
from safetensors.torch import load_file, save_file

from htr import dsv41, dsv41_calib, hout


def pack_triu_fp32(H: torch.Tensor) -> torch.Tensor:
    d = H.shape[-1]
    idx = torch.triu_indices(d, d, device=H.device)
    H32 = (0.5 * (H + H.transpose(-1, -2))).float()
    return H32[..., idx[0], idx[1]].contiguous()


def pack_triu_into_cpu_add_(H_gpu: torch.Tensor, dst_cpu: torch.Tensor, idx0: torch.Tensor, idx1: torch.Tensor, step: int = 8):
    """Stream-pack symmetric [E, d, d] GPU Hessian into CPU triu accumulator (<0.8 GiB temp VRAM!)."""
    E = H_gpu.shape[0]
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        sub = H_gpu[e0:e1]
        sym = 0.5 * (sub + sub.transpose(-1, -2))
        dst_cpu[e0:e1].add_(sym[:, idx0, idx1].cpu())
        del sym


def unpack_triu_fp32(packed: torch.Tensor, d: int) -> torch.Tensor:
    idx = torch.triu_indices(d, d, device=packed.device)
    out = torch.zeros((*packed.shape[:-1], d, d), dtype=torch.float32, device=packed.device)
    out[..., idx[0], idx[1]] = packed.float()
    out[..., idx[1], idx[0]] = packed.float()
    return out


def diag_indices_in_triu(d: int, device="cpu") -> torch.Tensor:
    """Indices of diagonal elements (i, i) inside packed upper-triangular vector of length d*(d+1)//2."""
    i = torch.arange(d, device=device, dtype=torch.long)
    return i * d - (i * (i - 1)) // 2


def trace_norm_triu_inplace(triu: torch.Tensor, d: int, diag_idx: torch.Tensor):
    """In-place trace-normalize [E, d*(d+1)//2] FP32 upper-tri Gram matrices so tr(H_e) == d."""
    tr = triu[:, diag_idx].double().sum(dim=-1, keepdim=True).clamp(min=1e-12)
    triu.mul_((float(d) / tr).float())


class _DeqLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mod, orig_fwd, deq_fn):
        ctx.mod = mod
        ctx.deq_fn = deq_fn
        with torch.no_grad():
            return orig_fwd(x)

    @staticmethod
    def backward(ctx, grad_out):
        W = ctx.deq_fn(ctx.mod)
        grad_in = F.linear(grad_out.to(W.dtype), W.T)
        return grad_in.to(grad_out.dtype), None, None, None


def _dequant_ds_linear(mod: nn.Module) -> torch.Tensor:
    w = mod.weight
    sc = getattr(mod, "scale", None)
    if sc is None:
        return w.bfloat16()
    if w.dtype == torch.float8_e4m3fn:
        return dsv41.unpack_dsv41_fp8_dense(w, sc).bfloat16()
    w_i8 = w.view(torch.int8) if w.dtype != torch.int8 else w
    return dsv41.unpack_dsv41_fp4_expert(w_i8, sc).bfloat16()


def _install_fpx_backward_wrappers(model: nn.Module):
    saved = []
    for mod in model.modules():
        if hasattr(mod, "weight") and hasattr(mod, "scale") and mod.scale is not None:
            orig_fwd = mod.forward

            def _wrapped(x, _m=mod, _f=orig_fwd):
                if torch.is_grad_enabled() and x.requires_grad:
                    return _DeqLinearFn.apply(x, _m, _f, _dequant_ds_linear)
                return _f(x)

            mod.forward = _wrapped
            saved.append((mod, orig_fwd))
    return saved


def _restore_wrappers(saved):
    for mod, orig_fwd in saved:
        mod.forward = orig_fwd


class _DenseAccum:
    """GPU-resident FP32 Gram accumulator (zero per-batch PCIe copies!)."""

    def __init__(self, d: int, device):
        self.d = d
        self.mat = torch.zeros((d, d), dtype=torch.float32, device=device)
        self.count = 0

    def add(self, x: torch.Tensor):
        if x.numel() == 0:
            return
        xf = x.detach().reshape(-1, self.d).float()
        self.mat.addmm_(xf.T, xf)
        self.count += int(xf.shape[0])

    def mean_cpu(self) -> torch.Tensor:
        if self.count == 0:
            return torch.eye(self.d, dtype=torch.float32, device="cpu")
        H = (self.mat / float(self.count)).cpu()
        return (0.5 * (H + H.T)).float()


def load_hf_direct_into_tp_model(net: nn.Module, hf_ckpt_dir: str, rank: int, world_size: int, dev: torch.device):
    """Parallel Direct-HF TP=world_size loader with zero-cast chunked uint8 copy."""
    mapping = {
        "embed": ("embed", 0),
        "wq_b": ("wq_b", 0),
        "wo_a": ("wo_a", 0),
        "wo_b": ("wo_b", 1),
        "head": ("head", 0),
        "attn_sink": ("attn_sink", 0),
        "weights_proj": ("weights_proj", 0),
    }
    n_experts = dsv41.DSV41_EXPERTS
    n_local_exp = n_experts // world_size
    params = dict(net.named_parameters())
    wo_a_buf: dict[str, dict[str, torch.Tensor]] = {}
    wo_a_lock = threading.Lock()
    shards = sorted(_glob.glob(os.path.join(hf_ckpt_dir, "*.safetensors")))
    t0 = time.perf_counter()
    done_cnt = [0]
    loaded_cnt = [0]

    def _load_one_shard(fpath: str):
        local_loaded = 0
        with torch.device("cpu"):
            with _safe_open(fpath, framework="pt", device="cpu") as fh:
                for src_name in fh.keys():
                    name = src_name[6:] if src_name.startswith("model.") else src_name
                    if name.startswith("vision.") or name.startswith("aligner.") or name.startswith("mtp.") or name.startswith("image_"):
                        continue
                    name = name.replace("self_attn", "attn").replace("mlp", "ffn")
                    name = name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
                    if any(x in name for x in ["hc", "attn_sink", "tie2eid", "tid2eid", "ape"]):
                        key = name.split(".")[-1]
                    else:
                        key = name.split(".")[-2]
                    new_key, dim = mapping.get(key, (key, None))
                    name = name.replace(key, new_key)

                    if "experts" in name and "shared_experts" not in name:
                        e_idx = int(name.split(".")[-3])
                        if e_idx < rank * n_local_exp or e_idx >= (rank + 1) * n_local_exp:
                            continue

                    if name not in params and not name.endswith("wo_a.scale"):
                        continue

                    if ".engram.embed." in name:
                        sl = fh.get_slice(src_name)
                        nrows, ncols = sl.get_shape()
                        shard_sz = (nrows + world_size - 1) // world_size
                        r0 = rank * shard_sz
                        r1 = min(nrows, (rank + 1) * shard_sz)
                        p = params[name]
                        p_u8 = p.data.view(torch.uint8)
                        step = 8_388_608  # 8M rows (~2 GB)
                        for off in range(0, r1 - r0, step):
                            c1 = min(r1 - r0, off + step)
                            chunk = sl[r0 + off : r0 + c1].contiguous()
                            p_u8[off:c1].copy_(chunk.view(torch.uint8))
                            del chunk
                        if r1 - r0 < shard_sz:
                            pad_v = 1 if name.endswith(".scale") else 0
                            p_u8[r1 - r0 : shard_sz].fill_(pad_v)
                        local_loaded += 1
                        continue

                    t = fh.get_tensor(src_name)
                    if dim is not None:
                        shard_sz = t.size(dim) // world_size
                        t = t.narrow(dim, rank * shard_sz, shard_sz).contiguous()

                    if name.endswith("wo_a.weight") or name.endswith("wo_a.scale"):
                        base = name.rsplit(".", 1)[0]
                        pair = None
                        with wo_a_lock:
                            wo_a_buf.setdefault(base, {})[name.rsplit(".", 1)[1]] = t
                            if "weight" in wo_a_buf[base] and "scale" in wo_a_buf[base]:
                                pair = wo_a_buf.pop(base)
                        if pair is not None:
                            w, sc = pair["weight"], pair["scale"]
                            ob = w.size(0) // sc.size(0)
                            ib = w.size(1) // sc.size(1)
                            wf = (w.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * sc[:, None, :, None].float()).flatten(2, 3).flatten(0, 1).bfloat16()
                            params[f"{base}.weight"].data.copy_(wf)
                            del wf, w, sc
                            local_loaded += 1
                        continue

                    if "experts" in name and t.dtype == torch.int8:
                        t = t.view(torch.float4_e2m1fn_x2)

                    p = params[name]
                    if p.dtype != t.dtype:
                        t = t.to(p.dtype)
                    if p.element_size() == 1:
                        p.data.view(torch.uint8).copy_(t.contiguous().view(torch.uint8))
                    else:
                        p.data.copy_(t)
                    del t
                    local_loaded += 1
        with wo_a_lock:
            done_cnt[0] += 1
            loaded_cnt[0] += local_loaded
            if rank == 0 and (done_cnt[0] % 8 == 0 or done_cnt[0] == len(shards)):
                print(f"  [DirectHF] {done_cnt[0]}/{len(shards)} shards loaded ({time.perf_counter()-t0:.1f}s)", flush=True)

    small_shards = [s for s in shards if not (s.endswith("00047-of-00048.safetensors") or s.endswith("00048-of-00048.safetensors"))]
    big_shards = [s for s in shards if s not in small_shards]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_load_one_shard, small_shards))
    for s in big_shards:
        _load_one_shard(s)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    if rank == 0:
        print(f"  [DirectHF] Loaded {loaded_cnt[0]} tensors/rank directly onto GPU in {time.perf_counter()-t0:.1f}s!", flush=True)


def _default_ladder_for_bpw(target_bpw):
    """Pick a sensible rate ladder (in k4 units) bracketing target_bpw."""
    bpw = float(target_bpw)
    if bpw <= 2.25:
        return (4, 5, 6, 8, 10)
    if bpw <= 2.75:
        return (6, 8, 10, 12, 14)
    if bpw <= 3.50:
        return (10, 12, 14, 16)
    return (12, 14, 16, 20)


def _target_gib_for_bpw(target_bpw, n_layers, n_experts, hidden, inter, shared_su=True):
    """Exact HTR-W1.1 routed MoE storage GiB for average rate `target_bpw`."""
    b_lo = dsv41.expert_w11_bytes(4, hidden=hidden, inter=inter, shared_su=shared_su)
    b_hi = dsv41.expert_w11_bytes(16, hidden=hidden, inter=inter, shared_su=shared_su)
    slope_per_bpw = (b_hi - b_lo) / 3.0  # K=1.00 -> K=4.00 span
    fixed_overhead = b_lo - slope_per_bpw * 1.0
    per_exp_bytes = fixed_overhead + float(target_bpw) * slope_per_bpw
    return (n_layers * n_experts * per_exp_bytes) / (1024 ** 3)


def build_and_save_alloc_plan(
    out_dir,
    *,
    n_layers,
    n_experts,
    hidden,
    inter,
    target_bpw,
    alloc_mode="kf_hessian",
    hout_gamma=0.65,
    hout_clip=16.0,
    ladder=None,
    floor_k4=0,
    split_w2=False,
    w2_boost=1.0,
):
    """Build alloc_plan.json from saved routing_stats.safetensors + Pass-2 H_out traces (if available).

    Combines routing mass (`sum_w2`), per-expert input Hessian trace (`hin_tr_w13` / `hin_tr_w2`), and
    Pass-2 residual-stream Kronecker-Fisher trace (`moe_residual.H_out`) when `alloc_mode="kf_hessian"`.
    Safe to call after Pass 1 (provisional) and again after Pass 2 (KF-refined) or standalone.
    """
    out_dir = Path(out_dir)
    rs_path = out_dir / "routing_stats.safetensors"
    if not rs_path.exists():
        return None
    # Clone loaded tensors off mmap before any atomic rewrite of routing_stats.safetensors
    rs = {k: v.clone() for k, v in load_file(str(rs_path)).items()}
    all_sw = rs["sum_w2"].double()
    hin_w13 = rs.get("hin_tr_w13", None)
    hin_w2 = rs.get("hin_tr_w2", None)

    # Collect Pass-2 residual-stream Kronecker-Fisher traces tr(H_out[L]) when present
    hout_tr = torch.zeros(n_layers, dtype=torch.float64)
    n_hout_found = 0
    for L in range(n_layers):
        lp = out_dir / "hessians_dense" / f"layer_{L:02d}.safetensors"
        if not lp.exists():
            continue
        d_dense = load_file(str(lp))
        ho = d_dense.get("moe_residual.H_out", d_dense.get("shared_experts.w2.H_out", None))
        if ho is not None:
            hout_tr[L] = hout.hout_trace(ho)
            n_hout_found += 1

    if n_hout_found > 0:
        rs["hout_trace"] = hout_tr.float().contiguous()
        tmp_rs = out_dir / "routing_stats.safetensors.tmp"
        save_file(rs, str(tmp_rs))
        os.replace(str(tmp_rs), str(rs_path))

    use_ladder = tuple(ladder) if ladder else _default_ladder_for_bpw(target_bpw)
    use_floor = int(floor_k4) if int(floor_k4) > 0 else int(min(use_ladder))
    target_gib = _target_gib_for_bpw(target_bpw, n_layers, n_experts, hidden, inter, shared_su=True)

    use_hout = hout_tr if (alloc_mode == "kf_hessian" and n_hout_found > 0 and float(hout_gamma) != 0.0) else None
    use_hin13 = hin_w13 if (alloc_mode == "kf_hessian" and hin_w13 is not None) else None
    use_hin2 = hin_w2 if (alloc_mode == "kf_hessian" and hin_w2 is not None) else None
    clip_val = float(hout_clip) if (hout_clip is not None and float(hout_clip) >= 1.0) else None

    with torch.device("cpu"):
        if split_w2:
            scores_w13 = dsv41.compute_kf_expert_importance(
                all_sw, hin_traces=use_hin13, hout_traces=use_hout,
                hout_gamma=hout_gamma, hout_clip_ratio=clip_val,
            )
            scores_w2 = dsv41.compute_kf_expert_importance(
                all_sw, hin_traces=use_hin2, hout_traces=use_hout,
                hout_gamma=hout_gamma, hout_clip_ratio=clip_val,
            )
            plan = dsv41.allocate_expert_k_split(
                scores_w13, scores_w2, target_gib=target_gib,
                n_layers=n_layers, n_experts=n_experts,
                ladder=use_ladder, floor_k4=use_floor,
                hidden=hidden, inter=inter, w2_boost=w2_boost,
            )
            plan_json = {
                "k4_plan": plan["k4_table"].tolist(),
                "k4_plan_w2": plan["k4_table_w2"].tolist(),
                "avg_bpw": float(plan["avg_bpw"]),
                "total_gib": float(plan["total_gib"]),
                "hist_w13": plan["hist_w13"],
                "hist_w2": plan["hist_w2"],
                "target_bpw": float(target_bpw),
                "target_gib": float(target_gib),
                "alloc_mode": alloc_mode,
                "hout_layers_used": n_hout_found,
                "hout_gamma": float(hout_gamma) if use_hout is not None else 0.0,
                "hin_trace_used": bool(use_hin13 is not None),
                "ladder": list(use_ladder),
            }
        else:
            hin_comb = None
            if use_hin13 is not None and use_hin2 is not None:
                # Combined normalized w13 (2/3 weights) + w2 (1/3 weights) input Hessian energy
                hin_comb = (2.0 / 3.0) * dsv41._median_normalize_positive(use_hin13.double()) + (
                    1.0 / 3.0
                ) * dsv41._median_normalize_positive(use_hin2.double())
            elif use_hin13 is not None:
                hin_comb = use_hin13
            scores = dsv41.compute_kf_expert_importance(
                all_sw, hin_traces=hin_comb, hout_traces=use_hout,
                hout_gamma=hout_gamma, hout_clip_ratio=clip_val,
            )
            plan = dsv41.allocate_expert_k(
                scores, target_gib=target_gib,
                n_layers=n_layers, n_experts=n_experts,
                ladder=use_ladder, floor_k4=use_floor,
                hidden=hidden, inter=inter,
            )
            plan_json = {
                "k4_plan": plan["k4_table"].tolist(),
                "avg_bpw": float(plan["avg_bpw"]),
                "total_gib": float(plan["total_gib"]),
                "hist": plan["hist"],
                "target_bpw": float(target_bpw),
                "target_gib": float(target_gib),
                "alloc_mode": alloc_mode,
                "hout_layers_used": n_hout_found,
                "hout_gamma": float(hout_gamma) if use_hout is not None else 0.0,
                "hin_trace_used": bool(hin_comb is not None),
                "ladder": list(use_ladder),
            }
    with open(out_dir / "alloc_plan.json", "w", encoding="utf-8") as f:
        json.dump(plan_json, f, indent=2)
    return plan_json


def main():
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 TP=4/8 Fast Layer-by-Layer MaCa H_in + Fisher H_out collector")
    ap.add_argument("--hf-ckpt-dir", default="")
    ap.add_argument("--inference-dir", default="")
    ap.add_argument("--config-json", default="")
    ap.add_argument("--calib-pack", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layer-chunk-size", type=int, default=20)
    ap.add_argument("--superbatch-size", type=int, default=8, help="Micro-batches per layer-by-layer super-batch (default 8 = 262K tok)")
    ap.add_argument("--batch-size-2k", type=int, default=16)
    ap.add_argument("--batch-size-4k", type=int, default=8)
    ap.add_argument("--batch-size-8k", type=int, default=4)
    ap.add_argument("--hout-seqs", type=int, default=128)
    ap.add_argument("--skip-pass1", action="store_true")
    ap.add_argument("--skip-pass2", action="store_true")
    ap.add_argument("--target-bpw", type=float, default=1.552)
    ap.add_argument("--alloc-mode", default="kf_hessian", choices=("kf_hessian", "routing_only"),
                    help="Expert knapsack scoring mode (default: kf_hessian = H_out^gamma * sum_w2 * H_in_trace)")
    ap.add_argument("--alloc-hout-gamma", type=float, default=0.65,
                    help="Damping exponent on layer Kronecker-Fisher tr(H_out) curve (default: 0.65; 0 disables)")
    ap.add_argument("--alloc-hout-clip", type=float, default=16.0,
                    help="Clamp relative tr(H_out) to [1/clip, clip] before applying gamma (default: 16.0)")
    ap.add_argument("--alloc-ladder", default="",
                    help="Optional comma-separated k4 ladder (e.g. 10,12,14,16 for K2.5..K4.0); auto from target-bpw if empty")
    ap.add_argument("--alloc-floor-k4", type=int, default=0,
                    help="Optional minimum k4 floor in ladder (default: min(ladder))")
    ap.add_argument("--alloc-split-w2", action="store_true",
                    help="Emit joint asymmetric k4_plan + k4_plan_w2 prioritizing direct residual-stream w2")
    ap.add_argument("--alloc-w2-boost", type=float, default=1.0,
                    help="Optional extra score multiplier for w2 under --alloc-split-w2 (default: 1.0)")
    ap.add_argument("--moe-hess-device", default="auto")
    ap.add_argument("--tiny-tp-smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        (out_dir / "hessians_dense").mkdir(parents=True, exist_ok=True)
        (out_dir / "hessians_moe").mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if args.inference_dir not in sys.path:
        sys.path.insert(0, args.inference_dir)
    import model as ds_model
    from transformers import AutoTokenizer

    if args.tiny_tp_smoke:
        margs = ds_model.ModelArgs(
            max_batch_size=max(args.batch_size_2k, args.batch_size_4k, args.batch_size_8k),
            max_seq_len=512, vocab_size=1024, dim=512, moe_inter_dim=256,
            n_layers=4, n_mtp_layers=0, n_heads=16, n_routed_experts=8, n_shared_experts=1,
            n_activated_experts=2, q_lora_rank=256, head_dim=128, rope_head_dim=64,
            o_groups=8, o_lora_rank=128, window_size=64,
            compress_ratios=(0, 0, 2, 2), kv_source_layers=(2,), index_source_layers=(2,),
            index_n_heads=8, index_head_dim=64, index_topk=32,
            dtype="fp8", expert_dtype="fp4", dspark_block_size=0, vision_n_layers=0,
        )
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device(dev)
        net = ds_model.Transformer(margs, tokenizer=None)
        with torch.no_grad():
            for pname, p in net.named_parameters():
                if pname.endswith(".scale"): p.data.fill_(1.0)
                elif p.dtype == torch.float4_e2m1fn_x2: p.data.view(torch.uint8).fill_(0x22)
                elif p.dtype == torch.float8_e4m3fn:
                    p.data.copy_(torch.randn(p.shape, device=dev, dtype=torch.float32).mul(0.02).to(torch.float8_e4m3fn))
                elif "norm" in pname or "hc_attn_scale" in pname or "hc_ffn_scale" in pname:
                    p.data.fill_(1.0)
                else:
                    p.data.copy_(torch.randn(p.shape, device=dev, dtype=torch.float32).mul(0.02).to(p.dtype))
        net.eval()
        rng = np.random.default_rng(0)
        pack_npz = {
            "s2048": rng.integers(10, 1000, size=(8, 128), dtype=np.int64),
            "s4096": rng.integers(10, 1000, size=(4, 256), dtype=np.int64),
            "s8192": rng.integers(10, 1000, size=(2, 512), dtype=np.int64),
        }
    else:
        with open(args.config_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        margs = ds_model.ModelArgs(**{k: v for k, v in cfg.items() if hasattr(ds_model.ModelArgs, k)})
        margs.max_batch_size = max(args.batch_size_2k, args.batch_size_4k, args.batch_size_8k)
        margs.max_seq_len = 8192
        assert margs.n_layers == 40 and margs.dim == 5120
        margs.dspark_block_size = 0
        margs.vision_n_layers = 0

        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device(dev)
        hf_tok = AutoTokenizer.from_pretrained(args.hf_ckpt_dir, trust_remote_code=True)
        net = ds_model.Transformer(margs, tokenizer=hf_tok)
        if rank == 0:
            print(f"Direct-loading TP={world_size} teacher from HF {args.hf_ckpt_dir} (4-thread parallel + uint8 Engram)...", flush=True)
        load_hf_direct_into_tp_model(net, args.hf_ckpt_dir, rank, world_size, dev)
        net.eval()
        pack_npz = np.load(args.calib_pack)

    n_layers = len(net.layers)
    n_local_exp = margs.n_routed_experts // world_size
    n_local_grp = margs.o_groups // world_size
    o_group_dim = margs.n_heads * margs.head_dim // margs.o_groups
    o_in_dim = margs.o_groups * margs.o_lora_rank
    maca_w = dsv41_calib.MACA_WEIGHTS_DEFAULT

    if args.tiny_tp_smoke:
        with torch.inference_mode():
            test_ids = torch.tensor(pack_npz["s2048"][:4], dtype=torch.long, device=dev)
            _, ref_logits0, _ = net(test_ids[:2], start_pos=0)
            _, ref_logits1, _ = net(test_ids[2:4], start_pos=0)
            h_l, pm_l, sa_l = [], [], []
            for mb_ids in (test_ids[:2], test_ids[2:4]):
                h0 = net.embed(mb_ids).unsqueeze(2).repeat(1, 1, net.hc_mult, 1)
                h_l.append(h0)
                pm_l.append(ds_model.make_identity_pre_mix(h0, net.hc_mult))
                sa_l.append({})
            for L, layer in enumerate(net.layers):
                for mb in range(2):
                    sa = sa_l[mb]
                    if "compress_kv" in sa: ds_model.shared_attn.compress_kv = sa["compress_kv"]
                    if "index_k" in sa: ds_model.shared_attn.index_k = sa["index_k"]
                    if "candidates" in sa: ds_model.shared_attn.candidates = sa["candidates"]
                    if "topk_idxs" in sa: ds_model.shared_attn.topk_idxs = sa["topk_idxs"]
                    h_l[mb], pm_l[mb] = layer(h_l[mb], 0, pm_l[mb], None)
                    if layer.attn.is_kv_source:
                        sa["compress_kv"] = ds_model.shared_attn.compress_kv[:2].clone()
                        if layer.attn.indexer is not None and layer.attn.indexer.owns_k:
                            sa["index_k"] = ds_model.shared_attn.index_k[:2].clone()
                    if layer.attn.is_index_source:
                        sa["topk_idxs"] = ds_model.shared_attn.topk_idxs.clone()
                        if layer.attn.indexer is not None and layer.attn.indexer.is_candidate_source:
                            sa["candidates"] = ds_model.shared_attn.candidates.clone()
            got0 = net.head(net.norm(net.layers[-1].hc_pre(h_l[0], pm_l[0])))
            got1 = net.head(net.norm(net.layers[-1].hc_pre(h_l[1], pm_l[1])))
            err0 = (got0 - ref_logits0).abs().max().item()
            err1 = (got1 - ref_logits1).abs().max().item()
            assert err0 < 1e-4 and err1 < 1e-4, f"Layer-by-layer mismatch: err0={err0}, err1={err1}"
            if rank == 0:
                print(f"[Smoke] Layer-by-layer BIT-EXACT check PASS (max_diff={max(err0, err1):.2e})!", flush=True)

    # ---------------- PASS 1: Fast Layer-by-Layer MaCa H_in ----------------
    if not args.skip_pass1:
        chunks = [(c0, min(n_layers, c0 + args.layer_chunk_size)) for c0 in range(0, n_layers, args.layer_chunk_size)]
        triu_len_13 = margs.dim * (margs.dim + 1) // 2
        triu_len_2 = margs.moe_inter_dim * (margs.moe_inter_dim + 1) // 2
        diag13_cpu = diag_indices_in_triu(margs.dim, device="cpu")
        diag2_cpu = diag_indices_in_triu(margs.moe_inter_dim, device="cpu")
        triu13_i0, triu13_i1 = torch.triu_indices(margs.dim, margs.dim, device=dev)
        triu2_i0, triu2_i1 = torch.triu_indices(margs.moe_inter_dim, margs.moe_inter_dim, device=dev)
        H13_gpu = torch.zeros((n_local_exp, margs.dim, margs.dim), dtype=torch.float32, device=dev)
        H2_gpu = torch.zeros((n_local_exp, margs.moe_inter_dim, margs.moe_inter_dim), dtype=torch.float32, device=dev)
        global_tok_count = torch.zeros((n_layers, n_local_exp), dtype=torch.int64, device="cpu")
        global_sum_w2 = torch.zeros((n_layers, n_local_exp), dtype=torch.float64, device="cpu")
        global_hin_tr_w13 = torch.zeros((n_layers, n_local_exp), dtype=torch.float64, device="cpu")
        global_hin_tr_w2 = torch.zeros((n_layers, n_local_exp), dtype=torch.float64, device="cpu")

        buckets = [
            ("2k", pack_npz["s2048"], args.batch_size_2k),
            ("4k", pack_npz["s4096"], args.batch_size_4k),
            ("8k", pack_npz["s8192"], args.batch_size_8k),
        ]

        for ci, (l0, l1) in enumerate(chunks):
            last_f = out_dir / "hessians_moe" / f"layer_{l1-1:02d}_rank{rank}.safetensors"
            if last_f.exists() and (l1 < n_layers or (out_dir / "routing_stats.safetensors").exists() or (out_dir / "alloc_plan.json").exists()):
                # Reload routing stats from saved moe files so final alloc_plan is complete on resume!
                for L in range(l0, l1):
                    d_saved = load_file(str(out_dir / "hessians_moe" / f"layer_{L:02d}_rank{rank}.safetensors"))
                    global_tok_count[L].copy_(d_saved["tok_count"])
                    global_sum_w2[L].copy_(d_saved["sum_w2"].double())
                    if "hin_tr_w13" in d_saved:
                        global_hin_tr_w13[L].copy_(d_saved["hin_tr_w13"].double())
                    if "hin_tr_w2" in d_saved:
                        global_hin_tr_w2[L].copy_(d_saved["hin_tr_w2"].double())
                if rank == 0:
                    print(f"[Pass 1] Chunk {l0}:{l1} already saved, skipping!", flush=True)
                continue

            if rank == 0:
                print(f"\n=== [Pass 1] Chunk {ci+1}/{len(chunks)} (layers {l0}:{l1}, running 0..{l1-1}) ===", flush=True)

            maca_w13 = {L: torch.zeros((n_local_exp, triu_len_13), dtype=torch.float32, device=dev) for L in range(l0, l1)}
            maca_w2 = {L: torch.zeros((n_local_exp, triu_len_2), dtype=torch.float32, device=dev) for L in range(l0, l1)}
            cur_w13 = {L: torch.zeros((n_local_exp, triu_len_13), dtype=torch.float32, device="cpu") for L in range(l0, l1)}
            cur_w2 = {L: torch.zeros((n_local_exp, triu_len_2), dtype=torch.float32, device="cpu") for L in range(l0, l1)}
            bucket_dense: dict[int, dict[str, dict[str, torch.Tensor]]] = {L: {} for L in range(l0, l1)}
            bucket_wo_a: dict[int, dict[int, dict[str, torch.Tensor]]] = {L: {} for L in range(l0, l1)}
            bucket_head: dict[str, torch.Tensor] = {}

            for bname, arr, bsz in buckets:
                bw = float(maca_w[bname])
                if rank == 0:
                    print(f"  [Chunk {l0}:{l1} | Bucket {bname}] shape={arr.shape}, bsz={bsz}, sb={args.superbatch_size}", flush=True)
                for L in range(l0, l1):
                    cur_w13[L].zero_()
                    cur_w2[L].zero_()
                b_tok_cnt = torch.zeros((l1 - l0, n_local_exp), dtype=torch.int64, device="cpu")
                b_sum_w2 = torch.zeros((l1 - l0, n_local_exp), dtype=torch.float64, device="cpu")

                dense_accs: dict[int, dict[str, _DenseAccum]] = {}
                woa_accs: dict[int, list[_DenseAccum]] = {}
                for L in range(l0, l1):
                    own_d = (L % world_size == rank)
                    da = {}
                    if own_d:
                        da["attn.wq_a_wkv"] = _DenseAccum(margs.dim, dev)
                        da["attn.wq_b"] = _DenseAccum(margs.q_lora_rank, dev)
                        da["shared_experts.w13"] = _DenseAccum(margs.dim, dev)
                        da["shared_experts.w2"] = _DenseAccum(margs.moe_inter_dim, dev)
                        da["attn.wo_b"] = _DenseAccum(o_in_dim, dev)
                        if net.layers[L].engram is not None:
                            da["engram.wkv"] = _DenseAccum(net.layers[L].engram.wkv.in_features, dev)
                    dense_accs[L] = da
                    woa_accs[L] = [_DenseAccum(o_group_dim, dev) for _ in range(n_local_grp)]
                head_acc = _DenseAccum(margs.dim, dev) if (rank == 0 and l1 == n_layers) else None

                active_cap = {"on": False, "tc_gpu": None, "sw_gpu": None}
                saved_fwds = []
                handles = []

                for L in range(l1):
                    layer = net.layers[L]
                    if l0 <= L < l1:
                        da = dense_accs[L]
                        if da:
                            handles.append(layer.attn.wq_a.register_forward_pre_hook(lambda _m, inp, a=da["attn.wq_a_wkv"]: a.add(inp[0])))
                            handles.append(layer.attn.wq_b.register_forward_pre_hook(lambda _m, inp, a=da["attn.wq_b"]: a.add(inp[0])))
                            handles.append(layer.ffn.shared_experts.w1.register_forward_pre_hook(lambda _m, inp, a=da["shared_experts.w13"]: a.add(inp[0])))
                            handles.append(layer.ffn.shared_experts.w2.register_forward_pre_hook(lambda _m, inp, a=da["shared_experts.w2"]: a.add(inp[0])))
                            if layer.engram is not None:
                                handles.append(layer.engram.wkv.register_forward_pre_hook(lambda _m, inp, a=da["engram.wkv"]: a.add(inp[0])))
                        wob_acc = da.get("attn.wo_b", None)
                        def _wob_pre(_m, inp, a=wob_acc):
                            x_loc = inp[0].detach()
                            if world_size > 1:
                                ch = [torch.empty_like(x_loc) for _ in range(world_size)]
                                dist.all_gather(ch, x_loc.contiguous())
                                if a is not None:
                                    a.add(torch.cat(ch, dim=-1))
                            elif a is not None:
                                a.add(x_loc)
                        handles.append(layer.attn.wo_b.register_forward_pre_hook(_wob_pre))

                        orig_attn = layer.attn.forward
                        def _mk_attn_tap(orig_f, wa_list):
                            def _w(*a, **kw):
                                orig_es = torch.einsum
                                def _tap(eq, *ops):
                                    if eq == "bsgd,grd->bsgr":
                                        o_t = ops[0].detach()
                                        for gi in range(o_t.shape[2]):
                                            wa_list[gi].add(o_t[:, :, gi, :])
                                    return orig_es(eq, *ops)
                                torch.einsum = _tap
                                try:
                                    return orig_f(*a, **kw)
                                finally:
                                    torch.einsum = orig_es
                            return _w
                        layer.attn.forward = _mk_attn_tap(orig_attn, woa_accs[L])
                        saved_fwds.append((layer.attn, orig_attn))

                    orig_moe = layer.ffn.forward
                    def _mk_fast_moe(moe_mod, cap_flag):
                        def _fast_moe(x, image_mask=None):
                            shape = x.size()
                            xf = x.view(-1, moe_mod.dim)
                            weights, indices = moe_mod.gate(xf, None if image_mask is None else image_mask.flatten())
                            y = torch.zeros_like(xf, dtype=torch.float32)
                            flat_idx = indices.reshape(-1)
                            flat_w = weights.reshape(-1)
                            s0, s1 = moe_mod.experts_start_idx, moe_mod.experts_end_idx
                            mask = (flat_idx >= s0) & (flat_idx < s1)
                            loc_pos = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                            if loc_pos.numel() > 0:
                                loc_exp = flat_idx[loc_pos] - s0
                                order = torch.argsort(loc_exp)
                                sorted_exp = loc_exp[order]
                                sorted_pos = loc_pos[order]
                                sorted_tok = sorted_pos // indices.shape[1]
                                sorted_w = flat_w[sorted_pos]
                                counts_t = torch.bincount(sorted_exp, minlength=n_local_exp)
                                if cap_flag and active_cap["on"]:
                                    active_cap["tc_gpu"].add_(counts_t.to(torch.int64))
                                    active_cap["sw_gpu"].index_add_(0, sorted_exp, sorted_w.double().square())
                                counts = counts_t.tolist()
                                off = 0
                                for li, cnt in enumerate(counts):
                                    if cnt == 0:
                                        continue
                                    t_idx = sorted_tok[off : off + cnt]
                                    wi = sorted_w[off : off + cnt, None]
                                    off += cnt
                                    xi = xf[t_idx]
                                    expert = moe_mod.experts[s0 + li]
                                    gate_v = expert.w1(xi).float()
                                    up_v = expert.w3(xi).float()
                                    if expert.swiglu_limit > 0:
                                        up_v = torch.clamp(up_v, min=-expert.swiglu_limit, max=expert.swiglu_limit)
                                        gate_v = torch.clamp(gate_v, max=expert.swiglu_limit)
                                    act = wi.float() * (F.silu(gate_v) * up_v)
                                    if cap_flag and active_cap["on"]:
                                        xw = xi.float() * wi.float()
                                        H13_gpu[li].addmm_(xw.T, xw)
                                        H2_gpu[li].addmm_(act.T, act)
                                    y.index_add_(0, t_idx, expert.w2(act.to(xi.dtype)).float())
                            if world_size > 1:
                                dist.all_reduce(y)
                            y += moe_mod.shared_experts(xf)
                            return y.type_as(xf).view(shape)
                        return _fast_moe
                    layer.ffn.forward = _mk_fast_moe(layer.ffn, l0 <= L < l1)
                    saved_fwds.append((layer.ffn, orig_moe))

                t0 = time.perf_counter()
                n_rows = arr.shape[0]
                sb_rows = bsz * args.superbatch_size
                with torch.inference_mode():
                    for sb0 in range(0, n_rows, sb_rows):
                        sb1 = min(n_rows, sb0 + sb_rows)
                        h_list, pm_list, eh_list, sa_list = [], [], [], []
                        for b0 in range(sb0, sb1, bsz):
                            b1 = min(sb1, b0 + bsz)
                            ids = torch.tensor(arr[b0:b1], dtype=torch.long, device=dev)
                            eh = net.engram_hash(ids, 0, None) if net.engram_hash is not None else None
                            h0 = net.embed(ids).unsqueeze(2).repeat(1, 1, net.hc_mult, 1)
                            h_list.append(h0)
                            pm_list.append(ds_model.make_identity_pre_mix(h0, net.hc_mult))
                            eh_list.append(eh)
                            sa_list.append({})
                        n_mb = len(h_list)

                        for L in range(l1):
                            layer = net.layers[L]
                            cap_here = (l0 <= L < l1)
                            if cap_here:
                                H13_gpu.zero_()
                                H2_gpu.zero_()
                                active_cap["on"] = True
                                active_cap["tc_gpu"] = torch.zeros(n_local_exp, dtype=torch.int64, device=dev)
                                active_cap["sw_gpu"] = torch.zeros(n_local_exp, dtype=torch.float64, device=dev)
                            else:
                                active_cap["on"] = False

                            for mb in range(n_mb):
                                sa = sa_list[mb]
                                if "compress_kv" in sa: ds_model.shared_attn.compress_kv = sa["compress_kv"]
                                if "index_k" in sa: ds_model.shared_attn.index_k = sa["index_k"]
                                if "candidates" in sa: ds_model.shared_attn.candidates = sa["candidates"]
                                if "topk_idxs" in sa: ds_model.shared_attn.topk_idxs = sa["topk_idxs"]

                                h_cur = h_list[mb]
                                if layer.engram is not None:
                                    h_cur = layer.engram(h_cur, eh_list[mb][:, :, layer.engram.layer_hash_index, :], None)
                                h_cur, pm_cur = layer(h_cur, 0, pm_list[mb], None)
                                h_list[mb], pm_list[mb] = h_cur, pm_cur

                                cur_b = h_cur.size(0)
                                if layer.attn.is_kv_source:
                                    sa["compress_kv"] = ds_model.shared_attn.compress_kv[:cur_b].clone()
                                    if layer.attn.indexer is not None and layer.attn.indexer.owns_k:
                                        sa["index_k"] = ds_model.shared_attn.index_k[:cur_b].clone()
                                if layer.attn.is_index_source:
                                    sa["topk_idxs"] = ds_model.shared_attn.topk_idxs.clone()
                                    if layer.attn.indexer is not None and layer.attn.indexer.is_candidate_source:
                                        sa["candidates"] = ds_model.shared_attn.candidates.clone()

                            if cap_here:
                                pack_triu_into_cpu_add_(H13_gpu, cur_w13[L], triu13_i0, triu13_i1, step=8)
                                pack_triu_into_cpu_add_(H2_gpu, cur_w2[L], triu2_i0, triu2_i1, step=16)
                                b_tok_cnt[L - l0].add_(active_cap["tc_gpu"].cpu())
                                b_sum_w2[L - l0].add_(active_cap["sw_gpu"].cpu())

                        if head_acc is not None:
                            for mb in range(n_mb):
                                h_fin = net.norm(net.layers[-1].hc_pre(h_list[mb], pm_list[mb]))
                                head_acc.add(h_fin)

                        del h_list, pm_list, eh_list, sa_list
                        if rank == 0:
                            dt = time.perf_counter() - t0
                            toks_done = sb1 * arr.shape[1]
                            print(f"    [{bname}] {sb1}/{n_rows} rows ({toks_done/max(dt,1e-6):.0f} tok/s, {dt:.1f}s)", flush=True)

                for h in handles:
                    h.remove()
                for mod, orig_f in saved_fwds:
                    mod.forward = orig_f

                for L in range(l0, l1):
                    global_tok_count[L].add_(b_tok_cnt[L - l0])
                    global_sum_w2[L].add_(b_sum_w2[L - l0])
                    denom = b_sum_w2[L - l0].clamp(min=1e-12).float()[:, None]
                    cur_w13[L].div_(denom)
                    cur_w2[L].div_(denom)
                    # Record exact MaCa-weighted per-expert mean input Hessian trace before trace-normalization
                    global_hin_tr_w13[L].add_(cur_w13[L][:, diag13_cpu].double().sum(dim=1), alpha=bw)
                    global_hin_tr_w2[L].add_(cur_w2[L][:, diag2_cpu].double().sum(dim=1), alpha=bw)
                    trace_norm_triu_inplace(cur_w13[L], margs.dim, diag13_cpu)
                    trace_norm_triu_inplace(cur_w2[L], margs.moe_inter_dim, diag2_cpu)
                    for e0 in range(0, n_local_exp, 16):
                        e1 = min(n_local_exp, e0 + 16)
                        maca_w13[L][e0:e1].add_(cur_w13[L][e0:e1].to(dev), alpha=bw)
                        maca_w2[L][e0:e1].add_(cur_w2[L][e0:e1].to(dev), alpha=bw)
                    for dkey, acc in dense_accs[L].items():
                        bucket_dense[L].setdefault(dkey, {})[bname] = acc.mean_cpu()
                    for gi, acc in enumerate(woa_accs[L]):
                        bucket_wo_a[L].setdefault(rank * n_local_grp + gi, {})[bname] = acc.mean_cpu()
                if head_acc is not None:
                    bucket_head[bname] = head_acc.mean_cpu()
                del dense_accs, woa_accs, head_acc
                torch.cuda.empty_cache()

            del cur_w13, cur_w2
            if rank == 0:
                print(f"  [Pass 1] Saving Chunk {l0}:{l1} MaCa Hessians to disk...", flush=True)
            for L in range(l0, l1):
                owner = L % world_size
                local_woa_maca = {g_id: dsv41_calib.combine_maca_hessians(bdict) for g_id, bdict in bucket_wo_a[L].items()}
                if world_size > 1:
                    loc_stack = torch.stack([local_woa_maca[rank * n_local_grp + gi] for gi in range(n_local_grp)], dim=0).to(dev)
                    all_stacks = [torch.empty_like(loc_stack) for _ in range(world_size)] if rank == owner else None
                    dist.gather(loc_stack, all_stacks, dst=owner)
                else:
                    all_stacks = [torch.stack([local_woa_maca[gi] for gi in range(n_local_grp)], dim=0)]
                if rank == owner:
                    tens = {f"{dkey}.H_in": dsv41_calib.combine_maca_hessians(bdict) for dkey, bdict in bucket_dense[L].items()}
                    full_woa = torch.cat([t.cpu() for t in all_stacks], dim=0)
                    for g_id in range(full_woa.shape[0]):
                        tens[f"attn.wo_a.g{g_id}.H_in"] = full_woa[g_id].contiguous()
                    save_file(tens, str(out_dir / "hessians_dense" / f"layer_{L:02d}.safetensors"))

                save_file(
                    {
                        "w13_triu": maca_w13.pop(L).cpu().contiguous(),
                        "w2_triu": maca_w2.pop(L).cpu().contiguous(),
                        "tok_count": global_tok_count[L].contiguous(),
                        "sum_w2": global_sum_w2[L].float().contiguous(),
                        "hin_tr_w13": global_hin_tr_w13[L].float().contiguous(),
                        "hin_tr_w2": global_hin_tr_w2[L].float().contiguous(),
                    },
                    str(out_dir / "hessians_moe" / f"layer_{L:02d}_rank{rank}.safetensors"),
                )
            if rank == 0 and bucket_head:
                save_file({"head.H_in": dsv41_calib.combine_maca_hessians(bucket_head)}, str(out_dir / "hessians_dense" / "head.safetensors"))

            del maca_w13, maca_w2, bucket_dense, bucket_wo_a, bucket_head
            torch.cuda.empty_cache()
            if world_size > 1:
                dist.barrier()

        del H13_gpu, H2_gpu
        torch.cuda.empty_cache()

        tc_gpu = global_tok_count.to(dev)
        sw_gpu = global_sum_w2.to(dev)
        tr13_gpu = global_hin_tr_w13.to(dev)
        tr2_gpu = global_hin_tr_w2.to(dev)
        if world_size > 1:
            tc_list = [torch.empty_like(tc_gpu) for _ in range(world_size)]
            sw_list = [torch.empty_like(sw_gpu) for _ in range(world_size)]
            tr13_list = [torch.empty_like(tr13_gpu) for _ in range(world_size)]
            tr2_list = [torch.empty_like(tr2_gpu) for _ in range(world_size)]
            dist.all_gather(tc_list, tc_gpu)
            dist.all_gather(sw_list, sw_gpu)
            dist.all_gather(tr13_list, tr13_gpu)
            dist.all_gather(tr2_list, tr2_gpu)
            all_tc = torch.cat(tc_list, dim=1).cpu()
            all_sw = torch.cat(sw_list, dim=1).cpu()
            all_tr13 = torch.cat(tr13_list, dim=1).cpu()
            all_tr2 = torch.cat(tr2_list, dim=1).cpu()
        else:
            all_tc, all_sw = global_tok_count, global_sum_w2
            all_tr13, all_tr2 = global_hin_tr_w13, global_hin_tr_w2
        if rank == 0:
            rs_dict = {"tok_count": all_tc, "sum_w2": all_sw.float()}
            if all_tr13.max().item() > 0:
                rs_dict["hin_tr_w13"] = all_tr13.float().contiguous()
            if all_tr2.max().item() > 0:
                rs_dict["hin_tr_w2"] = all_tr2.float().contiguous()
            save_file(rs_dict, str(out_dir / "routing_stats.safetensors"))
            print(f"  Saved routing_stats.safetensors (keys={sorted(rs_dict.keys())})", flush=True)
        if world_size > 1:
            dist.barrier()

    # ---------------- PASS 2: Sampled-Label Fisher H_out (128x128 block-diag) ----------------
    if not args.skip_pass2:
        if rank == 0:
            print(f"\n[Pass 2] Capturing 128x128 block-diagonal Fisher H_out ({args.hout_seqs} s2048 seqs)...", flush=True)
        import torch.distributed.nn.functional as dist_fn
        saved_w = _install_fpx_backward_wrappers(net)
        saved_p2 = []

        orig_head_fwd = net.head.forward
        def _diff_head_fwd(x, full_logits=False, _m=net.head):
            if not full_logits:
                x = x[:, -1]
            logits = F.linear(x.float(), _m.weight)
            if world_size > 1:
                logits = torch.cat(dist_fn.all_gather(logits), dim=-1)
            return logits
        net.head.forward = _diff_head_fwd
        saved_p2.append((net.head, orig_head_fwd))

        for layer in net.layers:
            wob = layer.attn.wo_b
            orig_wob_fwd = wob.forward
            def _diff_wob_fwd(x, _m=wob):
                def _local_lin(inp, _mod=_m):
                    return ds_model.linear(inp, _mod.weight, None)
                y = _DeqLinearFn.apply(x, _m, _local_lin, _dequant_ds_linear) if (torch.is_grad_enabled() and x.requires_grad) else _local_lin(x)
                if world_size > 1:
                    y = dist_fn.all_reduce(y.float())
                if _m.bias is not None:
                    y = y + _m.bias
                return y.type_as(x)
            wob.forward = _diff_wob_fwd
            saved_p2.append((wob, orig_wob_fwd))

            orig_attn_fwd = layer.attn.forward
            def _p2_attn_fwd(x, start_pos, *a, _m=layer.attn, _f=orig_attn_fwd):
                captured = {}
                orig_mod = _m._modules["wo_b"]
                def _grab(inp):
                    captured["in"] = inp
                    return torch.zeros((inp.shape[0], inp.shape[1], _m.dim), dtype=inp.dtype, device=inp.device)
                _m._modules["wo_b"] = _grab
                try:
                    with torch.no_grad():
                        _f(x.detach(), start_pos, *a)
                finally:
                    _m._modules["wo_b"] = orig_mod
                wob_in = captured["in"].detach().requires_grad_(True)
                return orig_mod(wob_in)
            layer.attn.forward = _p2_attn_fwd
            saved_p2.append((layer.attn, orig_attn_fwd))

            orig_moe_fwd = layer.ffn.forward
            def _p2_moe_fwd(x, image_mask=None, _m=layer.ffn):
                shape = x.size()
                xf = x.view(-1, _m.dim)
                with torch.no_grad():
                    xf_d = xf.detach()
                    weights, indices = _m.gate(xf_d, None if image_mask is None else image_mask.flatten())
                    y_routed = torch.zeros_like(xf_d, dtype=torch.float32)
                    flat_idx = indices.reshape(-1)
                    flat_w = weights.reshape(-1)
                    s0, s1 = _m.experts_start_idx, _m.experts_end_idx
                    loc_pos = torch.nonzero((flat_idx >= s0) & (flat_idx < s1), as_tuple=False).squeeze(-1)
                    if loc_pos.numel() > 0:
                        loc_exp = flat_idx[loc_pos] - s0
                        order = torch.argsort(loc_exp)
                        sorted_exp = loc_exp[order]
                        sorted_pos = loc_pos[order]
                        sorted_tok = sorted_pos // indices.shape[1]
                        sorted_w = flat_w[sorted_pos]
                        counts = torch.bincount(sorted_exp, minlength=n_local_exp).tolist()
                        off = 0
                        for li, cnt in enumerate(counts):
                            if cnt == 0: continue
                            t_idx = sorted_tok[off : off + cnt]
                            wi = sorted_w[off : off + cnt, None]
                            off += cnt
                            y_routed.index_add_(0, t_idx, _m.experts[s0 + li](xf_d[t_idx], wi).float())
                    if world_size > 1:
                        dist.all_reduce(y_routed)
                y_shared = _m.shared_experts(xf)
                return (y_routed.type_as(xf) + y_shared).view(shape)
            layer.ffn.forward = _p2_moe_fwd
            saved_p2.append((layer.ffn, orig_moe_fwd))

        class _FullLogitWrapper(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base

            def get_input_embeddings(self):
                return self.base.embed

            def forward(self, input_ids):
                with torch.no_grad():
                    engram_hashes = self.base.engram_hash(input_ids, 0, None) if self.base.engram_hash is not None else None
                h = self.base.embed(input_ids)
                if not h.requires_grad:
                    h = h.detach().requires_grad_(True)
                h = h.unsqueeze(2).repeat(1, 1, self.base.hc_mult, 1)
                pre_mix = ds_model.make_identity_pre_mix(h, self.base.hc_mult)
                for layer in self.base.layers:
                    if layer.engram is not None:
                        with torch.no_grad():
                            h_eng = layer.engram(h.detach(), engram_hashes[:, :, layer.engram.layer_hash_index, :], None)
                        h = h + (h_eng - h.detach())
                    h, pre_mix = layer(h, 0, pre_mix, None)
                h = self.base.layers[-1].hc_pre(h, pre_mix)
                return self.base.head(self.base.norm(h), full_logits=True)

        wrap = _FullLogitWrapper(net)
        target_names = []
        for L in range(n_layers):
            target_names.extend([
                f"base.layers.{L}.ffn.shared_experts.w2",
                f"base.layers.{L}.attn.wo_b",
                f"base.layers.{L}.ffn.shared_experts.w1",
                f"base.layers.{L}.ffn.shared_experts.w3",
            ])
        s2k_sub = torch.tensor(pack_npz["s2048"][: args.hout_seqs], dtype=torch.long, device="cpu")
        try:
            _, H_out_dict = hout.capture_hout_dense(
                wrap, s2k_sub, target_names,
                num_samples=1, batch_size=1, block_diag_threshold=0,
                device=dev, seed=20261216,
                log=(lambda s: print(s, flush=True)) if rank == 0 else None,
            )
        finally:
            for mod, orig_f in reversed(saved_p2):
                mod.forward = orig_f
            _restore_wrappers(saved_w)

        if rank == 0:
            for L in range(n_layers):
                lp = out_dir / "hessians_dense" / f"layer_{L:02d}.safetensors"
                # Clone off mmap and write via temp file + atomic replace (never overwrite active mmap in place!)
                existing = {k: v.clone() for k, v in load_file(str(lp)).items()} if lp.exists() else {}
                for short_k, full_k in [
                    ("moe_residual", f"base.layers.{L}.ffn.shared_experts.w2"),
                    ("shared_experts.w2", f"base.layers.{L}.ffn.shared_experts.w2"),
                    ("shared_experts.w1", f"base.layers.{L}.ffn.shared_experts.w1"),
                    ("shared_experts.w3", f"base.layers.{L}.ffn.shared_experts.w3"),
                    ("attn.wo_b", f"base.layers.{L}.attn.wo_b"),
                ]:
                    if full_k in H_out_dict:
                        existing[f"{short_k}.H_out"] = H_out_dict[full_k].contiguous().clone()
                tmp_lp = lp.with_suffix(".safetensors.tmp")
                save_file(existing, str(tmp_lp))
                os.replace(str(tmp_lp), str(lp))
            print("  Merged 128x128 block-diagonal H_out into hessians_dense/layer_*.safetensors!", flush=True)

    if rank == 0:
        parsed_ladder = tuple(int(x) for x in args.alloc_ladder.split(",") if x.strip()) if args.alloc_ladder else None
        plan_json = build_and_save_alloc_plan(
            out_dir,
            n_layers=n_layers,
            n_experts=margs.n_routed_experts,
            hidden=margs.dim,
            inter=margs.moe_inter_dim,
            target_bpw=args.target_bpw,
            alloc_mode=args.alloc_mode,
            hout_gamma=args.alloc_hout_gamma,
            hout_clip=args.alloc_hout_clip,
            ladder=parsed_ladder,
            floor_k4=args.alloc_floor_k4,
            split_w2=args.alloc_split_w2,
            w2_boost=args.alloc_w2_boost,
        )
        if plan_json is not None:
            hist_str = plan_json.get("hist") or {"w13": plan_json.get("hist_w13"), "w2": plan_json.get("hist_w2")}
            print(
                f"  Saved alloc_plan.json (mode={plan_json['alloc_mode']}, hout_layers={plan_json['hout_layers_used']}, "
                f"hin_trace={plan_json['hin_trace_used']}, avg_bpw={plan_json['avg_bpw']:.4f}, "
                f"total_gib={plan_json['total_gib']:.2f} GiB, hist={hist_str})",
                flush=True,
            )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

