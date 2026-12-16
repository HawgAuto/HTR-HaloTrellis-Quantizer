#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 live teacher MaCa H_in + sampled-label Fisher H_out capture harness
for 8x H100 / 8x B200 (TP=8 / EP=8) using DeepSeek's official inference/model.py.

Captures in two clean passes:
  Pass 1 (torch.inference_mode, full 7.86M-token MaCa pack s2048/s4096/s8192):
    - Dense & shared H_in: wq_a, wq_b, wkv, wo_a.g0..7 (per-group [4096,4096]),
      wo_b (all-gathered full [8192,8192] across TP ranks!), shared_experts.w13/w2,
      engram.wkv (L1, L14), and final head (lm_head).
    - Routed MoE (expert-parallel, 48 experts/rank on TP=8, zero cross-rank Hessian comms):
      * w13 H_in weighted by w_route^2 (sqrtsoftplus * 1.5), + tok_count & sum_w2 stats
        for global knapsack allocation (allocate_expert_k) & softp_sq_blend tail stabilization.
      * w2 H_in UNWEIGHTED (NO double-weighting: Expert.forward already multiplies w_route before w2!).
    - Memory-safe chunked layer groups (--capture-layers L0:L1) + FP32 upper-triangle packing
      so host RAM stays bounded even on 1 TB nodes.

  Pass 2 (sampled-label Fisher H_out, ~128 s2048 seqs = ~262K tokens):
    - Wraps FP8/FP4 Linear.forward with an exact custom autograd.Function backward
      (grad_input = grad_output @ dequant(W), zero parameter grads) so gradients flow cleanly
      through quantized teacher weights.
    - Captures exact 128x128 block-diagonal H_out on shared_experts.w2 (shared across all 384
      routed w2 down_projs in that layer via hout.share_dense_hout_for_moe_down!), plus
      wo_b, wq_a, wkv, shared_experts.w1/w3.

  Output layout (directly consumed by htr/dsv41_encode.py):
    <out_dir>/
      routing_stats.safetensors         # tok_count [40, 384], sum_w2 [40, 384]
      alloc_plan.json                   # global convex knapsack K-allocation (k4_plan [40, 384])
      hessians_dense/
        layer_{L:02d}.safetensors       # H_in + H_out for dense/shared/engram (preserved for Phase-2 SO4!)
        head.safetensors                # lm_head H_in [5120, 5120]
      hessians_moe/
        layer_{L:02d}_rank{r}.safetensors  # upper-tri packed w13 & w2 H_in for rank r's local experts
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

from htr import dsv41, dsv41_calib, hout


def pack_triu_fp32(H: torch.Tensor) -> torch.Tensor:
    """Pack symmetric [..., d, d] tensor into upper-triangular FP32 [..., d*(d+1)//2] (2x smaller on disk/RAM)."""
    d = H.shape[-1]
    idx = torch.triu_indices(d, d, device=H.device)
    H32 = (0.5 * (H + H.transpose(-1, -2))).float()
    return H32[..., idx[0], idx[1]].contiguous()


def unpack_triu_fp32(packed: torch.Tensor, d: int) -> torch.Tensor:
    """Inverse of pack_triu_fp32 -> symmetric FP32 [..., d, d]."""
    idx = torch.triu_indices(d, d, device=packed.device)
    out = torch.zeros((*packed.shape[:-1], d, d), dtype=torch.float32, device=packed.device)
    out[..., idx[0], idx[1]] = packed.float()
    out[..., idx[1], idx[0]] = packed.float()
    return out


class _DeqLinearFn(torch.autograd.Function):
    """Forward uses the module's exact fast FP8/FP4 forward; backward propagates grad_input via dequant(W)."""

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
    """Dequantize a DeepSeek-V4.1 Linear (BF16, FP8 32x32, or FP4 1x32) to BF16 [out, in] for H_out backward."""
    w = mod.weight
    sc = getattr(mod, "scale", None)
    if sc is None:
        return w.bfloat16()
    if w.dtype == torch.float8_e4m3fn:
        return dsv41.unpack_dsv41_fp8_dense(w, sc).bfloat16()
    w_i8 = w.view(torch.int8) if w.dtype != torch.int8 else w
    return dsv41.unpack_dsv41_fp4_expert(w_i8, sc).bfloat16()


def _install_fpx_backward_wrappers(model: nn.Module):
    """Wrap Linear modules that hold quantized weights so autograd flows during Pass-2 H_out capture."""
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
    """FP64 CPU Gram accumulator for a single [d, d] matrix, accumulated per-batch on GPU in FP32."""

    def __init__(self, d: int):
        self.d = d
        self.mat = torch.zeros((d, d), dtype=torch.float64, device="cpu")
        self.count = 0

    def add(self, x: torch.Tensor):
        if x.numel() == 0:
            return
        xf = x.detach().reshape(-1, self.d).float()
        g = (xf.T @ xf).to(device="cpu", dtype=torch.float64)
        self.mat.add_(g)
        self.count += int(xf.shape[0])

    def mean(self) -> torch.Tensor:
        if self.count == 0:
            return torch.eye(self.d, dtype=torch.float32)
        H = self.mat / float(self.count)
        return (0.5 * (H + H.T)).float()


class _LayerPass1State:
    """Per-layer Pass-1 H_in accumulators for ONE MaCa bucket (2k, 4k, or 8k) on one TP/EP rank."""

    def __init__(self, layer_id: int, local_experts: int, n_local_groups: int,
                 hidden: int, q_lora: int, inter: int, o_in: int, o_group_dim: int,
                 has_engram: bool, engram_in: int, capture_moe: bool, own_dense: bool, own_wo_b: bool,
                 moe_dev="cpu"):
        self.layer_id = layer_id
        self.capture_moe = capture_moe
        self.own_dense = own_dense
        self.own_wo_b = own_wo_b
        self.dense: dict[str, _DenseAccum] = {}
        if own_dense:
            self.dense["attn.wq_a_wkv"] = _DenseAccum(hidden)
            self.dense["attn.wq_b"] = _DenseAccum(q_lora)
            self.dense["shared_experts.w13"] = _DenseAccum(hidden)
            self.dense["shared_experts.w2"] = _DenseAccum(inter)
            if has_engram:
                self.dense["engram.wkv"] = _DenseAccum(engram_in)
        if own_wo_b:
            self.dense["attn.wo_b"] = _DenseAccum(o_in)
        self.wo_a_local = [_DenseAccum(o_group_dim) for _ in range(n_local_groups)]

        self.tok_count = torch.zeros(local_experts, dtype=torch.int64)
        self.sum_w2 = torch.zeros(local_experts, dtype=torch.float64)
        if capture_moe:
            self.H_w13 = torch.zeros((local_experts, hidden, hidden), dtype=torch.float32, device=moe_dev)
            self.H_w2 = torch.zeros((local_experts, inter, inter), dtype=torch.float32, device=moe_dev)
        else:
            self.H_w13 = None
            self.H_w2 = None


def _run_synthetic_tp_test(out_dir: Path):
    """Self-contained synthetic GPU test verifying triu pack/unpack roundtrip and sampled-label Fisher
    H_out backward across FP8-quantized Linear modules."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d, inter, E = 256, 128, 4

    A = torch.randn(E, d, d)
    A = 0.5 * (A + A.transpose(-1, -2))
    assert torch.equal(unpack_triu_fp32(pack_triu_fp32(A), d), A)

    class _ToyFP8Linear(nn.Module):
        def __init__(self, inf, outf):
            super().__init__()
            W = torch.randn(outf, inf, device=dev) * 0.05
            Wb = W.reshape(outf // 32, 32, inf // 32, 32)
            amax = Wb.abs().amax(dim=(1, 3)).clamp(min=1e-6)
            exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
            sc_f = torch.pow(2.0, exp)
            q = (Wb / sc_f[:, None, :, None]).clamp(-448.0, 448.0).reshape(outf, inf).to(torch.float8_e4m3fn)
            sc_u8 = (exp.to(torch.int32) + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
            self.weight = nn.Parameter(q, requires_grad=False)
            self.scale = nn.Parameter(sc_u8, requires_grad=False)

        def forward(self, x):
            W = dsv41.unpack_dsv41_fp8_dense(self.weight, self.scale).to(x.dtype)
            return F.linear(x, W)

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, d, device=dev, dtype=torch.bfloat16)
            self.w1 = _ToyFP8Linear(d, inter)
            self.w2 = _ToyFP8Linear(inter, d)
            self.head = nn.Linear(d, 64, bias=False, device=dev, dtype=torch.bfloat16)

        def forward(self, ids):
            h = self.emb(ids)
            h = h + self.w2(F.silu(self.w1(h)))
            return self.head(h)

    m = _ToyModel().eval()
    saved = _install_fpx_backward_wrappers(m)
    try:
        toks = torch.randint(0, 64, (4, 32), device=dev)
        Hin, Hout = hout.capture_hout_dense(
            m, toks, ["w1", "w2"], num_samples=1, batch_size=2, block_diag_threshold=0, device=dev
        )
        assert Hin["w2"].shape == (inter, inter) and torch.isfinite(Hin["w2"]).all()
        assert Hout["w2"].shape == (d // 128, 128, 128) and torch.isfinite(Hout["w2"]).all()
        assert Hout["w2"].diagonal(dim1=1, dim2=2).mean().item() > 0.0
    finally:
        _restore_wrappers(saved)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({"w2.H_in": Hin["w2"], "w2.H_out": Hout["w2"]}, str(out_dir / "synthetic_hout_check.safetensors"))
    print("dsv41_collect_hessians --synthetic-tp-test PASS (triu exact + FP8 autograd H_out verified!)")


def main():
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 TP=8 MaCa H_in + H_out Hessian collector")
    ap.add_argument("--mp-ckpt-dir", default="", help="Directory containing model{r}-mp{W}.safetensors + tokenizer")
    ap.add_argument("--inference-dir", default="", help="Directory containing DeepSeek inference/model.py + engram.py")
    ap.add_argument("--config-json", default="", help="Path to DeepSeek-V4.1 config.json")
    ap.add_argument("--calib-pack", default="", help="Path to dsv41_maca_8m.npz (or dsv41_maca_selfgen_8m.npz)")
    ap.add_argument("--out-dir", required=True, help="Output directory for Hessians + routing stats + alloc_plan.json")
    ap.add_argument("--capture-layers", default="0:40", help="Layer range L0:L1 for routed MoE H_in (default 0:40)")
    ap.add_argument("--moe-hess-device", choices=["auto", "cuda", "cpu"], default="auto", help="Where to hold active layer-chunk MoE Hessians during Pass 1 (cuda avoids PCIe bottleneck on H200/B300!)")
    ap.add_argument("--batch-size-2k", type=int, default=4)
    ap.add_argument("--batch-size-4k", type=int, default=2)
    ap.add_argument("--batch-size-8k", type=int, default=1)
    ap.add_argument("--hout-seqs", type=int, default=128, help="Number of s2048 sequences for Pass-2 Fisher H_out")
    ap.add_argument("--skip-pass1", action="store_true", help="Skip Pass-1 H_in capture")
    ap.add_argument("--skip-pass2", action="store_true", help="Skip Pass-2 H_out capture")
    ap.add_argument("--target-bpw", type=float, default=1.552, help="Target average routed MoE bpw for knapsack plan")
    ap.add_argument("--synthetic-tp-test", action="store_true", help="Run self-contained FP8 H_out + triu test")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.synthetic_tp_test:
        _run_synthetic_tp_test(out_dir)
        return

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    l0, l1 = (int(x) for x in args.capture_layers.split(":"))
    if rank == 0:
        (out_dir / "hessians_dense").mkdir(parents=True, exist_ok=True)
        (out_dir / "hessians_moe").mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if args.inference_dir not in sys.path:
        sys.path.insert(0, args.inference_dir)
    import model as ds_model
    from safetensors.torch import load_model
    from transformers import AutoTokenizer

    with open(args.config_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    margs = ds_model.ModelArgs(**{k: v for k, v in cfg.items() if hasattr(ds_model.ModelArgs, k)})
    margs.max_batch_size = max(args.batch_size_2k, args.batch_size_4k, args.batch_size_8k)
    margs.max_seq_len = 8192

    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(dev)
    hf_tok = AutoTokenizer.from_pretrained(args.mp_ckpt_dir, trust_remote_code=True)
    net = ds_model.Transformer(margs, tokenizer=hf_tok)
    ckpt_file = os.path.join(args.mp_ckpt_dir, f"model{rank}-mp{world_size}.safetensors")
    if rank == 0:
        print(f"Loading TP={world_size} teacher from {args.mp_ckpt_dir} (capture layers {l0}:{l1})...", flush=True)
    load_model(net, ckpt_file)
    net.eval()

    pack_npz = np.load(args.calib_pack)
    n_layers = len(net.layers)
    n_local_exp = margs.n_routed_experts // world_size
    n_local_grp = margs.o_groups // world_size

    # ---------------- PASS 1: Full MaCa H_in (torch.inference_mode) ----------------
    if not args.skip_pass1:
        buckets = [
            ("2k", pack_npz["s2048"], args.batch_size_2k),
            ("4k", pack_npz["s4096"], args.batch_size_4k),
            ("8k", pack_npz["s8192"], args.batch_size_8k),
        ]
        bucket_dense: dict[int, dict[str, dict[str, torch.Tensor]]] = {L: {} for L in range(n_layers)}
        bucket_wo_a: dict[int, dict[int, dict[str, torch.Tensor]]] = {L: {} for L in range(n_layers)}
        bucket_moe_w13: dict[int, dict[str, torch.Tensor]] = {L: {} for L in range(l0, l1)}
        bucket_moe_w2: dict[int, dict[str, torch.Tensor]] = {L: {} for L in range(l0, l1)}
        bucket_head: dict[str, torch.Tensor] = {}

        total_tok_count = torch.zeros((n_layers, n_local_exp), dtype=torch.int64)
        total_sum_w2 = torch.zeros((n_layers, n_local_exp), dtype=torch.float64)

        n_cap = max(0, l1 - l0)
        bytes_per_layer = n_local_exp * (margs.dim * margs.dim + margs.moe_inter_dim * margs.moe_inter_dim) * 4
        need_bytes = n_cap * bytes_per_layer
        free_vram = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 0
        if args.moe_hess_device == "cuda" or (args.moe_hess_device == "auto" and free_vram > need_bytes * 1.25 + 16 * (1024 ** 3)):
            moe_dev = dev
        else:
            moe_dev = torch.device("cpu")
        if rank == 0:
            print(f"[Pass 1] MoE Hessian device={moe_dev} (need={need_bytes/1e9:.1f} GB/rank, free_vram={free_vram/1e9:.1f} GB/rank)", flush=True)
        for bname, arr, bsz in buckets:
            if rank == 0:
                print(f"\n[Pass 1] Bucket {bname}: shape={arr.shape}, bsz={bsz}", flush=True)
            states = {}
            for L, layer in enumerate(net.layers):
                own_dense = (L % world_size == rank) and (l0 == 0)
                own_wo_b = (L % world_size == rank) and (l0 == 0)
                has_eng = layer.engram is not None
                eng_in = layer.engram.wkv.in_features if has_eng else 0
                states[L] = _LayerPass1State(
                    L, n_local_exp, n_local_grp,
                    margs.dim, margs.q_lora_rank, margs.moe_inter_dim,
                    margs.o_groups * margs.o_lora_rank, margs.o_group_dim,
                    has_eng, eng_in, capture_moe=(l0 <= L < l1),
                    own_dense=own_dense, own_wo_b=own_wo_b,
                    moe_dev=moe_dev,
                )
            head_acc = _DenseAccum(margs.dim) if (rank == 0 and l0 == 0) else None

            handles = []
            saved_fwds = []
            for L, layer in enumerate(net.layers):
                st = states[L]
                if st.own_dense:
                    handles.append(layer.attn.wq_a.register_forward_pre_hook(
                        lambda _m, inp, s=st: s.dense["attn.wq_a_wkv"].add(inp[0])
                    ))
                    handles.append(layer.attn.wq_b.register_forward_pre_hook(
                        lambda _m, inp, s=st: s.dense["attn.wq_b"].add(inp[0])
                    ))
                    handles.append(layer.ffn.shared_experts.w1.register_forward_pre_hook(
                        lambda _m, inp, s=st: s.dense["shared_experts.w13"].add(inp[0])
                    ))
                    handles.append(layer.ffn.shared_experts.w2.register_forward_pre_hook(
                        lambda _m, inp, s=st: s.dense["shared_experts.w2"].add(inp[0])
                    ))
                    if layer.engram is not None:
                        handles.append(layer.engram.wkv.register_forward_pre_hook(
                            lambda _m, inp, s=st: s.dense["engram.wkv"].add(inp[0])
                        ))

                def _wo_b_pre(_m, inp, s=st):
                    x_loc = inp[0].detach()
                    if world_size > 1:
                        chunks = [torch.empty_like(x_loc) for _ in range(world_size)]
                        dist.all_gather(chunks, x_loc.contiguous())
                        if s.own_wo_b:
                            s.dense["attn.wo_b"].add(torch.cat(chunks, dim=-1))
                    elif s.own_wo_b:
                        s.dense["attn.wo_b"].add(x_loc)

                if l0 == 0:
                    handles.append(layer.attn.wo_b.register_forward_pre_hook(_wo_b_pre))
                    orig_attn_fwd = layer.attn.forward

                    def _make_attn_tap(orig_f, s):
                        def _wrapped_attn(*a, **kw):
                            orig_einsum = torch.einsum

                            def _tap_einsum(eq, *ops):
                                if eq == "bsgd,grd->bsgr":
                                    o_t = ops[0].detach()
                                    for gi in range(o_t.shape[2]):
                                        s.wo_a_local[gi].add(o_t[:, :, gi, :])
                                return orig_einsum(eq, *ops)

                            torch.einsum = _tap_einsum
                            try:
                                return orig_f(*a, **kw)
                            finally:
                                torch.einsum = orig_einsum

                        return _wrapped_attn

                    layer.attn.forward = _make_attn_tap(orig_attn_fwd, st)
                    saved_fwds.append((layer.attn, orig_attn_fwd))

                orig_moe_fwd = layer.ffn.forward

                def _make_moe_tap(moe_mod, s):
                    def _wrapped_moe(x, image_mask=None):
                        shape = x.size()
                        xf = x.view(-1, moe_mod.dim)
                        weights, indices = moe_mod.gate(xf, None if image_mask is None else image_mask.flatten())
                        y = torch.zeros_like(xf, dtype=torch.float32)
                        counts = torch.bincount(indices.flatten(), minlength=moe_mod.n_routed_experts).tolist()
                        for i in range(moe_mod.experts_start_idx, moe_mod.experts_end_idx):
                            if counts[i] == 0:
                                continue
                            li = i - moe_mod.experts_start_idx
                            expert = moe_mod.experts[i]
                            idx, top = torch.where(indices == i)
                            xi = xf[idx]
                            wi = weights[idx, top, None]
                            s.tok_count[li] += int(idx.numel())
                            s.sum_w2[li] += float(wi.float().square().sum().item())
                            dtype = xi.dtype
                            gate_v = expert.w1(xi).float()
                            up_v = expert.w3(xi).float()
                            if expert.swiglu_limit > 0:
                                up_v = torch.clamp(up_v, min=-expert.swiglu_limit, max=expert.swiglu_limit)
                                gate_v = torch.clamp(gate_v, max=expert.swiglu_limit)
                            act = wi.float() * (F.silu(gate_v) * up_v)
                            if s.capture_moe:
                                xw = xi.float() * wi.float()
                                if s.H_w13.device == xw.device:
                                    s.H_w13[li].addmm_(xw.T, xw)
                                    s.H_w2[li].addmm_(act.T, act)
                                else:
                                    s.H_w13[li].add_((xw.T @ xw).cpu())
                                    s.H_w2[li].add_((act.T @ act).cpu())
                            y[idx] += expert.w2(act.to(dtype))
                        if world_size > 1:
                            dist.all_reduce(y)
                        y += moe_mod.shared_experts(xf)
                        return y.type_as(xf).view(shape)

                    return _wrapped_moe

                layer.ffn.forward = _make_moe_tap(layer.ffn, st)
                saved_fwds.append((layer.ffn, orig_moe_fwd))

            if head_acc is not None:
                handles.append(net.head.register_forward_pre_hook(
                    lambda _m, inp: head_acc.add(inp[0])
                ))

            t0 = time.perf_counter()
            n_rows = arr.shape[0]
            with torch.inference_mode():
                for b0 in range(0, n_rows, bsz):
                    b1 = min(n_rows, b0 + bsz)
                    ids = torch.tensor(arr[b0:b1], dtype=torch.long, device=dev)
                    net(ids, start_pos=0)
                    if rank == 0 and ((b0 // bsz) % 16 == 0 or b1 == n_rows):
                        dt = time.perf_counter() - t0
                        toks_done = b1 * arr.shape[1]
                        print(f"  [{bname}] {b1}/{n_rows} rows ({toks_done/max(dt,1e-6):.0f} tok/s)", flush=True)

            for h in handles:
                h.remove()
            for mod, orig_f in saved_fwds:
                mod.forward = orig_f

            for L in range(n_layers):
                st = states[L]
                total_tok_count[L] += st.tok_count
                total_sum_w2[L] += st.sum_w2
                for dkey, acc in st.dense.items():
                    bucket_dense[L].setdefault(dkey, {})[bname] = acc.mean()
                if l0 == 0:
                    for gi, acc in enumerate(st.wo_a_local):
                        g_global = rank * n_local_grp + gi
                        bucket_wo_a[L].setdefault(g_global, {})[bname] = acc.mean()
                if st.capture_moe:
                    denom = st.sum_w2.clamp(min=1e-12).float()[:, None, None]
                    bucket_moe_w13[L][bname] = (st.H_w13.cpu() / denom).clone()
                    bucket_moe_w2[L][bname] = (st.H_w2.cpu() / denom).clone()
                    st.H_w13 = None
                    st.H_w2 = None
            if head_acc is not None:
                bucket_head[bname] = head_acc.mean()
            del states

        if rank == 0:
            print("\n[Pass 1] Combining MaCa (2K/4K/8K) Hessians & saving to disk...", flush=True)

        if l0 == 0:
            tc_gpu = total_tok_count.to(dev)
            sw_gpu = total_sum_w2.to(dev)
            if world_size > 1:
                tc_list = [torch.empty_like(tc_gpu) for _ in range(world_size)]
                sw_list = [torch.empty_like(sw_gpu) for _ in range(world_size)]
                dist.all_gather(tc_list, tc_gpu)
                dist.all_gather(sw_list, sw_gpu)
                all_tc = torch.cat(tc_list, dim=1).cpu()
                all_sw = torch.cat(sw_list, dim=1).cpu()
            else:
                all_tc, all_sw = total_tok_count, total_sum_w2
            if rank == 0:
                save_file(
                    {"tok_count": all_tc, "sum_w2": all_sw.float()},
                    str(out_dir / "routing_stats.safetensors"),
                )
                plan = dsv41.allocate_expert_k(all_sw.float(), target_avg_bpw=args.target_bpw)
                with open(out_dir / "alloc_plan.json", "w", encoding="utf-8") as f:
                    json.dump(plan, f, indent=2)
                print(
                    f"  Saved routing_stats.safetensors + alloc_plan.json "
                    f"(avg_bpw={plan['achieved_bpw']:.4f}, total_gib={plan['routed_gib']:.2f} GiB, hist={plan['histogram']})",
                    flush=True,
                )

            if rank == 0 and bucket_head:
                H_head = dsv41_calib.combine_maca_hessians(bucket_head)
                save_file({"head.H_in": H_head}, str(out_dir / "hessians_dense" / "head.safetensors"))

            for L in range(n_layers):
                owner = L % world_size
                local_woa_maca = {
                    g_id: dsv41_calib.combine_maca_hessians(bdict)
                    for g_id, bdict in bucket_wo_a[L].items()
                }
                if world_size > 1:
                    loc_stack = torch.stack([local_woa_maca[rank * n_local_grp + gi] for gi in range(n_local_grp)], dim=0).to(dev)
                    all_stacks = [torch.empty_like(loc_stack) for _ in range(world_size)] if rank == owner else None
                    dist.gather(loc_stack, all_stacks, dst=owner)
                else:
                    all_stacks = [torch.stack([local_woa_maca[gi] for gi in range(n_local_grp)], dim=0)]

                if rank == owner:
                    tens = {}
                    for dkey, bdict in bucket_dense[L].items():
                        tens[f"{dkey}.H_in"] = dsv41_calib.combine_maca_hessians(bdict)
                    full_woa = torch.cat([t.cpu() for t in all_stacks], dim=0)
                    for g_id in range(full_woa.shape[0]):
                        tens[f"attn.wo_a.g{g_id}.H_in"] = full_woa[g_id].contiguous()
                    save_file(tens, str(out_dir / "hessians_dense" / f"layer_{L:02d}.safetensors"))

        for L in range(l0, l1):
            H13_maca = dsv41_calib.combine_maca_hessians(bucket_moe_w13[L])
            H2_maca = dsv41_calib.combine_maca_hessians(bucket_moe_w2[L])
            save_file(
                {
                    "w13_triu": pack_triu_fp32(H13_maca),
                    "w2_triu": pack_triu_fp32(H2_maca),
                    "tok_count": total_tok_count[L],
                    "sum_w2": total_sum_w2[L].float(),
                },
                str(out_dir / "hessians_moe" / f"layer_{L:02d}_rank{rank}.safetensors"),
            )
            if rank == 0:
                print(f"  Saved hessians_moe/layer_{L:02d}_rank*.safetensors (triu FP32)", flush=True)

        if world_size > 1:
            dist.barrier()

    # ---------------- PASS 2: Sampled-Label Fisher H_out (128x128 block-diag) ----------------
    if not args.skip_pass2 and l0 == 0:
        if rank == 0:
            print(f"\n[Pass 2] Capturing 128x128 block-diagonal Fisher H_out ({args.hout_seqs} s2048 seqs)...", flush=True)
        saved_w = _install_fpx_backward_wrappers(net)

        class _FullLogitWrapper(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base

            def forward(self, input_ids):
                engram_hashes = self.base.engram_hash(input_ids, 0, None) if self.base.engram_hash is not None else None
                h = self.base.embed(input_ids)
                h = h.unsqueeze(2).repeat(1, 1, self.base.hc_mult, 1)
                pre_mix = ds_model.make_identity_pre_mix(h, self.base.hc_mult)
                for layer in self.base.layers:
                    if layer.engram is not None:
                        h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], None)
                    h, pre_mix = layer(h, 0, pre_mix, None)
                h = self.base.layers[-1].hc_pre(h, pre_mix)
                return self.base.head(self.base.norm(h), full_logits=True)

        wrap = _FullLogitWrapper(net)
        target_names = []
        for L in range(n_layers):
            target_names.extend([
                f"base.layers.{L}.ffn.shared_experts.w2",
                f"base.layers.{L}.attn.wo_b",
                f"base.layers.{L}.attn.wq_a",
                f"base.layers.{L}.attn.wkv",
                f"base.layers.{L}.ffn.shared_experts.w1",
                f"base.layers.{L}.ffn.shared_experts.w3",
            ])
        s2k_sub = torch.tensor(pack_npz["s2048"][: args.hout_seqs], dtype=torch.long)
        try:
            _, H_out_dict = hout.capture_hout_dense(
                wrap, s2k_sub, target_names,
                num_samples=1, batch_size=1, block_diag_threshold=0,
                device=dev, seed=20261216,
                log=(lambda s: print(s, flush=True)) if rank == 0 else None,
            )
        finally:
            _restore_wrappers(saved_w)

        if rank == 0:
            for L in range(n_layers):
                lp = out_dir / "hessians_dense" / f"layer_{L:02d}.safetensors"
                existing = dict(load_file(str(lp))) if lp.exists() else {}
                for short_k, full_k in [
                    ("moe_residual", f"base.layers.{L}.ffn.shared_experts.w2"),
                    ("shared_experts.w2", f"base.layers.{L}.ffn.shared_experts.w2"),
                    ("shared_experts.w1", f"base.layers.{L}.ffn.shared_experts.w1"),
                    ("shared_experts.w3", f"base.layers.{L}.ffn.shared_experts.w3"),
                    ("attn.wo_b", f"base.layers.{L}.attn.wo_b"),
                    ("attn.wq_a", f"base.layers.{L}.attn.wq_a"),
                    ("attn.wkv", f"base.layers.{L}.attn.wkv"),
                ]:
                    if full_k in H_out_dict:
                        existing[f"{short_k}.H_out"] = H_out_dict[full_k].contiguous()
                save_file(existing, str(lp))
            print("  Merged 128x128 block-diagonal H_out into hessians_dense/layer_*.safetensors!", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
