"""DeepSeek-V4.1-Flash-1214 modular HTR-W1.1 checkpoint encoder & multi-GPU sharded writer.

Emits clean independent shard groups ready for Phase-2 drop-in SO4 swaps (zero MoE re-encode):
  out_dir/
    manifest.json         # wire='HTR-W1.1', locked K5/K4 backbone policy, per-group codec & SHA-256
    dense/                # K5 (head, wq_a, wkv, wo_b, engram.wkv) + K4 (wq_b, wo_a.g0..7)
    shared_experts/       # K5 shared experts (Phase-2 SO4-K5.0 swap target)
    routed_moe/           # layer_{00..39}.safetensors (16B-aligned variable-K HTR-W1.1-MoE pools)
    draft/                # mtp_{00..02}.safetensors DSpark-5 (Phase-2 SO4 swap target)
    unquantized/          # exact FP32/BF16 passthrough (embed, norm, hc_*, gate, indexer, compressor, vision)
    engram_ssd/           # NVMe lm4 Engram sidecar
    hessians_dense/       # preserved MaCa H_in + H_out for zero-recalibration Phase-2 SO4 swaps
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import time
import torch
from safetensors.torch import load_file, save_file

from . import dsv41, dsv41_calib, encode, hout, kl_refit, twosided, vit_v2, wire


def _atomic_save(tensors, path):
    tmp = path + ".tmp"
    save_file(tensors, tmp)
    os.replace(tmp, path)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unpack_triu_fp32(packed: torch.Tensor, d: int) -> torch.Tensor:
    idx = torch.triu_indices(d, d, device=packed.device)
    out = torch.zeros((*packed.shape[:-1], d, d), dtype=torch.float32, device=packed.device)
    out[..., idx[0], idx[1]] = packed.float()
    out[..., idx[1], idx[0]] = packed.float()
    return out


def encode_dense_module_w11(W, H, K, seed, *, H_out=None, seam="qtip", intra_block_curv=True, damp=0.01, device="cuda", generator="rdna24"):
    """Encode one dense/shared/head module in HTR-W1.1 (two-sided Kronecker-Fisher when H_out given; scale_refit=False)."""
    encode.VITERBI = vit_v2.viterbi_auto
    Wf = W.to(device=device, dtype=torch.float32)
    Hf = H.to(device=device, dtype=torch.float32)
    if H_out is not None:
        Hof = hout.to_block_diag_128(H_out).to(device=device, dtype=torch.float32)
        out = twosided.encode_twosided_group(
            [dict(W=Wf, H=Hf, H_out=Hof)],
            K=K,
            seed=seed,
            shared_su=False,
            damp_in=damp,
            damp_out=damp,
            seam=seam,
            scale_refit=False,  # CRITICAL HTR invariant: dense/trunk/shared/head keep scale_refit OFF!
            curv2d=intra_block_curv,
            generator=generator,
        )[0]
    else:
        out = encode.encode_group(
            [dict(W=Wf, H=Hf)],
            K=K,
            seed=seed,
            shared_su=False,
            damp=damp,
            seam=seam,
            scale_refit=False,  # CRITICAL HTR invariant: dense/trunk/shared/head keep scale_refit OFF!
            intra_block_curv=intra_block_curv,
            generator=generator,
        )[0]
    return dict(
        qweight=out["qweight"].cpu(),
        scales=out["scales"].cpu(),
        su=out["su"].cpu(),
        sv=out["sv"].cpu(),
    )


def encode_wo_a_grouped_w11(wo_a_W, wo_a_Hs, K=4, seed_base=50000, *, wo_a_H_outs=None,
                            o_groups=dsv41.DSV41_O_GROUPS, seam="qtip", intra_block_curv=True, damp=0.01, device="cuda", generator="rdna24"):
    """Encode block-diagonal Attention wo_a as `o_groups` independent HTR-W1.1 matrices (never crossing groups)."""
    groups = dsv41.split_wo_a_groups(wo_a_W, o_groups=o_groups)
    tensors = {}
    for gi, (Wg, Hg) in enumerate(zip(groups, wo_a_Hs)):
        H_out_g = None if wo_a_H_outs is None else wo_a_H_outs[gi]
        res = encode_dense_module_w11(
            Wg, Hg, K=K, seed=seed_base + 97 * gi, H_out=H_out_g,
            seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device, generator=generator,
        )
        for k, v in res.items():
            tensors[f"wo_a.g{gi}.htr_{k}"] = v
    return tensors


class _LazyRankMoeHessian:
    """Rank-buffered streaming unpacker for EP-sharded upper-tri MoE Hessians (~5 GB peak RAM vs 97 GB eager)."""

    def __init__(self, files, counts, tensor_key, d, w_sum, H_fallback):
        self.files = list(files)
        self.counts = list(counts)
        self.offsets = [0]
        for c in counts:
            self.offsets.append(self.offsets[-1] + c)
        self.tensor_key = tensor_key
        self.d = int(d)
        self.w_sum = w_sum
        self.H_fallback = H_fallback.float().contiguous()
        self._triu_idx = torch.triu_indices(self.d, self.d)
        self._cached_rank = -1
        self._cached_triu = None

    def _load_rank(self, r):
        if self._cached_rank == r:
            return self._cached_triu
        self._cached_triu = None
        from safetensors import safe_open
        with safe_open(self.files[r], framework="pt") as f:
            self._cached_triu = f.get_tensor(self.tensor_key)
        self._cached_rank = r
        return self._cached_triu

    def __getitem__(self, e: int) -> torch.Tensor:
        r = 0
        while r + 1 < len(self.files) and e >= self.offsets[r + 1]:
            r += 1
        local_e = e - self.offsets[r]
        ne = float(self.w_sum[e].item())
        gamma = max(0.05, 256.0 / (ne + 256.0))
        if ne > 0.0:
            triu = self._load_rank(r)[local_e].float()
            H = torch.zeros((self.d, self.d), dtype=torch.float32)
            H[self._triu_idx[0], self._triu_idx[1]] = triu
            H[self._triu_idx[1], self._triu_idx[0]] = triu
            H.mul_(1.0 - gamma).add_(self.H_fallback, alpha=gamma)
        else:
            H = self.H_fallback.clone()
        return 0.5 * (H + H.T)


def _load_layer_moe_hessians(hessians_dir, layer_id, H_shared_w13, hidden, inter, n_experts):
    """Load EP-sharded upper-tri MoE Hessians lazily with exact softp_sq_blend (floor_alpha=0.05, n0=256.0)."""
    pattern = os.path.join(hessians_dir, "hessians_moe", f"layer_{layer_id:02d}_rank*.safetensors")
    files = sorted(glob.glob(pattern), key=lambda p: int(p.rsplit("rank", 1)[1].split(".")[0]))
    if not files:
        # Fallback to identity Hessians (e.g. weight-only Layer-0 screen without prior Pass-1 capture)
        return (
            torch.eye(hidden, dtype=torch.float32),
            torch.eye(inter, dtype=torch.float32),
        )
    from safetensors import safe_open
    sw_list, counts = [], []
    w2_global_triu = torch.zeros(inter * (inter + 1) // 2, dtype=torch.float64)
    for fp in files:
        with safe_open(fp, framework="pt") as f:
            sw = f.get_tensor("sum_w2").float().clamp(min=0.0)
            counts.append(int(sw.numel()))
            sw_list.append(sw)
            w2t = f.get_tensor("w2_triu").to(torch.float64)
            w2_global_triu.add_(torch.matmul(sw.to(torch.float64), w2t))
            del w2t
    w_sum = torch.cat(sw_list, dim=0)
    assert int(w_sum.numel()) == n_experts, f"Expected {n_experts} experts in layer {layer_id}, got {int(w_sum.numel())}"
    total_w = max(float(w_sum.sum().item()), 1e-12)
    H2_global = _unpack_triu_fp32((w2_global_triu / total_w).float(), inter)
    Hs = H_shared_w13.float()
    Hs = Hs * (float(hidden) / Hs.diagonal().sum().clamp(min=1e-12))
    return (
        _LazyRankMoeHessian(files, counts, "w13_triu", hidden, w_sum, Hs),
        _LazyRankMoeHessian(files, counts, "w2_triu", inter, w_sum, H2_global),
    )


def encode_dsv41_layer(
    rd: dsv41_calib.DSV41ShardReader,
    layer_id: int,
    k4_row,
    hessians_dir: str | None,
    out_dir: str,
    *,
    device: str = "cuda",
    resume: bool = True,
    max_experts: int | None = None,
    seam: str = "qtip",
    intra_block_curv: bool = True,
    damp: float = 0.01,
    delete_layer_hessians: bool = False,
    generator: str = "rdna24",
    moe_only: bool = False,
    k4_row_w2=None,
):
    """Encode ONE full DeepSeek-V4.1-Flash-1214 backbone layer (or routed_moe only when moe_only=True)."""
    dense_path = os.path.join(out_dir, "dense", f"layer_{layer_id:02d}.safetensors")
    sh_path = os.path.join(out_dir, "shared_experts", f"layer_{layer_id:02d}.safetensors")
    moe_path = os.path.join(out_dir, "routed_moe", f"layer_{layer_id:02d}.safetensors")
    unq_path = os.path.join(out_dir, "unquantized", f"layer_{layer_id:02d}.safetensors")
    req_paths = (moe_path,) if moe_only else (dense_path, sh_path, moe_path, unq_path)
    if resume and all(os.path.exists(p) for p in req_paths):
        print(f"[Layer {layer_id:02d}] Already encoded (--resume), skipping.", flush=True)
        return

    t0 = time.perf_counter()
    h_dense = {}
    if hessians_dir:
        hd_path = os.path.join(hessians_dir, "hessians_dense", f"layer_{layer_id:02d}.safetensors")
        if os.path.exists(hd_path):
            h_dense = dict(load_file(hd_path))

    def _get_h(key, d_in):
        h = h_dense.get(f"{key}.H_in", None)
        if h is None:
            return torch.eye(d_in, dtype=torch.float32)
        h = h.float()
        return 0.5 * (h + h.T)

    def _get_ho(key):
        return h_dense.get(f"{key}.H_out", None)

    pfx = f"layers.{layer_id}"
    quantized_prefixes = set()

    if not moe_only:
        # 1. Dense trunk (locked K5/K4 split, scale_refit=False, twosided when H_out present)
        dense_tensors = {}
        for sub_name, h_key, K_rate, s_off in [
            ("attn.wq_a", "attn.wq_a_wkv", dsv41.DSV41_BACKBONE_K["attn.wq_a"], 101),
            ("attn.wq_b", "attn.wq_b",     dsv41.DSV41_BACKBONE_K["attn.wq_b"], 202),
            ("attn.wkv",  "attn.wq_a_wkv", dsv41.DSV41_BACKBONE_K["attn.wkv"],  303),
            ("attn.wo_b", "attn.wo_b",     dsv41.DSV41_BACKBONE_K["attn.wo_b"], 404),
        ]:
            full = f"{pfx}.{sub_name}"
            W = rd.get_dense_weight(full)
            res = encode_dense_module_w11(
                W, _get_h(h_key, W.shape[1]), K=K_rate, seed=10000 + layer_id * 1000 + s_off,
                H_out=_get_ho(sub_name), seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device, generator=generator,
            )
            for tk, tv in res.items():
                dense_tensors[f"{full}.htr_{tk}"] = tv
            quantized_prefixes.add(full)

        # Attention wo_a: 8 independent [1024, 4096] groups @ K4
        wo_a_full = f"{pfx}.attn.wo_a"
        wo_a_W = rd.get_dense_weight(wo_a_full)
        wo_a_Hs = [_get_h(f"attn.wo_a.g{gi}", wo_a_W.shape[1]) for gi in range(dsv41.DSV41_O_GROUPS)]
        wo_a_t = encode_wo_a_grouped_w11(
            wo_a_W, wo_a_Hs, K=dsv41.DSV41_BACKBONE_K["attn.wo_a"],
            seed_base=50000 + layer_id * 1000, o_groups=dsv41.DSV41_O_GROUPS,
            seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device, generator=generator,
        )
        for tk, tv in wo_a_t.items():
            dense_tensors[f"{pfx}.attn.{tk}"] = tv
        quantized_prefixes.add(wo_a_full)

        # Optional Engram wkv (L1 & L14) @ K5
        eng_wkv_full = f"{pfx}.engram.wkv"
        if rd.has(f"{eng_wkv_full}.weight"):
            W_eng = rd.get_dense_weight(eng_wkv_full)
            res = encode_dense_module_w11(
                W_eng, _get_h("engram.wkv", W_eng.shape[1]), K=dsv41.DSV41_BACKBONE_K["engram.wkv"],
                seed=70000 + layer_id * 1000, seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device, generator=generator,
            )
            for tk, tv in res.items():
                dense_tensors[f"{eng_wkv_full}.htr_{tk}"] = tv
            quantized_prefixes.add(eng_wkv_full)

        _atomic_save(dense_tensors, dense_path)

        # 2. Shared expert @ K5 (isolated for zero-recal Phase-2 SO4-K5 swap)
        sh_tensors = {}
        for sname, h_key, s_off in [
            ("w1", "shared_experts.w13", 11),
            ("w3", "shared_experts.w13", 22),
            ("w2", "shared_experts.w2",  33),
        ]:
            full = f"{pfx}.ffn.shared_experts.{sname}"
            W = rd.get_dense_weight(full)
            res = encode_dense_module_w11(
                W, _get_h(h_key, W.shape[1]), K=dsv41.DSV41_BACKBONE_K[f"shared_experts.{sname}"],
                seed=20000 + layer_id * 1000 + s_off, H_out=_get_ho(f"shared_experts.{sname}"),
                seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device, generator=generator,
            )
            for tk, tv in res.items():
                sh_tensors[f"{full}.htr_{tk}"] = tv
            quantized_prefixes.add(full)
        _atomic_save(sh_tensors, sh_path)


    # 3. Routed MoE pool (variable-K HTR-W1.1-MoE, shared_layer_su=True, twosided H_out on w2, scale_refit=True)
    n_exp = dsv41.DSV41_EXPERTS if max_experts is None else min(int(max_experts), dsv41.DSV41_EXPERTS)
    k4_slice = list(k4_row[:n_exp])
    raw_experts = []
    for e in range(n_exp):
        ep = f"{pfx}.ffn.experts.{e}"
        raw_experts.append(dict(
            w1=(rd.get_raw(f"{ep}.w1.weight"), rd.get_raw(f"{ep}.w1.scale")),
            w3=(rd.get_raw(f"{ep}.w3.weight"), rd.get_raw(f"{ep}.w3.scale")),
            w2=(rd.get_raw(f"{ep}.w2.weight"), rd.get_raw(f"{ep}.w2.scale")),
        ))

    H_shared_w13 = _get_h("shared_experts.w13", dsv41.DSV41_HIDDEN)
    if hessians_dir and max_experts is None:
        H_w13, H_w2 = _load_layer_moe_hessians(
            hessians_dir, layer_id, H_shared_w13, dsv41.DSV41_HIDDEN, dsv41.DSV41_MOE_INTER, n_exp
        )
    else:
        H_w13 = H_shared_w13
        H_w2 = torch.eye(dsv41.DSV41_MOE_INTER, dtype=torch.float32)

    k4_w2_slice = None if k4_row_w2 is None else list(k4_row_w2[:n_exp])
    moe_packed = dsv41.encode_dsv41_moe_layer(
        raw_experts, H_w13, H_w2, k4_slice, layer_id=layer_id,
        k4_row_w2=k4_w2_slice,
        H_out_w2=_get_ho("moe_residual"),
        shared_layer_su=True, seam=seam, intra_block_curv=intra_block_curv,
        scale_refit=True, damp=damp, device=device, generator=generator,
    )
    moe_tensors = {
        f"{pfx}.ffn.experts.w13.qweight_pool": moe_packed["w13_qweight_pool"],
        f"{pfx}.ffn.experts.w13.meta": moe_packed["w13_meta"],
        f"{pfx}.ffn.experts.w13.scales": moe_packed["w13_scales"],
        f"{pfx}.ffn.experts.w13.su": moe_packed["w13_su"],
        f"{pfx}.ffn.experts.w13.sv": moe_packed["w13_sv"],
        f"{pfx}.ffn.experts.w2.qweight_pool": moe_packed["w2_qweight_pool"],
        f"{pfx}.ffn.experts.w2.meta": moe_packed["w2_meta"],
        f"{pfx}.ffn.experts.w2.scales": moe_packed["w2_scales"],
        f"{pfx}.ffn.experts.w2.su": moe_packed["w2_su"],
        f"{pfx}.ffn.experts.w2.sv": moe_packed["w2_sv"],
    }
    _atomic_save(moe_tensors, moe_path)

    unq_tensors = {}
    if not moe_only:
        # 4. Exact unquantized passthrough (norms, hc_*, attn_sink, compressor, indexer, gate, engram q/k)
        unq_tensors = {}
        layer_prefix = f"{pfx}."
        for key in sorted(rd.weight_map.keys()):
            if not key.startswith(layer_prefix):
                continue
            if ".ffn.experts." in key or ".engram.embed." in key:
                continue
            base = key.rsplit(".", 1)[0]
            if base in quantized_prefixes:
                continue
            unq_tensors[key] = rd.get_raw(key).contiguous()
        _atomic_save(unq_tensors, unq_path)


    if delete_layer_hessians and hessians_dir:
        for fp in glob.glob(os.path.join(hessians_dir, "hessians_moe", f"layer_{layer_id:02d}_rank*.safetensors")):
            try:
                os.remove(fp)
            except OSError:
                pass
    dt = time.perf_counter() - t0
    print(f"[Layer {layer_id:02d}] DONE in {dt/60:.2f} min ({n_exp} experts, {len(unq_tensors)} aux passthrough)", flush=True)


def encode_dsv41_head_and_draft(
    rd: dsv41_calib.DSV41ShardReader,
    hessians_dir: str | None,
    out_dir: str,
    *,
    device: str = "cuda",
    resume: bool = True,
    encode_draft: bool = True,
    seam: str = "qtip",
    intra_block_curv: bool = True,
    damp: float = 0.01,
    generator: str = "rdna24",
):
    """Encode K5 lm_head, DSpark-5 MTP draft layers (mtp.0..2), and passthrough top-level embed/norm/vision."""
    t0 = time.perf_counter()
    # 1. K5 lm_head
    head_path = os.path.join(out_dir, "dense", "head.safetensors")
    if resume and os.path.exists(head_path):
        print("[Head] Already encoded (--resume), skipping.", flush=True)
    else:
        head_H = torch.eye(dsv41.DSV41_HIDDEN, dtype=torch.float32)
        if hessians_dir:
            hp = os.path.join(hessians_dir, "hessians_dense", "head.safetensors")
            if os.path.exists(hp):
                head_H = load_file(hp)["head.H_in"].float()
                head_H = 0.5 * (head_H + head_H.T)
        W_head = rd.get_dense_weight("head")
        res_head = encode_dense_module_w11(
            W_head, head_H, K=dsv41.DSV41_BACKBONE_K["head"], seed=999001,
            seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device, generator=generator,
        )
        _atomic_save({f"head.htr_{k}": v for k, v in res_head.items()}, head_path)
        print(f"[Head] Encoded K5 lm_head in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)

    # 2. Top-level unquantized passthrough (embed, norm, image_*, vision, aligner)
    top_path = os.path.join(out_dir, "unquantized", "top.safetensors")
    vis_path = os.path.join(out_dir, "unquantized", "vision.safetensors")
    if resume and os.path.exists(top_path) and os.path.exists(vis_path):
        print("[Top/Vision] Already saved (--resume), skipping.", flush=True)
    else:
        top_unq = {}
        vis_unq = {}
        for key in sorted(rd.weight_map.keys()):
            if key.startswith("layers.") or key.startswith("mtp.") or key == "head.weight":
                continue
            if key.startswith("vision.") or key.startswith("aligner."):
                vis_unq[key] = rd.get_raw(key).contiguous()
            else:
                top_unq[key] = rd.get_raw(key).contiguous()
        if top_unq:
            _atomic_save(top_unq, top_path)
        if vis_unq:
            _atomic_save(vis_unq, vis_path)

    # 3. DSpark-5 draft layers (mtp.0..2) isolated in draft/ (Phase-2 SO4 swap target!)
    if encode_draft:
        for m in range(3):
            pfx = f"mtp.{m}"
            mtp_path = os.path.join(out_dir, "draft", f"mtp_{m:02d}.safetensors")
            if resume and os.path.exists(mtp_path):
                print(f"[Draft mtp.{m}] Already encoded (--resume), skipping.", flush=True)
                continue
            if not rd.has(f"{pfx}.attn.wq_a.weight"):
                continue
            d_tens = {}
            q_pfxs = set()
            for sub, K_rate, soff in [
                ("attn.wq_a", 4, 1), ("attn.wkv", 4, 2), ("attn.wo_b", 4, 3), ("attn.wq_b", 3, 4),
                ("ffn.shared_experts.w1", 4, 5), ("ffn.shared_experts.w3", 4, 6), ("ffn.shared_experts.w2", 4, 7),
                ("main_proj", 4, 8),
            ]:
                full = f"{pfx}.{sub}"
                if not rd.has(f"{full}.weight"):
                    continue
                W = rd.get_dense_weight(full)
                res = encode_dense_module_w11(
                    W, torch.eye(W.shape[1], dtype=torch.float32), K=K_rate,
                    seed=800000 + m * 1000 + soff, seam=seam, intra_block_curv=intra_block_curv,
                    damp=damp, device=device, generator=generator,
                )
                for tk, tv in res.items():
                    d_tens[f"{full}.htr_{tk}"] = tv
                q_pfxs.add(full)

            wo_a_full = f"{pfx}.attn.wo_a"
            if rd.has(f"{wo_a_full}.weight"):
                wo_a_W = rd.get_dense_weight(wo_a_full)
                wo_a_t = encode_wo_a_grouped_w11(
                    wo_a_W, [torch.eye(wo_a_W.shape[1], dtype=torch.float32)] * dsv41.DSV41_O_GROUPS,
                    K=3, seed_base=850000 + m * 1000, o_groups=dsv41.DSV41_O_GROUPS,
                    seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device, generator=generator,
                )
                for tk, tv in wo_a_t.items():
                    d_tens[f"{pfx}.attn.{tk}"] = tv
                q_pfxs.add(wo_a_full)

            # 128 draft routed experts @ K2.00 (~3.4 GiB total across mtp.0..2)
            raw_exp = []
            e_idx = 0
            while rd.has(f"{pfx}.ffn.experts.{e_idx}.w1.weight"):
                ep = f"{pfx}.ffn.experts.{e_idx}"
                raw_exp.append(dict(
                    w1=(rd.get_raw(f"{ep}.w1.weight"), rd.get_raw(f"{ep}.w1.scale")),
                    w3=(rd.get_raw(f"{ep}.w3.weight"), rd.get_raw(f"{ep}.w3.scale")),
                    w2=(rd.get_raw(f"{ep}.w2.weight"), rd.get_raw(f"{ep}.w2.scale")),
                ))
                e_idx += 1
            if raw_exp:
                mp = dsv41.encode_dsv41_moe_layer(
                    raw_exp,
                    torch.eye(dsv41.DSV41_HIDDEN, dtype=torch.float32),
                    torch.eye(dsv41.DSV41_MOE_INTER, dtype=torch.float32),
                    [8] * len(raw_exp),  # K2.00 uniform for DSpark-5 draft experts
                    layer_id=40 + m, shared_layer_su=True, seam=seam,
                    intra_block_curv=intra_block_curv, scale_refit=True, damp=damp, device=device, generator=generator,
                )
                for grp in ("w13", "w2"):
                    for fld in ("qweight_pool", "meta", "scales", "su", "sv"):
                        d_tens[f"{pfx}.ffn.experts.{grp}.{fld}"] = mp[f"{grp}_{fld}"]

            # Passthrough remaining mtp.{m}.* aux weights (norms, hc_*, gate, markov head)
            for key in sorted(rd.weight_map.keys()):
                if not key.startswith(f"{pfx}.") or ".ffn.experts." in key:
                    continue
                if key.rsplit(".", 1)[0] in q_pfxs:
                    continue
                d_tens[key] = rd.get_raw(key).contiguous()

            _atomic_save(d_tens, mtp_path)
            print(f"[Draft mtp.{m}] Encoded ({len(raw_exp)} experts @ K2.00)!", flush=True)

    print(f"[Head + Draft + Top] DONE in {(time.perf_counter()-t0)/60:.2f} min", flush=True)


def finalize_manifest(model_dir, hessians_dir, out_dir, generator="rdna24"):
    """Copy tokenizer/config + dense Hessians (for Phase-2 SO4 swaps) and emit SHA-256 manifest.json."""
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json"):
        src = os.path.join(model_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))
    if hessians_dir:
        src_hd = os.path.join(hessians_dir, "hessians_dense")
        dst_hd = os.path.join(out_dir, "hessians_dense")
        if os.path.isdir(src_hd) and os.path.abspath(src_hd) != os.path.abspath(dst_hd):
            os.makedirs(dst_hd, exist_ok=True)
            for fn in os.listdir(src_hd):
                shutil.copy2(os.path.join(src_hd, fn), os.path.join(dst_hd, fn))
        for extra_fn in ("alloc_plan.json", "routing_stats.safetensors"):
            src_ex = os.path.join(hessians_dir, extra_fn)
            if os.path.exists(src_ex):
                shutil.copy2(src_ex, os.path.join(out_dir, extra_fn))

    groups = {}
    for gname, meta in [
        ("dense", {"codec": "htr_w11"}),
        ("shared_experts", {"codec": "htr_w11", "swap_target": "so4_k5"}),
        ("routed_moe", {"codec": "htr_w11_moe", "shared_layer_su": True}),
        ("draft", {"codec": "htr_w11", "swap_target": "so4_k2"}),
        ("unquantized", {"codec": "passthrough"}),
        ("engram_ssd", {"codec": "lm4_nvme"}),
    ]:
        gdir = os.path.join(out_dir, gname)
        files = {}
        if os.path.isdir(gdir):
            for fn in sorted(os.listdir(gdir)):
                fp = os.path.join(gdir, fn)
                if os.path.isfile(fp) and not fn.endswith(".json"):
                    files[fn] = {"bytes": os.path.getsize(fp), "sha256": _sha256_file(fp)}
        groups[gname] = {**meta, "files": files}

    manifest = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "wire": "HTR-W1.1",
        "generator": generator,
        "backbone_policy": dsv41.DSV41_BACKBONE_K,
        "twosided_hout": True,
        "kl_refit_ready": True,
        "hessians_dense_preserved": True,
        "shard_groups": groups,
    }
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Finalized manifest -> {mpath}", flush=True)
    return manifest


def run_synthetic_smoke(out_dir, device="cuda"):
    """End-to-end synthetic smoke test building a complete modular DeepSeek-V4.1 HTR-W1.1 checkpoint tree."""
    g = torch.Generator().manual_seed(20261215)
    hidden, inter, o_groups, o_rank, q_rank, n_heads, head_dim = 256, 128, 2, 128, 128, 4, 128
    E = 4
    k4_row = [10, 8, 6, 4]  # K2.50, K2.00, K1.50, K1.00

    for sub in ("dense", "shared_experts", "routed_moe", "draft", "engram_ssd", "hessians_dense"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    st_2k = dsv41_calib.DSV41LayerCalibState(hidden=hidden, inter=inter, n_experts=E, q_rank=q_rank,
                                             o_groups=o_groups, o_rank=o_rank, head_dim=head_dim, n_heads=n_heads)
    st_4k = dsv41_calib.DSV41LayerCalibState(hidden=hidden, inter=inter, n_experts=E, q_rank=q_rank,
                                             o_groups=o_groups, o_rank=o_rank, head_dim=head_dim, n_heads=n_heads)
    for st in (st_2k, st_4k):
        x = torch.randn(128, hidden, generator=g)
        st.add_dense("attn.wq_a", x)
        st.add_dense("attn.wq_b", torch.randn(128, q_rank, generator=g))
        st.add_dense("attn.wkv", x)
        st.add_wo_a(torch.randn(128, o_groups, (n_heads * head_dim) // o_groups, generator=g))
        st.add_dense("attn.wo_b", torch.randn(128, o_groups * o_rank, generator=g))
        st.add_dense("shared_experts.w13", x)
        st.add_dense("shared_experts.w2", torch.randn(128, inter, generator=g))
        st.add_hout("attn.wo_b", torch.randn(128, hidden, generator=g))
        st.add_hout("moe_residual", torch.randn(128, hidden, generator=g))
        for e in range(E):
            w_r = torch.rand(32, generator=g) * 1.5
            z_w = w_r[:, None] * torch.randn(32, inter, generator=g)
            st.add_routed_expert(e, torch.randn(32, hidden, generator=g), z_w, w_r)

    fin2, fin4 = st_2k.finalize(), st_4k.finalize()
    maca_dense = {
        k: dsv41_calib.combine_maca_hessians({"2k": fin2["dense"][k], "4k": fin4["dense"][k]}, {"2k": 0.6, "4k": 0.4})
        for k in fin2["dense"]
    }
    maca_H13 = dsv41_calib.combine_maca_hessians({"2k": fin2["H_w13"], "4k": fin4["H_w13"]}, {"2k": 0.6, "4k": 0.4})
    maca_H2 = dsv41_calib.combine_maca_hessians({"2k": fin2["H_w2"], "4k": fin4["H_w2"]}, {"2k": 0.6, "4k": 0.4})
    maca_hout = {
        k: dsv41_calib.combine_maca_hessians({"2k": fin2["hout"][k], "4k": fin4["hout"][k]}, {"2k": 0.6, "4k": 0.4})
        for k in fin2["hout"]
    }
    torch.save({"H_in": maca_dense, "H_out": maca_hout}, os.path.join(out_dir, "hessians_dense", "layer_00.pt"))

    dense_tensors = {}
    for pname, shape, K, hkey in [
        ("attn.wq_a", (q_rank, hidden), dsv41.DSV41_BACKBONE_K["attn.wq_a"], "attn.wq_a"),
        ("attn.wq_b", (n_heads * head_dim, q_rank), dsv41.DSV41_BACKBONE_K["attn.wq_b"], "attn.wq_b"),
        ("attn.wkv", (128, hidden), dsv41.DSV41_BACKBONE_K["attn.wkv"], "attn.wkv"),
        ("attn.wo_b", (hidden, o_groups * o_rank), dsv41.DSV41_BACKBONE_K["attn.wo_b"], "attn.wo_b"),
    ]:
        W = torch.randn(*shape, generator=g) * 0.04
        res = encode_dense_module_w11(W, maca_dense[hkey], K=K, seed=1001, H_out=maca_hout.get(pname), device=device)
        for tk, tv in res.items():
            dense_tensors[f"layers.0.{pname}.htr_{tk}"] = tv

    wo_a_W = torch.randn(o_groups * o_rank, (n_heads * head_dim) // o_groups, generator=g) * 0.04
    wo_a_Hs = [maca_dense[f"attn.wo_a.g{gi}"] for gi in range(o_groups)]
    wo_a_t = encode_wo_a_grouped_w11(wo_a_W, wo_a_Hs, K=dsv41.DSV41_BACKBONE_K["attn.wo_a"],
                                     o_groups=o_groups, device=device)
    for tk, tv in wo_a_t.items():
        dense_tensors[f"layers.0.attn.{tk}"] = tv
    dense_path = os.path.join(out_dir, "dense", "layer_00.safetensors")
    save_file(dense_tensors, dense_path)

    sh_tensors = {}
    for sname, shape, hkey in [
        ("w1", (inter, hidden), "shared_experts.w13"),
        ("w3", (inter, hidden), "shared_experts.w13"),
        ("w2", (hidden, inter), "shared_experts.w2"),
    ]:
        W = torch.randn(*shape, generator=g) * 0.04
        res = encode_dense_module_w11(W, maca_dense[hkey], K=5, seed=2001, device=device)
        for tk, tv in res.items():
            sh_tensors[f"layers.0.ffn.shared_experts.{sname}.htr_{tk}"] = tv
    sh_path = os.path.join(out_dir, "shared_experts", "layer_00.safetensors")
    save_file(sh_tensors, sh_path)

    experts = []
    for _ in range(E):
        def mk(od, id_):
            return (
                torch.randint(-128, 128, (od, id_ // 2), dtype=torch.int8, generator=g),
                torch.randint(120, 126, (od, id_ // 32), dtype=torch.uint8, generator=g),
            )
        experts.append(dict(w1=mk(inter, hidden), w3=mk(inter, hidden), w2=mk(hidden, inter)))

    moe_packed = dsv41.encode_dsv41_moe_layer(
        experts, maca_H13, maca_H2, k4_row, layer_id=0,
        H_out_w2=maca_hout["moe_residual"],
        shared_layer_su=True, seam="qtip", intra_block_curv=True, scale_refit=True, device=device,
    )
    e_refit_idx = 2
    qw_15 = wire.slice_moe_expert_qweight(moe_packed["w2_qweight_pool"], moe_packed["w2_meta"], e_refit_idx, hidden // 16, inter // 16)
    mod_refit = kl_refit.HTRScaleRefitLinear(
        dict(qweight=qw_15, scales=moe_packed["w2_scales"][e_refit_idx],
             su=moe_packed["w2_su"][e_refit_idx], sv=moe_packed["w2_sv"][e_refit_idx]),
        mode="htr_scales", device=device,
    )
    y_kl_check = mod_refit(torch.randn(4, inter, device=device, dtype=torch.bfloat16))
    assert tuple(y_kl_check.shape) == (4, hidden) and torch.isfinite(y_kl_check).all()
    moe_tensors = {
        "layers.0.ffn.experts.w13.qweight_pool": moe_packed["w13_qweight_pool"],
        "layers.0.ffn.experts.w13.meta": moe_packed["w13_meta"],
        "layers.0.ffn.experts.w13.scales": moe_packed["w13_scales"],
        "layers.0.ffn.experts.w13.su": moe_packed["w13_su"],
        "layers.0.ffn.experts.w13.sv": moe_packed["w13_sv"],
        "layers.0.ffn.experts.w2.qweight_pool": moe_packed["w2_qweight_pool"],
        "layers.0.ffn.experts.w2.meta": moe_packed["w2_meta"],
        "layers.0.ffn.experts.w2.scales": moe_packed["w2_scales"],
        "layers.0.ffn.experts.w2.su": moe_packed["w2_su"],
        "layers.0.ffn.experts.w2.sv": moe_packed["w2_sv"],
    }
    moe_path = os.path.join(out_dir, "routed_moe", "layer_00.safetensors")
    save_file(moe_tensors, moe_path)

    manifest = {
        "wire": "HTR-W1.1",
        "generator": "rdna24",
        "backbone_policy": dsv41.DSV41_BACKBONE_K,
        "shard_groups": {
            "dense": {"codec": "htr_w11", "files": {"layer_00.safetensors": _sha256_file(dense_path)}},
            "shared_experts": {"codec": "htr_w11", "swap_target": "so4_k5", "files": {"layer_00.safetensors": _sha256_file(sh_path)}},
            "routed_moe": {"codec": "htr_w11_moe", "shared_layer_su": True, "k4_row": k4_row, "files": {"layer_00.safetensors": _sha256_file(moe_path)}},
            "draft": {"codec": "htr_w11", "swap_target": "so4_k2", "files": {}},
            "engram_ssd": {"codec": "lm4_nvme", "files": {}},
        },
        "twosided_hout_w2": True,
        "kl_refit_ready": True,
        "hessians_dense_preserved": True,
    }
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 modular HTR-W1.1 checkpoint encoder")
    ap.add_argument("--out", required=True, help="Output checkpoint directory")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run end-to-end synthetic DS-V4.1 GPU smoke encode")
    ap.add_argument("--model-dir", default="", help="HF DeepSeek-V4.1-Flash-1214 checkpoint directory")
    ap.add_argument("--hessians-dir", default="", help="Hessians & alloc_plan.json directory from dsv41_collect_hessians.py")
    ap.add_argument("--layer-range", default="", help="Explicit layer range L0:L1 (overrides --rank/--world-size)")
    ap.add_argument("--rank", type=int, default=0, help="Worker rank for multi-GPU layer sharding")
    ap.add_argument("--world-size", type=int, default=1, help="Total worker GPUs")
    ap.add_argument("--device", default="cuda", help="Torch device (e.g. cuda:0)")
    ap.add_argument("--encode-head", action="store_true", help="Encode K5 lm_head + DSpark-5 draft + top/vision passthrough")
    ap.add_argument("--no-draft", action="store_true", help="Skip DSpark-5 MTP draft encoding during --encode-head")
    ap.add_argument("--max-experts", type=int, default=None, help="Optional cap on routed experts per layer (Layer-0 test)")
    ap.add_argument("--no-resume", action="store_true", help="Re-encode even if layer files already exist")
    ap.add_argument("--delete-layer-hessians", action="store_true", help="Delete hessians_moe/layer_L_rank*.safetensors after layer is encoded")
    ap.add_argument("--generator", default="rdna24", choices=list(wire.VALID_GENERATORS), help="HTR codebook generator (default: rdna24)")
    ap.add_argument("--moe-only", action="store_true", help="Only encode routed_moe/layer_XX.safetensors (reuse shared trunk/draft/engram)")
    ap.add_argument("--fixed-k4", type=int, default=0, help="Override alloc_plan with uniform k4 (e.g. 12 for K3.00, 10 for K2.50)")
    ap.add_argument("--fixed-w2-k4", type=int, default=0, help="Optional separate uniform k4 for w2 (down_proj) on --w2-k4-layers (or all layers if empty)")
    ap.add_argument("--w2-k4-layers", default="", help="Comma-separated layer IDs that receive --fixed-w2-k4 (e.g. 0,1,23,27,29,30,31,32,33,34,35,36,37,38,39)")
    ap.add_argument("--plan-json", default="", help="Optional explicit alloc_plan JSON path (supports optional k4_plan_w2 for per-expert asymmetric w13/w2)")
    ap.add_argument("--finalize-manifest", action="store_true", help="Emit final manifest.json + copy dense Hessians")
    args = ap.parse_args()

    if args.synthetic_smoke:
        m = run_synthetic_smoke(args.out, device=args.device)
        print("Synthetic DS-V4.1 HTR-W1.1 checkpoint smoke PASS:", json.dumps(m["shard_groups"], indent=2))
        return

    if not args.model_dir:
        raise SystemExit("Provide --model-dir (or --synthetic-smoke).")

    for sub in ("dense", "shared_experts", "routed_moe", "draft", "unquantized", "engram_ssd", "hessians_dense"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    if args.finalize_manifest:
        finalize_manifest(args.model_dir, args.hessians_dir or None, args.out, generator=args.generator)
        return

    rd = dsv41_calib.DSV41ShardReader(args.model_dir, max_open=4)
    try:
        # Load global knapsack allocation plan (supports optional asymmetric k4_plan_w2!)
        k4_plan = None
        k4_plan_w2 = None
        pp = args.plan_json or (os.path.join(args.hessians_dir, "alloc_plan.json") if args.hessians_dir else "")
        if pp and os.path.exists(pp):
            with open(pp, "r", encoding="utf-8") as f:
                pj = json.load(f)
                k4_plan = pj["k4_plan"]
                k4_plan_w2 = pj.get("k4_plan_w2", None)
                if k4_plan_w2 is not None:
                    print(f"[Plan] Loaded asymmetric k4_plan + k4_plan_w2 from {pp}", flush=True)
        if args.fixed_k4 > 0:
            assert args.fixed_k4 in wire.K4_SCHED, f"Invalid --fixed-k4={args.fixed_k4}"
            k4_plan = [[int(args.fixed_k4)] * dsv41.DSV41_EXPERTS for _ in range(dsv41.DSV41_LAYERS)]
            print(f"[Plan] Overriding k4_plan with uniform k4={args.fixed_k4} (K={args.fixed_k4/4.0:.2f})", flush=True)
        elif k4_plan is None:
            k4_plan = [[6] * dsv41.DSV41_EXPERTS for _ in range(dsv41.DSV41_LAYERS)]

        if args.layer_range:
            l0, l1 = (int(x) for x in args.layer_range.split(":"))
            layers = list(range(l0, l1))
        else:
            layers = [L for L in range(dsv41.DSV41_LAYERS) if L % args.world_size == args.rank]

        w2_k4_layers = {int(x) for x in args.w2_k4_layers.split(",") if x.strip()} if args.w2_k4_layers else None
        if args.fixed_w2_k4 > 0:
            assert args.fixed_w2_k4 in wire.K4_SCHED, f"Invalid --fixed-w2-k4={args.fixed_w2_k4}"
            print(f"[Plan] Asymmetric w2 override: k4_w2={args.fixed_w2_k4} (K={args.fixed_w2_k4/4.0:.2f}) on layers={sorted(w2_k4_layers) if w2_k4_layers is not None else 'ALL'}", flush=True)
        print(f"[Rank {args.rank}/{args.world_size} on {args.device}] Encoding layers {layers}...", flush=True)
        for L in layers:
            w2_row = None if k4_plan_w2 is None else k4_plan_w2[L]
            if args.fixed_w2_k4 > 0 and (w2_k4_layers is None or L in w2_k4_layers):
                w2_row = [int(args.fixed_w2_k4)] * dsv41.DSV41_EXPERTS
            encode_dsv41_layer(
                rd, L, k4_plan[L], args.hessians_dir or None, args.out,
                device=args.device, resume=not args.no_resume, max_experts=args.max_experts,
                delete_layer_hessians=args.delete_layer_hessians,
                generator=args.generator,
                moe_only=args.moe_only,
                k4_row_w2=w2_row,
            )

        if args.encode_head:
            encode_dsv41_head_and_draft(
                rd, args.hessians_dir or None, args.out,
                device=args.device, resume=not args.no_resume, encode_draft=not args.no_draft,
                generator=args.generator,
            )
    finally:
        rd.close()


if __name__ == "__main__":
    main()
