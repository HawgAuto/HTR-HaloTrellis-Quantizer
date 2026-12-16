"""DeepSeek-V4.1-Flash-1214 modular HTR-W1.1 checkpoint encoder & writer.

Emits clean independent shard groups ready for Phase-2 drop-in SO4 swaps (zero MoE re-encode):
  out_dir/
    manifest.json         # wire='HTR-W1.1', locked K5/K4 backbone policy, per-group codec & SHA-256
    dense/                # K5 (head, wq_a, wkv, wo_b, engram.wkv) + K4 (wq_b, wo_a.g0..7) + BF16/FP32 aux
    shared_experts/       # K5 shared experts (Phase-2 SO4-K5.0 swap target)
    routed_moe/           # layer_{00..39}.safetensors (16B-aligned variable-K HTR-W1.1-MoE pools)
    draft/                # mtp.0..2 DSpark-5 (Phase-2 SO4 swap target)
    engram_ssd/           # NVMe Engram sidecar manifest
    hessians_dense/       # preserved MaCa FP32 Hessians for zero-recalibration Phase-2 SO4 swaps
"""
import argparse
import hashlib
import json
import os
import torch
from safetensors.torch import save_file

from . import dsv41, dsv41_calib, encode, hout, kl_refit, twosided, vit_v2, wire


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_dense_module_w11(W, H, K, seed, *, H_out=None, seam="qtip", intra_block_curv=True, damp=0.01, device="cuda"):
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
        )[0]
    return dict(
        qweight=out["qweight"].cpu(),
        scales=out["scales"].cpu(),
        su=out["su"].cpu(),
        sv=out["sv"].cpu(),
    )


def encode_wo_a_grouped_w11(wo_a_W, wo_a_Hs, K=4, seed_base=50000, *, wo_a_H_outs=None,
                            o_groups=dsv41.DSV41_O_GROUPS, seam="qtip", intra_block_curv=True, damp=0.01, device="cuda"):
    """Encode block-diagonal Attention wo_a as `o_groups` independent HTR-W1.1 matrices (never crossing groups)."""
    groups = dsv41.split_wo_a_groups(wo_a_W, o_groups=o_groups)
    tensors = {}
    for gi, (Wg, Hg) in enumerate(zip(groups, wo_a_Hs)):
        H_out_g = None if wo_a_H_outs is None else wo_a_H_outs[gi]
        res = encode_dense_module_w11(
            Wg, Hg, K=K, seed=seed_base + 97 * gi, H_out=H_out_g,
            seam=seam, intra_block_curv=intra_block_curv, damp=damp, device=device,
        )
        for k, v in res.items():
            tensors[f"wo_a.g{gi}.htr_{k}"] = v
    return tensors


def run_synthetic_smoke(out_dir, device="cuda"):
    """End-to-end synthetic smoke test building a complete modular DeepSeek-V4.1 HTR-W1.1 checkpoint tree."""
    g = torch.Generator().manual_seed(20261215)
    hidden, inter, o_groups, o_rank, q_rank, n_heads, head_dim = 256, 128, 2, 128, 128, 4, 128
    E = 4
    k4_row = [10, 8, 6, 4]  # K2.50, K2.00, K1.50, K1.00

    for sub in ("dense", "shared_experts", "routed_moe", "draft", "engram_ssd", "hessians_dense"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    # 1. Calib state + MaCa combine smoke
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
    # Save dense H_in + H_out for zero-recalibration Phase-2 SO4 swaps
    torch.save({"H_in": maca_dense, "H_out": maca_hout}, os.path.join(out_dir, "hessians_dense", "layer_00.pt"))

    # 2. Encode locked K5/K4 dense trunk (K5 on wq_a/wkv/wo_b; K4 on wq_b/wo_a.g0..1)
    dense_tensors = {}
    for name, shape, K in [
        ("attn.wq_a", (q_rank, hidden), dsv41.DSV41_BACKBONE_K["attn.wq_a"]),
        ("attn.wq_b", (n_heads * head_dim, q_rank), dsv41.DSV41_BACKBONE_K["attn.wq_b"]),
        ("attn.wkv", (head_dim, hidden), dsv41.DSV41_BACKBONE_K["attn.wkv"]),
        ("attn.wo_b", (hidden, o_groups * o_rank), dsv41.DSV41_BACKBONE_K["attn.wo_b"]),
    ]:
        W = torch.randn(*shape, generator=g) * 0.04
        res = encode_dense_module_w11(W, maca_dense[name], K=K, seed=1001, H_out=maca_hout.get(name), device=device)
        for tk, tv in res.items():
            dense_tensors[f"layers.0.{name}.htr_{tk}"] = tv

    wo_a_W = torch.randn(o_groups * o_rank, (n_heads * head_dim) // o_groups, generator=g) * 0.04
    wo_a_Hs = [maca_dense[f"attn.wo_a.g{gi}"] for gi in range(o_groups)]
    wo_a_t = encode_wo_a_grouped_w11(wo_a_W, wo_a_Hs, K=dsv41.DSV41_BACKBONE_K["attn.wo_a"],
                                     o_groups=o_groups, device=device)
    for tk, tv in wo_a_t.items():
        dense_tensors[f"layers.0.attn.{tk}"] = tv
    dense_path = os.path.join(out_dir, "dense", "layer_00.safetensors")
    save_file(dense_tensors, dense_path)

    # 3. Encode K5 shared expert into isolated shared_experts/ shard group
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

    # 4. Encode variable-K HTR-W1.1-MoE routed experts from raw upstream FP4 tuples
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
    # Smoke-test zero-byte kl_refit wrapper on a fractional-K (K1.50) routed expert slice from the pool!
    e_refit_idx = 2  # k4=6 (K1.50)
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
    args = ap.parse_args()
    if args.synthetic_smoke:
        m = run_synthetic_smoke(args.out)
        print("Synthetic DS-V4.1 HTR-W1.1 checkpoint smoke PASS:", json.dumps(m["shard_groups"], indent=2))
    else:
        raise SystemExit("Pass --synthetic-smoke or supply --model-dir + --plan + --hessians-dir for full model encode.")


if __name__ == "__main__":
    main()
