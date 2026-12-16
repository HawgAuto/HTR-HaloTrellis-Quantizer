"""Real-weight Layer-0 qualification of HTR-W1.1 + twosided + kl_refit + gfx1151 HIP kernels
against genuine deepseek-ai/DeepSeek-V4.1-Flash-1214 weights (model-00003-of-00048.safetensors)."""
import math
import os
import sys
import time
import torch
import torch.nn.functional as F

from htr import dsv41, dsv41_calib, dsv41_encode, hout, kl_refit, w11_kernels, wire


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/hawg/work/dsv41-layer0-val"
    rd = dsv41_calib.DSV41ShardReader(model_dir, max_open=2)

    print("=== 1. Real DeepSeek-V4.1-Flash-1214 Layer 0 Tensor Audit ===")
    dense_names = [
        "layers.0.attn.wq_a", "layers.0.attn.wq_b", "layers.0.attn.wkv",
        "layers.0.attn.wo_a", "layers.0.attn.wo_b",
        "layers.0.ffn.shared_experts.w1", "layers.0.ffn.shared_experts.w2", "layers.0.ffn.shared_experts.w3",
    ]
    for p in dense_names:
        raw_w = rd.get_raw(f"{p}.weight")
        has_sc = rd.has(f"{p}.scale")
        sc_info = f"scale={tuple(rd.get_raw(f'{p}.scale').shape)} {rd.get_raw(f'{p}.scale').dtype}" if has_sc else "no scale"
        W = rd.get_dense_weight(p)
        assert torch.isfinite(W).all(), f"Non-finite in {p}!"
        print(f"  {p:34s} raw={tuple(raw_w.shape)} {str(raw_w.dtype):18s} {sc_info:28s} -> rms={W.pow(2).mean().sqrt().item():.5f} max={W.abs().max().item():.4f}")

    # Inspect first 5 routed FP4 experts
    print("\n=== 2. Real Layer 0 Routed FP4 Experts (e=0..4) Unpack Audit ===")
    raw_experts = []
    unpacked_experts = []
    for e in range(5):
        p1 = f"layers.0.ffn.experts.{e}.w1"
        p3 = f"layers.0.ffn.experts.{e}.w3"
        p2 = f"layers.0.ffn.experts.{e}.w2"
        w1_raw = (rd.get_raw(f"{p1}.weight"), rd.get_raw(f"{p1}.scale"))
        w3_raw = (rd.get_raw(f"{p3}.weight"), rd.get_raw(f"{p3}.scale"))
        w2_raw = (rd.get_raw(f"{p2}.weight"), rd.get_raw(f"{p2}.scale"))
        raw_experts.append(dict(w1=w1_raw, w3=w3_raw, w2=w2_raw))
        W1 = dsv41.unpack_dsv41_fp4_expert(*w1_raw)
        W3 = dsv41.unpack_dsv41_fp4_expert(*w3_raw)
        W2 = dsv41.unpack_dsv41_fp4_expert(*w2_raw)
        assert torch.isfinite(W1).all() and torch.isfinite(W3).all() and torch.isfinite(W2).all()
        unpacked_experts.append((torch.cat([W1, W3], dim=0), W2))
        if e == 0:
            print(f"  e=0 w1 raw={tuple(w1_raw[0].shape)} {w1_raw[0].dtype}, scale={tuple(w1_raw[1].shape)} {w1_raw[1].dtype}")
            print(f"  e=0 w2 raw={tuple(w2_raw[0].shape)} {w2_raw[0].dtype}, scale={tuple(w2_raw[1].shape)} {w2_raw[1].dtype}")
        print(f"  e={e}: w13 rms={unpacked_experts[-1][0].pow(2).mean().sqrt().item():.5f} max={unpacked_experts[-1][0].abs().max().item():.4f} | "
              f"w2 rms={W2.pow(2).mean().sqrt().item():.5f} max={W2.abs().max().item():.4f}")

    # 3. Real-weight GPU encode of 5 routed experts across K2.50, K2.00, K1.50, K1.25, K1.00
    print("\n=== 3. Real Layer 0 Routed Experts HTR-W1.1 Encode (twosided H_out w2 + QTIP + CurveTQ + scale_refit) ===")
    k4_row = [10, 8, 6, 5, 4]  # K2.50, K2.00, K1.50, K1.25, K1.00
    H_w13 = torch.eye(dsv41.DSV41_HIDDEN, dtype=torch.float32)
    H_w2 = torch.eye(dsv41.DSV41_MOE_INTER, dtype=torch.float32)
    # 128x128 block-diagonal H_out for w2 (identity placeholder for weight-only real-data screen)
    H_out_w2 = torch.eye(128, dtype=torch.float32)[None].expand(dsv41.DSV41_HIDDEN // 128, 128, 128).contiguous()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    packed = dsv41.encode_dsv41_moe_layer(
        raw_experts, H_w13, H_w2, k4_row, layer_id=0,
        H_out_w2=H_out_w2, shared_layer_su=True, seam="qtip",
        intra_block_curv=True, scale_refit=True, device="cuda",
    )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"  Encoded 5 full real DS-V4.1 experts (5 x 35.39M = 176.9M params) on gfx1151 in {dt:.1f}s ({dt/5:.2f}s/expert)")
    print(f"  Extrapolated 15,360-expert full-model encode on 1x Radeon 8060S: {dt/5 * 15360 / 3600:.1f} h (or {dt/5 * 15360 / 3600 / 8:.1f} h on 8x GPU)")

    for e, k4 in enumerate(k4_row):
        W13_ref, W2_ref = unpacked_experts[e]
        W13_hat = wire.dequant_moe_expert(
            packed["w13_qweight_pool"], packed["w13_meta"],
            packed["w13_scales"], packed["w13_su"], packed["w13_sv"],
            e, 2 * dsv41.DSV41_MOE_INTER, dsv41.DSV41_HIDDEN,
        )
        W2_hat = wire.dequant_moe_expert(
            packed["w2_qweight_pool"], packed["w2_meta"],
            packed["w2_scales"], packed["w2_su"], packed["w2_sv"],
            e, dsv41.DSV41_HIDDEN, dsv41.DSV41_MOE_INTER,
        )
        snr13 = 10.0 * math.log10(W13_ref.pow(2).mean().item() / (W13_ref - W13_hat).pow(2).mean().item())
        snr2 = 10.0 * math.log10(W2_ref.pow(2).mean().item() / (W2_ref - W2_hat).pow(2).mean().item())
        cos13 = F.cosine_similarity(W13_ref.flatten(), W13_hat.flatten(), dim=0).item()
        cos2 = F.cosine_similarity(W2_ref.flatten(), W2_hat.flatten(), dim=0).item()
        print(f"  REAL e={e} K={k4/4.0:4.2f} | w13 SQNR={snr13:5.2f} dB (cos={cos13:.5f}) | w2 SQNR={snr2:5.2f} dB (cos={cos2:.5f})")

    # 4. Verify our gfx1151 fused mixed-K HIP GEMV directly on the REAL Layer-0 MoE pool!
    print("\n=== 4. gfx1151 Fused Mixed-K HIP GEMV Parity on REAL DS-V4.1 Layer 0 Pool ===")
    xt = (torch.randn(dsv41.DSV41_HIDDEN) * 0.5).half().cuda()
    topk_ids = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device="cuda")
    y_hip = w11_kernels.moe_gemv_mixed_w11(
        packed["w13_qweight_pool"].cuda(), packed["w13_meta"].cuda(),
        packed["w13_scales"].cuda(), xt, topk_ids,
        2 * dsv41.DSV41_MOE_INTER, dsv41.DSV41_HIDDEN,
    )
    max_rel = 0.0
    for e in range(5):
        qw_e = wire.slice_moe_expert_qweight(packed["w13_qweight_pool"], packed["w13_meta"], e,
                                             2 * dsv41.DSV41_MOE_INTER // 16, dsv41.DSV41_HIDDEN // 16).cuda()
        Q_e = wire.dequant_Q(qw_e, packed["w13_scales"][e].cuda())
        y_ref = Q_e @ xt.float()
        rel = (y_ref - y_hip[e]).norm().item() / y_ref.norm().item()
        max_rel = max(max_rel, rel)
        assert rel < 1e-5, f"HIP mismatch on real expert {e}: rel={rel}"
    print(f"  REAL Layer-0 fused 5-rate MoE HIP GEMV parity: PASS (max rel_err = {max_rel:.2e})")

    # 5. Real Layer 0 Locked K5/K4 Dense Trunk checks (wq_a @ K5, wo_a.g0 @ K4)
    print("\n=== 5. Real Layer 0 Locked K5/K4 Dense Checks (wq_a @ K5, wo_a.g0 @ K4, shared.w2 @ K5) ===")
    for name, W, K in [
        ("layers.0.attn.wq_a", rd.get_dense_weight("layers.0.attn.wq_a"), 5),
        ("layers.0.attn.wo_a.g0", dsv41.split_wo_a_groups(rd.get_dense_weight("layers.0.attn.wo_a"))[0], 4),
        ("layers.0.ffn.shared_experts.w2", rd.get_dense_weight("layers.0.ffn.shared_experts.w2"), 5),
    ]:
        H = torch.eye(W.shape[1], dtype=torch.float32)
        res = dsv41_encode.encode_dense_module_w11(W, H, K=K, seed=42, device="cuda")
        W_hat = wire.dequant(res["qweight"].cuda(), res["scales"].cuda(), res["su"].cuda(), res["sv"].cuda()).cpu()
        snr = 10.0 * math.log10(W.pow(2).mean().item() / (W - W_hat).pow(2).mean().item())
        cos = F.cosine_similarity(W.flatten(), W_hat.flatten(), dim=0).item()
        print(f"  REAL {name:32s} {str(tuple(W.shape)):14s} K={K} | SQNR={snr:5.2f} dB (cos={cos:.6f})")

    rd.close()
    print("\nALL REAL DEEPSEEK-V4.1 LAYER-0 QUALIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
