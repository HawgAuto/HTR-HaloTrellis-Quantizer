"""End-to-end unit & gfx1151 GPU tests for HTR-W1.1 fractional-K encode+refit and DeepSeek-V4.1-Flash-1214."""
import math
import unittest
import torch
import torch.nn.functional as F

from htr import dsv41, encode, hout, kl_refit, scale_refit, twosided, vit_v2, wire


class TestDSV41LoadersAndPlan(unittest.TestCase):
    def test_fp4_e2m1_e8m0_unpack_matches_convert_py(self):
        g = torch.Generator().manual_seed(11)
        out_d, in_d = 128, 256
        # Random nibbles packed into int8 [out_d, in_d//2]
        w_i8 = torch.randint(-128, 128, (out_d, in_d // 2), dtype=torch.int8, generator=g)
        # Random finite UE8M0 exponents in [120, 134] -> scales 2^-7 .. 2^7
        s_u8 = torch.randint(120, 135, (out_d, in_d // 32), dtype=torch.uint8, generator=g)

        # Reference oracle matching inference/convert.py
        tbl = torch.tensor(dsv41._FP4_TABLE, dtype=torch.float32)
        u = w_i8.view(torch.uint8)
        ref = torch.stack([tbl[(u & 0x0F).long()], tbl[((u >> 4) & 0x0F).long()]], dim=-1).flatten(1)
        s_f32 = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
        ref = ref * s_f32.repeat_interleave(32, dim=-1)

        got_u8 = dsv41.unpack_dsv41_fp4_expert(w_i8, s_u8)
        self.assertTrue(torch.equal(ref, got_u8))
        if hasattr(torch, "float8_e8m0fnu"):
            got_e8m0 = dsv41.unpack_dsv41_fp4_expert(w_i8, s_u8.view(torch.float8_e8m0fnu))
            self.assertTrue(torch.equal(ref, got_e8m0))

    def test_fp8_32x32_dense_unpack(self):
        g = torch.Generator().manual_seed(22)
        m, n = 128, 256
        w_f32 = torch.randn(m, n, generator=g).clamp(-10, 10)
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        s_u8 = torch.randint(124, 131, (m // 32, n // 32), dtype=torch.uint8, generator=g)
        got = dsv41.unpack_dsv41_fp8_dense(w_fp8, s_u8)
        s_f32 = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
        ref = w_fp8.float() * s_f32.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
        self.assertTrue(torch.equal(got, ref))

    def test_wo_a_group_split_matches_einsum(self):
        g = torch.Generator().manual_seed(33)
        o_groups, o_rank, g_in = 8, 128, 256
        wo_a_flat = torch.randn(o_groups * o_rank, g_in, generator=g)
        o = torch.randn(2, 5, o_groups, g_in, generator=g)
        ref = torch.einsum("bsgd,grd->bsgr", o, wo_a_flat.view(o_groups, o_rank, g_in))
        groups = dsv41.split_wo_a_groups(wo_a_flat, o_groups=o_groups)
        self.assertEqual(len(groups), o_groups)
        got = torch.stack([F.linear(o[:, :, gi, :], groups[gi]) for gi in range(o_groups)], dim=2)
        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))

    def test_hessian_no_double_weight_on_w2_and_softp_blend(self):
        g = torch.Generator().manual_seed(44)
        E, hid, inter, n_tok = 4, 32, 16, 64
        H_w13 = torch.zeros(E, hid, hid, dtype=torch.float64)
        H_w2 = torch.zeros(E, inter, inter, dtype=torch.float64)
        n_eff = torch.zeros(E, dtype=torch.float64)

        x = torch.randn(n_tok, hid, generator=g)
        w_route = torch.rand(n_tok, generator=g) * 1.5
        raw_z = torch.randn(n_tok, inter, generator=g)
        z_weighted = w_route[:, None] * raw_z  # Expert.forward multiplies weights BEFORE w2!

        dsv41.accumulate_dsv41_moe_hessians(H_w13, H_w2, n_eff, x, z_weighted, w_route, expert_id=0)
        # Check w13 weighted by w^2, w2 equals z_weighted^T z_weighted (NOT w^4!)
        self.assertTrue(torch.allclose(H_w13[0], (x.double() * w_route.double()[:, None]).T @ (x.double() * w_route.double()[:, None])))
        self.assertTrue(torch.allclose(H_w2[0], z_weighted.double().T @ z_weighted.double()))
        # Dead experts 1..3 should cleanly inherit H_global via finalize_softp_sq_blend
        H13_fin = dsv41.finalize_softp_sq_blend(H_w13, n_eff, floor_alpha=0.05, n0=256.0)
        self.assertTrue(torch.isfinite(H13_fin).all())
        self.assertTrue(torch.allclose(H13_fin[1], H13_fin[2]))

    def test_full_dsv41_plan_fits_128gb_strix_halo(self):
        for mode in ("knapsack", "profile_a", "profile_b"):
            plan = dsv41.build_dsv41_plan(routed_target_gib=98.5, mode=mode, draft_k=1.5)
            mem = plan["memory_gib"]
            print(f"\n[DS-V4.1 Plan mode={mode}] avg_bpw={plan['routed']['avg_bpw']:.3f} hist={plan['routed']['hist']} mem={mem}")
            self.assertEqual(plan["backbone_policy"]["head"], 5)
            self.assertEqual(plan["backbone_policy"]["shared_experts.w1"], 5)
            self.assertEqual(plan["backbone_policy"]["attn.wq_a"], 5)
            self.assertEqual(plan["backbone_policy"]["attn.wkv"], 5)
            self.assertEqual(plan["backbone_policy"]["attn.wo_b"], 5)
            self.assertEqual(plan["backbone_policy"]["attn.wq_b"], 4)
            self.assertEqual(plan["backbone_policy"]["attn.wo_a"], 4)
            if mode == "knapsack":
                self.assertLessEqual(plan["routed"]["total_gib"], 98.5)
            self.assertLess(mem["total_resident"], 114.0, f"plan {mode} exceeds Strix Halo 117g cap!")


@unittest.skipUnless(torch.cuda.is_available(), "GPU required for end-to-end fractional-K encode+refit")
class TestEndToEndFractionalEncodeAndDSV41MoE(unittest.TestCase):
    def test_encode_group_and_scale_refit_fractional_k(self):
        encode.VITERBI = vit_v2.viterbi_auto
        g = torch.Generator().manual_seed(77)
        m, n = 128, 256
        W = (torch.randn(m, n, generator=g) * 0.05).cuda()
        X = torch.randn(512, n, generator=g).cuda()
        H = (X.T @ X) / 512.0

        for K in (1.0, 1.25, 1.5, 2.5):
            out = encode.encode_group(
                [dict(W=W, H=H)],
                K=K,
                seed=123,
                seam="qtip",
                scale_refit=True,
                intra_block_curv=True,
            )[0]
            self.assertEqual(tuple(out["qweight"].shape), (m // 16, n // 16, wire.words_per_tile(K)))
            # Bit-exact reconstruction from packed wire!
            Q_dec = wire.dequant_Q(out["qweight"].cuda(), out["scales"].cuda())
            W_dec = wire.dequant(out["qweight"].cuda(), out["scales"].cuda(), out["su"].cuda(), out["sv"].cuda())
            self.assertTrue(torch.equal(Q_dec, out["Q"]), f"dequant_Q mismatch at K={K}")
            self.assertTrue(torch.equal(W_dec, out["What"]), f"dequant mismatch at K={K}")
            self.assertLessEqual(out["scale_refit"]["after"], out["scale_refit"]["before"])

    def test_encode_dsv41_moe_layer_mixed_k_fp4_inputs(self):
        g = torch.Generator().manual_seed(88)
        E, hidden, inter = 5, 256, 128
        k4_row = [10, 8, 6, 5, 4]  # K2.50, K2.00, K1.50, K1.25, K1.00 in one layer!

        experts = []
        ref_w13, ref_w2 = [], []
        for e in range(E):
            def make_fp4_pair(od, id_):
                w_i8 = torch.randint(-128, 128, (od, id_ // 2), dtype=torch.int8, generator=g)
                s_u8 = torch.randint(120, 127, (od, id_ // 32), dtype=torch.uint8, generator=g)
                return (w_i8, s_u8)
            p1, p3, p2 = make_fp4_pair(inter, hidden), make_fp4_pair(inter, hidden), make_fp4_pair(hidden, inter)
            experts.append(dict(w1=p1, w3=p3, w2=p2))
            ref_w13.append(torch.cat([dsv41.unpack_dsv41_fp4_expert(*p1), dsv41.unpack_dsv41_fp4_expert(*p3)], dim=0))
            ref_w2.append(dsv41.unpack_dsv41_fp4_expert(*p2))

        X13 = torch.randn(512, hidden, generator=g)
        X2 = torch.randn(512, inter, generator=g)
        H13 = ((X13.T @ X13) / 512.0)[None].expand(E, hidden, hidden).contiguous()
        H2 = ((X2.T @ X2) / 512.0)[None].expand(E, inter, inter).contiguous()

        packed = dsv41.encode_dsv41_moe_layer(
            experts, H13, H2, k4_row, layer_id=0,
            shared_layer_su=True, seam="qtip", intra_block_curv=True, scale_refit=True, device="cuda",
        )
        # Verify shared su (1D), 16B alignment, and decreasing proxy error from K1.00 -> K2.50!
        self.assertEqual(packed["w13_su"].ndim, 1)
        snrs = []
        for e, k4 in enumerate(k4_row):
            off13, mk4, _, flags = wire.parse_moe_meta(packed["w13_meta"][e])
            self.assertEqual(off13 % 4, 0)
            self.assertEqual(mk4, k4)
            self.assertTrue(bool(flags & wire.FLAG_SHARED_LAYER_SU))
            W13_hat = wire.dequant_moe_expert(
                packed["w13_qweight_pool"], packed["w13_meta"],
                packed["w13_scales"], packed["w13_su"], packed["w13_sv"],
                e, 2 * inter, hidden,
            )
            W2_hat = wire.dequant_moe_expert(
                packed["w2_qweight_pool"], packed["w2_meta"],
                packed["w2_scales"], packed["w2_su"], packed["w2_sv"],
                e, hidden, inter,
            )
            mse13 = (ref_w13[e] - W13_hat).pow(2).mean().item()
            var13 = ref_w13[e].pow(2).mean().item()
            snr13 = 10.0 * math.log10(var13 / mse13)
            mse2 = (ref_w2[e] - W2_hat).pow(2).mean().item()
            var2 = ref_w2[e].pow(2).mean().item()
            snr2 = 10.0 * math.log10(var2 / mse2)
            snrs.append(snr13)
            print(f"  DS-V4.1 FP4->HTR-W1.1 expert {e} (K={k4/4.0:.2f}): w13 SQNR={snr13:.2f} dB, w2 SQNR={snr2:.2f} dB")
        # Monotonic quality improvement K2.50 > K2.00 > K1.50 > K1.25 > K1.00!
        for i in range(len(snrs) - 1):
            self.assertGreater(snrs[i], snrs[i + 1] + 1.0)


    def test_twosided_and_kl_refit_fractional_k(self):
        encode.VITERBI = vit_v2.viterbi_auto
        g = torch.Generator().manual_seed(314)
        m, n = 256, 256
        W = (torch.randn(m, n, generator=g) * 0.05).cuda()
        X = torch.randn(512, n, generator=g).cuda()
        H_in = (X.T @ X) / 512.0
        # Anisotropic 128x128 block-diagonal output Fisher H_out
        G_out = torch.randn(512, m, generator=g).cuda()
        G_out[:, :128] *= 4.0
        H_out = hout.to_block_diag_128((G_out.T @ G_out) / 512.0)

        for K in (1.0, 1.5, 2.5):
            out_2s = twosided.encode_twosided_group(
                [dict(W=W, H=H_in, H_out=H_out)],
                K=K, seed=77, seam="qtip", scale_refit=True, curv2d=True,
            )[0]
            self.assertEqual(tuple(out_2s["qweight"].shape), (m // 16, n // 16, wire.words_per_tile(K)))
            W_dec = wire.dequant(out_2s["qweight"].cuda(), out_2s["scales"].cuda(),
                                 out_2s["su"].cuda(), out_2s["sv"].cuda())
            self.assertTrue(torch.equal(W_dec, out_2s["What"]))

        # Verify zero-byte kl_refit differentiable wrapper on K=1.50 packed linear
        out_15 = twosided.encode_twosided_group(
            [dict(W=W, H=H_in, H_out=H_out)],
            K=1.5, seed=77, seam="qtip", scale_refit=False, curv2d=True,
        )[0]
        mod = kl_refit.HTRScaleRefitLinear(out_15, mode="htr_scales", device="cuda")
        opt = torch.optim.Adam(mod.parameters(), lr=1e-2)
        x_cal = X[:32].bfloat16()
        y_tgt = (x_cal.float() @ W.T).bfloat16()
        loss0 = F.mse_loss(mod(x_cal).float(), y_tgt.float()).item()
        for _ in range(15):
            opt.zero_grad()
            loss = F.mse_loss(mod(x_cal).float(), y_tgt.float())
            loss.backward()
            opt.step()
        loss1 = F.mse_loss(mod(x_cal).float(), y_tgt.float()).item()
        self.assertLess(loss1, loss0, f"kl_refit did not reduce loss at K=1.50 ({loss0} -> {loss1})")

if __name__ == "__main__":
    unittest.main()
