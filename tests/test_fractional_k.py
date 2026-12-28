"""Bit-exact parity & wire tests for HTR-W1.1 fractional-K (K1.00..K5.00) and variable-K MoE pools."""
import math
import time
import unittest
import torch

from htr import wire, vit_v2


def ref_viterbi_frac_cpu(x, w, cb, K, tailbite=True, seam="htr"):
    """Pure-PyTorch CPU brute-force reference Viterbi for periodic 4-step schedule (L=16)."""
    k4 = wire.resolve_k4(K)
    sched = wire.K4_SCHED[k4]
    k0 = sched[0]
    B, T = x.shape
    NS = 1 << 16
    Sj0 = NS >> k0

    def fwd(xx, ww, j0, sp_sched, bplo=0):
        cost = ww[:, 0:1] * (xx[:, 0:1] - cb[None, :]).pow(2)
        if j0 is not None:
            mask = (torch.arange(NS) >> k0)[None, :] != j0[:, None]
            cost = cost.masked_fill(mask, float("inf"))
        bps = {}
        for t in range(1, T):
            kt = sp_sched[t & 3]
            nb = 1 << kt
            Sj = NS >> kt
            # cost[:, (top << (16-kt)) | q] -> shape [B, nb, Sj]
            c_view = cost.view(B, nb, Sj)
            m, arg = c_view.min(dim=1)  # [B, Sj]
            if t - 1 >= bplo:
                bps[t] = arg.to(torch.uint8)
            # s_t = (q << kt) | v -> shape [B, Sj, nb] -> [B, NS]
            emit = ww[:, t:t + 1] * (xx[:, t:t + 1] - cb[None, :]).pow(2)
            cost = m.repeat_interleave(nb, dim=1) + emit
        return cost, bps

    def backtrack(bps, s_end, sp_sched, stop_t=0):
        states = torch.empty((B, T), dtype=torch.int64)
        s = s_end.clone()
        states[:, T - 1] = s
        for t in range(T - 1, stop_t, -1):
            kt = sp_sched[t & 3]
            Sj = NS >> kt
            low = s >> kt
            top = bps[t].gather(1, low[:, None]).squeeze(1).long()
            s = top * Sj + low
            states[:, t - 1] = s
        return states, s

    if seam == "qtip":
        h = T // 2
        sched_roll = tuple(sched[(t - h) & 3] for t in range(4))
        cost, bps = fwd(torch.roll(x, h, 1), torch.roll(w, h, 1), None, sched_roll, bplo=h)
        _, s_h = backtrack(bps, cost.argmin(dim=1), sched_roll, stop_t=h)
        j0 = s_h >> k0
    else:
        cost, bps = fwd(x, w, None, sched, bplo=T if tailbite else 0)
        j0 = (cost.argmin(dim=1) & (Sj0 - 1)) if tailbite else None

    if tailbite:
        cost, bps = fwd(x, w, j0, sched, bplo=0)
        mask = (torch.arange(NS) & (Sj0 - 1))[None, :] != j0[:, None]
        cost = cost.masked_fill(mask, float("inf"))
    states, _ = backtrack(bps, cost.argmin(dim=1), sched, stop_t=0)
    return states


class TestWireFractionalK(unittest.TestCase):
    def test_all_k4_pack_unpack_roundtrip(self):
        g = torch.Generator().manual_seed(42)
        for k4, sched in wire.K4_SCHED.items():
            W = 2 * k4
            # Random valid int32 words -> unpack -> verify tail-biting transitions -> repack == words!
            words = torch.randint(-2**31, 2**31 - 1, (16, W), dtype=torch.int32, generator=g)
            states = wire.unpack_states_k4(words, k4)
            self.assertEqual(states.shape, (16, 256))
            # Check circular shift-register invariant at every step t=0..255
            for t in range(256):
                kt = sched[t & 3]
                prev = states[:, (t - 1) % 256]
                cur = states[:, t]
                expected_top = (prev << kt) & 0xFFFF
                self.assertTrue(torch.equal(cur >> kt, expected_top >> kt), f"tailbite broken at k4={k4}, t={t}")
            repacked = wire.pack_states_k4(states, k4)
            self.assertTrue(torch.equal(words, repacked), f"repack mismatch at k4={k4}")

    def test_float_k_aliases_match_integer_w1(self):
        g = torch.Generator().manual_seed(7)
        for K in (2, 3, 4, 5):
            words = torch.randint(-2**31, 2**31 - 1, (8, 8 * K), dtype=torch.int32, generator=g)
            s_int = wire.unpack_states(words, K)
            s_flt = wire.unpack_states(words, float(K))
            self.assertTrue(torch.equal(s_int, s_flt))
            self.assertTrue(torch.equal(wire.pack_states(s_int, K), wire.pack_states(s_flt, float(K))))

    def test_rdna24u_generator_codebook_and_dequant(self):
        states = torch.arange(wire.S, dtype=torch.int64)
        v_base = wire.gen_values(states, generator="rdna24")
        v_u = wire.gen_values(states, generator="rdna24u")
        self.assertEqual(v_u.shape, (wire.S,))
        self.assertFalse(torch.equal(v_base, v_u))
        self.assertGreaterEqual(int(v_u.min()), -510)
        self.assertLessEqual(int(v_u.max()), 510)

        cb_u = wire.codebook_f32("cpu", generator="rdna24u")
        self.assertAlmostEqual(float(cb_u.pow(2).mean().sqrt()), 1.0, places=5)
        self.assertAlmostEqual(
            wire.cbscale("rdna24u"),
            float(1.0 / v_u.double().pow(2).mean().sqrt()),
            places=10,
        )

        g = torch.Generator().manual_seed(123)
        qw = torch.randint(-2**31, 2**31 - 1, (8, 8, 12), dtype=torch.int32, generator=g)  # k4=6 (K1.50)
        scales = torch.ones(128, dtype=torch.float16)
        su8 = wire.pack_signs(torch.ones(128))
        sv8 = wire.pack_signs(torch.ones(128))
        q_base = wire.dequant_Q(qw, scales, generator="rdna24")
        q_u = wire.dequant_Q(qw, scales, generator="rdna24u")
        self.assertEqual(q_u.shape, (128, 128))
        self.assertFalse(torch.allclose(q_base, q_u))
        w_u = wire.dequant(qw, scales, su8, sv8, generator="rdna24u")
        self.assertEqual(w_u.shape, (128, 128))
        self.assertTrue(torch.isfinite(w_u).all())
        with self.assertRaises(ValueError):
            wire.gen_values(states[:4], generator="invalid_gen")

    def test_dequant_and_moe_variable_k_pool(self):
        g = torch.Generator().manual_seed(99)
        m, n = 128, 256
        mt, nt = m // 16, n // 16
        k4_list = [4, 5, 6, 8, 10, 12]
        qweights = [torch.randint(-2**31, 2**31 - 1, (mt, nt, 2 * k4), dtype=torch.int32, generator=g) for k4 in k4_list]
        scales = torch.randn(len(k4_list), m, generator=g).abs().half() + 0.1
        shared_su = wire.pack_signs(torch.where(torch.randn(n, generator=g) >= 0, 1.0, -1.0))
        svs = torch.stack([wire.pack_signs(torch.where(torch.randn(m, generator=g) >= 0, 1.0, -1.0)) for _ in k4_list])

        pool, meta = wire.pack_moe_pool(qweights, k4_list, flags_list=[wire.FLAG_SHARED_LAYER_SU] * len(k4_list))
        for e, k4 in enumerate(k4_list):
            off, mk4, codec, flags = wire.parse_moe_meta(meta[e])
            self.assertEqual(off % 4, 0, "16-byte alignment violated")
            self.assertEqual(mk4, k4)
            self.assertEqual(codec, wire.CODEC_HTR_W11)
            W_ref = wire.dequant(qweights[e], scales[e], shared_su, svs[e])
            W_pool = wire.dequant_moe_expert(pool, meta, scales, shared_su, svs, e, m, n)
            self.assertTrue(torch.equal(W_ref, W_pool), f"MoE pool dequant mismatch on expert {e} (k4={k4})")


@unittest.skipUnless(torch.cuda.is_available(), "GPU required for vit_v2 fractional-K parity")
class TestVitV2FractionalK(unittest.TestCase):
    def test_bit_exact_gpu_vs_cpu_ref_all_sub2_and_halfbit(self):
        g = torch.Generator().manual_seed(1234)
        B, T = 4, 256
        x_cpu = torch.randn(B, T, generator=g)
        w_cpu = 0.5 + torch.rand(B, T, generator=g)
        cb_cpu = wire.codebook_f32("cpu")
        x_gpu = x_cpu.cuda()
        w_gpu = w_cpu.cuda()
        cb_gpu = cb_cpu.cuda()

        for K in (1.0, 1.25, 1.5, 1.75, 2.5, 3.5):
            for seam in ("htr", "qtip"):
                ref = ref_viterbi_frac_cpu(x_cpu, w_cpu, cb_cpu, K, tailbite=True, seam=seam)
                # Test serial group kernel AND wave-cooperative DPP kernel
                s_grp = vit_v2.viterbi(x_gpu, w_gpu, cb_gpu, K, tailbite=True, seam=seam, impl="group").cpu()
                s_coop = vit_v2.viterbi_auto(x_gpu, w_gpu, cb_gpu, K, tailbite=True, seam=seam).cpu()
                self.assertTrue(torch.equal(ref, s_grp), f"group != CPU ref at K={K} seam={seam}")
                self.assertTrue(torch.equal(ref, s_coop), f"coop != CPU ref at K={K} seam={seam}")
                # Verify pack -> unpack roundtrip on actual Viterbi output!
                words = wire.pack_states(s_coop, K)
                self.assertTrue(torch.equal(s_coop, wire.unpack_states(words, K)), f"wire roundtrip failed K={K}")

    def test_frac_kernel_matches_shipped_integer_k2_k3(self):
        g = torch.Generator().manual_seed(567)
        B, T = 8, 256
        x = torch.randn(B, T, generator=g).cuda()
        w = (0.5 + torch.rand(B, T, generator=g)).cuda()
        cb = wire.codebook_f32("cuda")
        for K in (2, 3):
            for seam in ("htr", "qtip"):
                s_ship = vit_v2.viterbi_auto(x, w, cb, K, tailbite=True, seam=seam)
                s_frac = vit_v2.viterbi_frac(x, w, cb, K, tailbite=True, seam=seam, impl="coop_dpp" if torch.version.hip else "coop")
                self.assertTrue(torch.equal(s_ship, s_frac), f"viterbi_frac != shipped viterbi at K={K} seam={seam}")

    def test_gaussian_sqnr_and_speed_gfx1151(self):
        g = torch.Generator().manual_seed(2026)
        B, T = 128, 256  # 32,768 N(0,1) weights (128 tiles = 1 full 2048-row block)
        x = torch.randn(B, T, generator=g).cuda()
        w = torch.ones(B, T, device="cuda")
        cb = wire.codebook_f32("cuda")
        print("\n=== gfx1151 HTR-W1.1 Fractional-K GPU SQNR & Speed (B=128 tiles = 32,768 N(0,1) weights, QTIP seam) ===")
        for K in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0):
            # Warmup
            _ = vit_v2.viterbi_auto(x[:8], w[:8], cb, K, tailbite=True, seam="qtip")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s = vit_v2.viterbi_auto(x, w, cb, K, tailbite=True, seam="qtip")
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            c = cb[s]
            # Single global/row least-squares scale refit
            sc = (x * c).sum() / (c * c).sum()
            mse = (x - sc * c).pow(2).mean().item()
            var = x.pow(2).mean().item()
            snr = 10.0 * math.log10(var / mse)
            bpw = K + 0.004
            gap = 6.0206 * bpw - snr
            print(f"  K={K:4.2f} (W={wire.words_per_tile(K):2d} u32) | SQNR={snr:6.2f} dB | gap={gap:4.2f} dB | {dt:6.1f} ms ({B*T/dt*1e-3:.2f} M w/s)")
            # Sanity floor on SQNR
            self.assertGreater(snr, 6.0206 * K - 1.10, f"SQNR unexpectedly low at K={K}: {snr:.2f} dB")


if __name__ == "__main__":
    unittest.main()
