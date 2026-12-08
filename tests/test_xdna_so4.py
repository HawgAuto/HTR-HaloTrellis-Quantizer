"""CPU unit tests for the HTR-XDNA SO4-3.00 (3.000 BPW) codec and unified AIE2P slab."""
import math
import unittest
import numpy as np
from htr import xdna_so4


class XdnaSo4Tests(unittest.TestCase):
    def test_vldb4x32_lut_layout(self):
        rng = np.random.default_rng(7)
        cb = rng.integers(0, 127, size=(xdna_so4.S_STATES, xdna_so4.V_DIM), dtype=np.int8)
        lut = xdna_so4.build_vldb4x32_lut(cb)
        self.assertEqual(lut.dtype, np.int8)
        self.assertEqual(lut.size, 16384)
        # Every 64-byte block duplicates 32B across both banks for vldb.4x32
        blocks = lut.reshape(xdna_so4.S_STATES // 8, 2, 8, 4)
        self.assertTrue(np.array_equal(blocks[:, 0], blocks[:, 1]))
        self.assertTrue(np.array_equal(blocks[:, 0].reshape(-1, 4), cb))

    def test_viterbi_c_and_numpy_parity(self):
        rng = np.random.default_rng(42)
        cb_i8 = rng.integers(0, 100, size=(xdna_so4.S_STATES, xdna_so4.V_DIM), dtype=np.int8)
        cb_f = cb_i8.astype(np.float32) / xdna_so4.S_CB
        x = rng.standard_normal((4, xdna_so4.T_RING, xdna_so4.V_DIM)).astype(np.float32)
        w = rng.uniform(0.5, 1.5, size=x.shape).astype(np.float32)
        rec_c, st_c, neg_c = xdna_so4.run_so4_viterbi(x, w, cb_f, seam_qtip=1, use_c=True)
        rec_py, st_py, neg_py = xdna_so4.run_so4_viterbi(x, w, cb_f, seam_qtip=1, use_c=False)
        self.assertTrue(np.array_equal(st_c, st_py))
        self.assertTrue(np.array_equal(neg_c, neg_py))
        self.assertTrue(np.allclose(rec_c, rec_py, atol=1e-6))
        # Verify circular tail-biting shift invariant: state[t] >> 8 == state[t-1] & 7
        prev_low = np.roll(st_c, 1, axis=1) & 7
        self.assertTrue(np.array_equal(st_c >> 8, prev_low))

    def test_encode_pack_decode_roundtrip(self):
        rng = np.random.default_rng(123)
        cb_i8 = np.clip(np.rint(np.abs(rng.standard_normal((xdna_so4.S_STATES, xdna_so4.V_DIM))) * xdna_so4.S_CB), 0, 127).astype(np.int8)
        N, K = 512, 256
        W = (rng.standard_normal((N, K)) * 0.02).astype(np.float32)
        H = np.eye(K, dtype=np.float32)
        res = xdna_so4.encode_matrix_so4(W, H, None, cb_i8, seed=99, beta=0.0)
        # Exactly 3.000 bits/weight = (512 * 256 * 3) / 8 = 49,152 bytes
        self.assertEqual(res["slab"].size, (N * K * 3) // 8)
        err = xdna_so4.verify_slab_exact(res["slab"], res["su"], res["sv"], res["rs"], res["What"], cb_i8, N, K)
        self.assertLess(err, 1e-4)
        self.assertLess(res["rel_H"], 0.15)

    def test_gelu_and_mlp_activation(self):
        x = np.linspace(-20.0, 20.0, 1001, dtype=np.float32)
        g = xdna_so4.gelu(x)
        ref = np.array([0.5 * float(v) * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in x], dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(g)))
        self.assertLess(float(np.max(np.abs(g - ref))), 1e-6)
        self.assertTrue(np.array_equal(xdna_so4.mlp_activation(x, "gelu"), g))
        self.assertTrue(np.array_equal(xdna_so4.mlp_activation(x, "silu"), xdna_so4.silu(x)))

    def test_slice_partial_rope_and_spark_attn(self):
        S, Dh, theta, pf = 16, 256, 5000000.0, 0.25
        cos, sin = xdna_so4.make_rope_tables(S, Dh, theta, partial_factor=pf, rope_style="slice")
        self.assertEqual(cos.shape, (S, 64))
        self.assertEqual(sin.shape, (S, 64))
        rng = np.random.default_rng(7)
        x = rng.standard_normal((1, 2, S, Dh)).astype(np.float32)
        y = xdna_so4.apply_rope(x, cos, sin, rope_style="slice")
        self.assertEqual(y.shape, x.shape)
        # Unrotated tail [64:256] must be bit-identical
        self.assertTrue(np.array_equal(y[..., 64:], x[..., 64:]))
        # Rotated prefix [0:64] must differ at pos > 0 and preserve norm
        self.assertFalse(np.allclose(y[:, :, 1:, :64], x[:, :, 1:, :64]))
        self.assertTrue(np.allclose(np.linalg.norm(y[..., :64], axis=-1), np.linalg.norm(x[..., :64], axis=-1), atol=1e-5))

        # Spark-style attention: NULL q_norm/k_norm + per-head sigmoid g_proj + slice partial RoPE
        B, D, nH, nKV = 1, 512, 2, 1
        x_norm = rng.standard_normal((B, S, D)).astype(np.float32) * 0.1
        W_qkv = rng.standard_normal(((nH + 2 * nKV) * Dh, D)).astype(np.float32) * 0.02
        W_o = rng.standard_normal((D, nH * Dh)).astype(np.float32) * 0.02
        gate_w = rng.standard_normal((nH, D)).astype(np.float32) * 0.1
        out_gated, pre_gated = xdna_so4.run_attn_op(
            x_norm, W_qkv, None, None, gate_w, W_o, cos, sin, nH, nKV, Dh, 1e-6, None, rope_style="slice"
        )
        out_ungated, _ = xdna_so4.run_attn_op(
            x_norm, W_qkv, None, None, None, W_o, cos, sin, nH, nKV, Dh, 1e-6, None, rope_style="slice"
        )
        self.assertEqual(out_gated.shape, (B, S, D))
        self.assertEqual(pre_gated.shape, (B, S, nH * Dh))
        self.assertTrue(np.all(np.isfinite(out_gated)))
        self.assertFalse(np.allclose(out_gated, out_ungated))


if __name__ == "__main__":
    unittest.main()
