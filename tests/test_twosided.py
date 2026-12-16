"""CPU unit tests for PR #1: two-sided Kronecker-Fisher wavefront BlockLDLQ and H_out capture."""
import unittest
import torch
import torch.nn as nn

from htr import encode, hout, twosided, wire


class TestTwoSidedMath(unittest.TestCase):
    def test_rev_cholesky_inv_upper_exact_identity(self):
        g = torch.Generator().manual_seed(7)
        A = torch.randn(128, 256, generator=g)
        H = (A @ A.T) / 256.0
        H_d, dead, _ = twosided.prep_H_norm(H, damp=0.01)
        self.assertFalse(dead.any())
        U = twosided.rev_cholesky_inv_upper(H_d)
        # U must be strictly upper-triangular
        self.assertTrue(torch.allclose(U, torch.triu(U), atol=0.0))
        # U^T U H_d == I
        prod = U.double().T @ U.double() @ H_d
        err = (prod - torch.eye(128, dtype=torch.float64)).abs().max().item()
        self.assertLess(err, 1e-4)

    def test_rev_cholesky_handles_rank_deficient_and_dead_channels(self):
        g = torch.Generator().manual_seed(11)
        A = torch.randn(16, 128, generator=g)  # rank 16 << 128
        H = (A.T @ A) / 16.0
        H[3, :] = 0.0
        H[:, 3] = 0.0
        H_d, dead, _ = twosided.prep_H_norm(H, damp=1e-4)
        self.assertTrue(bool(dead[3].item()))
        U = twosided.rev_cholesky_inv_upper(H_d)
        self.assertTrue(torch.isfinite(U).all())
        prod = U.double().T @ U.double() @ H_d
        err = (prod - torch.eye(128, dtype=torch.float64)).abs().max().item()
        self.assertLess(err, 1e-3)

    def test_blockdiag_rev_cholesky_matches_dense(self):
        g = torch.Generator().manual_seed(19)
        A0 = torch.randn(256, 128, generator=g)
        A1 = torch.randn(256, 128, generator=g) * 2.0
        Hb = torch.stack([(A0.T @ A0) / 256.0, (A1.T @ A1) / 256.0], dim=0)
        H_dense = torch.block_diag(Hb[0], Hb[1])

        Hb_d, _, _ = twosided.prep_H_blockdiag_norm(Hb, damp=0.01)
        Hd_d, _, _ = twosided.prep_H_norm(H_dense, damp=0.01)
        Ub = twosided.rev_cholesky_inv_upper_blockdiag(Hb_d)
        Ud = twosided.rev_cholesky_inv_upper(Hd_d)
        Ud_expected = torch.block_diag(Ub[0], Ub[1])
        self.assertTrue(torch.allclose(Ud, Ud_expected, atol=1e-5, rtol=1e-4))


class TestTwoSidedEncoder(unittest.TestCase):
    def test_anisotropic_hout_reduces_kronecker_fisher_proxy_and_roundtrips_wire(self):
        g = torch.Generator().manual_seed(42)
        m, n = 128, 128
        W = torch.randn(m, n, generator=g) * 0.05
        X = torch.randn(512, n, generator=g)
        X[:, :16] *= 3.0
        H_in = (X.T @ X) / 512.0

        # Strongly anisotropic output Fisher (16 high-importance output directions)
        G = torch.randn(512, m, generator=g)
        G[:, :16] *= 8.0
        H_out = (G.T @ G) / 512.0

        old_vit = encode.VITERBI
        try:
            encode.VITERBI = None
            r1 = encode.encode_group([{"W": W, "H": H_in}], K=3, seed=1234, seam="qtip", max_batch=64)[0]
            r2 = twosided.encode_twosided_group(
                [{"W": W, "H": H_in, "H_out": H_out}], K=3, seed=1234, seam="qtip", max_batch=64
            )[0]
        finally:
            encode.VITERBI = old_vit

        # Wire compatibility: dequant matches What identically
        dec = wire.dequant(r2["qweight"], r2["scales"], r2["su"], r2["sv"])
        self.assertTrue(torch.equal(dec, r2["What"]))
        self.assertEqual(tuple(r2["qweight"].shape), (8, 8, 24))
        self.assertEqual(r2["scales"].dtype, torch.float16)

        # Two-sided encoder must substantially reduce the Kronecker-Fisher objective
        p1 = twosided.rel_proxy_2s(W, r1["What"], H_in, H_out)
        p2 = twosided.rel_proxy_2s(W, r2["What"], H_in, H_out)
        self.assertLess(p2, p1 * 0.75, f"expected 2-sided proxy ({p2:.6f}) << 1-sided ({p1:.6f})")

    def test_blockdiag_hout_matches_dense_blockdiag_bitwise_or_tight(self):
        g = torch.Generator().manual_seed(55)
        m, n = 256, 128
        W = torch.randn(m, n, generator=g) * 0.04
        H_in = torch.eye(n)
        G0 = torch.randn(256, 128, generator=g)
        G0[:, :8] *= 5.0
        G1 = torch.randn(256, 128, generator=g)
        G1[:, :8] *= 2.0
        Hb = torch.stack([(G0.T @ G0) / 256.0, (G1.T @ G1) / 256.0], dim=0)
        H_dense = torch.block_diag(Hb[0], Hb[1])

        old_vit = encode.VITERBI
        try:
            encode.VITERBI = None
            r_bd = twosided.encode_twosided_group(
                [{"W": W, "H": H_in, "H_out": Hb}], K=2, seed=77, seam="qtip", max_batch=64
            )[0]
            r_dn = twosided.encode_twosided_group(
                [{"W": W, "H": H_in, "H_out": H_dense}], K=2, seed=77, seam="qtip", max_batch=64
            )[0]
        finally:
            encode.VITERBI = old_vit

        # Same wire codes and closely matching reconstruction
        self.assertAlmostEqual(r_bd["rel_proxy_2s"], r_dn["rel_proxy_2s"], places=5)
        self.assertTrue(torch.allclose(r_bd["What"], r_dn["What"], atol=1e-5))

    def test_diagonal_and_none_hout_modes_and_group_batching(self):
        g = torch.Generator().manual_seed(88)
        W1 = torch.randn(128, 128, generator=g) * 0.05
        W2 = torch.randn(256, 128, generator=g) * 0.05
        H_in = torch.eye(128)
        h_diag = torch.linspace(1.0, 16.0, 128)

        old_vit = encode.VITERBI
        try:
            encode.VITERBI = None
            res = twosided.encode_twosided_group(
                [
                    {"W": W1, "H": H_in, "H_out": h_diag},
                    {"W": W2, "H": H_in, "H_out": None},
                ],
                K=2,
                seed=99,
                seam="qtip",
                max_batch=32,
                scale_refit=True,
            )
        finally:
            encode.VITERBI = old_vit

        self.assertEqual(len(res), 2)
        for r, W in zip(res, (W1, W2)):
            dec = wire.dequant(r["qweight"], r["scales"], r["su"], r["sv"])
            self.assertTrue(torch.equal(dec, r["What"]))
            self.assertEqual(tuple(dec.shape), tuple(W.shape))
            self.assertIn("scale_refit", r)


class _ToyLM(nn.Module):
    def __init__(self, vocab=64, d=128, hidden=256):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.fc1 = nn.Linear(d, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids):
        x = self.embed(input_ids)
        x = x + self.fc2(torch.nn.functional.silu(self.fc1(x)))
        return self.head(x)


class TestHoutCapture(unittest.TestCase):
    def test_capture_hout_dense_and_blockdiag_and_moe_share(self):
        torch.manual_seed(123)
        model = _ToyLM(vocab=64, d=128, hidden=256)
        ids = torch.randint(0, 64, (4, 16))
        valid_mask = torch.ones((4, 16), dtype=torch.bool)
        valid_mask[:, -2:] = False

        H_in, H_out = hout.capture_hout_dense(
            model,
            ids,
            ["fc1", "fc2"],
            num_samples=2,
            batch_size=2,
            block_diag_threshold=128,  # fc1 (out=256) -> block-diag [2,128,128]; fc2 (out=128) -> dense [128,128]
            valid_mask=valid_mask,
            seed=42,
        )
        self.assertEqual(tuple(H_in["fc1"].shape), (128, 128))
        self.assertEqual(tuple(H_out["fc1"].shape), (2, 128, 128))
        self.assertEqual(tuple(H_in["fc2"].shape), (256, 256))
        self.assertEqual(tuple(H_out["fc2"].shape), (128, 128))

        # Symmetry and PSD sanity
        self.assertTrue(torch.allclose(H_out["fc2"], H_out["fc2"].T, atol=1e-6))
        self.assertGreater(float(torch.diag(H_out["fc2"]).mean().item()), 0.0)
        self.assertTrue(torch.allclose(H_out["fc1"], H_out["fc1"].transpose(1, 2), atol=1e-6))

        # MoE down_proj sharing helper
        shared = hout.share_dense_hout_for_moe_down({0: H_out["fc2"]}, block_diag_128=True)
        self.assertEqual(tuple(shared[0].shape), (1, 128, 128))
        self.assertTrue(torch.allclose(shared[0][0], H_out["fc2"], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
