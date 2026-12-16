"""Unit tests for PR #2: M=1 split-K sudot4 (v_dot4_i32_iu8) GEMV in HTR-W1."""
import os
import unittest
import torch

from htr import ops, wire


class TestSudot4OpsPolicy(unittest.TestCase):
    def test_nsplit_sudot4_bounds(self):
        for mt, nt in [(8, 8), (64, 128), (160, 160), (256, 256), (688, 256)]:
            ns = ops.nsplit_sudot4(mt, nt)
            self.assertGreaterEqual(ns, 1)
            self.assertLessEqual(ns, nt // 8)
            self.assertLessEqual(ns, 32)


@unittest.skipUnless(torch.cuda.is_available(), "GPU required for sudot4 kernel tests")
class TestSudot4GpuParity(unittest.TestCase):
    def _make_random_htr_w1(self, m, n, K, seed=123, device="cuda"):
        g = torch.Generator().manual_seed(seed)
        mt, nt = m // 16, n // 16
        qw = torch.randint(-(2**31), 2**31, (mt, nt, 8 * K), dtype=torch.int32, generator=g).to(device)
        scales = (torch.rand(m, generator=g) * 0.04 + 0.01).half().to(device)
        su = wire.pack_signs((torch.randint(0, 2, (n,), generator=g) * 2 - 1).float()).to(device)
        sv = wire.pack_signs((torch.randint(0, 2, (m,), generator=g) * 2 - 1).float()).to(device)
        bias = (torch.randn(m, generator=g) * 0.05).bfloat16().to(device)
        return qw, scales, su, sv, bias

    def test_a8_and_a15_numerical_parity_across_K_and_splits(self):
        for K in (2, 3, 4, 5):
            qw, scales, su, sv, bias = self._make_random_htr_w1(512, 1024, K, seed=100 + K)
            W_ref = wire.dequant(qw, scales, su, sv).float()
            g = torch.Generator().manual_seed(200 + K)
            x = torch.randn(1, 1024, generator=g, dtype=torch.bfloat16).to("cuda")
            y_ref = (x.float() @ W_ref.T) + bias.float()

            for ns in (1, 4, 8):
                y_a8 = ops.linear_sudot4(x, qw, scales, su, sv, bias, residual=False, nsplit=ns).float()
                y_a15 = ops.linear_sudot4(x, qw, scales, su, sv, bias, residual=True, nsplit=ns).float()

                cos_a8 = torch.nn.functional.cosine_similarity(y_a8, y_ref, dim=-1).item()
                rel_a8 = ((y_a8 - y_ref).norm() / y_ref.norm()).item()
                cos_a15 = torch.nn.functional.cosine_similarity(y_a15, y_ref, dim=-1).item()
                rel_a15 = ((y_a15 - y_ref).norm() / y_ref.norm()).item()

                self.assertGreater(cos_a8, 0.9998, f"K={K} ns={ns} A8 cos={cos_a8}")
                self.assertLess(rel_a8, 0.02, f"K={K} ns={ns} A8 rel_L2={rel_a8}")
                self.assertGreater(cos_a15, 0.99999, f"K={K} ns={ns} A15 cos={cos_a15}")
                self.assertLess(rel_a15, 0.004, f"K={K} ns={ns} A15 rel_L2={rel_a15}")

    def test_zero_input_and_fp32_fp16_output_dtypes(self):
        qw, scales, su, sv, _ = self._make_random_htr_w1(256, 256, 3, seed=77)
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            x0 = torch.zeros(1, 256, dtype=dt, device="cuda")
            y0 = ops.linear_sudot4(x0, qw, scales, su, sv, None, residual=False)
            self.assertEqual(y0.dtype, dt)
            self.assertTrue(torch.equal(y0, torch.zeros_like(y0)))

    def test_ops_linear_sudot4_toggle(self):
        qw, scales, su, sv, _ = self._make_random_htr_w1(2560, 2560, 3, seed=88)
        x = torch.randn(1, 2560, dtype=torch.bfloat16, device="cuda")
        old_flag = ops.SUDOT4
        try:
            ops.SUDOT4 = 0
            y_base = ops.linear(x, qw, scales, su, sv).float()
            ops.SUDOT4 = 2
            y_a15 = ops.linear(x, qw, scales, su, sv).float()
        finally:
            ops.SUDOT4 = old_flag
        cos = torch.nn.functional.cosine_similarity(y_base, y_a15, dim=-1).item()
        self.assertGreater(cos, 0.99999)


if __name__ == "__main__":
    unittest.main()
