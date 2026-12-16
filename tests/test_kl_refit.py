"""CPU unit tests for PR #3: zero-byte post-pack end-to-end logit-KL refit."""
import copy
import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

from htr import encode, kl_refit, wire


class _TinyNormLM(nn.Module):
    def __init__(self, vocab=64, d=128):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.norm1 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d, bias=False)
        self.fc2 = nn.Linear(d, d, bias=False)
        self.norm_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        h = self.norm1(x)
        x = x + self.fc2(F.silu(self.fc1(h)))
        return self.head(self.norm_out(x))


def _eval_kl(teacher, student, ids):
    with torch.no_grad():
        lt = teacher(ids)[:, :-1, :].float()
        ls = student(ids)[:, :-1, :].float()
        lpt = F.log_softmax(lt, dim=-1)
        lps = F.log_softmax(ls, dim=-1)
        return float((lpt.exp() * (lpt - lps)).sum(dim=-1).mean().item())


class TestKLRefit(unittest.TestCase):
    def _build_teacher_and_packed(self, seed=42):
        torch.manual_seed(seed)
        teacher = _TinyNormLM(vocab=64, d=128).eval()
        # Slightly perturb packed scales so KL refit has clear signal to recover
        H = torch.eye(128)
        old_vit = encode.VITERBI
        try:
            encode.VITERBI = None
            r1 = encode.encode_group([{"W": teacher.fc1.weight.detach().float(), "H": H}], K=2, seed=11, max_batch=64)[0]
            r2 = encode.encode_group([{"W": teacher.fc2.weight.detach().float(), "H": H}], K=2, seed=22, max_batch=64)[0]
        finally:
            encode.VITERBI = old_vit

        packed = {}
        for nm, r in (("fc1", r1), ("fc2", r2)):
            # Deliberately mis-scale by 0.85x so KL distillation must restore scales cleanly
            packed[nm] = {
                "qweight": r["qweight"].clone(),
                "scales": (r["scales"].float() * 0.85).half(),
                "su": r["su"].clone(),
                "sv": r["sv"].clone(),
            }
        return teacher, packed

    def test_htr_scales_zero_byte_refit_preserves_codes_and_reduces_kl(self):
        teacher, packed = self._build_teacher_and_packed(seed=101)
        student = copy.deepcopy(teacher).eval()
        with torch.no_grad():
            for nm, rec in packed.items():
                mod = getattr(student, nm)
                mod.weight.copy_(wire.dequant(rec["qweight"], rec["scales"], rec["su"], rec["sv"]))

        g = torch.Generator().manual_seed(7)
        calib_ids = torch.randint(0, 64, (16, 16), generator=g)
        eval_ids = torch.randint(0, 64, (8, 16), generator=g)

        kl_before = _eval_kl(teacher, student, eval_ids)

        res = kl_refit.refit_kl_scales_and_norms(
            teacher,
            student,
            packed,
            calib_ids,
            mode="htr_scales",
            batch_size=4,
            epochs=3,
            lr=2e-2,
            train_norms=True,
        )

        kl_after = _eval_kl(teacher, student, eval_ids)
        self.assertLess(kl_after, kl_before * 0.85, f"expected KL drop: {kl_before:.5f} -> {kl_after:.5f}")

        # Verify codes & signs are 100% bit-identical and scales are exact finite FP16
        for nm, rec in packed.items():
            upd = res["updated_packed"][nm]
            self.assertTrue(torch.equal(upd["qweight"], rec["qweight"]))
            self.assertTrue(torch.equal(upd["su"], rec["su"]))
            self.assertTrue(torch.equal(upd["sv"], rec["sv"]))
            self.assertEqual(upd["scales"].dtype, torch.float16)
            self.assertTrue(torch.isfinite(upd["scales"]).all())
            # Student exported weight must match wire.dequant with updated FP16 scales
            dec = wire.dequant(upd["qweight"], upd["scales"], upd["su"], upd["sv"])
            self.assertTrue(torch.allclose(getattr(student, nm).weight.float(), dec.float(), atol=1e-5))

        self.assertIn("norm1.weight", res["updated_norms"])
        self.assertIn("norm_out.weight", res["updated_norms"])

    def test_svh_mode_and_valid_mask(self):
        teacher, packed = self._build_teacher_and_packed(seed=202)
        student = copy.deepcopy(teacher).eval()
        g = torch.Generator().manual_seed(9)
        calib_ids = torch.randint(0, 64, (8, 16), generator=g)
        valid_mask = torch.ones((8, 16), dtype=torch.bool)
        valid_mask[:, -3:] = False

        res = kl_refit.refit_kl_scales_and_norms(
            teacher,
            student,
            packed,
            calib_ids,
            mode="svh",
            batch_size=4,
            epochs=2,
            lr=1e-2,
            train_norms=False,
            valid_mask=valid_mask,
        )
        self.assertEqual(res["updated_norms"], {})
        for nm, rec in packed.items():
            upd = res["updated_packed"][nm]
            self.assertTrue(torch.equal(upd["qweight"], rec["qweight"]))
            self.assertTrue(torch.equal(upd["scales"], rec["scales"]))
            self.assertIn("svh", upd)
            self.assertEqual(upd["svh"].dtype, torch.float16)
            self.assertTrue(torch.isfinite(upd["svh"]).all())


if __name__ == "__main__":
    unittest.main()
