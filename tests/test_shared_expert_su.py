"""CPU-only unit tests for layer-wide shared expert input signs (--shared-expert-su / HTR_SHARED_EXPERT_SU=1)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from htr import encode, wire
from htr.xdna_so4 import make_layer_expert_su
from test_moe_refit_cli import legal_backend, source_module

torch.set_num_threads(2)


class TestSharedExpertSu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.is_initialized():
            raise AssertionError("test must be device-free")
        rng = torch.Generator().manual_seed(91207)
        # 4 synthetic experts across 2 chunks of 2 experts each
        cls.gu = (torch.randn(4, 1280, 128, generator=rng) * 0.02).bfloat16()
        cls.dn = (torch.randn(4, 128, 640, generator=rng) * 0.02).bfloat16()
        cls.x = (torch.randn(32, 128, generator=rng) * 0.4).bfloat16()
        cls.ids = torch.tensor([[0, 1], [2, 3]] * 16)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.m = source_module()

    def _run_two_chunks(self, out: Path, extra=(), env_val=None):
        gu, dn = self.gu, self.dn

        class Source:
            def __init__(self, *a):
                pass

            def chunk(self, e0, e1):
                if (e0, e1) not in ((0, 2), (2, 4)):
                    raise AssertionError(f"unexpected chunk {(e0, e1)}")
                return gu[e0:e1].clone(), dn[e0:e1].clone()

        class Release:
            bits = [8] * 512

            def __init__(self, *a):
                pass

            def expert(self, e):
                return gu[e, :640].float(), gu[e, 640:].float(), dn[e].float()

        argv = [
            "htr.moe_encode", "--dump", "SYNTHETIC", "--src", "SYNTHETIC", "--reference", "SYNTHETIC",
            "--out", str(out), "--bits", "4", "--layers", "0", "--chunk", "2", "--max-chunks", "2", "--margin-gb", "0",
        ] + list(extra)
        env_patch = {"HTR_SHARED_EXPERT_SU": env_val} if env_val is not None else {}
        with contextlib.ExitStack() as stack:
            if env_val is not None:
                stack.enter_context(patch.dict(os.environ, env_patch, clear=False))
            else:
                stack.enter_context(patch.dict(os.environ, {"HTR_SHARED_EXPERT_SU": "0"}, clear=False))
            for target, name, value in [
                (self.m, "SourceExperts", Source),
                (self.m.M, "Release", Release),
                (self.m, "load_dump", lambda *args: (self.x.clone(), self.ids.clone(), 1)),
                (encode, "VITERBI", legal_backend),
            ]:
                stack.enter_context(patch.object(target, name, value))
            stack.enter_context(patch.object(torch.cuda, "get_device_name", return_value="CPU_TEST"))
            stack.enter_context(patch.object(torch.cuda, "empty_cache", return_value=None))
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            self.m.main()

    def test_make_signs_su_seed_override(self):
        su0, sv0 = encode.make_signs(128, 256, seed=1000, ji=0, shared_su=True, su_seed=777)
        su1, sv1 = encode.make_signs(128, 256, seed=99999, ji=0, shared_su=True, su_seed=777)
        self.assertTrue(torch.equal(su0, su1))
        self.assertFalse(torch.equal(sv0, sv1))
        # Legacy default (su_seed=None) matches explicit su_seed=seed
        su_def, sv_def = encode.make_signs(128, 256, seed=1000, ji=3, shared_su=True)
        su_exp, sv_exp = encode.make_signs(128, 256, seed=1000, ji=3, shared_su=True, su_seed=1000)
        self.assertTrue(torch.equal(su_def, su_exp))
        self.assertTrue(torch.equal(sv_def, sv_exp))

    def test_shared_expert_su_across_chunks_cli_and_env(self):
        out_cli = self.root / "shared_cli"
        self._run_two_chunks(out_cli, extra=("--shared-expert-su",))
        plan = json.loads((out_cli / "PLAN.json").read_text())
        self.assertTrue(plan.get("shared_expert_su"))

        c0 = torch.load(out_cli / "L0/c000.pt", map_location="cpu")
        c2 = torch.load(out_cli / "L0/c002.pt", map_location="cpu")
        self.assertTrue(c0["encoder"]["shared_expert_su"])
        self.assertTrue(c2["encoder"]["shared_expert_su"])

        ref_su = c0["experts"][0]["packed"]["gate"]["su"]
        sv_set = set()
        for chunk in (c0, c2):
            for ex in chunk["experts"]:
                self.assertTrue(torch.equal(ex["packed"]["gate"]["su"], ref_su))
                self.assertTrue(torch.equal(ex["packed"]["up"]["su"], ref_su))
                sv_set.add(ex["packed"]["gate"]["sv"].numpy().tobytes())
                sv_set.add(ex["packed"]["up"]["sv"].numpy().tobytes())
        # All 8 (4 experts x gate/up) output sign vectors remain independent
        self.assertEqual(len(sv_set), 8)

        # Env var HTR_SHARED_EXPERT_SU=1 produces identical layer-wide su without CLI flag
        out_env = self.root / "shared_env"
        self._run_two_chunks(out_env, env_val="1")
        c0_env = torch.load(out_env / "L0/c000.pt", map_location="cpu")
        c2_env = torch.load(out_env / "L0/c002.pt", map_location="cpu")
        self.assertTrue(torch.equal(c0_env["experts"][0]["packed"]["gate"]["su"], ref_su))
        self.assertTrue(torch.equal(c2_env["experts"][1]["packed"]["up"]["su"], ref_su))

    def test_default_legacy_differs_across_chunks_and_plan_blocks_mixing(self):
        out_leg = self.root / "legacy"
        self._run_two_chunks(out_leg)
        plan = json.loads((out_leg / "PLAN.json").read_text())
        self.assertNotIn("shared_expert_su", plan)
        c0 = torch.load(out_leg / "L0/c000.pt", map_location="cpu")
        c2 = torch.load(out_leg / "L0/c002.pt", map_location="cpu")
        self.assertFalse(torch.equal(
            c0["experts"][0]["packed"]["gate"]["su"],
            c2["experts"][0]["packed"]["gate"]["su"],
        ))
        # Mixing --shared-expert-su into a legacy output tree must fail PLAN validation
        with self.assertRaisesRegex(ValueError, "shared-expert-su PLAN mismatch"):
            self._run_two_chunks(out_leg, extra=("--shared-expert-su",))

    def test_xdna_so4_layer_su_helper(self):
        s1 = make_layer_expert_su(256, 42)
        s2 = make_layer_expert_su(256, 42)
        s3 = make_layer_expert_su(256, 43)
        self.assertEqual(s1.shape, (256,))
        self.assertEqual(s1.dtype, np.float32)
        self.assertTrue(set(np.unique(s1).tolist()).issubset({-1.0, 1.0}))
        self.assertTrue(np.array_equal(s1, s2))
        self.assertFalse(np.array_equal(s1, s3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
