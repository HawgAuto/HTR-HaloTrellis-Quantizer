"""CPU regression tests for ERNIE-5.5 v4 (`htr/ernie55.py`) and logit-cached multi-GPU `kl_refit` + `HadaSmooth` (`htr/kl_refit_dist.py`)."""

import copy
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from htr import dsv41, encode, ernie55, hadasmooth, hout, kl_refit_dist, wire


class _TinyCausalLM(nn.Module):
    """Minimal multi-layer Causal LM (dims multiple of 128) for CPU kl_refit_dist + HadaSmooth tests."""

    def __init__(self, vocab: int = 256, hidden: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden, bias=False)
        self.final_norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids):
        h = self.embed(input_ids)
        h = h + torch.nn.functional.silu(self.fc1(self.norm1(h)))
        h = h + self.fc2(self.norm2(h))
        return self.lm_head(self.final_norm(h))


class TestErnie55V4PlanAndEncoder(unittest.TestCase):
    def test_ernie55_v4_plan_308_fits_strix_halo_and_boosts_kf_layers(self):
        g = torch.Generator().manual_seed(2026)
        L, E = ernie55.ERNIE55_MOE_LAYERS, ernie55.ERNIE55_EXPERTS
        ranks = torch.arange(1, E + 1, dtype=torch.float64)
        routing = (1.0 / ranks.pow(0.75))[None, :].expand(L, E) * (0.8 + 0.4 * torch.rand(L, E, generator=g, dtype=torch.float64))
        hin13 = 0.7 + 0.6 * torch.rand(L, E, generator=g, dtype=torch.float64)
        hin2 = 0.7 + 0.6 * torch.rand(L, E, generator=g, dtype=torch.float64)
        hout_tr = torch.ones(L, dtype=torch.float64)
        hout_tr[0], hout_tr[1], hout_tr[-1] = 12.0, 8.0, 10.0

        # Exact baseline check at K=3.00 vs 3.08
        self.assertAlmostEqual(ernie55.routed_target_gib_for_bpw(3.00), 94.77, delta=0.15)
        self.assertAlmostEqual(ernie55.routed_target_gib_for_bpw(3.08), 97.29, delta=0.15)

        for split_w2 in (False, True):
            plan = ernie55.build_ernie55_v4_plan(
                routing, hin_tr_w13=hin13, hin_tr_w2=hin2, hout_traces=hout_tr,
                target_bpw=3.08, ladder=(10, 12, 14, 16), floor_k4=10,
                hout_gamma=0.65, split_w2=split_w2,
            )
            mem = plan["memory_gib"]
            self.assertEqual(plan["generator"], "rdna24")
            self.assertTrue(plan["shared_expert_su"])
            self.assertTrue(mem["fits_strix_117g"], f"3.08 plan exceeded 117g cap: {mem}")
            self.assertAlmostEqual(plan["routed"]["avg_bpw"], 3.08, delta=0.01)
            self.assertLess(mem["est_1m_nvfp4_gtt"], 116.5)

            if split_w2:
                self.assertIn("k4_table_w2", plan["routed"])
                self.assertGreater(
                    plan["routed"]["k4_table_w2"].float().mean().item(),
                    plan["routed"]["k4_table"].float().mean().item(),
                )
            else:
                hot = plan["routed"]["k4_table"][[0, 1, -1]].float().mean().item()
                mid = plan["routed"]["k4_table"][10:30].float().mean().item()
                self.assertGreater(hot, mid + 0.5)

    def test_encode_ernie55_moe_layer_arm1_and_arm2_cpu_roundtrip(self):
        # Use fast scalar mock Viterbi so CPU test finishes in <1s while exercising full wire/twosided/shared_su path
        orig_vit = encode.VITERBI

        def _fast_mock_vit(x, w, cb, K, tailbite=True, seam="htr"):
            B, T = x.shape
            k4 = wire.resolve_k4(K)
            sched = wire.step_schedule(K, T=T)
            # Valid constant tail-biting state sequence (state 0 repeats cleanly under any shift schedule!)
            return torch.zeros((B, T), dtype=torch.int64, device=x.device)

        encode.VITERBI = _fast_mock_vit
        try:
            g = torch.Generator().manual_seed(11)
            E, lat, inter = 4, 128, 128
            experts = [
                dict(
                    w1=torch.randn(inter, lat, generator=g) * 0.05,
                    w3=torch.randn(inter, lat, generator=g) * 0.05,
                    w2=torch.randn(lat, inter, generator=g) * 0.05,
                )
                for _ in range(E)
            ]
            H13 = torch.eye(lat)[None].expand(E, lat, lat).contiguous()
            H2 = torch.eye(inter)[None].expand(E, inter, inter).contiguous()
            H_out_lat = torch.eye(128).unsqueeze(0).contiguous()  # [1, 128, 128]

            # Arm 1: K3-pure (w1_per_expert layout, shared_layer_su=True, rdna24)
            arm1 = ernie55.encode_ernie55_moe_layer(
                experts, H13, H2, [12] * E, layer_id=1, H_out_latent=H_out_lat,
                shared_layer_su=True, generator="rdna24", layout="auto", device="cpu",
            )
            self.assertEqual(arm1["layout"], "w1_per_expert")
            self.assertTrue(arm1["shared_expert_su"])
            # All experts' w1 & w3 must share the EXACT same input sign vector su!
            su0 = arm1["tensors"]["experts.0.w1.htr_su"]
            for e in range(E):
                self.assertTrue(torch.equal(arm1["tensors"][f"experts.{e}.w1.htr_su"], su0))
                self.assertTrue(torch.equal(arm1["tensors"][f"experts.{e}.w3.htr_su"], su0))

            # Arm 2: Mixed fractional-K (K2.50, K3.00, K3.50, K4.00) with split-w2 + FLAG_SHARED_LAYER_SU!
            arm2 = ernie55.encode_ernie55_moe_layer(
                experts, H13, H2, [10, 12, 14, 16], k4_row_w2=[12, 14, 16, 16],
                layer_id=1, H_out_latent=H_out_lat, shared_layer_su=True,
                generator="rdna24", layout="auto", device="cpu",
            )
            self.assertEqual(arm2["layout"], "w11_pool")
            tens = arm2["tensors"]
            self.assertEqual(tens["w13_su"].ndim, 1)  # shared layer-wide su!
            for e, (k13, k2) in enumerate(zip([10, 12, 14, 16], [12, 14, 16, 16])):
                off13, mk13, _, fl13 = wire.parse_moe_meta(tens["w13_meta"][e])
                off2, mk2, _, _ = wire.parse_moe_meta(tens["w2_meta"][e])
                self.assertEqual(off13 % 4, 0)
                self.assertEqual(off2 % 4, 0)
                self.assertEqual(mk13, k13)
                self.assertEqual(mk2, k2)
                self.assertTrue(bool(fl13 & wire.FLAG_SHARED_LAYER_SU))
                # Verify dequant_moe_expert round-trip shape & finiteness
                W13_hat = wire.dequant_moe_expert(
                    tens["w13_qweight_pool"], tens["w13_meta"],
                    tens["w13_scales"], tens["w13_su"], tens["w13_sv"], e, 2 * inter, lat,
                )
                W2_hat = wire.dequant_moe_expert(
                    tens["w2_qweight_pool"], tens["w2_meta"],
                    tens["w2_scales"], tens["w2_su"], tens["w2_sv"], e, lat, inter,
                )
                self.assertEqual(tuple(W13_hat.shape), (2 * inter, lat))
                self.assertEqual(tuple(W2_hat.shape), (lat, inter))
                self.assertTrue(torch.isfinite(W13_hat).all() and torch.isfinite(W2_hat).all())
        finally:
            encode.VITERBI = orig_vit



    def test_v5_token_weight_masks_in_gram_and_ernie55_moe_hessians(self):
        g = torch.Generator().manual_seed(99)
        N, D = 32, 64
        x = torch.randn(N, D, generator=g)
        z = torch.randn(N, D, generator=g)
        wr = torch.rand(N, generator=g) + 0.2
        tw = torch.ones(N, dtype=torch.uint8)
        tw[:12] = 0  # mask out 12 boilerplate tokens!

        acc = ernie55.WeightedGramAccum(D)
        acc.add(x, token_weights=tw)
        ref_h = (x[12:].T @ x[12:]) / 20.0
        self.assertTrue(torch.allclose(acc.mean_cpu(), ref_h, atol=1e-5))

        H13 = torch.zeros(2, D, D, dtype=torch.float64)
        H2 = torch.zeros(2, D, D, dtype=torch.float64)
        sw = torch.zeros(2, dtype=torch.float64)
        ernie55.accumulate_ernie55_moe_hessians(H13, H2, sw, x, z, wr, expert_id=0, token_weights=tw)
        xw_ref = x[12:].double() * wr[12:].double()[:, None]
        zw_ref = z[12:].double() * wr[12:].double()[:, None]
        self.assertTrue(torch.allclose(H13[0], xw_ref.T @ xw_ref, atol=1e-6))
        self.assertTrue(torch.allclose(H2[0], zw_ref.T @ zw_ref, atol=1e-6))
        self.assertAlmostEqual(float(sw[0].item()), float(wr[12:].double().pow(2).sum().item()), places=6)


class TestLogitCachedKLRefitWithHadaSmooth(unittest.TestCase):
    def test_two_phase_logit_cache_and_hadasmooth_fold_reduces_kl(self):
        torch.manual_seed(123)
        teacher = _TinyCausalLM(vocab=256, hidden=128).eval()
        student = copy.deepcopy(teacher).eval()

        # Construct realistic packed HTR-W1 representations for fc1 & fc2 (perturb scales so KL > 0!)
        packed_map = {}
        for name in ("fc1", "fc2"):
            mod = getattr(student, name)
            W = mod.weight.detach().float()
            m, n = W.shape
            # Deterministic valid K=3 qweight with deliberately miscalibrated scales (0.82x)
            qw = torch.randint(-2**31, 2**31 - 1, (m // 16, n // 16, 24), dtype=torch.int32)
            su = wire.pack_signs(torch.ones(n))
            sv = wire.pack_signs(torch.ones(m))
            scales = (W.norm(dim=1) / (n ** 0.5) * 0.82).clamp(min=1e-4).half()
            packed_map[name] = dict(qweight=qw, scales=scales, su=su, sv=sv, K=3, generator="rdna24")

        calib_ids = torch.randint(0, 256, (8, 32), dtype=torch.long)
        # v5-style per-position uint8 weight mask (zero out first 6 prefix tokens on half the rows)
        tok_wts = torch.ones((8, 32), dtype=torch.uint8)
        tok_wts[4:, :6] = 0

        with tempfile.TemporaryDirectory() as td:
            # Phase A: Cache top-64 teacher logits, then delete teacher completely!
            meta = kl_refit_dist.cache_teacher_topk_logits(
                teacher, calib_ids, td, topk=64, batch_size=2,
            )
            self.assertEqual(meta["n_shards"], 4)
            del teacher

            # Snapshot pre-refit qweight/su/sv to prove 100% bit-exact immutability
            snap_qw = {k: v["qweight"].clone() for k, v in packed_map.items()}
            snap_su = {k: v["su"].clone() for k, v in packed_map.items()}
            snap_sv = {k: v["sv"].clone() for k, v in packed_map.items()}

            # Phase B: Refit student from logit cache with HadaSmooth lm_head QAT + FP64 fold!
            res = kl_refit_dist.refit_from_logit_cache(
                student, packed_map, calib_ids, td,
                token_weights=tok_wts, mode="htr_scales",
                epochs=4, lr=1e-2, hadasmooth_lm_head=True,
                train_norms=True, grad_accum=1,
            )
            self.assertLess(res["final_kl"], res["initial_kl"])
            self.assertIsNotNone(res["folded_lm_head_weight"])
            self.assertEqual(tuple(res["folded_lm_head_weight"].shape), (256, 128))
            # lm_head must be unwrapped back to standard nn.Linear (0 runtime ops!)
            self.assertIsInstance(student.lm_head, nn.Linear)
            # Packed codes & signs must be 100% untouched, scales IEEE FP16!
            for k in ("fc1", "fc2"):
                self.assertTrue(torch.equal(res["updated_packed"][k]["qweight"], snap_qw[k]))
                self.assertTrue(torch.equal(res["updated_packed"][k]["su"], snap_su[k]))
                self.assertTrue(torch.equal(res["updated_packed"][k]["sv"], snap_sv[k]))
                self.assertEqual(res["updated_packed"][k]["scales"].dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()
