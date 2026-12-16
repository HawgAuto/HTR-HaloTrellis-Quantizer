"""DeepSeek-V4.1-Flash-1214 streaming shard reader, MaCa (2K/4K/8K) Hessian accumulator,
and calibration plan driver for HTR-W1.1 (Phase-1 pure GPU + Phase-2 SO4 swap ready).

Hard numerical invariants enforced:
  - torch.backends.cuda.matmul.allow_tf32 = False during Hessian accumulation.
  - NO double-weighting on w2 (down_proj): Expert.forward() multiplies routing weights BEFORE w2.
  - w1/w3 weighted by w_route^2 via sqrtsoftplus + norm_topk_prob * 1.5; rare tail experts blended
    via softp_sq_blend (floor_alpha=0.05, n0=256.0).
  - Attention wo_a splits into 8 independent [1024, 4096] group Hessians (never crosses group boundaries).
  - Dense/shared/draft MaCa Hessians are preserved in hessians_dense/ for zero-recalibration Phase-2 SO4 swaps.
"""
import argparse
import hashlib
import json
import os
from collections import OrderedDict
import torch
from safetensors import safe_open

from . import dsv41, hout, wire

MACA_WEIGHTS_DEFAULT = {"2k": 0.50, "4k": 0.28, "8k": 0.22}


def _fadvise_dontneed(path):
    """Advise kernel to drop page cache for large >2 GiB safetensors shards on unified-memory Strix Halo."""
    try:
        if os.path.getsize(path) >= 2 * (1024 ** 3):
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    except OSError:
        pass


class DSV41ShardReader:
    """Bounded-handle streaming reader for DeepSeek-V4.1-Flash-1214 HF safetensors shards."""

    def __init__(self, model_dir, max_open=4):
        self.model_dir = model_dir
        self.max_open = max_open
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path, "r", encoding="utf-8") as f:
            self.weight_map = json.load(f)["weight_map"]
        self._handles = OrderedDict()

    def _get_handle(self, shard_name):
        if shard_name in self._handles:
            self._handles.move_to_end(shard_name)
            return self._handles[shard_name]
        while len(self._handles) >= self.max_open:
            old_name, _ = self._handles.popitem(last=False)
            _fadvise_dontneed(os.path.join(self.model_dir, old_name))
        path = os.path.join(self.model_dir, shard_name)
        fh = safe_open(path, framework="pt", device="cpu")
        self._handles[shard_name] = fh
        return fh

    def has(self, key):
        return key in self.weight_map

    def get_raw(self, key):
        shard = self.weight_map[key]
        return self._get_handle(shard).get_tensor(key)

    def get_fp4_expert_weight(self, prefix):
        """Load & unpack upstream FP4 expert weight `prefix.weight` + `prefix.scale` -> FP32 [out, in]."""
        w_i8 = self.get_raw(f"{prefix}.weight")
        sc = self.get_raw(f"{prefix}.scale")
        return dsv41.unpack_dsv41_fp4_expert(w_i8, sc)

    def get_dense_weight(self, prefix):
        """Load & unpack upstream block-FP8 (or BF16/FP32) dense weight -> FP32 [out, in]."""
        w = self.get_raw(f"{prefix}.weight")
        sc_key = f"{prefix}.scale"
        if self.has(sc_key):
            return dsv41.unpack_dsv41_fp8_dense(w, self.get_raw(sc_key))
        return w.float()

    def close(self):
        for old_name in list(self._handles.keys()):
            _fadvise_dontneed(os.path.join(self.model_dir, old_name))
        self._handles.clear()


def combine_maca_hessians(bucket_hessians, weights=None):
    """Trace-normalized convex MaCa combination across 2K/4K/8K calibration buckets (HTR v0.3.0/v4).

    bucket_hessians: dict mapping bucket name (e.g. '2k', '4k', '8k') -> [..., d, d] float32/float64 tensor.
    weights:         dict of convex weights (defaults to 0.50 / 0.28 / 0.22).
    """
    weights = weights or MACA_WEIGHTS_DEFAULT
    total_w = 0.0
    acc = None
    for name, H in bucket_hessians.items():
        w = float(weights[name])
        if w <= 0.0:
            continue
        Hd = H.double()
        # Trace-normalize each matrix along last two dims so context buckets contribute cleanly
        tr = Hd.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-12)
        d = Hd.shape[-1]
        Hn = Hd * (float(d) / tr)
        acc = (w * Hn) if acc is None else (acc + w * Hn)
        total_w += w
    assert acc is not None and total_w > 0.0
    out = acc / total_w
    return (0.5 * (out + out.transpose(-1, -2))).float()


def norm_psd_fp64(H, damp=0.01):
    """FP64 symmetry + PSD Cholesky guard with automatic FP64 eigh fallback (HTR v4 numerics invariant)."""
    Hd = H.double()
    Hd = 0.5 * (Hd + Hd.T)
    diag_mean = Hd.diagonal().mean().clamp(min=1e-12)
    Hd = Hd + (damp * diag_mean) * torch.eye(Hd.shape[0], dtype=torch.float64, device=Hd.device)
    L, info = torch.linalg.cholesky_ex(Hd)
    if int(info.item()) == 0:
        return Hd.float(), False
    evals, evecs = torch.linalg.eigh(Hd)
    evals = evals.clamp(min=1e-6 * float(diag_mean.item()))
    H_psd = (evecs * evals.unsqueeze(0)) @ evecs.T
    return (0.5 * (H_psd + H_psd.T)).float(), True


class DSV41LayerCalibState:
    """Streaming FP64 Hessian accumulator for one DeepSeek-V4.1 layer (dense + 8-group wo_a + E routed experts)."""

    def __init__(self, hidden=dsv41.DSV41_HIDDEN, inter=dsv41.DSV41_MOE_INTER,
                 n_experts=dsv41.DSV41_EXPERTS, q_rank=dsv41.DSV41_Q_LORA_RANK,
                 o_groups=dsv41.DSV41_O_GROUPS, o_rank=dsv41.DSV41_O_LORA_RANK,
                 head_dim=dsv41.DSV41_HEAD_DIM, n_heads=dsv41.DSV41_N_HEADS, device="cpu"):
        torch.backends.cuda.matmul.allow_tf32 = False
        self.hidden = hidden
        self.inter = inter
        self.n_experts = n_experts
        self.o_groups = o_groups
        g_in = (n_heads * head_dim) // o_groups

        self.dense = {
            "attn.wq_a": torch.zeros((hidden, hidden), dtype=torch.float64, device=device),
            "attn.wq_b": torch.zeros((q_rank, q_rank), dtype=torch.float64, device=device),
            "attn.wkv": torch.zeros((hidden, hidden), dtype=torch.float64, device=device),
            "attn.wo_b": torch.zeros((o_groups * o_rank, o_groups * o_rank), dtype=torch.float64, device=device),
            "shared_experts.w13": torch.zeros((hidden, hidden), dtype=torch.float64, device=device),
            "shared_experts.w2": torch.zeros((inter, inter), dtype=torch.float64, device=device),
        }
        for gi in range(o_groups):
            self.dense[f"attn.wo_a.g{gi}"] = torch.zeros((g_in, g_in), dtype=torch.float64, device=device)
        self.dense_tokens = {k: 0 for k in self.dense}

        self.H_w13 = torch.zeros((n_experts, hidden, hidden), dtype=torch.float64, device=device)
        self.H_w2 = torch.zeros((n_experts, inter, inter), dtype=torch.float64, device=device)
        self.n_eff = torch.zeros((n_experts,), dtype=torch.float64, device=device)
        # 128x128 block-diagonal output Fisher H_out for dense trunk + zero-extra-cost MoE w2 sharing (htr/hout.py)
        self.hout_blocks = {}
        self.hout_tokens = {}

    def add_dense(self, name, x):
        x2 = x.reshape(-1, x.shape[-1]).double()
        self.dense[name].add_(x2.T @ x2)
        self.dense_tokens[name] += int(x2.shape[0])

    def add_wo_a(self, o_grouped):
        """o_grouped: [..., o_groups, g_in] pre-wo_a attention output."""
        o_flat = o_grouped.reshape(-1, self.o_groups, o_grouped.shape[-1])
        for gi in range(self.o_groups):
            self.add_dense(f"attn.wo_a.g{gi}", o_flat[:, gi, :])

    def add_hout(self, name, grad_y):
        """Accumulate 128x128 block-diagonal sampled-label Fisher H_out [m//128, 128, 128] from grad_y [..., m].
        For MoE residual stream, call add_hout('moe_residual', grad_y) once per layer to feed all 384 routed w2."""
        g2 = grad_y.reshape(-1, grad_y.shape[-1]).double()
        m = g2.shape[1]
        assert m % 128 == 0, f"H_out dim m={m} must divide 128"
        nb = m // 128
        gb = g2.reshape(-1, nb, 128)  # [N, nb, 128]
        # Batched outer product per 128-block: [nb, 128, 128]
        blk = torch.einsum("nbi,nbj->bij", gb, gb)
        if name not in self.hout_blocks:
            self.hout_blocks[name] = torch.zeros((nb, 128, 128), dtype=torch.float64, device=g2.device)
            self.hout_tokens[name] = 0
        self.hout_blocks[name].add_(blk)
        self.hout_tokens[name] += int(g2.shape[0])

    def add_routed_expert(self, expert_id, x_e, z_e_weighted, w_route_e):
        """Accumulate w13 (weighted by w_route^2) and w2 (already multiplied by w_route -> NO double-weight!)."""
        dsv41.accumulate_dsv41_moe_hessians(
            self.H_w13, self.H_w2, self.n_eff, x_e, z_e_weighted, w_route_e, expert_id
        )

    def finalize(self, floor_alpha=0.05, n0=256.0):
        dense_out = {}
        for k, H in self.dense.items():
            cnt = max(self.dense_tokens[k], 1)
            dense_out[k] = (0.5 * (H + H.T) / float(cnt)).float().cpu()
        H13_fin = dsv41.finalize_softp_sq_blend(self.H_w13, self.n_eff, floor_alpha=floor_alpha, n0=n0).cpu()
        H2_fin = dsv41.finalize_softp_sq_blend(self.H_w2, self.n_eff, floor_alpha=floor_alpha, n0=n0).cpu()
        # Importance score per expert = N_eff * tr(H_w13) for global knapsack rate allocation
        tr13 = H13_fin.diagonal(dim1=-2, dim2=-1).sum(dim=-1).double()
        scores = (self.n_eff.cpu().double() * tr13).float()
        hout_out = {}
        for k, Hb in self.hout_blocks.items():
            cnt = max(self.hout_tokens[k], 1)
            Hb_sym = 0.5 * (Hb + Hb.transpose(1, 2)) / float(cnt)
            hout_out[k] = Hb_sym.float().cpu()
        return dict(
            dense=dense_out,
            hout=hout_out,
            H_w13=H13_fin,
            H_w2=H2_fin,
            n_eff=self.n_eff.cpu().float(),
            importance_scores=scores,
        )


def save_plan_json(plan, out_path):
    """Serialize DeepSeek-V4.1 HTR-W1.1 plan with SHA-256 fingerprint of k4_table."""
    k4_list = plan["routed"]["k4_table"].tolist()
    k4_sha = hashlib.sha256(json.dumps(k4_list).encode()).hexdigest()
    doc = dict(plan)
    doc["routed"] = {
        "total_bytes": plan["routed"]["total_bytes"],
        "total_gib": round(plan["routed"]["total_gib"], 4),
        "avg_bpw": round(plan["routed"]["avg_bpw"], 5),
        "hist": plan["routed"]["hist"],
        "k4_table_sha256": k4_sha,
        "k4_table": k4_list,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return k4_sha


def main():
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 HTR-W1.1 calibration & plan driver")
    ap.add_argument("--out", required=True, help="Output directory for PLAN.json and Hessians")
    ap.add_argument("--routed-target-gib", type=float, default=98.5, help="Routed MoE GiB cap (default: 98.5)")
    ap.add_argument("--mode", default="knapsack", choices=["knapsack", "profile_a", "profile_b"])
    ap.add_argument("--draft-k", type=float, default=1.5, help="DSpark-5 drafter routed expert K (default: 1.5)")
    ap.add_argument("--scores-pt", default=None, help="Optional [40, 384] importance_scores .pt from calibration capture")
    ap.add_argument("--plan-only", action="store_true", help="Emit PLAN.json + memory budget immediately")
    args = ap.parse_args()

    scores = torch.load(args.scores_pt, map_location="cpu", weights_only=True) if args.scores_pt else None
    plan = dsv41.build_dsv41_plan(
        importance_scores=scores,
        routed_target_gib=args.routed_target_gib,
        mode=args.mode,
        draft_k=args.draft_k,
    )
    os.makedirs(args.out, exist_ok=True)
    plan_path = os.path.join(args.out, "PLAN.json")
    sha = save_plan_json(plan, plan_path)
    print(f"Wrote {plan_path} (k4_sha={sha[:12]})")
    print(f"Routed avg_bpw={plan['routed']['avg_bpw']:.3f} hist={plan['routed']['hist']}")
    print(f"Strix Halo 128 GB budget (GiB): {plan['memory_gib']}")


if __name__ == "__main__":
    main()
