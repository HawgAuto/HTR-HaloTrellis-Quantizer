"""DeepSeek-V4.1-Flash-1214 HTR-W1.1 loader, calibration Hessian guards, K5/K4 backbone plan,
per-expert mixed-K knapsack allocator, and fused HTR-W1.1-MoE layer encoder.

Key architecture invariants (verified from deepseek-ai/DeepSeek-V4.1-Flash-1214 inference/model.py & convert.py):
  - hidden_size=5120 (40*128), moe_intermediate_size=2304 (18*128) -> 100% RHT-128 aligned, 0 escapes on MoE.
  - 40 backbone layers x 384 routed experts (543.58B params) + 3 DSpark-5 layers x 128 experts (13.59B params).
  - Upstream routed experts are packed int8 E2M1 FP4 [out, in//2] with 1x32 float8_e8m0fnu scales [out, in//32].
  - Attention wo_a is block-diagonal over o_groups=8 groups (8 independent [1024, 4096] linears).
  - Expert.forward() multiplies routing weights BEFORE w2 (down_proj), so w2's input Hessian already carries w_route^2
    (NEVER double-weight w2 by w_route^2!).
  - Full 1M-token KV cache is 0.83 GiB native FP4/MXFP4/FP8 (4 kv_source_layers [2, 8, 14, 20]).
  - Locked K5/K4 backbone split: K5 on head, shared_experts, wq_a, wkv, wo_b, engram.wkv; K4 on wq_b & wo_a.g0..7.
"""
import math
import torch

from . import encode, hout, twosided, vit_v2, wire

# DeepSeek-V4.1-Flash-1214 canonical dimensions
DSV41_HIDDEN = 5120
DSV41_MOE_INTER = 2304
DSV41_LAYERS = 40
DSV41_EXPERTS = 384
DSV41_TOPK = 6
DSV41_O_GROUPS = 8
DSV41_O_LORA_RANK = 1024
DSV41_HEAD_DIM = 512
DSV41_N_HEADS = 64
DSV41_Q_LORA_RANK = 1280
DSV41_VOCAB = 129280
DSV41_MTP_LAYERS = 3
DSV41_MTP_EXPERTS = 128
DSV41_SWIGLU_LIMIT = 10.0

# Exact E2M1 FP4 LUT matching DeepSeek inference/convert.py (low nibble = even col, high nibble = odd col)
_FP4_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

# Locked Phase-1 pure HTR-W1.1 backbone policy (scale_refit=False for all dense/shared/head modules)
DSV41_BACKBONE_K = {
    "head": 5,
    "shared_experts.w1": 5,
    "shared_experts.w2": 5,
    "shared_experts.w3": 5,
    "attn.wq_a": 5,
    "attn.wkv": 5,
    "attn.wo_b": 5,
    "engram.wkv": 5,
    "attn.wq_b": 4,
    "attn.wo_a": 4,  # split into 8 independent [1024, 4096] groups g0..g7
}

# Measured rdna24 QTIP-seam Gaussian SQNR (dB) per k4 for marginal gain-per-byte knapsack allocation.
# Covers every rate in wire.K4_SCHED (K1.00..K8.00).
K4_SQNR_DB = {
    4: 5.64,   # K1.00
    5: 7.14,   # K1.25
    6: 8.64,   # K1.50
    7: 10.11,  # K1.75
    8: 11.59,  # K2.00
    10: 14.53, # K2.50
    12: 17.43, # K3.00
    14: 20.36, # K3.50
    16: 23.21, # K4.00
    20: 28.47, # K5.00
    24: 33.29, # K6.00
    28: 35.86, # K7.00
    32: 37.69, # K8.00
}


def _e8m0_to_f32(scale):
    """Convert float8_e8m0fnu, raw uint8 UE8M0, or float tensor to float32."""
    if scale.dtype == torch.uint8:
        exp = scale.to(torch.int32) - 127
        out = torch.ldexp(torch.ones_like(scale, dtype=torch.float32), exp)
        return torch.where(scale == 255, torch.tensor(float("nan"), device=scale.device), out)
    return scale.float()


def unpack_dsv41_fp4_expert(weight_i8, scale_e8m0):
    """Dequantize upstream DeepSeek-V4.1 packed FP4 expert weight to float32 [out_dim, in_dim].

    weight_i8:  int8 or uint8 [out_dim, in_dim // 2] (E2M1 x2 along in_dim)
    scale_e8m0: float8_e8m0fnu or uint8 [out_dim, in_dim // 32] (1x32 UE8M0 scales along in_dim)
    """
    assert weight_i8.ndim == 2
    out_dim, half_in = weight_i8.shape
    in_dim = half_in * 2
    assert in_dim % 32 == 0, f"in_dim={in_dim} must divide 32"
    assert scale_e8m0.shape == (out_dim, in_dim // 32), (
        f"expected scale {(out_dim, in_dim // 32)}, got {tuple(scale_e8m0.shape)}"
    )
    u = weight_i8.view(torch.uint8)
    tbl = torch.tensor(_FP4_TABLE, dtype=torch.float32, device=weight_i8.device)
    lo = tbl[(u & 0x0F).long()]
    hi = tbl[((u >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(out_dim, in_dim)
    s = _e8m0_to_f32(scale_e8m0).to(weight_i8.device)
    return (w * s.repeat_interleave(32, dim=-1)).contiguous()


def unpack_dsv41_fp8_dense(weight_fp8, scale):
    """Dequantize upstream DeepSeek-V4.1 block-FP8 dense weight (32x32 or 128x128) to float32."""
    assert weight_fp8.ndim == 2 and scale.ndim == 2
    m, n = weight_fp8.shape
    sm, sn = scale.shape
    assert m % sm == 0 and n % sn == 0
    bm, bn = m // sm, n // sn
    assert (bm, bn) in ((32, 32), (128, 128)), f"unexpected FP8 block size {(bm, bn)}"
    s = _e8m0_to_f32(scale).to(weight_fp8.device)
    w = weight_fp8.float().unflatten(0, (sm, bm)).unflatten(-1, (sn, bn)) * s[:, None, :, None]
    return w.flatten(2, 3).flatten(0, 1).contiguous()


def split_wo_a_groups(wo_a_weight, o_groups=DSV41_O_GROUPS):
    """Split block-diagonal Attention wo_a [o_groups*o_lora_rank, group_in] into `o_groups` independent matrices.

    Each returned matrix has shape [o_lora_rank, group_in] ([1024, 4096] on DS-V4.1) so both-side RHT-128
    never mixes across attention head groups.
    """
    assert wo_a_weight.ndim == 2 and wo_a_weight.shape[0] % o_groups == 0
    return list(wo_a_weight.contiguous().chunk(o_groups, dim=0))


def expert_proj_w11_bytes(k4, out_dim, in_dim, shared_su=False):
    """Exact HTR-W1.1-MoE storage bytes for one routed projection [out_dim, in_dim] in a 16B-aligned pool."""
    w_tile = 2 * k4
    n_tiles = (out_dim // 16) * (in_dim // 16)
    words = n_tiles * w_tile
    words += (-words) & 3
    q_bytes = words * 4
    scale_bytes = out_dim * 2
    sign_bytes = (0 if shared_su else in_dim // 8) + out_dim // 8
    meta_bytes = 16  # 2x uint64 (word_offset, packed k4|codec|flags)
    return q_bytes + scale_bytes + sign_bytes + meta_bytes


def expert_w11_bytes(k4, hidden=DSV41_HIDDEN, inter=DSV41_MOE_INTER, shared_su=True):
    """Exact HTR-W1.1-MoE storage bytes for one routed expert (w1 + w3 + w2, 16B-aligned pool)."""
    return (
        expert_proj_w11_bytes(k4, 2 * inter, hidden, shared_su=shared_su)
        + expert_proj_w11_bytes(k4, hidden, inter, shared_su=False)
    )


def _median_normalize_positive(t, eps=1e-12):
    """Scale non-negative tensor by its median positive value (leaves all-zero tensors as ones)."""
    pos = t[t > 0]
    if pos.numel() == 0:
        return torch.ones_like(t)
    med = pos.median().clamp(min=eps)
    return t / med


def compute_kf_expert_importance(
    routing_sum_w2,
    hin_traces=None,
    hout_traces=None,
    *,
    weight_energy=None,
    hout_gamma=0.65,
    hout_clip_ratio=16.0,
    routing_already_in_hin=False,
    eps=1e-12,
):
    """Compute unified Kronecker-Fisher + input-Hessian + routing importance scores [n_layers, n_experts].

    Combines the three orthogonal axes of second-order logit-KL sensitivity:
      score[L, e] = (tr(H_out[L])_rel ^ hout_gamma) * routing_mass[L, e] * tr(H_in[L, e])_rel * weight_energy[L, e]_rel

    Args:
      routing_sum_w2: [L, E] router weight-squared mass per expert (e.g. sum_w2 from Pass 1).
      hin_traces: Optional [L, E] per-expert input Hessian trace tr(H_in). Pass routing_already_in_hin=True
                  if hin_traces was accumulated WITHOUT dividing by routing_sum_w2 (prevents double-counting w^2).
      hout_traces: Optional [L] (residual-stream Fisher tr(H_out[L])) or [L, E]. Missing/zero entries default to 1.0
                   so layers that skipped Pass 2 stay neutral rather than zeroed.
      weight_energy: Optional [L, E] Frobenius norm squared ||W||_F^2 (or proxy weight energy).
      hout_gamma: Damping exponent on relative layer Fisher trace (default 0.65; 0.0 disables KF layer weighting).
      hout_clip_ratio: Optional clamp on relative H_out trace to [1/clip, clip] before applying hout_gamma.
                       Set None to disable clipping.
      routing_already_in_hin: Set True when hin_traces already includes routing_sum_w2 weighting.
    Returns:
      Float64 tensor [L, E] of non-negative importance scores.
    """
    routing = torch.as_tensor(routing_sum_w2, dtype=torch.float64).clamp(min=0.0)
    if routing.ndim != 2:
        raise ValueError(f"routing_sum_w2 must be 2D [L, E], got shape={tuple(routing.shape)}")
    n_layers, n_experts = routing.shape

    score = torch.ones_like(routing) if routing_already_in_hin else routing.clone()

    if hin_traces is not None:
        htr = torch.as_tensor(hin_traces, dtype=torch.float64).clamp(min=0.0)
        if tuple(htr.shape) != (n_layers, n_experts):
            raise ValueError(f"hin_traces shape {tuple(htr.shape)} != {(n_layers, n_experts)}")
        score = score * _median_normalize_positive(htr, eps=eps)

    if weight_energy is not None:
        we = torch.as_tensor(weight_energy, dtype=torch.float64).clamp(min=0.0)
        if tuple(we.shape) != (n_layers, n_experts):
            raise ValueError(f"weight_energy shape {tuple(we.shape)} != {(n_layers, n_experts)}")
        score = score * _median_normalize_positive(we, eps=eps)

    if hout_traces is not None and float(hout_gamma) != 0.0:
        ho = torch.as_tensor(hout_traces, dtype=torch.float64).clamp(min=0.0)
        if ho.ndim == 1:
            if ho.shape[0] != n_layers:
                raise ValueError(f"1D hout_traces length {ho.shape[0]} != n_layers={n_layers}")
            ho = ho[:, None]
        elif tuple(ho.shape) != (n_layers, n_experts):
            raise ValueError(f"hout_traces shape {tuple(ho.shape)} != {(n_layers, n_experts)}")
        pos = ho[ho > 0]
        if pos.numel() > 0:
            med_ho = pos.median().clamp(min=eps)
            ho_rel = torch.where(ho > 0, ho / med_ho, torch.ones_like(ho))
            if hout_clip_ratio is not None:
                cr = float(hout_clip_ratio)
                if cr < 1.0:
                    raise ValueError(f"hout_clip_ratio must be >= 1.0 or None, got {cr}")
                ho_rel = ho_rel.clamp(min=1.0 / cr, max=cr)
            score = score * ho_rel.pow(float(hout_gamma))

    return score


def allocate_expert_k(
    importance_scores=None,
    target_gib=98.5,
    n_layers=DSV41_LAYERS,
    n_experts=DSV41_EXPERTS,
    ladder=(4, 5, 6, 8, 10),
    floor_k4=4,
    mode="knapsack",
    hidden=DSV41_HIDDEN,
    inter=DSV41_MOE_INTER,
):
    """Allocate per-expert k4 across [n_layers, n_experts] under a strict GiB budget.

    mode:
      - 'knapsack': global greedy promotion by score * delta_SQNR_linear / delta_bytes up `ladder`
                    (falls back to uniform/profile_b if importance_scores is None).
      - 'profile_a': per-layer Top 64@K2.5, Next 64@K2.0, Mid 128@K1.5, Cold 128@K1.0 (1.563 bpw, ~98.9 GiB).
      - 'profile_b': per-layer Top 96@K2.0, Mid 160@K1.5, Cold 128@K1.25 (1.542 bpw, ~97.6 GiB).
    Returns dict with 'k4_table' [n_layers, n_experts] int32, 'total_gib', 'avg_bpw', 'hist'.
    """
    if importance_scores is None:
        # Synthetic Zipfian prior when planning before calibration capture
        ranks = torch.arange(1, n_experts + 1, dtype=torch.float64)
        importance_scores = (1.0 / ranks.pow(0.85))[None, :].expand(n_layers, n_experts).clone()
    else:
        importance_scores = torch.as_tensor(importance_scores, dtype=torch.float64)
        assert tuple(importance_scores.shape) == (n_layers, n_experts)

    k4_table = torch.full((n_layers, n_experts), int(floor_k4), dtype=torch.int32)

    if mode in ("profile_a", "profile_b"):
        assert n_experts == 384, f"{mode} expects 384 experts/layer, got {n_experts}"
        tiers = (
            [(64, 10), (64, 8), (128, 6), (128, 4)]
            if mode == "profile_a"
            else [(96, 8), (160, 6), (128, 5)]
        )
        for l in range(n_layers):
            order = torch.argsort(importance_scores[l], descending=True)
            pos = 0
            for count, k4 in tiers:
                k4_table[l, order[pos : pos + count]] = k4
                pos += count
    elif mode == "knapsack":
        ladder = tuple(sorted(set(int(v) for v in ladder)))
        assert floor_k4 in ladder
        target_bytes = int(target_gib * (1024 ** 3))
        b_map = {k4: expert_w11_bytes(k4, hidden, inter, shared_su=True) for k4 in ladder}
        # Expected distortion MSE ~ 10^(-SQNR_dB / 10); promoting reduces weighted MSE by score * (mse_lo - mse_hi)
        mse_map = {k4: 10.0 ** (-K4_SQNR_DB[k4] / 10.0) for k4 in ladder}
        total_bytes = n_layers * n_experts * b_map[floor_k4]
        assert total_bytes <= target_bytes, (
            f"floor k4={floor_k4} requires {total_bytes / 1024**3:.2f} GiB > target {target_gib:.2f} GiB"
        )
        # Build all candidate step promotions; marginal gain decreases monotonically along ladder
        # so global sort by (gain / delta_bytes) is optimal for convex rate-distortion curves!
        scores_flat = importance_scores.reshape(-1)
        idx_start = ladder.index(floor_k4)
        cands_gain = []
        cands_ei = []
        cands_k_lo = []
        cands_k_next = []
        for si in range(idx_start, len(ladder) - 1):
            k_lo, k_hi = ladder[si], ladder[si + 1]
            d_mse = mse_map[k_lo] - mse_map[k_hi]
            d_bytes = b_map[k_hi] - b_map[k_lo]
            density = scores_flat * (d_mse / float(d_bytes))
            cands_gain.append(density)
            cands_ei.append(torch.arange(scores_flat.numel(), dtype=torch.int64))
            cands_k_lo.append(torch.full((scores_flat.numel(),), k_lo, dtype=torch.int32))
            cands_k_next.append(torch.full((scores_flat.numel(),), k_hi, dtype=torch.int32))
        if cands_gain:
            all_gain = torch.cat(cands_gain)
            all_ei = torch.cat(cands_ei)
            all_k_lo = torch.cat(cands_k_lo)
            all_k = torch.cat(cands_k_next)
            order = torch.argsort(all_gain, descending=True)
            flat_k4 = k4_table.reshape(-1)
            for idx in order.tolist():
                ei = int(all_ei[idx])
                k_lo = int(all_k_lo[idx])
                if int(flat_k4[ei]) != k_lo:
                    continue
                k_new = int(all_k[idx])
                db = b_map[k_new] - b_map[k_lo]
                if total_bytes + db <= target_bytes:
                    flat_k4[ei] = k_new
                    total_bytes += db
    else:
        raise ValueError(f"unknown allocation mode {mode!r}")

    # Exact accounting
    hist = {}
    tot_b = 0
    for k4 in sorted(wire.K4_SCHED):
        cnt = int((k4_table == k4).sum().item())
        if cnt:
            hist[f"K{k4 / 4.0:.2f}"] = cnt
            tot_b += cnt * expert_w11_bytes(k4, hidden, inter, shared_su=True)
    avg_bpw = float(k4_table.float().mean().item() / 4.0)
    return dict(
        k4_table=k4_table,
        total_bytes=tot_b,
        total_gib=tot_b / (1024 ** 3),
        avg_bpw=avg_bpw,
        hist=hist,
    )


def allocate_expert_k_split(
    scores_w13,
    scores_w2,
    target_gib=98.5,
    n_layers=DSV41_LAYERS,
    n_experts=DSV41_EXPERTS,
    ladder=(4, 5, 6, 8, 10),
    floor_k4=4,
    hidden=DSV41_HIDDEN,
    inter=DSV41_MOE_INTER,
    shared_su=True,
    w2_boost=1.0,
):
    """Joint convex knapsack allocating independent per-expert rates for w13 (gate+up) and w2 (down_proj).

    Matches `htr/dsv41_encode.py`'s `k4_plan` + `k4_plan_w2` schema. Because `w2` costs half the bytes of
    `w13` (`hidden*inter` vs `2*inter*hidden`) and directly feeds the residual stream, scoring `w13` and `w2`
    jointly lets Fisher-hot layers upgrade `w2` first under the same strict GiB budget.
    """
    s13 = torch.as_tensor(scores_w13, dtype=torch.float64).clamp(min=0.0)
    s2 = torch.as_tensor(scores_w2, dtype=torch.float64).clamp(min=0.0) * float(w2_boost)
    assert tuple(s13.shape) == (n_layers, n_experts)
    assert tuple(s2.shape) == (n_layers, n_experts)

    ladder = tuple(sorted(set(int(v) for v in ladder)))
    assert floor_k4 in ladder
    target_bytes = int(target_gib * (1024 ** 3))
    b13 = {k4: expert_proj_w11_bytes(k4, 2 * inter, hidden, shared_su=shared_su) for k4 in ladder}
    b2 = {k4: expert_proj_w11_bytes(k4, hidden, inter, shared_su=False) for k4 in ladder}
    mse_map = {k4: 10.0 ** (-K4_SQNR_DB[k4] / 10.0) for k4 in ladder}

    k4_w13 = torch.full((n_layers, n_experts), int(floor_k4), dtype=torch.int32)
    k4_w2 = torch.full((n_layers, n_experts), int(floor_k4), dtype=torch.int32)
    n_items = n_layers * n_experts
    total_bytes = n_items * (b13[floor_k4] + b2[floor_k4])
    assert total_bytes <= target_bytes, (
        f"floor k4={floor_k4} requires {total_bytes / 1024**3:.2f} GiB > target {target_gib:.2f} GiB"
    )

    # Item ids: 0..n_items-1 = w13, n_items..2*n_items-1 = w2
    s13_flat = s13.reshape(-1)
    s2_flat = s2.reshape(-1)
    idx_start = ladder.index(floor_k4)
    cands_gain, cands_id, cands_k_lo, cands_k_next = [], [], [], []
    base_ids_13 = torch.arange(n_items, dtype=torch.int64)
    base_ids_2 = base_ids_13 + n_items
    for si in range(idx_start, len(ladder) - 1):
        k_lo, k_hi = ladder[si], ladder[si + 1]
        d_mse = mse_map[k_lo] - mse_map[k_hi]
        db13 = b13[k_hi] - b13[k_lo]
        db2 = b2[k_hi] - b2[k_lo]
        cands_gain.append(s13_flat * (d_mse / float(db13)))
        cands_id.append(base_ids_13)
        cands_k_lo.append(torch.full((n_items,), k_lo, dtype=torch.int32))
        cands_k_next.append(torch.full((n_items,), k_hi, dtype=torch.int32))
        cands_gain.append(s2_flat * (d_mse / float(db2)))
        cands_id.append(base_ids_2)
        cands_k_lo.append(torch.full((n_items,), k_lo, dtype=torch.int32))
        cands_k_next.append(torch.full((n_items,), k_hi, dtype=torch.int32))

    if cands_gain:
        all_gain = torch.cat(cands_gain)
        all_id = torch.cat(cands_id)
        all_k_lo = torch.cat(cands_k_lo)
        all_k = torch.cat(cands_k_next)
        order = torch.argsort(all_gain, descending=True)
        flat_13 = k4_w13.reshape(-1)
        flat_2 = k4_w2.reshape(-1)
        for idx in order.tolist():
            item = int(all_id[idx])
            k_lo = int(all_k_lo[idx])
            k_new = int(all_k[idx])
            if item < n_items:
                if int(flat_13[item]) != k_lo:
                    continue
                db = b13[k_new] - b13[k_lo]
                if total_bytes + db <= target_bytes:
                    flat_13[item] = k_new
                    total_bytes += db
            else:
                e2 = item - n_items
                if int(flat_2[e2]) != k_lo:
                    continue
                db = b2[k_new] - b2[k_lo]
                if total_bytes + db <= target_bytes:
                    flat_2[e2] = k_new
                    total_bytes += db

    hist_w13, hist_w2 = {}, {}
    tot_b = 0
    for k4 in sorted(wire.K4_SCHED):
        c13 = int((k4_w13 == k4).sum().item())
        c2 = int((k4_w2 == k4).sum().item())
        if c13:
            hist_w13[f"K{k4 / 4.0:.2f}"] = c13
            tot_b += c13 * expert_proj_w11_bytes(k4, 2 * inter, hidden, shared_su=shared_su)
        if c2:
            hist_w2[f"K{k4 / 4.0:.2f}"] = c2
            tot_b += c2 * expert_proj_w11_bytes(k4, hidden, inter, shared_su=False)
    avg_bpw = float((2.0 * k4_w13.float().mean().item() + k4_w2.float().mean().item()) / 12.0)
    return dict(
        k4_table=k4_w13,
        k4_table_w2=k4_w2,
        total_bytes=tot_b,
        total_gib=tot_b / (1024 ** 3),
        avg_bpw=avg_bpw,
        hist_w13=hist_w13,
        hist_w2=hist_w2,
    )


def build_dsv41_plan(importance_scores=None, routed_target_gib=98.5, mode="knapsack", draft_k=1.5):
    """Build complete DeepSeek-V4.1-Flash-1214 Phase-1 HTR-W1.1 checkpoint plan + Strix Halo 128 GB budget."""
    routed = allocate_expert_k(importance_scores=importance_scores, target_gib=routed_target_gib, mode=mode)
    # Exact non-routed parameter accounting (40 backbone layers)
    k5_params = (
        DSV41_VOCAB * DSV41_HIDDEN                                             # head
        + DSV41_LAYERS * (3 * DSV41_HIDDEN * DSV41_MOE_INTER)                  # shared_experts
        + DSV41_LAYERS * (DSV41_Q_LORA_RANK * DSV41_HIDDEN                     # wq_a
                          + DSV41_HEAD_DIM * DSV41_HIDDEN                      # wkv
                          + DSV41_HIDDEN * (DSV41_O_GROUPS * DSV41_O_LORA_RANK)) # wo_b
        + 2 * (25600 * 6144)                                                   # engram.wkv (L1, L14)
    )
    k4_params = (
        DSV41_LAYERS * (DSV41_N_HEADS * DSV41_HEAD_DIM * DSV41_Q_LORA_RANK)    # wq_b
        + DSV41_LAYERS * (DSV41_O_GROUPS * DSV41_O_LORA_RANK * (DSV41_N_HEADS * DSV41_HEAD_DIM // DSV41_O_GROUPS))  # wo_a
    )
    k5_gib = k5_params * 5.004 / 8.0 / (1024 ** 3)
    k4_gib = k4_params * 4.004 / 8.0 / (1024 ** 3)
    aux_bf16_gib = 2.40  # embed + vision + hc_* + Compressor + Indexer + gate + norms
    draft_k4 = wire.resolve_k4(draft_k)
    draft_moe_gib = (DSV41_MTP_LAYERS * DSV41_MTP_EXPERTS * expert_w11_bytes(draft_k4)) / (1024 ** 3)
    draft_dense_gib = 0.45
    kv_1m_gib = 0.83      # native FP4 compressed (4 src layers) + MXFP4 idx + FP8 SWA-128
    engram_lru_gib = 1.50 # bounded hot-row LRU; 768M-row lm4 sidecar (~98 GB) stays on NVMe
    runtime_gib = 1.50
    total_resident_gib = (
        routed["total_gib"] + k5_gib + k4_gib + aux_bf16_gib
        + draft_moe_gib + draft_dense_gib + kv_1m_gib + engram_lru_gib + runtime_gib
    )
    return dict(
        model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        wire="HTR-W1.1",
        backbone_policy=dict(DSV41_BACKBONE_K),
        routed=routed,
        draft_k=draft_k,
        shard_groups=("dense", "shared_experts", "routed_moe", "draft", "engram_ssd"),
        phase2_so4_swap_targets=("shared_experts", "draft", "dense"),
        memory_gib=dict(
            routed_moe=round(routed["total_gib"], 2),
            backbone_k5=round(k5_gib, 2),
            backbone_k4=round(k4_gib, 2),
            aux_bf16_fp32=round(aux_bf16_gib, 2),
            draft_dspark5=round(draft_moe_gib + draft_dense_gib, 2),
            kv_1m_native=round(kv_1m_gib, 2),
            engram_lru=round(engram_lru_gib, 2),
            runtime_graphs=round(runtime_gib, 2),
            total_resident=round(total_resident_gib, 2),
        ),
    )


def accumulate_dsv41_moe_hessians(H_w13, H_w2, n_eff, x_e, z_e_weighted, w_route_e, expert_id):
    """Accumulate DeepSeek-V4.1 MoE Hessians WITHOUT double-weighting w2.

    In DeepSeek-V4.1 Expert.forward():
      - w1 & w3 receive unweighted x_e -> weight H_w13 by w_route_e^2 (softp_sq).
      - w2 receives z_e_weighted = w_route_e * (silu(clamp(gate, max=10)) * clamp(up, -10, 10))
        which ALREADY includes w_route_e -> accumulate z_e_weighted^T @ z_e_weighted directly!
    """
    if x_e.numel() == 0:
        return
    w = w_route_e.double().reshape(-1, 1)
    xw = x_e.double() * w
    H_w13[expert_id].add_(xw.T @ xw)
    zd = z_e_weighted.double()
    H_w2[expert_id].add_(zd.T @ zd)
    n_eff[expert_id] += float(w.pow(2).sum().item())


def finalize_softp_sq_blend(H_raw, n_eff, floor_alpha=0.05, n0=256.0):
    """Blend per-expert raw Hessians with layer-global mean for rare tail experts (HTR v0.3.0/v4 recipe)."""
    E, d, _ = H_raw.shape
    total_n = max(float(n_eff.sum().item()), 1e-12)
    H_global = H_raw.sum(dim=0) / total_n
    H_out = torch.empty((E, d, d), dtype=torch.float32, device=H_raw.device)
    for e in range(E):
        ne = float(n_eff[e].item())
        gamma = max(floor_alpha, n0 / (ne + n0))
        if ne > 0.0:
            He = (1.0 - gamma) * (H_raw[e] / ne) + gamma * H_global
        else:
            He = H_global
        H_out[e] = (0.5 * (He + He.T)).float()
    return H_out


def encode_dsv41_moe_layer(
    experts,
    H_w13,
    H_w2,
    k4_row,
    layer_id,
    *,
    k4_row_w2=None,
    H_out_w2=None,
    shared_layer_su=True,
    seam="qtip",
    intra_block_curv=True,
    scale_refit=True,
    damp=0.01,
    seed_base=100003,
    device="cuda",
    generator="rdna24",
):
    """Encode a DeepSeek-V4.1 MoE layer (E experts, variable per-expert k4) into HTR-W1.1-MoE pools.

    experts: list of E dicts {'w1': T, 'w3': T, 'w2': T}, where each T is either float/bf16 [out, in]
             or a tuple (fp4_int8, e8m0_scale) unpacked via unpack_dsv41_fp4_expert().
    H_w13:   [E, hidden, hidden] finalized Hessians (or [hidden, hidden] shared).
    H_w2:    [E, inter, inter] finalized Hessians.
    k4_row:  sequence/tensor of E k4 ints (e.g. 4=K1.00, 5=K1.25, 6=K1.50, 8=K2.00, 10=K2.50).
    Returns dict with packed w13 & w2 pools, meta, scales, su, sv, and per-expert rel_H stats.
    """
    E = len(experts)
    assert len(k4_row) == E
    encode.VITERBI = vit_v2.viterbi_auto
    su_seed_layer = seed_base + 1000003 * int(layer_id)

    w13_qws, w2_qws = [], []
    w13_scales, w2_scales = [], []
    w13_sus, w13_svs, w2_sus, w2_svs = [], [], [], []
    k4_ints = [int(v) for v in k4_row]
    k4_w2_ints = k4_ints if k4_row_w2 is None else [int(v) for v in k4_row_w2]
    assert len(k4_w2_ints) == E
    w13_flags = [wire.FLAG_SHARED_LAYER_SU if shared_layer_su else 0] * E

    import time as _time
    _t_moe = _time.perf_counter()
    ho2 = hout.to_block_diag_128(H_out_w2).to(device=device, dtype=torch.float32) if H_out_w2 is not None else None
    h13_is_shared = isinstance(H_w13, torch.Tensor) and H_w13.ndim == 2
    h2_is_shared = isinstance(H_w2, torch.Tensor) and H_w2.ndim == 2

    def _to_f32(t):
        if isinstance(t, tuple):
            return unpack_dsv41_fp4_expert(t[0].to(device), t[1].to(device))
        return t.to(device=device, dtype=torch.float32)

    for e in range(E):
        k4 = k4_ints[e]
        K_rate = k4 / 4.0
        K_rate_w2 = k4_w2_ints[e] / 4.0
        w1 = _to_f32(experts[e]["w1"])
        w3 = _to_f32(experts[e]["w3"])
        w2 = _to_f32(experts[e]["w2"])
        Hw13 = (H_w13 if h13_is_shared else H_w13[e]).to(device=device, dtype=torch.float32)
        Hw2 = (H_w2 if h2_is_shared else H_w2[e]).to(device=device, dtype=torch.float32)

        # Fused w1 + w3 share input su (optionally layer-wide!) and matched k4
        w13 = torch.cat([w1, w3], dim=0).contiguous()
        out13 = encode.encode_group(
            [dict(W=w13, H=Hw13)],
            K=K_rate,
            seed=seed_base + 10007 * int(layer_id) + 37 * e,
            shared_su=shared_layer_su,
            su_seed=su_seed_layer if shared_layer_su else None,
            damp=damp,
            seam=seam,
            scale_refit=scale_refit,
            intra_block_curv=intra_block_curv,
            generator=generator,
        )[0]
        if ho2 is not None:
            out2 = twosided.encode_twosided_group(
                [dict(W=w2, H=Hw2, H_out=ho2)],
                K=K_rate_w2,
                seed=seed_base + 10007 * int(layer_id) + 37 * e + 19,
                shared_su=False,
                damp_in=damp,
                damp_out=damp,
                seam=seam,
                scale_refit=scale_refit,
                curv2d=intra_block_curv,
                generator=generator,
            )[0]
        else:
            out2 = encode.encode_group(
                [dict(W=w2, H=Hw2)],
                K=K_rate_w2,
                seed=seed_base + 10007 * int(layer_id) + 37 * e + 19,
                shared_su=False,
                damp=damp,
                seam=seam,
                scale_refit=scale_refit,
                intra_block_curv=intra_block_curv,
                generator=generator,
            )[0]
        w13_qws.append(out13["qweight"].cpu())
        w13_scales.append(out13["scales"].cpu())
        w13_sus.append(out13["su"].cpu())
        w13_svs.append(out13["sv"].cpu())

        w2_qws.append(out2["qweight"].cpu())
        w2_scales.append(out2["scales"].cpu())
        w2_sus.append(out2["su"].cpu())
        w2_svs.append(out2["sv"].cpu())
        if E >= 64 and ((e + 1) % 64 == 0 or e + 1 == E):
            dt = _time.perf_counter() - _t_moe
            eta = dt / (e + 1) * (E - e - 1)
            print(f"  [L{int(layer_id):02d} MoE] {e+1:3d}/{E} experts ({dt/(e+1):.2f}s/exp, elapsed {dt/60:.1f}m, ETA {eta/60:.1f}m)", flush=True)

    if shared_layer_su:
        for e in range(1, E):
            assert torch.equal(w13_sus[0], w13_sus[e]), "layer-shared su mismatch!"
        w13_su_out = w13_sus[0]
    else:
        w13_su_out = torch.stack(w13_sus, dim=0)

    w13_pool, w13_meta = wire.pack_moe_pool(w13_qws, k4_ints, flags_list=w13_flags)
    w2_pool, w2_meta = wire.pack_moe_pool(w2_qws, k4_w2_ints)

    return dict(
        w13_qweight_pool=w13_pool,
        w13_meta=w13_meta,
        w13_scales=torch.stack(w13_scales, dim=0),
        w13_su=w13_su_out,
        w13_sv=torch.stack(w13_svs, dim=0),
        w2_qweight_pool=w2_pool,
        w2_meta=w2_meta,
        w2_scales=torch.stack(w2_scales, dim=0),
        w2_su=torch.stack(w2_sus, dim=0),
        w2_sv=torch.stack(w2_svs, dim=0),
        k4_row=k4_ints,
    )
