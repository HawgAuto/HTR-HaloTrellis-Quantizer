"""ERNIE-5.5-Flash-Preview HTR-W1 / HTR-W1.1 v4 architecture policy, KF+Hessian+routing
latent-MoE mixed-K allocator, and routed MoE layer encoder.

Key architecture invariants (verified from baidu/ERNIE-5.5-Flash-Preview-BF16 & v3 shards):
  - 43 decoder layers: Layer 0 is dense SiTU-GLU MLP (14336); Layers 1..42 are Latent MoE.
  - 37 HCA layers + 6 MLA-DSA layers at indices (7, 14, 21, 28, 35, 42) where compress_ratios[L] == -2.
  - Latent MoE: fc1_latent_proj (4096 -> 2048, K5) -> 512 routed experts (w1, w3, w2: 2048 x 2048,
    100% RHT-128 aligned) -> latent_norm (RMSNorm 2048) -> fc2_latent_proj (2048 -> 4096, K5).
  - Every routed expert's w2 writes directly into the shared 2048-dim latent bus (input of latent_norm),
    so capturing a single 16x(128x128) block-diagonal H_out at `latent_norm` input gives exact
    two-sided Kronecker-Fisher conditioning for all 512 routed w2 matrices at zero extra backward cost.
  - Supports BOTH:
      1) Classic HTR-W1 integer per-expert tensors (Arm 1: K3-pure, 101.87 GiB, drop-in for vllm-htr)
      2) HTR-W1.1 variable-K MoE pools with FLAG_SHARED_LAYER_SU (Arm 2: avg 3.08 bpw, ~104.4 GiB)
  - Regular `rdna24` generator by default (zero kernel compatibility risk).
"""

from __future__ import annotations

import torch

from . import dsv41, encode, hout, twosided, vit_v2, wire

# ERNIE-5.5-Flash-Preview canonical dimensions
ERNIE55_LAYERS = 43
ERNIE55_MOE_START = 1
ERNIE55_MOE_LAYERS = 42
ERNIE55_DSA_LAYERS = (7, 14, 21, 28, 35, 42)
ERNIE55_HIDDEN = 4096
ERNIE55_DENSE_INTER = 14336
ERNIE55_MOE_LATENT = 2048
ERNIE55_MOE_INTER = 2048
ERNIE55_EXPERTS = 512
ERNIE55_TOPK = 10
ERNIE55_O_GROUPS = 8
ERNIE55_VOCAB = 201216
ERNIE55_DRAFT_LAYERS = 3

# Exact fixed non-routed target size measured from ERNIE-5.5-Flash-Preview-HTR-v3 (GiB):
#   K5 trunk/shared (4.120) + K5 lm_head (0.480) + BF16 embed (1.535) + norms/routers/other (0.954)
ERNIE55_NON_ROUTED_GIB = 7.095
ERNIE55_DRAFT_K2_GIB = 5.14
ERNIE55_KV_1M_NVFP4_GIB = 3.75
ERNIE55_RUNTIME_OVERHEAD_GIB = 1.15


def routed_target_gib_for_bpw(target_bpw: float, *, shared_su: bool = True) -> float:
    """Exact HTR-W1.1 routed-MoE GiB for ERNIE-5.5 (42 layers x 512 latent experts, 2048x2048)."""
    b_lo = dsv41.expert_w11_bytes(4, hidden=ERNIE55_MOE_LATENT, inter=ERNIE55_MOE_INTER, shared_su=shared_su)
    b_hi = dsv41.expert_w11_bytes(16, hidden=ERNIE55_MOE_LATENT, inter=ERNIE55_MOE_INTER, shared_su=shared_su)
    slope = (b_hi - b_lo) / 3.0
    fixed = b_lo - slope * 1.0
    per_exp = fixed + float(target_bpw) * slope
    return (ERNIE55_MOE_LAYERS * ERNIE55_EXPERTS * per_exp) / (1024 ** 3)


def build_ernie55_v4_plan(
    routing_sum_w2=None,
    hin_tr_w13=None,
    hin_tr_w2=None,
    hout_traces=None,
    *,
    target_bpw: float = 3.08,
    ladder: tuple[int, ...] = (10, 12, 14, 16),
    floor_k4: int = 10,
    hout_gamma: float = 0.65,
    hout_clip: float = 16.0,
    split_w2: bool = False,
    w2_boost: float = 1.0,
    routing_already_in_hin: bool = False,
):
    """Build ERNIE-5.5 v4 routed-MoE mixed-K plan + 128 GB Strix Halo memory budget.

    Uses Kronecker-Fisher layer curve (`tr(H_out)^gamma`) x routing mass (`sum_w2`) x input Hessian trace.
    Layer indices in `k4_table` map 0..41 -> model layers 1..42 (`layer_id = idx + ERNIE55_MOE_START`).
    """
    L, E = ERNIE55_MOE_LAYERS, ERNIE55_EXPERTS
    if routing_sum_w2 is None:
        ranks = torch.arange(1, E + 1, dtype=torch.float64)
        routing_sum_w2 = (1.0 / ranks.pow(0.75))[None, :].expand(L, E).clone()

    target_gib = routed_target_gib_for_bpw(target_bpw, shared_su=True)
    if split_w2:
        s13 = dsv41.compute_kf_expert_importance(
            routing_sum_w2, hin_traces=hin_tr_w13, hout_traces=hout_traces,
            hout_gamma=hout_gamma, hout_clip_ratio=hout_clip,
            routing_already_in_hin=routing_already_in_hin,
        )
        s2 = dsv41.compute_kf_expert_importance(
            routing_sum_w2, hin_traces=hin_tr_w2 if hin_tr_w2 is not None else hin_tr_w13,
            hout_traces=hout_traces, hout_gamma=hout_gamma, hout_clip_ratio=hout_clip,
            routing_already_in_hin=routing_already_in_hin,
        )
        routed = dsv41.allocate_expert_k_split(
            s13, s2, target_gib=target_gib, n_layers=L, n_experts=E,
            ladder=ladder, floor_k4=floor_k4,
            hidden=ERNIE55_MOE_LATENT, inter=ERNIE55_MOE_INTER,
            shared_su=True, w2_boost=w2_boost,
        )
    else:
        hin_comb = None
        if hin_tr_w13 is not None and hin_tr_w2 is not None:
            hin_comb = (2.0 / 3.0) * dsv41._median_normalize_positive(torch.as_tensor(hin_tr_w13, dtype=torch.float64)) + (
                1.0 / 3.0
            ) * dsv41._median_normalize_positive(torch.as_tensor(hin_tr_w2, dtype=torch.float64))
        elif hin_tr_w13 is not None:
            hin_comb = hin_tr_w13
        scores = dsv41.compute_kf_expert_importance(
            routing_sum_w2, hin_traces=hin_comb, hout_traces=hout_traces,
            hout_gamma=hout_gamma, hout_clip_ratio=hout_clip,
            routing_already_in_hin=routing_already_in_hin,
        )
        routed = dsv41.allocate_expert_k(
            scores, target_gib=target_gib, n_layers=L, n_experts=E,
            ladder=ladder, floor_k4=floor_k4,
            hidden=ERNIE55_MOE_LATENT, inter=ERNIE55_MOE_INTER,
        )

    target_ckpt_gib = routed["total_gib"] + ERNIE55_NON_ROUTED_GIB
    est_gtt_1m_gib = target_ckpt_gib + ERNIE55_DRAFT_K2_GIB + ERNIE55_KV_1M_NVFP4_GIB + ERNIE55_RUNTIME_OVERHEAD_GIB
    return dict(
        model="baidu/ERNIE-5.5-Flash-Preview-BF16",
        generator="rdna24",
        shared_expert_su=True,
        split_w2=split_w2,
        target_bpw=float(target_bpw),
        routed=routed,
        memory_gib=dict(
            routed_moe=round(routed["total_gib"], 2),
            non_routed_fixed=round(ERNIE55_NON_ROUTED_GIB, 2),
            target_ckpt=round(target_ckpt_gib, 2),
            draft_dspark_k2=ERNIE55_DRAFT_K2_GIB,
            kv_1m_nvfp4=ERNIE55_KV_1M_NVFP4_GIB,
            runtime_overhead=ERNIE55_RUNTIME_OVERHEAD_GIB,
            est_1m_nvfp4_gtt=round(est_gtt_1m_gib, 2),
            fits_strix_117g=bool(est_gtt_1m_gib < 116.8),
        ),
    )


def encode_ernie55_moe_layer(
    experts_bf16: list[dict[str, torch.Tensor]],
    H_w13: torch.Tensor,
    H_w2: torch.Tensor,
    k4_row,
    *,
    layer_id: int,
    k4_row_w2=None,
    H_out_latent=None,
    seed: int = 20261230,
    shared_layer_su: bool = True,
    seam: str = "qtip",
    intra_block_curv: bool = True,
    scale_refit: bool = True,
    generator: str = "rdna24",
    layout: str = "auto",
    device: str = "cuda",
):
    """Encode all routed experts of one ERNIE-5.5 latent-MoE layer (w1, w3, w2: [2048, 2048]).

    Args:
      experts_bf16: list of E dicts {'w1': [inter, lat], 'w3': [inter, lat], 'w2': [lat, inter]}.
      H_w13: [E, lat, lat] MaCa softp_sq_blend input Hessians for w1/w3.
      H_w2:  [E, inter, inter] MaCa softp_sq_blend input Hessians for w2.
      k4_row: sequence of E k4 ints (e.g. [12]*512 for K3-pure, or mixed {10,12,14,16} for 3.08 bpw).
      k4_row_w2: optional separate sequence of E k4 ints for w2 (split-w2 allocation).
      H_out_latent: optional [lat//128, 128, 128] or [lat, lat] Pass-2 Fisher H_out at `latent_norm` input
                    (shared across all E routed w2 matrices via two-sided Kronecker-Fisher BlockLDLQ!).
      shared_layer_su: True -> `--shared-expert-su` layer-wide input RHT sign vector for w1 & w3
                       (enables single-pass Act0 FWHT and 10x smaller prefill scratch).
      layout: 'w1_per_expert' (classic HTR-W1 safetensors keys, requires uniform integer k4)
              'w11_pool'      (HTR-W1.1 variable-K 16B-aligned pools)
              'auto'          ('w1_per_expert' if all k4 are identical integer rates, else 'w11_pool').
    """
    E = len(experts_bf16)
    k4_13 = [int(x) for x in k4_row]
    k4_2 = [int(x) for x in (k4_row if k4_row_w2 is None else k4_row_w2)]
    assert len(k4_13) == E and len(k4_2) == E

    all_k4 = set(k4_13) | set(k4_2)
    uniform_int = (len(all_k4) == 1) and ((next(iter(all_k4)) % 4) == 0) and (next(iter(all_k4)) >= 8)
    use_layout = ("w1_per_expert" if uniform_int else "w11_pool") if layout == "auto" else layout
    if use_layout == "w1_per_expert" and not uniform_int:
        raise ValueError(f"layout='w1_per_expert' requires uniform integer K>=2, got k4 set {sorted(all_k4)}")

    dev = torch.device(device)
    if dev.type == "cuda":
        encode.VITERBI = vit_v2.viterbi_auto

    su_seed = (int(seed) + 7919 * int(layer_id)) if shared_layer_su else None
    H_out_dev = None
    if H_out_latent is not None:
        H_out_dev = hout.to_block_diag_128(torch.as_tensor(H_out_latent, dtype=torch.float32)).to(dev)

    if use_layout == "w1_per_expert":
        K_int = next(iter(all_k4)) // 4
        out_tensors = {}
        proxy_w13, proxy_w2 = [], []
        with wire.no_tf32():
            for e in range(E):
                exp = experts_bf16[e]
                h13 = H_w13[e].to(dev, dtype=torch.float32)
                h2 = H_w2[e].to(dev, dtype=torch.float32)
                e_seed = int(seed) + 100003 * int(layer_id) + 97 * e
                # Encode w1 and w3 with shared input Hessian and layer-wide su_seed
                res13 = encode.encode_group(
                    [
                        dict(W=exp["w1"].to(dev, dtype=torch.float32), H=h13),
                        dict(W=exp["w3"].to(dev, dtype=torch.float32), H=h13),
                    ],
                    K=K_int, seed=e_seed, su_seed=su_seed, seam=seam,
                    scale_refit=scale_refit, intra_block_curv=intra_block_curv,
                    generator=generator,
                )
                for pname, r in zip(("w1", "w3"), res13):
                    pref = f"experts.{e}.{pname}"
                    out_tensors[f"{pref}.htr_qweight"] = r["qweight"].cpu().contiguous()
                    out_tensors[f"{pref}.htr_scales"] = r["scales"].cpu().contiguous()
                    out_tensors[f"{pref}.htr_su"] = r["su"].cpu().contiguous()
                    out_tensors[f"{pref}.htr_sv"] = r["sv"].cpu().contiguous()
                    proxy_w13.append(float(r.get("rel_proxy", 0.0)))

                # Encode w2 with two-sided Kronecker-Fisher H_out when available!
                if H_out_dev is not None:
                    r2 = twosided.encode_twosided_group(
                        [dict(W=exp["w2"].to(dev, dtype=torch.float32), H=h2, H_out=H_out_dev)],
                        K=K_int, seed=e_seed + 31, seam=seam,
                        scale_refit=scale_refit, curv2d=intra_block_curv,
                        generator=generator,
                    )[0]
                else:
                    r2 = encode.encode_group(
                        [dict(W=exp["w2"].to(dev, dtype=torch.float32), H=h2)],
                        K=K_int, seed=e_seed + 31, seam=seam,
                        scale_refit=scale_refit, intra_block_curv=intra_block_curv,
                        generator=generator,
                    )[0]
                pref2 = f"experts.{e}.w2"
                out_tensors[f"{pref2}.htr_qweight"] = r2["qweight"].cpu().contiguous()
                out_tensors[f"{pref2}.htr_scales"] = r2["scales"].cpu().contiguous()
                out_tensors[f"{pref2}.htr_su"] = r2["su"].cpu().contiguous()
                out_tensors[f"{pref2}.htr_sv"] = r2["sv"].cpu().contiguous()
                proxy_w2.append(float(r2.get("rel_proxy", 0.0)))

        return dict(
            layout="w1_per_expert",
            tensors=out_tensors,
            mean_rel_proxy_w13=sum(proxy_w13) / max(len(proxy_w13), 1),
            mean_rel_proxy_w2=sum(proxy_w2) / max(len(proxy_w2), 1),
            shared_expert_su=shared_layer_su,
        )

    # HTR-W1.1 variable-K pool layout (supports K2.50, K3.00, K3.50, K4.00 mixed in one layer!)
    q13_list, s13_list, su13_list, sv13_list = [], [], [], []
    q2_list, s2_list, su2_list, sv2_list = [], [], [], []
    proxy_w13, proxy_w2 = [], []
    with wire.no_tf32():
        for e in range(E):
            exp = experts_bf16[e]
            h13 = H_w13[e].to(dev, dtype=torch.float32)
            h2 = H_w2[e].to(dev, dtype=torch.float32)
            e_seed = int(seed) + 100003 * int(layer_id) + 97 * e
            W13 = torch.cat([exp["w1"].to(dev, dtype=torch.float32), exp["w3"].to(dev, dtype=torch.float32)], dim=0)
            r13 = encode.encode_group(
                [dict(W=W13, H=h13)],
                K=k4_13[e] / 4.0, seed=e_seed, su_seed=su_seed, seam=seam,
                scale_refit=scale_refit, intra_block_curv=intra_block_curv,
                generator=generator,
            )[0]
            q13_list.append(r13["qweight"].cpu())
            s13_list.append(r13["scales"].cpu())
            su13_list.append(r13["su"].cpu())
            sv13_list.append(r13["sv"].cpu())
            proxy_w13.append(float(r13.get("rel_proxy", 0.0)))

            if H_out_dev is not None:
                r2 = twosided.encode_twosided_group(
                    [dict(W=exp["w2"].to(dev, dtype=torch.float32), H=h2, H_out=H_out_dev)],
                    K=k4_2[e] / 4.0, seed=e_seed + 31, seam=seam,
                    scale_refit=scale_refit, curv2d=intra_block_curv,
                    generator=generator,
                )[0]
            else:
                r2 = encode.encode_group(
                    [dict(W=exp["w2"].to(dev, dtype=torch.float32), H=h2)],
                    K=k4_2[e] / 4.0, seed=e_seed + 31, seam=seam,
                    scale_refit=scale_refit, intra_block_curv=intra_block_curv,
                    generator=generator,
                )[0]
            q2_list.append(r2["qweight"].cpu())
            s2_list.append(r2["scales"].cpu())
            su2_list.append(r2["su"].cpu())
            sv2_list.append(r2["sv"].cpu())
            proxy_w2.append(float(r2.get("rel_proxy", 0.0)))

    flags13 = [wire.FLAG_SHARED_LAYER_SU if shared_layer_su else 0] * E
    w13_pool, w13_meta = wire.pack_moe_pool(q13_list, k4_list=k4_13, flags_list=flags13)
    w2_pool, w2_meta = wire.pack_moe_pool(q2_list, k4_list=k4_2, flags_list=[0] * E)
    tensors = {
        "w13_qweight_pool": w13_pool,
        "w13_meta": w13_meta,
        "w13_scales": torch.stack(s13_list, dim=0).contiguous(),
        "w13_su": su13_list[0].contiguous() if shared_layer_su else torch.stack(su13_list, dim=0).contiguous(),
        "w13_sv": torch.stack(sv13_list, dim=0).contiguous(),
        "w2_qweight_pool": w2_pool,
        "w2_meta": w2_meta,
        "w2_scales": torch.stack(s2_list, dim=0).contiguous(),
        "w2_su": torch.stack(su2_list, dim=0).contiguous(),
        "w2_sv": torch.stack(sv2_list, dim=0).contiguous(),
    }
    return dict(
        layout="w11_pool",
        tensors=tensors,
        mean_rel_proxy_w13=sum(proxy_w13) / max(len(proxy_w13), 1),
        mean_rel_proxy_w2=sum(proxy_w2) / max(len(proxy_w2), 1),
        shared_expert_su=shared_layer_su,
    )


class WeightedGramAccum:
    """FP32 Gram Hessian accumulator H = sum_t w_t * x_t x_t^T with native v5 uint8/float token weight masks."""

    def __init__(self, dim: int, device="cpu"):
        self.dim = int(dim)
        self.mat = torch.zeros((self.dim, self.dim), dtype=torch.float32, device=device)
        self.weight_sum = 0.0

    def add(self, x: torch.Tensor, token_weights: torch.Tensor | None = None) -> None:
        if x.numel() == 0:
            return
        xf = x.detach().reshape(-1, self.dim).float()
        if token_weights is not None:
            tw = token_weights.detach().reshape(-1).to(xf.device)
            if tw.shape[0] != xf.shape[0]:
                raise ValueError(f"token_weights len {tw.shape[0]} != tokens {xf.shape[0]}")
            sel = tw > 0
            if not bool(sel.any()):
                return
            xf = xf[sel]
            tw_sel = tw[sel].float()
            if not torch.all(tw_sel == 1.0):
                xf = xf * tw_sel.sqrt()[:, None]
            w_inc = float(tw_sel.sum().item())
        else:
            w_inc = float(xf.shape[0])
        with wire.no_tf32():
            self.mat.addmm_(xf.T, xf)
        self.weight_sum += w_inc

    def mean_cpu(self) -> torch.Tensor:
        if self.weight_sum <= 0.0:
            return torch.eye(self.dim, dtype=torch.float32)
        return (self.mat / self.weight_sum).cpu().contiguous()


def accumulate_ernie55_moe_hessians(
    H_w13: torch.Tensor,
    H_w2: torch.Tensor,
    sum_w2: torch.Tensor,
    x_latent: torch.Tensor,
    z_act: torch.Tensor,
    w_route: torch.Tensor,
    expert_id: int,
    *,
    token_weights: torch.Tensor | None = None,
    w_route_before_w2: bool = False,
) -> None:
    """Accumulate router-weighted + v5-masked input Hessians for one ERNIE-5.5 routed expert.

    In ERNIE-5.5, `topk_weights` multiplies the output of `w2` (`sum_k w_k * w2(SiTU(w1(x), w3(x)))`),
    so by default (`w_route_before_w2=False`) BOTH `w13` and `w2` carry `w_route^2 * token_weight`.
    Set `w_route_before_w2=True` if `z_act` was already pre-scaled by `w_route` (prevents `w_route^4`).
    """
    if x_latent.numel() == 0:
        return
    wr = w_route.detach().reshape(-1).to(H_w13.dtype)
    if token_weights is not None:
        tw = token_weights.detach().reshape(-1).to(H_w13.dtype)
        sel = tw > 0
        if not bool(sel.any()):
            return
        x_sel = x_latent.detach()[sel].to(H_w13.dtype)
        z_sel = z_act.detach()[sel].to(H_w2.dtype)
        wr = wr[sel]
        tw_sqrt = tw[sel].sqrt()
        w_eff = wr * tw_sqrt
        z_scale = tw_sqrt if w_route_before_w2 else w_eff
        w2_mass = (wr.pow(2) * tw[sel]).sum()
    else:
        x_sel = x_latent.detach().to(H_w13.dtype)
        z_sel = z_act.detach().to(H_w2.dtype)
        w_eff = wr
        z_scale = None if w_route_before_w2 else wr
        w2_mass = wr.pow(2).sum()

    xw = x_sel * w_eff[:, None]
    zw = z_sel if z_scale is None else (z_sel * z_scale[:, None])
    with wire.no_tf32():
        H_w13[expert_id].addmm_(xw.T, xw)
        H_w2[expert_id].addmm_(zw.T, zw)
    sum_w2[expert_id] += w2_mass.to(sum_w2.dtype)
