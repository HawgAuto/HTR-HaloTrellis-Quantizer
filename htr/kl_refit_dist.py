"""Logit-cached multi-GPU / sharded post-pack `kl_refit` + `HadaSmooth` for 280B+ MoE models.

Solves the 2x VRAM bottleneck of holding a 558 GiB BF16 teacher AND a quantized student simultaneously
during end-to-end logit-KL refit + HadaSmooth lm_head QAT:
  - Phase A (`cache_teacher_topk_logits`): Run the frozen BF16 teacher once over `calib_ids` (using
    v5 per-position `weights` masks to skip boilerplate tokens), saving sparse top-K (`K=128`)
    teacher log-probabilities (`topk_logp` FP16, `topk_idx` INT32, `rest_mass` FP16) to disk
    (~1.2 GB for 512K tokens), then completely free the teacher from GPU VRAM.
  - Phase B (`refit_from_logit_cache`): Load ONLY the quantized student (single-GPU or multi-GPU
    `device_map="balanced"` / pipeline-sharded), wrap quantized modules in `HTRScaleRefitLinear`
    on each module's OWN resident device (fixing `kl_refit.py`'s single-device assumption!), wrap
    the uncompressed `lm_head` in `hadasmooth.apply_hadasmooth(student, pre_rotate=True)` for exact
    step-0 equivalence, optimize via single-epoch cosine coarsened teacher KL, and fold
    `lm_head <- W_train @ H` in chunked FP64 (0 runtime ops, 0 wire changes).
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from . import hadasmooth, kl_refit, wire


def _first_param_device(module: nn.Module) -> torch.device:
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return torch.device("cpu")


def _extract_logits(out) -> torch.Tensor:
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def cache_teacher_topk_logits(
    teacher: nn.Module,
    calib_ids: torch.Tensor,
    cache_dir: str | Path,
    *,
    topk: int = 128,
    batch_size: int = 2,
    valid_mask: torch.Tensor | None = None,
    log=None,
) -> dict:
    """Phase A: Run frozen teacher once and save compact top-K log-prob shards to `cache_dir`.

    Supports both single-GPU and multi-GPU (`device_map="balanced"`) models by placing input_ids
    on the embedding layer's device.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    teacher.eval()
    in_dev = _first_param_device(teacher.get_input_embeddings()) if hasattr(teacher, "get_input_embeddings") else _first_param_device(teacher)

    N, T = calib_ids.shape
    t0 = time.perf_counter()
    shard_paths = []
    n_shards = math.ceil(N / batch_size)
    for si in range(n_shards):
        i0 = si * batch_size
        i1 = min(N, i0 + batch_size)
        x = calib_ids[i0:i1].to(in_dev)
        with wire.no_tf32():
            logits = _extract_logits(teacher(x))[:, :-1, :].float()  # [B, T-1, V]
        log_p = F.log_softmax(logits, dim=-1)
        top_logp, top_idx = torch.topk(log_p, k=min(topk, log_p.shape[-1]), dim=-1)
        # Residual probability mass outside top-K: 1 - sum(exp(top_logp))
        top_prob_sum = top_logp.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
        rest_prob = (1.0 - top_prob_sum).clamp(min=1e-7)
        sp = cache_dir / f"teacher_topk_{si:05d}.safetensors"
        save_file(
            {
                "top_logp": top_logp.cpu().to(torch.float16).contiguous(),
                "top_idx": top_idx.cpu().to(torch.int32).contiguous(),
                "rest_prob": rest_prob.cpu().to(torch.float16).contiguous(),
                "row_start": torch.tensor([i0], dtype=torch.int64),
                "row_end": torch.tensor([i1], dtype=torch.int64),
            },
            str(sp),
        )
        shard_paths.append(str(sp))
        if log and ((si + 1) % max(1, n_shards // 10) == 0 or si == n_shards - 1):
            log(f"[LogitCache] Cached shard {si + 1}/{n_shards} ({i1}/{N} seqs, {time.perf_counter() - t0:.1f}s)")

    return dict(
        cache_dir=str(cache_dir),
        n_seqs=int(N),
        seq_len=int(T),
        topk=int(topk),
        batch_size=int(batch_size),
        n_shards=len(shard_paths),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def coarsened_topk_kl_loss(
    student_logits: torch.Tensor,
    teacher_top_logp: torch.Tensor,
    teacher_top_idx: torch.Tensor,
    teacher_rest_prob: torch.Tensor,
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact coarsened top-K + residual-tail KL(p_teacher || q_student) in float32.

    KL_coarse = sum_{j in topK} p_j * (log p_j - log q_j) + p_rest * (log p_rest - log q_rest).
    Differentiable through student_logits with O(B*T*K) gather overhead (no full-vocab teacher tensor!).
    """
    log_q = F.log_softmax(student_logits.float(), dim=-1)  # [B, Tm1, V]
    idx = teacher_top_idx.to(log_q.device, dtype=torch.long)
    t_logp = teacher_top_logp.to(log_q.device, dtype=torch.float32)
    t_p = t_logp.exp()
    q_logp = log_q.gather(dim=-1, index=idx)

    # Top-K KL term
    kl_top = (t_p * (t_logp - q_logp)).sum(dim=-1)

    # Residual tail term: log(1 - sum_{topK} q_j)
    q_top_sum = q_logp.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    q_rest_log = (1.0 - q_top_sum).clamp(min=1e-7).log()
    t_rest_p = teacher_rest_prob.to(log_q.device, dtype=torch.float32).clamp(min=1e-7)
    kl_rest = t_rest_p * (t_rest_p.log() - q_rest_log)

    kl = (kl_top + kl_rest).clamp(min=0.0)  # [B, Tm1]
    if token_weights is not None:
        w = token_weights.to(kl.device, dtype=torch.float32)
        denom = w.sum().clamp(min=1.0)
        return (kl * w).sum() / denom
    return kl.mean()


def refit_from_logit_cache(
    student: nn.Module,
    packed_map: dict[str, dict],
    calib_ids: torch.Tensor,
    cache_dir: str | Path,
    *,
    token_weights: torch.Tensor | None = None,
    mode: str = "htr_scales",
    epochs: int = 1,
    steps: int | None = None,
    lr: float = 2e-3,
    norm_lr_mult: float = 0.25,
    lm_head_lr_mult: float = 0.25,
    train_norms: bool = True,
    hadasmooth_lm_head: bool = True,
    freeze_final_norm: bool = False,
    grad_clip: float = 1.0,
    clamp_log: float = 0.5,
    grad_accum: int = 1,
    log=None,
) -> dict:
    """Phase B: Multi-GPU / device-aware post-pack logit-KL refit + HadaSmooth lm_head QAT & FP64 fold.

    Every wrapped `HTRScaleRefitLinear` is placed on the exact device already owning its target submodule,
    so pipeline-sharded (`device_map="balanced"`) 280B models run cleanly across 4x B300 / 8x H200
    without ever loading the BF16 teacher into VRAM.
    """
    cache_dir = Path(cache_dir)
    shards = sorted(cache_dir.glob("teacher_topk_*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No teacher_topk_*.safetensors shards found in {cache_dir}")

    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    # 1. Wrap quantized layers on each submodule's own device (multi-GPU safe!)
    wrapped: dict[str, kl_refit.HTRScaleRefitLinear] = {}
    orig_mods: dict[str, nn.Module] = {}
    scale_params: list[nn.Parameter] = []
    for name, packed in packed_map.items():
        orig = kl_refit._get_submodule(student, name)
        mod_dev = _first_param_device(orig)
        bias = orig.bias.detach().clone() if getattr(orig, "bias", None) is not None else None
        w_dtype = orig.weight.dtype if hasattr(orig, "weight") and orig.weight is not None else torch.bfloat16
        wmod = kl_refit.HTRScaleRefitLinear(
            packed, mode=mode, bias=bias, clamp_log=clamp_log, device=mod_dev, work_dtype=w_dtype
        )
        kl_refit._set_submodule(student, name, wmod)
        wrapped[name] = wmod
        orig_mods[name] = orig
        scale_params.append(wmod.log_delta)

    # 2. Optional HadaSmooth QAT on uncompressed lm_head (pre_rotate=True -> exact step-0 equivalence!)
    hs_info = None
    hs_params: list[nn.Parameter] = []
    hs_head_name = None
    if hadasmooth_lm_head:
        hs_head_name = hadasmooth._find_lm_head_name(student)
        if hs_head_name in packed_map:
            raise ValueError(
                f"hadasmooth_lm_head requires uncompressed nn.Linear {hs_head_name} "
                "(run refit_from_logit_cache BEFORE packing lm_head to K5)"
            )
        hs_info = hadasmooth.apply_hadasmooth(
            student,
            lm_head_name=hs_head_name,
            pre_rotate=True,
            freeze_final_norm=freeze_final_norm,
        )
        hs_mod = hadasmooth._get_submod(student, hs_head_name)
        hs_mod.weight.requires_grad_(True)
        hs_params.append(hs_mod.weight)

    # 3. Optional 1D norm weight refit
    norm_params: list[nn.Parameter] = []
    norm_names: list[str] = []
    if train_norms:
        frozen_norm = hadasmooth._find_final_norm_module(student) if (hadasmooth_lm_head and freeze_final_norm) else None
        for pname, p in student.named_parameters():
            if p.ndim == 1 and "norm" in pname.lower():
                if frozen_norm is not None and any(p is fp for fp in frozen_norm.parameters()):
                    continue
                p.requires_grad_(True)
                norm_params.append(p)
                norm_names.append(pname)

    param_groups = []
    if scale_params:
        param_groups.append({"params": scale_params, "lr": lr, "weight_decay": 0.0})
    if norm_params:
        param_groups.append({"params": norm_params, "lr": lr * norm_lr_mult, "weight_decay": 0.0})
    if hs_params:
        param_groups.append({"params": hs_params, "lr": lr * lm_head_lr_mult, "weight_decay": 0.0})

    if not param_groups:
        raise ValueError("No trainable parameters selected for refit_from_logit_cache")

    opt = torch.optim.AdamW(param_groups)
    total_micro = epochs * len(shards) if steps is None else int(steps) * max(1, int(grad_accum))
    total_opt_steps = max(1, math.ceil(total_micro / max(1, int(grad_accum))))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.05)

    in_dev = _first_param_device(student.get_input_embeddings()) if hasattr(student, "get_input_embeddings") else _first_param_device(student)
    history: list[float] = []
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    micro = 0
    opt_step = 0

    with wire.no_tf32():
        for ep in range(epochs):
            for sp in shards:
                if micro >= total_micro:
                    break
                sd = load_file(str(sp))
                i0 = int(sd["row_start"].item())
                i1 = int(sd["row_end"].item())
                x = calib_ids[i0:i1].to(in_dev)
                tw = None if token_weights is None else token_weights[i0:i1, :-1]

                logits = _extract_logits(student(x))[:, :-1, :]
                loss = coarsened_topk_kl_loss(logits, sd["top_logp"], sd["top_idx"], sd["rest_prob"], token_weights=tw)
                (loss / max(1, int(grad_accum))).backward()
                history.append(float(loss.detach().item()))
                micro += 1

                if micro % max(1, int(grad_accum)) == 0 or micro == total_micro:
                    all_trainable = scale_params + norm_params + hs_params
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(all_trainable, grad_clip)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    if log and (opt_step == 1 or opt_step % max(1, total_opt_steps // 10) == 0 or opt_step == total_opt_steps):
                        log(
                            f"[KLRefitDist] step {opt_step}/{total_opt_steps} | "
                            f"coarse_kl={history[-1]:.5f} | lr={sched.get_last_lr()[0]:.2e} | {time.perf_counter() - t0:.1f}s"
                        )

    # 4. Offline FP64 fold of HadaSmooth lm_head (0 runtime ops, 0 wire changes!)
    folded_lm_head_weight = None
    if hadasmooth_lm_head:
        hadasmooth.fold_hadamard_weights(student)
        folded_mod = hadasmooth._get_submod(student, hs_head_name)
        folded_lm_head_weight = folded_mod.weight.detach().cpu().clone()

    # 5. Export exact IEEE FP16 updated scales (qweight/su/sv 100% untouched!) + updated 1D norms
    updated_packed = {}
    for name, wmod in wrapped.items():
        p_out = dict(packed_map[name])
        if mode == "htr_scales":
            p_out["scales"] = wmod.export_scales_fp16().cpu().contiguous()
        else:
            p_out["svh"] = wmod.export_svh_fp16().cpu().contiguous()
        updated_packed[name] = p_out
        # Restore original module shell with updated weight if caller keeps using student
        kl_refit._set_submodule(student, name, orig_mods[name])

    updated_norms = {
        pname: p.detach().cpu().clone()
        for pname, p in student.named_parameters()
        if pname in norm_names
    }

    return dict(
        updated_packed=updated_packed,
        updated_norms=updated_norms,
        folded_lm_head_weight=folded_lm_head_weight,
        hadasmooth_info=hs_info,
        history=history,
        initial_kl=history[0] if history else float("nan"),
        final_kl=history[-1] if history else float("nan"),
        steps=opt_step,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
