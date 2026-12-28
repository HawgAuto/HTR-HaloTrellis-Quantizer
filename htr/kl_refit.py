"""Zero-byte post-pack end-to-end logit-KL refit for HTR-W1 checkpoints.

Optimizes only the existing FP16 per-row trellis scales (`htr_scales`) and 1D
normalization weights (`*norm*.weight`) via single-epoch cosine teacher logit-KL
distillation while keeping all packed trellis codes (`htr_qweight`) and RHT sign
vectors (`htr_su`, `htr_sv`) 100% bit-identical.

Two scale modes are supported:
  - `mode="htr_scales"` (default): refits existing `htr_scales` directly with
    exact IEEE FP16 round-back (0 extra wire bytes, 100% HTR-W1 compatible).
  - `mode="svh"`: refits a post-Hadamard per-output-channel scale vector
    (research / HTR-W1.1 mode).

Lineage / attribution:
  Post-pack scale + norm logit-KL distillation is inspired by EXL3-KFC
  (spiritbuun / ExLlamaV3, MIT) and adapted to HTR-W1's Hadamard-rotated
  trellis scales with exact FP16 round-back and single-epoch anti-overfit schedule.
"""

import argparse
import glob
import json
import os
import shutil
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import encode, hadasmooth, wire


def _get_submodule(root, name):
    cur = root
    for p in name.split("."):
        cur = getattr(cur, p)
    return cur


def _set_submodule(root, name, mod):
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def _unpack_codebook_matrix(qweight, device, dtype, generator="rdna24"):
    """Decode frozen unit-scale trellis codebook matrix R_cb [m, n] from HTR-W1 qweight."""
    mt, nt, W = qweight.shape
    if W % 2 != 0 or (W // 2) not in wire.K4_SCHED:
        raise ValueError(f"unsupported HTR-W1/W1.1 qweight width W={W}")
    k4 = W // 2
    qw = qweight.to(device)
    st = wire.unpack_states_k4(qw.reshape(-1, W), k4)
    cb = wire.codebook_f32(device, generator=generator)
    R_cb = cb[st].reshape(mt, nt, 16, 16).permute(0, 2, 1, 3).reshape(mt * 16, nt * 16).contiguous()
    return R_cb.to(dtype)


class HTRScaleRefitLinear(nn.Module):
    """Differentiable wrapper over a frozen HTR-W1 linear layer for scale-only KL refit."""

    def __init__(self, packed, *, mode="htr_scales", bias=None, clamp_log=0.5, device=None, work_dtype=None):
        super().__init__()
        if mode not in ("htr_scales", "svh"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'htr_scales' or 'svh'")
        self.mode = mode
        self.clamp_log = float(clamp_log)
        qw = packed["qweight"]
        mt, nt = int(qw.shape[0]), int(qw.shape[1])
        m, n = mt * 16, nt * 16
        self.out_features = m
        self.in_features = n

        if device is None:
            device = packed["scales"].device
        else:
            device = torch.device(device)
        if work_dtype is None:
            work_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        self.register_buffer("s0", packed["scales"].detach().to(device=device, dtype=torch.float32))
        self.register_buffer("su", wire.unpack_signs(packed["su"].detach().to(device), n).float())
        self.register_buffer("sv", wire.unpack_signs(packed["sv"].detach().to(device), m).float())
        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().to(device=device, dtype=torch.float32))
        else:
            self.bias_buf = None

        if mode == "htr_scales":
            self.register_buffer("R_cb", _unpack_codebook_matrix(qw, device, work_dtype))
            self.W0 = None
        else:
            W0 = wire.dequant(
                qw.to(device),
                packed["scales"].to(device),
                packed["su"].to(device),
                packed["sv"].to(device),
            )
            self.register_buffer("W0", W0.to(work_dtype))
            self.R_cb = None

        self.log_delta = nn.Parameter(torch.zeros(m, device=device, dtype=torch.float32))

    def forward(self, x):
        orig_dtype = x.dtype
        sh = x.shape
        if self.mode == "htr_scales":
            xf = x.reshape(-1, sh[-1]).float()
            xh = encode.blk_had_cols(xf * self.su[None, :])
            y_rot = F.linear(xh.to(self.R_cb.dtype), self.R_cb).float()
            mult = torch.exp(self.log_delta.clamp(-self.clamp_log, self.clamp_log))
            y_rot = y_rot * (self.s0 * mult)[None, :]
            y = wire.blk_had_cols_T(y_rot) * self.sv[None, :]
            if self.bias_buf is not None:
                y = y + self.bias_buf[None, :]
            return y.reshape(*sh[:-1], self.out_features).to(orig_dtype)
        else:
            y = F.linear(x.to(self.W0.dtype), self.W0).float()
            mult = torch.exp(self.log_delta.clamp(-self.clamp_log, self.clamp_log))
            y = y * mult.view(*([1] * (y.ndim - 1)), -1)
            if self.bias_buf is not None:
                y = y + self.bias_buf.view(*([1] * (y.ndim - 1)), -1)
            return y.to(orig_dtype)

    @torch.no_grad()
    def export_scales_fp16(self):
        """Return exact IEEE FP16 updated `htr_scales` (for mode='htr_scales')."""
        mult = torch.exp(self.log_delta.clamp(-self.clamp_log, self.clamp_log))
        return (self.s0 * mult).half()

    @torch.no_grad()
    def export_svh_fp16(self):
        """Return exact IEEE FP16 post-Hadamard multiplier (for mode='svh')."""
        mult = torch.exp(self.log_delta.clamp(-self.clamp_log, self.clamp_log))
        return mult.half()

    @torch.no_grad()
    def export_weight(self, dtype=torch.bfloat16):
        """Export reconstructed weight using the exact FP16-rounded scale."""
        if self.mode == "htr_scales":
            s_fp16 = self.export_scales_fp16().float()
            Q = self.R_cb.float() * s_fp16[:, None]
            W = wire.blk_had_cols_T(Q.T.contiguous()).T
            W = wire.blk_had_cols_T(W.contiguous()) * self.sv[:, None] * self.su[None, :]
            return W.to(dtype)
        m_fp16 = self.export_svh_fp16().float()
        return (self.W0.float() * m_fp16[:, None]).to(dtype)


@wire.no_tf32()
def refit_kl_scales_and_norms(
    teacher,
    student,
    packed_map,
    calib_ids,
    *,
    mode="htr_scales",
    steps=None,
    batch_size=2,
    lr=2e-3,
    norm_lr_mult=0.25,
    train_norms=True,
    epochs=1,
    kl_mask=None,
    valid_mask=None,
    grad_clip=1.0,
    clamp_log=0.5,
    hadasmooth_lm_head=False,
    freeze_final_norm=False,
    lm_head_lr_mult=0.25,
    device=None,
    log=None,
):
    """Run end-to-end teacher logit-KL distillation on frozen-trellis HTR scales + 1D norms.

    Args:
        teacher: Frozen full-precision/BF16 reference Causal LM.
        student: Student Causal LM whose `packed_map` layers will be wrapped and refit in-place.
        packed_map: dict[module_name, dict(qweight, scales, su, sv)].
        calib_ids: LongTensor [N, T] of calibration token sequences.
        mode: 'htr_scales' (0 extra bytes, default) or 'svh' (post-Hadamard scale).
        steps: Explicit optimizer step count. Defaults to single pass: `epochs * ceil(N / batch_size)`.
        batch_size: Micro-batch size (default 2).
        lr: Peak AdamW learning rate for log-scales (default 2e-3, conservative anti-overfit).
        norm_lr_mult: Relative LR multiplier for 1D normalization weights (default 0.25).
        train_norms: If True (default), also refit 1D `*norm*.weight` parameters.
        epochs: Number of passes over `calib_ids` when `steps` is None (default 1).
        kl_mask: Optional float/bool tensor [N, T - 1] weighting next-token KL positions.
        valid_mask: Optional bool tensor [N, T] excluding padding/invalid tokens.
        grad_clip: Global gradient norm clip (default 1.0).
        clamp_log: Symmetric clamp on `log_delta` (default 0.5 -> scale ratio in [0.606, 1.649]).
        device: Torch device (inferred from student parameters if None).
        log: Optional callable(str).

    Returns:
        dict with keys:
          updated_packed: dict[name, dict(qweight, scales, su, sv, ...)] (qweight/su/sv untouched!)
          updated_norms: dict[param_name, Tensor] (updated 1D norm weights in original dtype, CPU)
          history: list[float] of per-step KL losses
          initial_kl: float
          final_kl: float
          steps: int
          elapsed_s: float
    """
    if device is None:
        device = next(student.parameters()).device
    else:
        device = torch.device(device)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in student.parameters():
        p.requires_grad_(False)

    wrappers = {}
    orig_dtypes = {}
    scale_params = []
    for name, rec in packed_map.items():
        orig_mod = _get_submodule(student, name)
        orig_dtypes[name] = orig_mod.weight.dtype
        bias = orig_mod.bias.detach() if getattr(orig_mod, "bias", None) is not None else None
        wmod = HTRScaleRefitLinear(rec, mode=mode, bias=bias, clamp_log=clamp_log, device=device)
        _set_submodule(student, name, wmod)
        wrappers[name] = wmod
        scale_params.append(wmod.log_delta)

    hs_head_name = None
    hs_head_orig_dt = None
    hs_tied_embed_names = []
    hs_params = []
    hs_hooks = []
    frozen_norm_mod = None
    if hadasmooth_lm_head:
        hs_head_name = hadasmooth._find_lm_head_name(student)
        if hs_head_name in packed_map:
            raise ValueError(
                f"hadasmooth_lm_head requires an uncompressed nn.Linear {hs_head_name} "
                "(apply before packing lm_head with htr.lmhead)"
            )
        head_raw = hadasmooth._get_submod(student, hs_head_name)
        hs_head_orig_dt = head_raw.weight.dtype
        head_ptr = head_raw.weight.data_ptr()
        for nm, mod in student.named_modules():
            if isinstance(mod, nn.Embedding) and mod.weight.data_ptr() == head_ptr:
                hs_tied_embed_names.append(nm)
        hadasmooth.apply_hadasmooth(student, freeze_final_norm=freeze_final_norm, lm_head_name=hs_head_name)
        if freeze_final_norm:
            frozen_norm_mod = hadasmooth._find_final_norm_module(student)
        hs_wrapped = hadasmooth._get_submod(student, hs_head_name)
        hs_wrapped.linear.weight.data = hs_wrapped.linear.weight.data.float()
        hs_wrapped.linear.weight.requires_grad_(True)
        hs_params.append(hs_wrapped.linear.weight)
        if hs_wrapped.linear.bias is not None:
            hs_wrapped.linear.bias.data = hs_wrapped.linear.bias.data.float()
            hs_wrapped.linear.bias.requires_grad_(True)
            hs_params.append(hs_wrapped.linear.bias)
        hs_dt_box = [None]
        def _hs_pre(_m, inp, box=hs_dt_box):
            x = inp[0]
            if isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != torch.float32:
                box[0] = x.dtype
                return (x.float(),) + inp[1:]
            box[0] = None
            return inp
        hs_hooks.append(hs_wrapped.register_forward_pre_hook(_hs_pre))
        for enm in hs_tied_embed_names:
            emod = hadasmooth._get_submod(student, enm)
            def _emb_post(_m, _inp, out, target_dt=hs_head_orig_dt):
                return out.to(target_dt) if isinstance(out, torch.Tensor) and out.dtype != target_dt else out
            hs_hooks.append(emod.register_forward_hook(_emb_post))

    norm_entries = []
    norm_params = []
    norm_hooks = []
    if train_norms:
        for nm, mod in student.named_modules():
            if mod is frozen_norm_mod:
                continue
            if "norm" in nm.lower() and hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 1:
                orig_dt = mod.weight.dtype
                mod.weight.data = mod.weight.data.float()
                mod.weight.requires_grad_(True)
                norm_entries.append((nm + ".weight", mod.weight, orig_dt))
                norm_params.append(mod.weight)
                bias_p = getattr(mod, "bias", None)
                if isinstance(bias_p, torch.Tensor) and bias_p.ndim == 1:
                    b_dt = bias_p.dtype
                    bias_p.data = bias_p.data.float()
                    norm_entries.append((nm + ".bias", bias_p, b_dt))
                in_dt_box = [None]

                def _pre_cast(_m, inp, box=in_dt_box):
                    x = inp[0]
                    if isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != torch.float32:
                        box[0] = x.dtype
                        return (x.float(),) + inp[1:]
                    box[0] = None
                    return inp

                def _post_cast(_m, _inp, out, box=in_dt_box):
                    dt = box[0]
                    if dt is not None and isinstance(out, torch.Tensor) and out.dtype != dt:
                        return out.to(dt)
                    return out

                norm_hooks.append(mod.register_forward_pre_hook(_pre_cast))
                norm_hooks.append(mod.register_forward_hook(_post_cast))

    N = int(calib_ids.shape[0])
    if N < 1:
        raise ValueError("calib_ids must contain at least 1 sequence")
    steps_per_epoch = max(1, (N + batch_size - 1) // batch_size)
    total_steps = int(steps) if steps is not None else max(1, int(epochs) * steps_per_epoch)

    param_groups = [{"params": scale_params, "lr": lr, "weight_decay": 0.0}]
    if norm_params:
        param_groups.append({"params": norm_params, "lr": lr * norm_lr_mult, "weight_decay": 0.0})
    if hs_params:
        param_groups.append({"params": hs_params, "lr": lr * lm_head_lr_mult, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    student.train()
    t0 = time.time()
    history = []

    for step in range(total_steps):
        opt.zero_grad(set_to_none=True)
        b0 = (step * batch_size) % N
        b1 = min(N, b0 + batch_size)
        inp = calib_ids[b0:b1].to(device)

        with torch.no_grad():
            t_out = teacher(inp)
            lt = (t_out.logits if hasattr(t_out, "logits") else t_out)[:, :-1, :].float()
            lpt = F.log_softmax(lt, dim=-1)
            pt = lpt.exp()

        s_out = student(inp)
        ls = (s_out.logits if hasattr(s_out, "logits") else s_out)[:, :-1, :].float()
        lps = F.log_softmax(ls, dim=-1)
        tok_kl = (pt * (lpt - lps)).sum(dim=-1)  # [B, T-1]

        w = None
        if valid_mask is not None:
            vm = valid_mask[b0:b1].to(device=device, dtype=torch.bool)
            w = (vm[:, :-1] & vm[:, 1:]).float()
        if kl_mask is not None:
            km = kl_mask[b0:b1].to(device=device, dtype=torch.float32)
            w = km if w is None else (w * km)

        if w is not None:
            kl = (tok_kl * w).sum() / w.sum().clamp_min(1.0)
        else:
            kl = tok_kl.mean()

        kl.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(scale_params + norm_params + hs_params, grad_clip)
        opt.step()
        sched.step()
        history.append(float(kl.item()))

        if log and (step == 0 or (step + 1) % max(1, total_steps // 4) == 0 or step == total_steps - 1):
            log(f"  kl_refit step {step + 1}/{total_steps} kl={history[-1]:.6f}")

    elapsed = time.time() - t0

    for h in norm_hooks + hs_hooks:
        h.remove()

    updated_packed = {}
    with torch.no_grad():
        for name, wmod in wrappers.items():
            rec = packed_map[name]
            out_rec = {
                "qweight": rec["qweight"].detach().cpu(),
                "su": rec["su"].detach().cpu(),
                "sv": rec["sv"].detach().cpu(),
            }
            if mode == "htr_scales":
                out_rec["scales"] = wmod.export_scales_fp16().cpu()
            else:
                out_rec["scales"] = rec["scales"].detach().cpu()
                out_rec["svh"] = wmod.export_svh_fp16().cpu()
            updated_packed[name] = out_rec

            dt = orig_dtypes[name]
            W_final = wmod.export_weight(dtype=dt)
            lin = nn.Linear(
                wmod.in_features,
                wmod.out_features,
                bias=(wmod.bias_buf is not None),
                device=device,
                dtype=dt,
            )
            lin.weight.copy_(W_final)
            if wmod.bias_buf is not None:
                lin.bias.copy_(wmod.bias_buf.to(dt))
            _set_submodule(student, name, lin)

        updated_norms = {}
        for pname, p, orig_dt in norm_entries:
            p.data = p.data.to(orig_dt)
            if p.requires_grad:
                p.requires_grad_(False)
                updated_norms[pname] = p.detach().cpu().clone()

    updated_extra = {}
    if hadasmooth_lm_head:
        hadasmooth.fold_hadamard_weights(student)
        unwrapped_head = hadasmooth._get_submod(student, hs_head_name)
        unwrapped_head.weight.data = unwrapped_head.weight.data.to(hs_head_orig_dt)
        unwrapped_head.weight.requires_grad_(False)
        updated_extra[hs_head_name + ".weight"] = unwrapped_head.weight.detach().cpu().clone()
        if unwrapped_head.bias is not None:
            unwrapped_head.bias.data = unwrapped_head.bias.data.to(hs_head_orig_dt)
            unwrapped_head.bias.requires_grad_(False)
            updated_extra[hs_head_name + ".bias"] = unwrapped_head.bias.detach().cpu().clone()
        for enm in hs_tied_embed_names:
            emod = hadasmooth._get_submod(student, enm)
            emod.weight = unwrapped_head.weight
            updated_extra[enm + ".weight"] = emod.weight.detach().cpu().clone()

    student.eval()
    tail_k = min(8, len(history))
    return dict(
        updated_packed=updated_packed,
        updated_norms=updated_norms,
        updated_extra=updated_extra,
        history=history,
        initial_kl=history[0],
        final_kl=sum(history[-tail_k:]) / tail_k,
        steps=total_steps,
        elapsed_s=elapsed,
    )


def _load_packed_checkpoint(quant_dir):
    """Load all HTR-W1 packed modules from a safetensors directory."""
    from safetensors.torch import load_file

    st_files = sorted(glob.glob(os.path.join(quant_dir, "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {quant_dir}")
    tensors = {}
    file_of = {}
    for fp in st_files:
        sd = load_file(fp)
        for k, v in sd.items():
            tensors[k] = v
            file_of[k] = os.path.basename(fp)
    packed = {}
    for k in list(tensors.keys()):
        if k.endswith(".htr_qweight"):
            pre = k[: -len(".htr_qweight")]
            packed[pre] = {
                "qweight": tensors[pre + ".htr_qweight"],
                "scales": tensors[pre + ".htr_scales"],
                "su": tensors[pre + ".htr_su"],
                "sv": tensors[pre + ".htr_sv"],
            }
    return packed, tensors, file_of


def _save_refit_checkpoint(quant_dir, out_dir, tensors, file_of, updated_packed, updated_norms, mode, report, updated_extra=None):
    """Write updated HTR-W1 checkpoint preserving qweight/su/sv bit-identically."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    # Copy non-safetensors metadata files (config.json, tokenizer, index, etc.)
    for fn in os.listdir(quant_dir):
        src = os.path.join(quant_dir, fn)
        dst = os.path.join(out_dir, fn)
        if os.path.isfile(src) and not fn.endswith(".safetensors"):
            shutil.copy2(src, dst)

    new_tensors = dict(tensors)
    for pre, rec in updated_packed.items():
        if mode == "htr_scales":
            new_tensors[pre + ".htr_scales"] = rec["scales"].contiguous().cpu()
        else:
            new_tensors[pre + ".htr_svh"] = rec["svh"].contiguous().cpu()
            file_of[pre + ".htr_svh"] = file_of[pre + ".htr_scales"]
    for pname, val in updated_norms.items():
        if pname in new_tensors:
            new_tensors[pname] = val.contiguous().cpu()
    for pname, val in (updated_extra or {}).items():
        if pname in new_tensors:
            new_tensors[pname] = val.contiguous().cpu()

    by_file = {}
    for k, fn in file_of.items():
        by_file.setdefault(fn, {})[k] = new_tensors[k]
    for fn, sd in by_file.items():
        save_file(sd, os.path.join(out_dir, fn))

    with open(os.path.join(out_dir, "kl_refit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Zero-byte post-pack end-to-end logit-KL refit for HTR-W1 checkpoints")
    ap.add_argument("--teacher", required=True, help="Original BF16 HuggingFace checkpoint directory")
    ap.add_argument("--quantized", required=True, help="Packed HTR-W1 checkpoint directory")
    ap.add_argument("--out", required=True, help="Output directory for refit HTR-W1 checkpoint")
    ap.add_argument("--calib", required=True, help="Calibration text file (one document per line)")
    ap.add_argument("--ncal", type=int, default=64, help="Number of calibration sequences (default 64)")
    ap.add_argument("--seqlen", type=int, default=512, help="Sequence length per calibration doc (default 512)")
    ap.add_argument("--batch-size", type=int, default=2, help="Micro-batch size (default 2)")
    ap.add_argument("--epochs", type=int, default=1, help="Epochs over calibration set (default 1)")
    ap.add_argument("--steps", type=int, default=None, help="Optional explicit step count (overrides --epochs)")
    ap.add_argument("--lr", type=float, default=2e-3, help="Peak learning rate for log-scales (default 2e-3)")
    ap.add_argument("--norm-lr-mult", type=float, default=0.25, help="LR multiplier for 1D norm weights")
    ap.add_argument("--mode", default="htr_scales", choices=["htr_scales", "svh"],
                    help="Scale mode: htr_scales (0 extra wire bytes, default) or svh (post-Hadamard)")
    ap.add_argument("--no-norms", action="store_true", help="Do not update 1D normalization weights")
    ap.add_argument("--hadasmooth", action="store_true", help="Wrap uncompressed lm_head with HadaSmooth during refit and fold W@H on export")
    ap.add_argument("--freeze-final-norm", action="store_true", help="Freeze final RMSNorm gamma during --hadasmooth refit (Frozen-gamma bonus)")
    ap.add_argument("--seed", type=int, default=1234, help="RNG seed for calibration sampling")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.teacher)
    lines = [l for l in open(args.calib, encoding="utf-8").read().splitlines() if l.strip()]
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(lines), generator=g).tolist()
    seqs = []
    for idx in perm:
        ids = tok.encode(lines[idx], add_special_tokens=False)
        if len(ids) >= args.seqlen:
            seqs.append(ids[: args.seqlen])
            if len(seqs) >= args.ncal:
                break
    if not seqs:
        raise ValueError(f"No calibration lines in {args.calib} reached seqlen={args.seqlen}")
    calib_ids = torch.tensor(seqs, dtype=torch.long)

    packed, tensors, file_of = _load_packed_checkpoint(args.quantized)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(dev).eval()
    student = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(dev).eval()

    # Map checkpoint prefixes to student module names
    mod_names = set(dict(student.named_modules()).keys())
    packed_map = {k: v for k, v in packed.items() if k in mod_names}
    if not packed_map:
        raise ValueError("No packed HTR-W1 module prefixes matched student.named_modules()")

    res = refit_kl_scales_and_norms(
        teacher,
        student,
        packed_map,
        calib_ids,
        mode=args.mode,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        norm_lr_mult=args.norm_lr_mult,
        train_norms=not args.no_norms,
        hadasmooth_lm_head=args.hadasmooth,
        freeze_final_norm=args.freeze_final_norm,
        epochs=args.epochs,
        device=dev,
        log=lambda s: print(s, flush=True),
    )

    report = dict(
        mode=args.mode,
        n_modules=len(packed_map),
        n_norms=len(res["updated_norms"]),
        ncal=len(seqs),
        seqlen=args.seqlen,
        steps=res["steps"],
        initial_kl=res["initial_kl"],
        final_kl=res["final_kl"],
        elapsed_s=res["elapsed_s"],
    )
    _save_refit_checkpoint(
        args.quantized, args.out, tensors, file_of,
        res["updated_packed"], res["updated_norms"], args.mode, report,
        updated_extra=res.get("updated_extra"),
    )
    print(f"KL refit complete: {res['initial_kl']:.6f} -> {res['final_kl']:.6f} in {res['elapsed_s']:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
