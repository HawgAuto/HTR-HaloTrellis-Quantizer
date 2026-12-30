"""Output-side Fisher Hessian (H_out) capture and MoE residual-stream sharing utilities.

Captures exact sampled-label Fisher output Hessians:
    H_out = E[g_y g_y^T],  where g_y = d/dy (-log p(y_hat | x)),  y_hat ~ p(. | x)
simultaneously with input Gram Hessians H_in = E[x x^T] in a single forward+backward
pass per calibration sequence.

For wide output dimensions (e.g., m > block_diag_threshold), accumulates exact
128x128 block-diagonal H_out [m // 128, 128, 128] matching HTR's 128-element
output Hadamard block structure in O(m * 128) memory instead of O(m^2).

For routed MoE layers, every routed expert's down_proj writes directly into the
same layer residual stream of width d_model, so the dense residual-stream output
Fisher H_out captured once per layer can be reused across all routed experts'
down_proj matrices with zero extra expert backward passes.

Lineage / attribution:
  Sampled-label Fisher H_out estimation follows FITQ (Morrowmake/fitq, Apache-2.0).
"""

import torch
import torch.nn.functional as F

from . import wire


def to_block_diag_128(H_out):
    """Extract 128x128 diagonal blocks [m // 128, 128, 128] from a dense [m, m] H_out.

    If H_out is already 3D [m // 128, 128, 128], returns a contiguous float32 copy/view.
    """
    if H_out.ndim == 3:
        if H_out.shape[1] != 128 or H_out.shape[2] != 128:
            raise ValueError(f"Expected [nb, 128, 128], got {tuple(H_out.shape)}")
        return H_out.contiguous()
    if H_out.ndim != 2 or H_out.shape[0] != H_out.shape[1] or H_out.shape[0] % 128 != 0:
        raise ValueError(f"Expected square [m, m] with m % 128 == 0, got {tuple(H_out.shape)}")
    nb = H_out.shape[0] // 128
    return (
        H_out.reshape(nb, 128, nb, 128)
        .diagonal(dim1=0, dim2=2)
        .permute(2, 0, 1)
        .contiguous()
    )


def hout_trace(H_out):
    """Return exact scalar trace tr(H_out) in float64 for 1D diag, 2D dense, or 3D [nb, B, B] block-diag H_out."""
    t = torch.as_tensor(H_out)
    if t.ndim == 1:
        return float(t.double().sum().item())
    if t.ndim == 2:
        if t.shape[0] != t.shape[1]:
            raise ValueError(f"Expected square 2D H_out, got {tuple(t.shape)}")
        return float(t.diagonal().double().sum().item())
    if t.ndim == 3:
        if t.shape[1] != t.shape[2]:
            raise ValueError(f"Expected square 3D block-diag H_out [nb, B, B], got {tuple(t.shape)}")
        return float(t.diagonal(dim1=-2, dim2=-1).double().sum().item())
    raise ValueError(f"Unsupported H_out ndim={t.ndim} (shape={tuple(t.shape)})")


def share_dense_hout_for_moe_down(dense_hout_by_layer, *, block_diag_128=True):
    """Prepare per-layer dense residual H_out for zero-extra-capture MoE down_proj reuse.

    Every routed expert's down_proj in layer L writes into the same residual stream
    of width d_model. Reusing the layer's dense residual H_out (e.g., captured from
    the layer's shared_expert.down_proj or MoE output projection) gives two-sided
    Kronecker-Fisher conditioning for all 512 routed down_proj matrices at zero
    additional backward-pass cost.

    Args:
        dense_hout_by_layer: dict[int | str, Tensor] mapping layer id -> [d_model, d_model]
            or [d_model // 128, 128, 128] H_out tensor.
        block_diag_128: If True (default), compress dense [d, d] to [d // 128, 128, 128].

    Returns:
        dict with the same keys mapped to symmetrized float32 CPU tensors.
    """
    out = {}
    for layer_id, H in dense_hout_by_layer.items():
        H32 = H.detach().float().cpu()
        if block_diag_128:
            Hb = to_block_diag_128(H32)
            out[layer_id] = 0.5 * (Hb + Hb.transpose(1, 2)).contiguous()
        else:
            if H32.ndim != 2 or H32.shape[0] != H32.shape[1]:
                raise ValueError(f"layer {layer_id}: expected 2D square H_out, got {tuple(H32.shape)}")
            out[layer_id] = 0.5 * (H32 + H32.T).contiguous()
    return out


@wire.no_tf32()
def capture_hout_dense(
    model,
    input_ids,
    target_names,
    *,
    num_samples=1,
    batch_size=1,
    block_diag_threshold=8192,
    kl_mask=None,
    valid_mask=None,
    device=None,
    seed=1234,
    log=None,
):
    """Capture paired (H_in, H_out) for target nn.Linear modules using sampled-label Fisher.

    Args:
        model: Causal LM (returns object with `.logits` [B, T, V] or raw logits tensor).
        input_ids: LongTensor [N, T] of calibration token IDs (single-doc recommended).
        target_names: Iterable of module names in `model.named_modules()` to capture.
        num_samples: Number of sampled-label Fisher draws per batch (default 1).
        batch_size: Micro-batch size for forward+backward passes (default 1).
        block_diag_threshold: Modules with out_features > threshold accumulate exact
            128x128 block-diagonal H_out [m // 128, 128, 128] instead of dense [m, m].
            Set to 0 to always accumulate block-diagonal 128x128 H_out.
        kl_mask: Optional bool/float mask [N, T - 1] weighting next-token positions
            (e.g. assistant-only tokens).
        valid_mask: Optional bool mask [N, T] indicating valid non-padding tokens.
            Positions where either token t or token t+1 is invalid are excluded.
        device: Torch device (inferred from model parameters if None).
        seed: RNG seed for reproducible label sampling.
        log: Optional callable(str) for progress logging.

    Returns:
        (H_in_dict, H_out_dict):
            H_in_dict[name]: float32 CPU tensor [n, n]
            H_out_dict[name]: float32 CPU tensor [m, m] or [m // 128, 128, 128]
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    mod_map = dict(model.named_modules())
    targets = {}
    for nm in target_names:
        if nm not in mod_map:
            raise KeyError(f"Target module {nm!r} not found in model")
        mod = mod_map[nm]
        if not (isinstance(mod, torch.nn.Linear) or (isinstance(getattr(mod, "weight", None), torch.Tensor) and mod.weight.ndim == 2)):
            raise TypeError(f"Target module {nm!r} must be linear-like (nn.Linear or 2D .weight), got {type(mod).__name__}")
        targets[nm] = mod
    if not targets:
        raise ValueError("target_names must be non-empty")

    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    acc_in = {}
    acc_out = {}
    cnt_in = {nm: 0 for nm in targets}
    cnt_out = {nm: 0 for nm in targets}
    is_bdiag = {}

    for nm, mod in targets.items():
        m, n = mod.weight.shape
        acc_in[nm] = torch.zeros((n, n), device=device, dtype=torch.float32)
        use_bd = (m % 128 == 0) and (m > block_diag_threshold)
        is_bdiag[nm] = use_bd
        if use_bd:
            acc_out[nm] = torch.zeros((m // 128, 128, 128), device=device, dtype=torch.float32)
        else:
            acc_out[nm] = torch.zeros((m, m), device=device, dtype=torch.float32)

    # Save parameter requires_grad state and disable weight grads so autograd only
    # propagates activation gradients through the residual graph.
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    was_training = model.training
    hooks = []
    # Current batch active token mask [B, T] (optional) and draw flag
    state = {"capture_in": True, "tok_mask": None}

    try:
        model.eval()
        for p, _ in saved_req:
            p.requires_grad_(False)

        # Anchor autograd graph at model inputs via embedding output hook if needed,
        # or on the earliest hooked module's input; to guarantee backward always flows
        # to all targets even when all weights are frozen, enable grad on output of
        # input embeddings or first linear input.
        anchor_handles = []
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        if emb is not None:
            def _emb_hook(_m, _inp, out):
                if isinstance(out, torch.Tensor) and not out.requires_grad:
                    return out.detach().requires_grad_(True)
                return out
            anchor_handles.append(emb.register_forward_hook(_emb_hook))
        else:
            # Fallback for toy models without get_input_embeddings(): enable grad on first target's input
            first_nm = next(iter(targets))
            def _in_anchor(_m, inp):
                x = inp[0]
                if isinstance(x, torch.Tensor) and not x.requires_grad:
                    return (x.detach().requires_grad_(True),) + inp[1:]
                return inp
            anchor_handles.append(targets[first_nm].register_forward_pre_hook(_in_anchor))

        for nm, mod in targets.items():
            def _fwd_pre(_m, inp, name=nm):
                if not state["capture_in"]:
                    return
                x = inp[0].detach().float()
                if state["tok_mask"] is not None and x.ndim == 3 and tuple(x.shape[:2]) == tuple(state["tok_mask"].shape):
                    x = x[state["tok_mask"]]
                else:
                    x = x.reshape(-1, x.shape[-1])
                if x.shape[0] > 0:
                    acc_in[name].addmm_(x.T, x)
                    cnt_in[name] += int(x.shape[0])

            def _bwd_hook(_m, _gi, go, name=nm):
                g = go[0]
                if g is None:
                    return
                g = g.detach().float()
                if state["tok_mask"] is not None and g.ndim == 3 and tuple(g.shape[:2]) == tuple(state["tok_mask"].shape):
                    g = g[state["tok_mask"]]
                else:
                    g = g.reshape(-1, g.shape[-1])
                n_tok = int(g.shape[0])
                if n_tok == 0:
                    return
                if is_bdiag[name]:
                    nb = g.shape[-1] // 128
                    gb = g.reshape(n_tok, nb, 128).permute(1, 0, 2)  # [nb, n_tok, 128]
                    acc_out[name].add_(torch.bmm(gb.transpose(1, 2), gb))
                else:
                    acc_out[name].addmm_(g.T, g)
                cnt_out[name] += n_tok

            hooks.append(mod.register_forward_pre_hook(_fwd_pre))
            hooks.append(mod.register_full_backward_hook(_bwd_hook))

        gen = torch.Generator(device=device).manual_seed(seed)
        N = input_ids.shape[0]

        for b0 in range(0, N, batch_size):
            b1 = min(N, b0 + batch_size)
            inp = input_ids[b0:b1].to(device)
            B, T = inp.shape

            # Build per-position next-token loss weight [B, T - 1] and activation mask [B, T]
            pos_w = torch.ones((B, T - 1), device=device, dtype=torch.float32)
            tok_mask = None
            if valid_mask is not None:
                vm = valid_mask[b0:b1].to(device=device, dtype=torch.bool)
                pos_w = pos_w * (vm[:, :-1] & vm[:, 1:]).float()
                tok_mask = vm
            if kl_mask is not None:
                km = kl_mask[b0:b1].to(device=device, dtype=torch.float32)
                pos_w = pos_w * km
                if tok_mask is None:
                    tok_mask = torch.ones((B, T), device=device, dtype=torch.bool)
                    tok_mask[:, :-1] = km > 0

            state["tok_mask"] = tok_mask
            active_pos = pos_w.sum().clamp_min(1.0)

            for s_idx in range(num_samples):
                state["capture_in"] = (s_idx == 0)
                with torch.enable_grad():
                    out = model(inp)
                    logits = out.logits if hasattr(out, "logits") else out
                    shift_logits = logits[:, :-1, :].float()
                    with torch.no_grad():
                        probs = F.softmax(shift_logits, dim=-1)
                        sampled = torch.multinomial(
                            probs.reshape(-1, probs.shape[-1]),
                            num_samples=1,
                            generator=gen,
                        ).reshape(B, T - 1)
                    nll = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        sampled.reshape(-1),
                        reduction="none",
                    ).reshape(B, T - 1)
                    # Scale by sqrt(active_pos) so per-token gradient magnitude is invariant
                    # to sequence length; dividing acc_out by cnt_out normalizes cleanly.
                    loss = (nll * pos_w).sum() / active_pos.sqrt()
                    loss.backward()

                model.zero_grad(set_to_none=True)

            if log and ((b0 // batch_size) % 8 == 0 or b1 == N):
                log(f"  H_out capture {b1}/{N} sequences")

        H_in_out = {}
        H_out_out = {}
        for nm in targets:
            ci = max(1, cnt_in[nm])
            co = max(1, cnt_out[nm])
            Hi = (acc_in[nm] / ci).cpu()
            Ho = (acc_out[nm] / co).cpu()
            H_in_out[nm] = 0.5 * (Hi + Hi.T)
            if is_bdiag[nm]:
                H_out_out[nm] = 0.5 * (Ho + Ho.transpose(1, 2))
            else:
                H_out_out[nm] = 0.5 * (Ho + Ho.T)
        return H_in_out, H_out_out
    finally:
        for h in hooks:
            h.remove()
        for h in anchor_handles:
            h.remove()
        for p, req in saved_req:
            p.requires_grad_(req)
        if was_training:
            model.train()
        else:
            model.eval()
