"""Two-sided Kronecker-Fisher (H_in + H_out) wavefront BlockLDLQ encoder for HTR-W1.

Minimizes the output-weighted Kronecker-Fisher quantization objective:
    tr(H_out @ (W - What) @ H_in @ (W - What)^T)
over HTR's 16x16 tail-biting trellis blocks while emitting the exact HTR-W1 wire
format (zero wire or runtime change).

Supports:
  - Dense output Fisher H_out [m, m]
  - Block-diagonal 128x128 output Fisher H_out [m // 128, 128, 128]
    (exact within HTR's 128-element output Hadamard blocks; O(m * 128) memory and
    enables zero-extra-capture reuse of dense residual H_out for routed MoE down_proj)
  - Diagonal output Fisher H_out [m] (auto-promoted to 128x128 block-diagonal)
  - Optional isotropic fallback H_out=None (block-diagonal identity)
  - 2D intra-tile CurveTQ curvature weighting (row_curv * col_curv * scale^2)
  - Both 'qtip' and 'htr' tail-biting seams and optional fixed-path scale_refit.

Lineage / attribution:
  The two-sided reverse-Cholesky wavefront LDLQ formulation (U^T U = H^{-1} on
  both input and output sides with anti-diagonal tile wavefronts) is adapted from
  FITQ (Morrowmake/fitq, Apache-2.0) to HTR's 16x16 Hadamard-rotated trellis
  codec and HTR-W1 wire format.
"""

from contextlib import contextmanager
import torch

from . import encode, wire


@contextmanager
def _no_tf32():
    """Disable TF32 during Hessian/Cholesky linear algebra when CUDA is present."""
    if not torch.cuda.is_available():
        yield
        return
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def prep_H_norm(H, damp=0.01):
    """Symmetrize, handle dead channels, normalize by mean diagonal, and damp in FP64.

    Args:
        H: Square PSD matrix [d, d].
        damp: Relative diagonal damping added after mean-diagonal normalization.

    Returns:
        (H_d, dead, scale):
            H_d: Normalized damped SPD matrix in float64 [d, d].
            dead: Boolean mask [d] where original diagonal <= 0.
            scale: Scalar float mean diagonal used for normalization.
    """
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"H must be square 2D, got shape {tuple(H.shape)}")
    if damp < 0:
        raise ValueError(f"damp must be non-negative, got {damp}")
    H_d = 0.5 * (H.double() + H.double().T)
    dead = torch.diag(H_d) <= 0
    if dead.any():
        H_d = H_d.clone()
        H_d[dead, :] = 0.0
        H_d[:, dead] = 0.0
        H_d[dead, dead] = 1.0
    scale = float(torch.diag(H_d).mean().clamp_min(1e-12).item())
    H_d = H_d / scale
    if damp > 0.0:
        H_d = H_d + float(damp) * torch.eye(H_d.shape[0], device=H_d.device, dtype=torch.float64)
    return H_d, dead, scale


def prep_H_blockdiag_norm(Hb, damp=0.01):
    """Batched prep_H_norm for block-diagonal PSD matrices [nb, blk, blk].

    Normalizes globally by the mean diagonal across all blocks so relative block
    importance (inter-128-block weighting) is preserved accurately.
    """
    if Hb.ndim != 3 or Hb.shape[1] != Hb.shape[2]:
        raise ValueError(f"Hb must have shape [nb, blk, blk], got {tuple(Hb.shape)}")
    if damp < 0:
        raise ValueError(f"damp must be non-negative, got {damp}")
    nb, blk, _ = Hb.shape
    H_d = 0.5 * (Hb.double() + Hb.double().transpose(1, 2))
    diag = H_d.diagonal(dim1=1, dim2=2)  # [nb, blk]
    dead = diag <= 0
    if dead.any():
        H_d = H_d.clone()
        for b in range(nb):
            db = dead[b]
            if db.any():
                H_d[b, db, :] = 0.0
                H_d[b, :, db] = 0.0
                H_d[b, db, db] = 1.0
        diag = H_d.diagonal(dim1=1, dim2=2)
    scale = float(diag.mean().clamp_min(1e-12).item())
    H_d = H_d / scale
    if damp > 0.0:
        eye = torch.eye(blk, device=H_d.device, dtype=torch.float64)
        H_d = H_d + float(damp) * eye.unsqueeze(0)
    return H_d, dead.reshape(-1), scale


def rev_cholesky_inv_upper(H_d):
    """Compute upper-triangular U [d, d] (float32) such that U^T @ U = H_d^{-1}.

    Uses reverse-permuted Cholesky with an FP64 eigendecomposition SPD guard.
    """
    n = H_d.shape[0]
    Hp = H_d.double().flip(0, 1).contiguous()
    try:
        L = torch.linalg.cholesky(Hp)
    except RuntimeError:
        evals, evecs = torch.linalg.eigh(Hp)
        floor = 1e-6 * evals.max().clamp_min(1e-12)
        evals = evals.clamp_min(floor)
        L = torch.linalg.cholesky((evecs * evals) @ evecs.T)
    eye = torch.eye(n, device=H_d.device, dtype=torch.float64)
    Linv = torch.linalg.solve_triangular(L, eye, upper=False)
    U = Linv.flip(0, 1).contiguous()
    return U.float()


def rev_cholesky_inv_upper_blockdiag(Hb_d):
    """Batched reverse-Cholesky upper-triangular U [nb, blk, blk] (float32) with U_b^T U_b = Hb_d[b]^{-1}."""
    nb, blk, _ = Hb_d.shape
    Hp = Hb_d.double().flip(1, 2).contiguous()
    try:
        L = torch.linalg.cholesky(Hp)
    except RuntimeError:
        L = torch.empty_like(Hp)
        for b in range(nb):
            try:
                L[b] = torch.linalg.cholesky(Hp[b])
            except RuntimeError:
                evals, evecs = torch.linalg.eigh(Hp[b])
                floor = 1e-6 * evals.max().clamp_min(1e-12)
                evals = evals.clamp_min(floor)
                L[b] = torch.linalg.cholesky((evecs * evals) @ evecs.T)
    eye = torch.eye(blk, device=Hb_d.device, dtype=torch.float64).unsqueeze(0).expand(nb, blk, blk).contiguous()
    Linv = torch.linalg.solve_triangular(L, eye, upper=False)
    U = Linv.flip(1, 2).contiguous()
    return U.float()


def rotate_H_out(H_out, sv, m):
    """Rotate H_out into HTR's output Hadamard basis: H128 @ diag(sv) @ H_out @ diag(sv) @ H128^T.

    Accepts:
      - None: returns block-diagonal identity [m // 128, 128, 128]
      - 1D [m]: diagonal Fisher -> promoted to rotated block-diagonal [m // 128, 128, 128]
      - 3D [m // 128, 128, 128]: block-diagonal Fisher -> rotated in-block [m // 128, 128, 128]
      - 2D [m, m]: dense Fisher -> rotated dense [m, m]
    """
    dev = sv.device
    nb128 = m // 128
    if H_out is None:
        return torch.eye(128, device=dev, dtype=torch.float32).unsqueeze(0).expand(nb128, 128, 128).contiguous()

    H_out = H_out.to(device=dev, dtype=torch.float32)
    had = wire.hadamard(128, dev)

    if H_out.ndim == 1:
        if H_out.shape[0] != m:
            raise ValueError(f"1D H_out length {H_out.shape[0]} != m={m}")
        # sv^2 == 1, so diag(sv) @ diag(h) @ diag(sv) = diag(h).
        # H128 @ diag(h_b) @ H128^T = (H128 * h_b[None, :]) @ H128^T.
        hb = H_out.reshape(nb128, 128)
        return torch.einsum("ij,bj,kj->bik", had, hb, had).contiguous()

    if H_out.ndim == 3:
        if tuple(H_out.shape) != (nb128, 128, 128):
            raise ValueError(f"3D H_out shape {tuple(H_out.shape)} != ({nb128}, 128, 128)")
        sv_b = sv.reshape(nb128, 128)
        Hs = H_out * sv_b[:, :, None] * sv_b[:, None, :]
        # had @ Hs @ had.T for each 128-block
        return torch.matmul(torch.matmul(had.unsqueeze(0), Hs), had.T.unsqueeze(0)).contiguous()

    if H_out.ndim == 2:
        if tuple(H_out.shape) != (m, m):
            raise ValueError(f"2D H_out shape {tuple(H_out.shape)} != ({m}, {m})")
        Ho = encode.blk_had_cols(H_out * sv[:, None] * sv[None, :])
        Ho = encode.blk_had_cols(Ho.T.contiguous()).T.contiguous()
        return Ho

    raise ValueError(f"Unsupported H_out ndim={H_out.ndim}; expected 1D, 2D, 3D, or None")


def _apply_H_out_left(H_out, M):
    """Compute H_out @ M in FP64 for dense [m, m], block-diagonal [m//128, 128, 128], or 1D [m] H_out."""
    Md = M.double()
    if H_out is None:
        return Md
    if H_out.ndim == 1:
        return H_out.double().to(Md.device)[:, None] * Md
    if H_out.ndim == 2:
        return H_out.double().to(Md.device) @ Md
    if H_out.ndim == 3:
        nb, blk, _ = H_out.shape
        n = Md.shape[1]
        return torch.bmm(H_out.double().to(Md.device), Md.reshape(nb, blk, n)).reshape(nb * blk, n)
    raise ValueError(f"Unsupported H_out ndim={H_out.ndim}")


@torch.no_grad()
def rel_proxy_2s(W, What, H_in, H_out=None):
    """Exact normalized Kronecker-Fisher proxy: tr(H_out dW H_in dW^T) / tr(H_out W H_in W^T)."""
    with _no_tf32():
        Wd = W.double()
        dW = (W - What).double()
        Hi = H_in.double().to(Wd.device)
        num = float((_apply_H_out_left(H_out, dW) * (dW @ Hi)).sum().item())
        den = float((_apply_H_out_left(H_out, Wd) * (Wd @ Hi)).sum().item())
        return num / max(den, 1e-30)


@torch.no_grad()
def encode_twosided_group(
    jobs,
    K,
    seed=1234,
    shared_su=True,
    damp_in=0.01,
    damp_out=0.01,
    max_batch=1024,
    log=None,
    *,
    scale_refit=False,
    refit_row_batch=128,
    seam="qtip",
    curv2d=True,
    generator="rdna24",
):
    """Encode jobs sharing input width n using two-sided Kronecker-Fisher wavefront BlockLDLQ.

    Each job dict must contain:
      - 'W': weight matrix [m, n] (m % 128 == 0, n % 128 == 0)
      - 'H': input Hessian / Gram [n, n]
      - 'H_out' (optional): output Fisher [m, m], block-diagonal [m // 128, 128, 128],
        1D diagonal [m], or None (isotropic identity).

    Returns a list of HTR-W1 dicts with keys:
      qweight, scales, su, sv, What, Q, loss_2s, loss_1s, rel_proxy_2s, rel_proxy_1s
      (plus scale_refit stats when scale_refit=True).
    """
    if not isinstance(scale_refit, bool):
        raise TypeError("scale_refit must be a bool")
    if not jobs:
        raise ValueError("jobs must be non-empty")

    vit = encode._seam_viterbi(encode.VITERBI or encode._viterbi_ref, seam)
    n = jobs[0]["W"].shape[1]
    assert n % 128 == 0, f"n must be multiple of 128, got {n}"
    C = n // 16
    dev = jobs[0]["W"].device
    cb = wire.codebook_f32(dev, generator=generator)
    eye16 = torch.eye(16, device=dev, dtype=torch.float32)

    P = []
    with _no_tf32():
        for ji, jb in enumerate(jobs):
            W = jb["W"].float()
            H_in = jb["H"].float().to(W.device)
            H_out = jb.get("H_out", None)
            m = W.shape[0]
            assert m % 128 == 0 and W.shape[1] == n, f"bad shape {tuple(W.shape)} for n={n}"
            R = m // 16

            su, sv = encode.make_signs(n, m, seed, ji, shared_su)
            su, sv = su.to(W.device), sv.to(W.device)

            # Rotate W and H_in into HTR's 128-Hadamard basis
            Wt = encode.blk_had_cols(W * sv[:, None] * su[None, :])
            Wt = encode.blk_had_cols(Wt.T.contiguous()).T.contiguous()

            Hi_rot = encode.blk_had_cols(H_in * su[:, None] * su[None, :])
            Hi_rot = encode.blk_had_cols(Hi_rot.T.contiguous()).T.contiguous()
            Hi_d, dead_in, _ = prep_H_norm(Hi_rot, damp_in)
            if dead_in.any():
                Wt = Wt.clone()
                Wt[:, dead_in] = 0.0

            Ui = rev_cholesky_inv_upper(Hi_d)  # [n, n] upper-triangular fp32
            Uib = Ui.view(C, 16, C, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            Uibinv = torch.linalg.solve_triangular(Uib, eye16.expand_as(Uib).contiguous(), upper=True)
            col_curv = Uibinv.diagonal(dim1=1, dim2=2).pow(2).clamp(min=1e-12)  # [C, 16]

            # Rotate and factor H_out (dense [m, m] or block-diagonal [m//128, 128, 128])
            Ho_rot = rotate_H_out(H_out, sv, m)
            is_bdiag = Ho_rot.ndim == 3
            if is_bdiag:
                Ho_d, _, _ = prep_H_blockdiag_norm(Ho_rot, damp_out)
                Uo = rev_cholesky_inv_upper_blockdiag(Ho_d)  # [nb128, 128, 128]
                # Extract 16x16 diagonal blocks of each 128x128 upper-triangular block: [nb128, 8, 16, 16] -> [R, 16, 16]
                nb128 = m // 128
                Uob = (
                    Uo.view(nb128, 8, 16, 8, 16)
                    .diagonal(dim1=1, dim2=3)
                    .permute(0, 3, 1, 2)
                    .reshape(R, 16, 16)
                    .contiguous()
                )
            else:
                Ho_d, _, _ = prep_H_norm(Ho_rot, damp_out)
                Uo = rev_cholesky_inv_upper(Ho_d)  # [m, m] upper-triangular fp32
                Uob = Uo.view(R, 16, R, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()

            Uobinv_T = (
                torch.linalg.solve_triangular(Uob, eye16.expand_as(Uob).contiguous(), upper=True)
                .transpose(1, 2)
                .contiguous()
            )
            row_curv = Uobinv_T.diagonal(dim1=1, dim2=2).pow(2).clamp(min=1e-12)  # [R, 16]

            rs = Wt.pow(2).mean(dim=1).sqrt().half().float().clamp(min=1e-8)

            P.append(
                dict(
                    Wt=Wt.float(),
                    rs=rs,
                    Ui=Ui,
                    Uibinv=Uibinv,
                    Uo=Uo,
                    Uobinv_T=Uobinv_T,
                    is_bdiag=is_bdiag,
                    col_curv=col_curv,
                    row_curv=row_curv,
                    Hi_d=Hi_d,
                    Ho_d=Ho_d,
                    su=su,
                    sv=sv,
                    R=R,
                    m=m,
                    Q=torch.zeros_like(Wt, dtype=torch.float32),
                    Gm=torch.zeros_like(Wt, dtype=torch.float32),
                    S=torch.zeros((R, C, 256), dtype=torch.int64, device=W.device),
                )
            )

        max_waves = max(p["R"] + C - 1 for p in P)

        for s in range(max_waves):
            x_list, w_list, meta_s = [], [], []
            for p in P:
                R = p["R"]
                if s >= R + C - 1:
                    continue
                r0 = max(0, s - (C - 1))
                r1 = min(R - 1, s)
                T = r1 - r0 + 1
                X_tiles = torch.empty((T, 16, 16), device=dev, dtype=torch.float32)
                W_tiles = torch.empty((T, 16, 16), device=dev, dtype=torch.float32)
                rs_tiles = torch.empty((T, 16, 1), device=dev, dtype=torch.float32)

                Uo = p["Uo"]
                Gm = p["Gm"]
                Wt = p["Wt"]
                rs = p["rs"]
                is_bdiag = p["is_bdiag"]

                for ti, r in enumerate(range(r0, r1 + 1)):
                    c = s - r
                    cs = c * 16
                    ce = cs + 16
                    rs0 = r * 16
                    rs1 = rs0 + 16
                    if is_bdiag:
                        blk = r >> 3
                        rl = r & 7
                        k_local = (rl + 1) * 16
                        b_off = blk * 128
                        F_rc = Uo[blk, :k_local, rl * 16 : k_local].T @ Gm[b_off : b_off + k_local, cs:ce]
                    else:
                        F_rc = Uo[:rs1, rs0:rs1].T @ Gm[:rs1, cs:ce]
                    X_tiles[ti] = Wt[rs0:rs1, cs:ce] - F_rc
                    rs_r = rs[rs0:rs1]
                    rs_tiles[ti, :, 0] = rs_r
                    if curv2d:
                        W_tiles[ti] = (rs_r[:, None] ** 2) * p["row_curv"][r][:, None] * p["col_curv"][c][None, :]
                    else:
                        W_tiles[ti] = (rs_r[:, None] ** 2).expand(16, 16)

                x_list.append((X_tiles / rs_tiles).reshape(T, 256))
                w_list.append(W_tiles.reshape(T, 256))
                meta_s.append((p, r0, r1, T, X_tiles, rs_tiles))

            X_all = torch.cat(x_list, dim=0).contiguous()
            Wg_all = torch.cat(w_list, dim=0).contiguous()
            Wg_all = Wg_all / Wg_all.mean(dim=1, keepdim=True).clamp_min(1e-30)

            ST_all = torch.empty(X_all.shape, dtype=torch.int64, device=dev)
            for b0 in range(0, X_all.shape[0], max_batch):
                ST_all[b0 : b0 + max_batch] = vit(
                    X_all[b0 : b0 + max_batch].contiguous(),
                    Wg_all[b0 : b0 + max_batch].contiguous(),
                    cb,
                    K,
                )

            off = 0
            for p, r0, r1, T, X_tiles, rs_tiles in meta_s:
                ST = ST_all[off : off + T]
                off += T
                Q_tiles = cb[ST].reshape(T, 16, 16) * rs_tiles
                err = X_tiles - Q_tiles

                r_idx = torch.arange(r0, r1 + 1, device=dev)
                c_idx = s - r_idx
                E = torch.bmm(torch.bmm(p["Uobinv_T"][r_idx], err), p["Uibinv"][c_idx])

                last_wave = p["R"] + C - 2
                for ti, r in enumerate(range(r0, r1 + 1)):
                    c = s - r
                    p["Q"][r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16] = Q_tiles[ti]
                    p["S"][r, c] = ST[ti]
                    if s < last_wave:
                        p["Gm"][r * 16 : (r + 1) * 16, c * 16 :] += E[ti] @ p["Ui"][c * 16 : (c + 1) * 16, c * 16 :]

            if log and (s % 64 == 0):
                log(f"  wavefront {s}/{max_waves}")

    outs = []
    with _no_tf32():
        for p in P:
            R = p["R"]
            qw = wire.pack_states(p["S"].reshape(-1, 256), K).reshape(R, C, wire.words_per_tile(K))
            W_rec = wire.blk_had_cols_T(p["Q"].T.contiguous()).T
            W_rec = wire.blk_had_cols_T(W_rec.contiguous())
            What = (W_rec * p["sv"][:, None] * p["su"][None, :]).contiguous()

            dQ = (p["Wt"] - p["Q"]).double()
            Wt_d = p["Wt"].double()
            Hi_d = p["Hi_d"]
            Ho_d = p["Ho_d"]
            loss_2s = float((_apply_H_out_left(Ho_d, dQ) * (dQ @ Hi_d)).sum().item())
            den_2s = float((_apply_H_out_left(Ho_d, Wt_d) * (Wt_d @ Hi_d)).sum().item())
            loss_1s = float((dQ * (dQ @ Hi_d)).sum().item())
            den_1s = float((Wt_d * (Wt_d @ Hi_d)).sum().item())

            outs.append(
                dict(
                    qweight=qw.cpu(),
                    scales=p["rs"].half().cpu(),
                    su=wire.pack_signs(p["su"]).cpu(),
                    sv=wire.pack_signs(p["sv"]).cpu(),
                    What=What,
                    Q=p["Q"],
                    loss_2s=loss_2s,
                    loss_1s=loss_1s,
                    rel_proxy_2s=loss_2s / max(den_2s, 1e-30),
                    rel_proxy_1s=loss_1s / max(den_1s, 1e-30),
                )
            )

    if scale_refit:
        from .scale_refit import refit_packed

        P.clear()
        for i, jb in enumerate(jobs):
            outs[i] = refit_packed(jb["W"], jb["H"], outs[i], damp=damp_in, row_batch=refit_row_batch, generator=generator)

    return outs
