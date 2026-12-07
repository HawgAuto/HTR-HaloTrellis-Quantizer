#!/usr/bin/env python3
"""
Standalone HTR-XDNA SO4-K5.0 (5.000 BPW, L=11, K_shift=8, V=2, T=64) Codec & Verifier.

Hardware-aligned design for AMD XDNA2 / AIE2P NPUs:
  - 2 weights/step (V=2), 8 shift bits/step (100% byte-aligned!), 2 sign bits/step -> 10 bits / 2 weights = 5.000 BPW
  - T=64 circular QTIP rings -> 64B state vector fits in 1x aie2p.vec512 (single-cycle vshift ring!)
  - 2 rings per kb block (256 weights) = 128B states + 32B signs = 160B
  - 2 kb blocks per kp pair (512 weights) = 256B states + 64B signs = 320B (5x 64B vector loads!)
  - 64x64 K-tile = 2560B (40x 64B cache lines), burst_kt in {4, 3, 2, 1} (<= 10,240B/burst)
  - 16 KiB bank-duplicated vldb.4x32 LUT ([2048, 2] padded to [2048, 4] -> identical 16 KiB LUT footprint)

Locked ERNIE-5.5 v4 Numerics Guards enforced in encode_matrix_so4_k5_gpu:
  - allow_tf32 = False everywhere
  - FP64 cholesky_ex -> automatic FP64 eigh PSD floor guard in norm_psd
  - Smooth low-count tail-expert GPTAQ damping guard (n_tokens < 256)
  - Both-side RHT-128 + 16-col Block-LDLQ + CurveTQ + QTIP seam + FP32 scale_refit
"""
from __future__ import annotations

import ctypes
import math
import os
import pathlib
import shutil
import subprocess
import time
from typing import Optional

import numpy as np

try:
    import torch
except ImportError:
    torch = None

L_BITS_K5 = 11
K_SHIFT_K5 = 8
V_DIM_K5 = 2
T_RING_K5 = 64
S_STATES_K5 = 1 << L_BITS_K5  # 2048
S_CB_K5 = 32.0                # Power-of-2 codebook scale (int8 [0..127] -> [0..3.96875 sigma])

_K5_LIB: Optional[ctypes.CDLL] = None
_H128_NP: Optional[np.ndarray] = None
_H128_GPU_CACHE: dict = {}


def pick_burst_kt_k5(q: int) -> int:
    for c in (4, 3, 2, 1):
        if q % c == 0:
            return c
    return 1


def load_k5_c_lib(so_path: Optional[str] = None) -> ctypes.CDLL:
    """Load or JIT-compile libhtr_so4_k5.so from htr_so4_k5.c in the same directory."""
    global _K5_LIB
    if _K5_LIB is not None and so_path is None:
        return _K5_LIB

    import hashlib
    here = pathlib.Path(__file__).resolve().parent
    csrc = here / "csrc" / "htr_so4_k5.c"
    if not csrc.exists():
        csrc = here / "htr_so4_k5.c"
    if so_path:
        target_so = pathlib.Path(so_path)
    else:
        digest = hashlib.sha256(csrc.read_bytes()).hexdigest()[:12]
        cache_dir = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "htr"
        cache_dir.mkdir(parents=True, exist_ok=True)
        target_so = cache_dir / f"libhtr_so4_k5_{digest}.so" 

    need_build = (not target_so.exists()) or (csrc.exists() and csrc.stat().st_mtime > target_so.stat().st_mtime)
    if need_build:
        gcc = shutil.which("gcc") or shutil.which("cc")
        if not gcc:
            raise RuntimeError("gcc not found; cannot build libhtr_so4_k5.so")
        tmp_so = target_so.with_suffix(".so.tmp")
        cmd = [gcc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(csrc), "-o", str(tmp_so), "-lm"]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, target_so)

    lib = ctypes.CDLL(str(target_so))
    lib.viterbi_k5_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.ldlq_fb_update_16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.pack_so4_k5_unified_c.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.wsum_k5_unified_c.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
    ]
    if so_path is None:
        _K5_LIB = lib
    return lib


def get_h128_np() -> np.ndarray:
    global _H128_NP
    if _H128_NP is None:
        H = np.array([[1.0]], dtype=np.float64)
        for _ in range(7):
            H = np.block([[H, H], [H, -H]])
        H /= np.sqrt(128.0)
        _H128_NP = np.ascontiguousarray(H, dtype=np.float32)
    return _H128_NP


def blk_had_cols_np(X: np.ndarray) -> np.ndarray:
    N, K = X.shape
    H = get_h128_np().astype(X.dtype, copy=False)
    return (X.reshape(N, K // 128, 128) @ H).reshape(N, K)


def blk_had_rows_np(X: np.ndarray) -> np.ndarray:
    N, K = X.shape
    H = get_h128_np().astype(X.dtype, copy=False)
    return (H @ X.reshape(N // 128, 128, K)).reshape(N, K)


# ---------- Reference NumPy Viterbi (bit-exact with C AVX-512 impl) ----------
def viterbi_k5_batch_numpy(target: np.ndarray, w: np.ndarray, cb_f32: np.ndarray, seam_qtip: int = 1) -> np.ndarray:
    """Reference NumPy Viterbi for L=11, K=8, V=2."""
    B, T, V = target.shape
    assert V == 2 and cb_f32.shape == (S_STATES_K5, 2)
    states = np.empty((B, T), dtype=np.int32)
    cb = cb_f32.astype(np.float32)
    for b in range(B):
        xb = target[b]
        wb = w[b]
        bps = np.empty((T - 1, 8), dtype=np.int32)
        cost_a = np.empty(S_STATES_K5, dtype=np.float32)
        for p in range(2):
            roll = (T // 2) if (p == 0 and seam_qtip) else 0
            j0 = -1
            if p == 1:
                best_s = int(np.argmin(cost_a))
                if seam_qtip:
                    s = best_s
                    for t in range(T - 1, T // 2, -1):
                        low = s >> 8
                        top = int(bps[t - 1, low])
                        s = (top << 3) | low
                    j0 = s >> 8
                else:
                    j0 = best_s & 7
            t0 = (0 - roll) % T
            dist0 = np.sum(wb[t0][None, :] * (xb[t0][None, :] - cb) ** 2, axis=1)
            if j0 < 0:
                cost_a[:] = dist0
            else:
                cost_a[:] = 1e30
                s0 = j0 << 8
                cost_a[s0 : s0 + 256] = dist0[s0 : s0 + 256]
            for t in range(1, T):
                ca_2d = cost_a.reshape(256, 8)
                arg = np.argmin(ca_2d, axis=0)
                min_low = ca_2d[arg, np.arange(8)]
                bps[t - 1] = arg
                tr = (t - roll) % T
                dist = np.sum(wb[tr][None, :] * (xb[tr][None, :] - cb) ** 2, axis=1)
                cost_a = dist + np.repeat(min_low, 256)
            if p == 1:
                cands = cost_a[(np.arange(256) << 3) | j0]
                s = (int(np.argmin(cands)) << 3) | j0
                states[b, T - 1] = s
                for t in range(T - 1, 0, -1):
                    low = s >> 8
                    top = int(bps[t - 1, low])
                    s = (top << 3) | low
                    states[b, t - 1] = s
    return states


def run_so4_k5_viterbi(
    x: np.ndarray,
    w: np.ndarray,
    cb_f32: np.ndarray,
    seam_qtip: int = 1,
    use_c: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run SO4-K5.0 Viterbi on x, w [B, T, 2] -> (rec [B, T, 2], states [B, T], neg [B, T, 2])."""
    B, T, V = x.shape
    assert V == 2 and T <= 64
    neg = x < 0.0
    target = np.ascontiguousarray(np.abs(x), dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    cb_c = np.ascontiguousarray(cb_f32, dtype=np.float32)
    if use_c:
        lib = load_k5_c_lib()
        states = np.empty((B, T), dtype=np.int32)
        lib.viterbi_k5_batch(
            target.ctypes.data, w_c.ctypes.data, cb_c.ctypes.data,
            B, T, int(seam_qtip), states.ctypes.data,
        )
    else:
        states = viterbi_k5_batch_numpy(target, w_c, cb_c, seam_qtip=int(seam_qtip))
    rec = cb_f32[states]
    rec = np.where(neg, -rec, rec)
    return rec, states, neg


# ---------- LUT Builders & Codebook Training ----------
def build_k5_vldb4x32_lut(cb_i8: np.ndarray) -> np.ndarray:
    """
    Pack [2048, 2] int8 unsigned codebook into 16,384 B AIE2P vldb.4x32 duplicated-bank LUT.
    Each 32-bit slot holds [m0, m1, 0, 0] -> identical 16 KiB hardware footprint as SO4-3.00!
    """
    assert cb_i8.shape == (S_STATES_K5, 2) and cb_i8.dtype == np.int8
    cb_pad4 = np.zeros((S_STATES_K5, 4), dtype=np.int8)
    cb_pad4[:, 0:2] = cb_i8
    lut = np.zeros((S_STATES_K5 // 8, 2, 8, 4), dtype=np.int8)
    blocks = cb_pad4.reshape(S_STATES_K5 // 8, 8, 4)
    lut[:, 0] = blocks
    lut[:, 1] = blocks
    return np.ascontiguousarray(lut.reshape(-1))


def cb_i8_to_u16(cb_i8: np.ndarray) -> np.ndarray:
    """View [2048, 2] int8 codebook as contiguous [2048] uint16 for wsum_k5_unified_c."""
    assert cb_i8.shape == (S_STATES_K5, 2) and cb_i8.dtype == np.int8
    return np.ascontiguousarray(cb_i8.view(np.uint16).reshape(S_STATES_K5))


def train_or_load_k5_codebook(
    cb_path: Optional[str] = None,
    n_iters: int = 26,
    batch: int = 6144,
    s_cb: float = S_CB_K5,
    seed: int = 20261205,
) -> tuple[np.ndarray, dict]:
    """Load an existing [2048, 2] int8 K5 codebook or train one via deterministic Viterbi-EM."""
    if cb_path and os.path.exists(cb_path):
        cb_i8 = np.load(cb_path)
        if cb_i8.shape != (S_STATES_K5, 2) or cb_i8.dtype != np.int8:
            raise ValueError(f"Expected {(S_STATES_K5, 2)} int8, got {cb_i8.shape} {cb_i8.dtype}")
        return cb_i8, {"loaded": True, "s_cb": s_cb}

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    # Initialize from half-normal samples with good coverage across [0..3.8 sigma]
    cb = np.abs(rng.standard_normal((S_STATES_K5, 2)).astype(np.float32))
    x_tr = np.abs(rng.standard_normal((batch, T_RING_K5, 2)).astype(np.float32))
    w_tr = np.ones_like(x_tr)

    for it in range(n_iters):
        _, states, _ = run_so4_k5_viterbi(x_tr, w_tr, cb, seam_qtip=(1 if it >= 10 else 0), use_c=True)
        st_flat = states.reshape(-1)
        x_flat = x_tr.reshape(-1, 2)
        counts = np.bincount(st_flat, minlength=S_STATES_K5).astype(np.float32)
        sums = np.zeros((S_STATES_K5, 2), dtype=np.float32)
        np.add.at(sums, st_flat, x_flat)
        alive = counts > 0
        cb[alive] = sums[alive] / counts[alive, None]
        # Re-seed any dead states near highest-count states with tiny jitter
        dead = ~alive
        if dead.any():
            n_dead = int(dead.sum())
            donors = np.argsort(counts)[-max(n_dead, 16):]
            pick = rng.choice(donors, size=n_dead, replace=True)
            cb[dead] = np.clip(cb[pick] + rng.normal(0.0, 0.03, size=(n_dead, 2)).astype(np.float32), 0.0, 127.0 / s_cb)

    cb_i8 = np.clip(np.round(cb * s_cb), 0, 127).astype(np.int8)
    cb_f = cb_i8.astype(np.float32) / float(s_cb)

    # Evaluate on held-out signed N(0, 1) Gaussian
    x_val = rng.standard_normal((4096, T_RING_K5, 2)).astype(np.float32)
    rec_v, st_v, _ = run_so4_k5_viterbi(x_val, np.ones_like(x_val), cb_f, seam_qtip=1, use_c=True)
    mse_i8 = float(np.mean((x_val - rec_v) ** 2))
    sqnr_i8 = -10.0 * math.log10(mse_i8)

    rec_f, _, _ = run_so4_k5_viterbi(x_val, np.ones_like(x_val), cb, seam_qtip=1, use_c=True)
    mse_fp = float(np.mean((x_val - rec_f) ** 2))
    sqnr_fp = -10.0 * math.log10(mse_fp)

    used_states = int(len(np.unique(st_v)))
    dt = time.perf_counter() - t0
    stats = {
        "loaded": False,
        "s_cb": float(s_cb),
        "train_sec": round(dt, 2),
        "mse_i8": mse_i8,
        "sqnr_i8_db": round(sqnr_i8, 3),
        "mse_fp": mse_fp,
        "sqnr_fp_db": round(sqnr_fp, 3),
        "used_states": used_states,
        "cb_max_i8": int(cb_i8.max()),
    }
    if cb_path:
        parent = os.path.dirname(os.path.abspath(cb_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.save(cb_path, cb_i8)
    return cb_i8, stats


# ---------- Exact Unified Slab Decoders (CPU NumPy + GPU PyTorch) ----------
def decode_so4_k5_codes_np(
    slab_u8: np.ndarray,
    cb_i8: np.ndarray,
    N: int,
    K: int,
) -> np.ndarray:
    """Decode unified AIE2P SO4-K5.0 slab -> exact signed int8 weight matrix Q_i8 [N, K]."""
    assert N % 512 == 0 and K % 256 == 0
    n_passes = N // 512
    k_tiles = K // 64
    q = k_tiles // 4
    burst_kt = pick_burst_kt_k5(q)
    n_bursts = q // burst_kt

    s = np.ascontiguousarray(slab_u8, dtype=np.uint8)
    s = s.reshape(8, n_passes, n_bursts, 4, burst_kt, 2, 4, 320)
    # Permute to [np, col, nh, r, bg, bkt, kp, 320] -> [N/32, K/16, 320]
    s = s.transpose(1, 0, 5, 3, 2, 4, 6, 7).reshape(N // 32, K // 16, 320)

    # Extract 2 kb blocks per kp, each has 2 rings of 64 bytes -> [N/32, K/8, 2, 64]
    b_pair = np.stack([s[:, :, 0:128], s[:, :, 128:256]], axis=2).reshape(N // 32, K // 8, 2, 64)
    sgn_pair = np.stack([s[:, :, 256:288], s[:, :, 288:320]], axis=2).reshape(N // 32, K // 8, 32)

    b_prev = np.roll(b_pair, 1, axis=-1)
    st = ((b_prev.astype(np.int32) & 7) << 8) | b_pair.astype(np.int32)
    # mags: [N/32, K/8, 2, 64, 2] -> reshape to [N/32, K/8, 4 (ns), 8 (k8), 8 (n8)]
    mags = cb_i8[st].reshape(N // 32, K // 8, 4, 8, 8).astype(np.int16)

    shifts = np.arange(8, dtype=np.uint8)
    bits = ((sgn_pair[..., None] >> shifts) & 1).reshape(N // 32, K // 8, 4, 8, 8)
    signed = np.where(bits == 1, -mags, mags).astype(np.int8)
    # Transpose (k8, n8) -> (n8, k8), then [n32, ns, n8, kb, k8] -> [N, K]
    Q_i8 = signed.transpose(0, 2, 4, 1, 3).reshape(N, K)
    return np.ascontiguousarray(Q_i8)


def decode_so4_k5_unified_slab_np(
    slab_u8: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    rs: np.ndarray,
    cb_i8: np.ndarray,
    N: int,
    K: int,
    s_cb: float = S_CB_K5,
) -> np.ndarray:
    """Bit-exact CPU NumPy decoder for unified AIE2P SO4-K5.0 slab -> float32 [N, K]."""
    Q_i8 = decode_so4_k5_codes_np(slab_u8, cb_i8, N, K)
    Q_rec = (Q_i8.astype(np.float32) / float(s_cb)) * rs.astype(np.float32)[:, None]
    Q_rec = blk_had_cols_np(blk_had_rows_np(Q_rec))
    return Q_rec * sv.astype(np.float32)[:, None] * su.astype(np.float32)[None, :]


def _get_h128_gpu(device, dtype):
    key = (str(device), dtype)
    if key not in _H128_GPU_CACHE:
        H = np.array([[1.0]], dtype=np.float64)
        for _ in range(7):
            H = np.block([[H, H], [H, -H]])
        H /= np.sqrt(128.0)
        _H128_GPU_CACHE[key] = torch.from_numpy(H).to(device=device, dtype=dtype).contiguous()
    return _H128_GPU_CACHE[key]


def blk_had_cols_gpu(X):
    N, K = X.shape
    H = _get_h128_gpu(X.device, X.dtype)
    return torch.matmul(X.view(N, K // 128, 128), H).reshape(N, K)


def blk_had_rows_gpu(X):
    N, K = X.shape
    H = _get_h128_gpu(X.device, X.dtype)
    return torch.matmul(H, X.view(N // 128, 128, K)).reshape(N, K)


def decode_so4_k5_unified_slab_gpu(
    slab_u8: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    rs: np.ndarray,
    cb_f32_gpu,
    N: int,
    K: int,
    device="cuda:0",
    out_dtype=None,
):
    """Bit-exact zero-loop GPU decoder for unified AIE2P SO4-K5.0 slab -> [N, K]."""
    assert torch is not None
    if out_dtype is None:
        out_dtype = torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    n_passes = N // 512
    k_tiles = K // 64
    q = k_tiles // 4
    burst_kt = pick_burst_kt_k5(q)
    n_bursts = q // burst_kt

    s = torch.from_numpy(np.ascontiguousarray(slab_u8)).to(device=device, dtype=torch.uint8)
    s = s.view(8, n_passes, n_bursts, 4, burst_kt, 2, 4, 320)
    s = s.permute(1, 0, 5, 3, 2, 4, 6, 7).contiguous().view(N // 32, K // 16, 320)

    b_pair = torch.stack([s[:, :, 0:128], s[:, :, 128:256]], dim=2).reshape(N // 32, K // 8, 2, 64)
    sgn_pair = torch.stack([s[:, :, 256:288], s[:, :, 288:320]], dim=2).reshape(N // 32, K // 8, 32)

    b_prev = torch.roll(b_pair, 1, dims=-1)
    st = ((b_prev.to(torch.int32) & 7) << 8) | b_pair.to(torch.int32)
    mags = cb_f32_gpu[st].view(N // 32, K // 8, 4, 8, 8)

    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    bits = ((sgn_pair.unsqueeze(-1) >> shifts) & 1).view(N // 32, K // 8, 4, 8, 8)
    signed = torch.where(bits == 1, -mags, mags).transpose(-2, -1)
    Q_rec = signed.permute(0, 2, 3, 1, 4).contiguous().view(N, K)

    rs_t = torch.from_numpy(np.ascontiguousarray(rs, dtype=np.float32)).to(device)
    su_t = torch.from_numpy(np.ascontiguousarray(su, dtype=np.float32)).to(device)
    sv_t = torch.from_numpy(np.ascontiguousarray(sv, dtype=np.float32)).to(device)

    Q_rec = Q_rec * rs_t[:, None]
    Q_rec = blk_had_cols_gpu(blk_had_rows_gpu(Q_rec))
    return (Q_rec * sv_t[:, None] * su_t[None, :]).to(out_dtype)


# ---------- CPU-only RTN / Identity-H Encoder (for zero-GPU verification & benchmarking) ----------
def encode_matrix_so4_k5_cpu(
    W_f32: np.ndarray,
    cb_i8: np.ndarray,
    seed: int = 12345,
    s_cb: float = S_CB_K5,
    verify_exact: bool = True,
) -> dict:
    """
    CPU-only identity-Hessian SO4-K5.0 encoder (RHT-128 + Viterbi + unified slab + wsum + FP32 scale_refit).
    Zero GPU usage; ideal for standalone verification and SQNR benchmarking while GPUs are busy.
    """
    N, K = W_f32.shape
    assert N % 512 == 0 and K % 256 == 0, f"Unaligned SO4-K5.0 shape {(N, K)}"
    lib = load_k5_c_lib()
    cb_f = cb_i8.astype(np.float32) / float(s_cb)
    cb_u16 = cb_i8_to_u16(cb_i8)

    rng = np.random.default_rng(seed)
    su_np = rng.choice([-1.0, 1.0], size=K).astype(np.float32)
    sv_np = rng.choice([-1.0, 1.0], size=N).astype(np.float32)

    Wt = blk_had_rows_np(blk_had_cols_np(W_f32.astype(np.float32) * sv_np[:, None] * su_np[None, :]))
    rs_np = np.sqrt(np.mean(Wt ** 2, axis=1) + 1e-12).astype(np.float32)

    nb16 = K // 16
    nb8 = K // 8
    n32 = N // 32
    Q = np.zeros_like(Wt)
    all_states = np.empty((nb8, n32, 2, 64), dtype=np.int32)
    all_negs = np.empty((nb8, n32, 2, 64, 2), dtype=np.uint8)
    rs_2 = rs_np.reshape(n32, 4, 8)[None, :, :, None, :]

    for k16 in range(nb16 - 1, -1, -1):
        sl = slice(16 * k16, 16 * k16 + 16)
        tgt = Wt[:, sl]
        # [n32, 4(ns), 8(n8), 2(k8_pair), 8(k8)] -> [2(k8_pair), n32, 4(ns), 8(k8), 8(n8)]
        tgt_2 = tgt.reshape(n32, 4, 8, 2, 8).transpose(3, 0, 1, 4, 2)
        # Flatten (4, 8, 8) = 256 weights -> (2 rings, 64 steps, 2 weights/step)
        x_norm = np.ascontiguousarray((tgt_2 / rs_2).reshape(2 * n32 * 2, 64, 2), dtype=np.float32)
        w_curv = np.ascontiguousarray(np.broadcast_to((rs_2 ** 2), tgt_2.shape).reshape(2 * n32 * 2, 64, 2), dtype=np.float32)
        w_curv /= float(np.mean(w_curv)) + 1e-12

        rec, states, negs = run_so4_k5_viterbi(x_norm, w_curv, cb_f, seam_qtip=1, use_c=True)
        st_2 = states.reshape(2, n32, 2, 64)
        ng_2 = negs.reshape(2, n32, 2, 64, 2).astype(np.uint8)
        all_states[2 * k16 + 0] = st_2[0]
        all_states[2 * k16 + 1] = st_2[1]
        all_negs[2 * k16 + 0] = ng_2[0]
        all_negs[2 * k16 + 1] = ng_2[1]

        q_2 = rec.reshape(2, n32, 4, 8, 8) * rs_2
        Q[:, sl] = q_2.transpose(1, 2, 4, 0, 3).reshape(N, 16)

    # Post-Viterbi FP32 row-scale refit (identity H: s_new = <C, Wt> / <C, C>)
    C_codes = Q.astype(np.float64) / np.maximum(rs_np.astype(np.float64), 1e-12)[:, None]
    curv = np.sum(C_codes * C_codes, axis=1)
    cross = np.sum(C_codes * Wt.astype(np.float64), axis=1)
    valid = (curv > 1e-15) & (cross > 0.0)
    rs_new = np.where(valid, np.maximum(cross / np.maximum(curv, 1e-15), 1e-8), rs_np.astype(np.float64)).astype(np.float32)
    rs_np = rs_new
    Q = (C_codes * rs_np.astype(np.float64)[:, None]).astype(np.float32)

    # Pack unified slab & compute wsum via C library
    slab = np.empty((N * K * 5) // 8, dtype=np.uint8)
    lib.pack_so4_k5_unified_c(all_states.ctypes.data, all_negs.ctypes.data, slab.ctypes.data, N, K)
    wsum = np.empty(N, dtype=np.int32)
    lib.wsum_k5_unified_c(slab.ctypes.data, cb_u16.ctypes.data, wsum.ctypes.data, N, K)

    What = blk_had_cols_np(blk_had_rows_np(Q)) * sv_np[:, None] * su_np[None, :]
    verr = 0.0
    wsum_err = 0
    if verify_exact:
        Q_i8_dec = decode_so4_k5_codes_np(slab, cb_i8, N, K)
        wsum_ref = Q_i8_dec.astype(np.int32).sum(axis=1)
        wsum_err = int(np.max(np.abs(wsum - wsum_ref)))
        if wsum_err != 0:
            raise AssertionError(f"SO4-K5.0 WSUM MISMATCH: max_int_err={wsum_err}")
        What_dec = decode_so4_k5_unified_slab_np(slab, su_np, sv_np, rs_np, cb_i8, N, K, s_cb=s_cb)
        verr = float(np.max(np.abs(What_dec - What)))
        if verr >= 1e-5:
            raise AssertionError(f"SO4-K5.0 SLAB DECODE MISMATCH: max_abs_err={verr:.2e}")

    rel_fro = float(np.linalg.norm(W_f32 - What) / max(float(np.linalg.norm(W_f32)), 1e-12))
    sqnr_db = -20.0 * math.log10(max(rel_fro, 1e-12))
    return {
        "slab": slab,
        "su": su_np,
        "sv": sv_np,
        "rs": rs_np,
        "wsum": wsum,
        "What": What,
        "rel_fro": rel_fro,
        "sqnr_db": sqnr_db,
        "verify_max_abs_err": verr,
        "wsum_max_int_err": wsum_err,
    }


# ---------- Full GPU Calibrated Encoder (Drop-in Parallel to so4_cuda_codec.encode_matrix_so4_gpu) ----------
def norm_psd_cholesky_fp64(H_f64, damp: float = 0.01):
    K = H_f64.shape[0]
    H = 0.5 * (H_f64 + H_f64.T)
    diag = torch.diagonal(H)
    dead = diag <= 0.0
    if dead.any():
        H = H.clone()
        H[dead, dead] = 1.0
        diag = torch.diagonal(H)
    mean_d = float(diag.mean().item())
    if not np.isfinite(mean_d) or mean_d <= 0.0:
        H = torch.eye(K, device=H_f64.device, dtype=torch.float64)
        return H, torch.ones(K, device=H_f64.device, dtype=torch.bool), True
    reg = damp * max(mean_d, 1e-12)
    idx = torch.arange(K, device=H.device)
    H = H.clone()
    H[idx, idx] += reg

    L, info = torch.linalg.cholesky_ex(H)
    if int(info.item()) == 0 and torch.isfinite(L).all():
        return L, dead, False

    evals, evecs = torch.linalg.eigh(H)
    evals = evals.clamp_min(max(reg * 0.1, 1e-12))
    H_psd = (evecs * evals.unsqueeze(0)) @ evecs.T
    H_psd = 0.5 * (H_psd + H_psd.T)
    H_psd[idx, idx] += max(reg * 0.05, 1e-12)
    L, info2 = torch.linalg.cholesky_ex(H_psd)
    if int(info2.item()) != 0 or not torch.isfinite(L).all():
        d_safe = torch.diagonal(H_psd).clamp_min(max(reg, 1e-8)).sqrt()
        L = torch.diag(d_safe)
    return L, dead, True


def apply_gptaq_shift_gpu(W_gpu_f32, H_hat_f64, cross_delta_f64, beta: float = 0.5, damp: float = 0.01):
    if beta == 0.0 or cross_delta_f64 is None:
        return W_gpu_f32, False
    L, dead, used_eigh = norm_psd_cholesky_fp64(H_hat_f64, damp=damp)
    cd = cross_delta_f64.clone()
    if dead.any():
        cd[:, dead] = 0.0
    B = torch.matmul(W_gpu_f32.double(), cd)
    Y = torch.linalg.solve_triangular(L, B.T, upper=False)
    X_T = torch.linalg.solve_triangular(L.T, Y, upper=True)
    W_eff = (W_gpu_f32.double() + float(beta) * X_T.T).float()
    if not torch.isfinite(W_eff).all():
        return W_gpu_f32, True
    return W_eff, used_eigh


def encode_matrix_so4_k5_gpu(
    W_gpu,
    H_hat_f64,
    cross_delta_f64,
    cb_f: np.ndarray,
    cb_u16: np.ndarray,
    seed: int,
    beta: float = 0.5,
    damp: float = 0.01,
    n_tokens: int = 10000,
    verify_cb_gpu=None,
) -> dict:
    """
    Full Locked v4 Calibrated HTR-XDNA SO4-K5.0 Encoder on GPU + AVX-512 C Viterbi.
    Drop-in twin of so4_cuda_codec.encode_matrix_so4_gpu for backbone matrices!
    """
    assert torch is not None
    with torch.no_grad():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = W_gpu.device
        N, K = W_gpu.shape
        assert N % 512 == 0 and K % 256 == 0, f"Unaligned SO4-K5.0 shape {(N, K)}"

        W_f32 = W_gpu.float()
        used_eigh = False

        if H_hat_f64 is None or n_tokens < 16:
            H_use = torch.eye(K, device=device, dtype=torch.float64)
            cd_use = None
            beta_eff = 0.0
            damp_eff = 0.01
        else:
            H_use = H_hat_f64.to(device=device, dtype=torch.float64)
            beta_eff = float(beta) * min(1.0, float(n_tokens) / 256.0)
            damp_eff = float(damp) if n_tokens >= 256 else float(damp) * max(1.0, 256.0 / max(n_tokens, 16))
            cd_use = cross_delta_f64.to(device=device, dtype=torch.float64) if (cross_delta_f64 is not None and beta_eff > 0.0) else None

        W_eff, e1 = apply_gptaq_shift_gpu(W_f32, H_use, cd_use, beta=beta_eff, damp=damp_eff)
        used_eigh = used_eigh or e1

        rng = np.random.default_rng(seed)
        su_np = rng.choice([-1.0, 1.0], size=K).astype(np.float32)
        sv_np = rng.choice([-1.0, 1.0], size=N).astype(np.float32)
        su_t = torch.from_numpy(su_np).to(device)
        sv_t = torch.from_numpy(sv_np).to(device)

        Wt_gpu = blk_had_rows_gpu(blk_had_cols_gpu(W_eff * sv_t[:, None] * su_t[None, :]))

        su_f64 = su_t.double()
        Ht_f64 = blk_had_rows_gpu(blk_had_cols_gpu(H_use * su_f64[:, None] * su_f64[None, :]))
        C_f64, dead, e2 = norm_psd_cholesky_fp64(Ht_f64, damp=damp_eff)
        used_eigh = used_eigh or e2
        if dead.any():
            Wt_gpu[:, dead] = 0.0

        nb16 = K // 16
        nb8 = K // 8
        C_f32 = C_f64.float()
        Cblk = torch.stack([C_f32[16 * k : 16 * k + 16, 16 * k : 16 * k + 16] for k in range(nb16)], dim=0)
        Binv = torch.linalg.inv(Cblk)
        Lb_gpu = torch.matmul(C_f32.view(K, nb16, 16).transpose(0, 1), Binv).transpose(0, 1).reshape(K, K)
        c_diag2_np = (torch.diagonal(Cblk, dim1=1, dim2=2).square().clamp_min(1e-12)).cpu().numpy().astype(np.float32)
        rs_np = torch.sqrt(Wt_gpu.square().mean(dim=1) + 1e-12).cpu().numpy().astype(np.float32)

        Wt_np = np.ascontiguousarray(Wt_gpu.cpu().numpy(), dtype=np.float32)
        Lb_np = np.ascontiguousarray(Lb_gpu.cpu().numpy(), dtype=np.float32)
        del Wt_gpu, Ht_f64, C_f64, C_f32, Cblk, Binv, Lb_gpu

        lib = load_k5_c_lib()
        Q = np.zeros_like(Wt_np)
        F_err = np.zeros_like(Wt_np)
        n32 = N // 32
        all_states = np.empty((nb8, n32, 2, 64), dtype=np.int32)
        all_negs = np.empty((nb8, n32, 2, 64, 2), dtype=np.uint8)
        rs_2 = rs_np.reshape(n32, 4, 8)[None, :, :, None, :]

        for k16 in range(nb16 - 1, -1, -1):
            sl = slice(16 * k16, 16 * k16 + 16)
            tgt = Wt_np[:, sl] + F_err[:, sl]
            tgt_2 = tgt.reshape(n32, 4, 8, 2, 8).transpose(3, 0, 1, 4, 2)
            x_norm = np.ascontiguousarray((tgt_2 / rs_2).reshape(2 * n32 * 2, 64, 2), dtype=np.float32)
            cd_2 = c_diag2_np[k16].reshape(2, 1, 1, 8, 1)
            w_curv = np.ascontiguousarray(((rs_2 ** 2) * cd_2).reshape(2 * n32 * 2, 64, 2), dtype=np.float32)
            w_curv /= float(np.mean(w_curv)) + 1e-12

            rec, states, negs = run_so4_k5_viterbi(x_norm, w_curv, cb_f, seam_qtip=1, use_c=True)
            st_2 = states.reshape(2, n32, 2, 64)
            ng_2 = negs.reshape(2, n32, 2, 64, 2).astype(np.uint8)
            all_states[2 * k16 + 0] = st_2[0]
            all_states[2 * k16 + 1] = st_2[1]
            all_negs[2 * k16 + 0] = ng_2[0]
            all_negs[2 * k16 + 1] = ng_2[1]

            q_2 = rec.reshape(2, n32, 4, 8, 8) * rs_2
            q = q_2.transpose(1, 2, 4, 0, 3).reshape(N, 16)
            Q[:, sl] = q
            if k16 > 0:
                Ek = np.ascontiguousarray(Wt_np[:, sl] - q, dtype=np.float32)
                Lb_sl = np.ascontiguousarray(Lb_np[sl, :], dtype=np.float32)
                lib.ldlq_fb_update_16(F_err.ctypes.data, Ek.ctypes.data, Lb_sl.ctypes.data, N, K, 16 * k16)

        slab = np.empty((N * K * 5) // 8, dtype=np.uint8)
        lib.pack_so4_k5_unified_c(all_states.ctypes.data, all_negs.ctypes.data, slab.ctypes.data, N, K)
        wsum = np.empty(N, dtype=np.int32)
        lib.wsum_k5_unified_c(slab.ctypes.data, cb_u16.ctypes.data, wsum.ctypes.data, N, K)

        # Post-Viterbi FP32 row-scale refit
        Q_gpu = torch.from_numpy(Q).to(device)
        Ht_refit = blk_had_rows_gpu(blk_had_cols_gpu(H_use * su_f64[:, None] * su_f64[None, :]))
        Ht_refit = 0.5 * (Ht_refit + Ht_refit.T)
        Wt_refit = blk_had_rows_gpu(blk_had_cols_gpu(W_eff * sv_t[:, None] * su_t[None, :])).double()
        rs_old = torch.from_numpy(rs_np).to(device).double()
        C_codes = Q_gpu.double() / rs_old.clamp_min(1e-12)[:, None]
        rs_new = rs_old.clone()
        for r0 in range(0, N, 512):
            r1 = min(N, r0 + 512)
            c_b = C_codes[r0:r1]
            w_b = Wt_refit[r0:r1]
            s_o = rs_old[r0:r1]
            ch = torch.matmul(c_b, Ht_refit)
            curv = (ch * c_b).sum(dim=1)
            cross = (ch * w_b).sum(dim=1)
            valid = torch.isfinite(curv) & torch.isfinite(cross) & (curv > 1e-15) & (cross > 0.0)
            s_cand = torch.where(valid, (cross / curv.clamp_min(1e-15)).clamp_min(1e-8), s_o).float().double()
            e_old = w_b - c_b * s_o[:, None]
            e_new = w_b - c_b * s_cand[:, None]
            err_old = (torch.matmul(e_old, Ht_refit) * e_old).sum(dim=1)
            err_new = (torch.matmul(e_new, Ht_refit) * e_new).sum(dim=1)
            improve = valid & torch.isfinite(err_new) & (err_new < err_old)
            rs_new[r0:r1] = torch.where(improve, s_cand, s_o)
        rs_np = rs_new.float().cpu().numpy().astype(np.float32)
        Q_gpu = (C_codes * rs_new.float().double()[:, None]).float()
        del Ht_refit, Wt_refit, C_codes

        What_f32 = blk_had_cols_gpu(blk_had_rows_gpu(Q_gpu)) * sv_t[:, None] * su_t[None, :]
        if verify_cb_gpu is not None:
            What_dec = decode_so4_k5_unified_slab_gpu(
                slab, su_np, sv_np, rs_np, verify_cb_gpu, N, K, device=device, out_dtype=torch.float32
            )
            verr = float((What_dec - What_f32).abs().max().item())
            if verr >= 1e-4:
                raise AssertionError(f"SO4-K5.0 GPU SLAB VERIFY FAILED: max_abs_err={verr:.2e}")

        E = (W_f32 - What_f32).double()
        num = float((torch.matmul(E, H_use) * E).sum().item())
        den = float((torch.matmul(W_f32.double(), H_use) * W_f32.double()).sum().item())
        rel_H = num / max(den, 1e-12)

        return {
            "slab": slab,
            "su": su_np,
            "sv": sv_np,
            "rs": rs_np,
            "wsum": wsum,
            "What_bf16": What_f32.to(torch.bfloat16),
            "rel_H": rel_H,
            "used_eigh": used_eigh,
        }
