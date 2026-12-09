#!/usr/bin/env python3
"""
HTR-XDNA SO4-3.00 (L=11, 16 KiB AIE2P vldb.4x32 LUT, 3.000 BPW) Streaming CPU Quantizer.

Zero-GPU streaming encoder designed for AMD XDNA2 / AIE2P NPUs (Strix Halo) and executed by
https://github.com/HawgAuto/htr-xdna-server.

Implements the full HTR v0.3.0 dense-layer recipe:
  1. Streaming layer-by-layer calibration Hessians H_hat = E[x_q x_q^T]
  2. GPTAQ asymmetric target compensation (beta=0.5, damp=0.01) using dual (X_fp, X_q) tracks
  3. Both-side RHT-128 (H_out * diag(sv) * W_eff * diag(su) * H_in)
  4. 16-col Block-LDLQ error feedback aligned with 8x8 AIE2P MMA tiles
  5. CurveTQ intra-block curvature weighting (w_blk = rs^2 * diag(Cblk)^2)
  6. QTIP tail-biting circular seam (T=64 rings -> 192 B aligned hardware pairs)
  7. Unified single weight slab (weights_so4.bin) bit-identical for both Decode and Prefill
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import time
from typing import Optional

import numpy as np

L_BITS = 11
K_SHIFT = 8
V_DIM = 4
T_RING = 64
S_STATES = 1 << L_BITS
S_CB = 32.0  # Power-of-2 codebook scale (int8 magnitude [0..127] -> [0..3.97 sigma])

_C_LIB: Optional[ctypes.CDLL] = None
_C_LIB_TRIED = False


def _load_c_accelerator() -> Optional[ctypes.CDLL]:
    """Load or JIT-compile htr/csrc/htr_xdna_viterbi.c; returns None if gcc unavailable."""
    global _C_LIB, _C_LIB_TRIED
    if _C_LIB_TRIED:
        return _C_LIB
    _C_LIB_TRIED = True

    override = os.environ.get("HTR_XDNA_VIT_LIB")
    if override and os.path.exists(override):
        lib = ctypes.CDLL(override)
        _bind_c_lib(lib)
        _C_LIB = lib
        return lib

    csrc = pathlib.Path(__file__).resolve().parent / "csrc" / "htr_xdna_viterbi.c"
    if not csrc.exists():
        return None

    gcc = shutil.which("gcc") or shutil.which("cc")
    if not gcc:
        return None

    digest = hashlib.sha256(csrc.read_bytes()).hexdigest()[:12]
    cache_dir = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "htr"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libhtr_xdna_vit_{digest}.so"

    if not so_path.exists():
        tmp_so = cache_dir / f".tmp_{os.getpid()}_{digest}.so"
        cmd = [gcc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(csrc), "-o", str(tmp_so), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            # Retry without -march=native / -fopenmp for minimal toolchains
            cmd_fallback = [gcc, "-O3", "-shared", "-fPIC", str(csrc), "-o", str(tmp_so), "-lm"]
            res = subprocess.run(cmd_fallback, capture_output=True, text=True)
            if res.returncode != 0:
                return None
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    _bind_c_lib(lib)
    _C_LIB = lib
    return lib


def _bind_c_lib(lib: ctypes.CDLL) -> None:
    lib.viterbi_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.ldlq_fb_update_16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.chol_solve_rows_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]


# ---------- Hadamard 128 ----------
def _make_h128() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])
    return (H / math.sqrt(128.0)).astype(np.float32)


H128 = _make_h128()


def blk_had_cols(W: np.ndarray) -> np.ndarray:
    M, K = W.shape
    return (W.reshape(M, K // 128, 128) @ H128.T).reshape(M, K)


def blk_had_rows(W: np.ndarray) -> np.ndarray:
    M, K = W.shape
    return (H128 @ W.reshape(M // 128, 128, K)).reshape(M, K)


# ---------- Pure-NumPy Viterbi Fallback ----------
def _viterbi_batch_numpy(target: np.ndarray, w: np.ndarray, cb_f32: np.ndarray, seam_qtip: int = 1) -> np.ndarray:
    """Reference NumPy Viterbi for L=11, K=8, V=4 (bit-exact with C implementation)."""
    B, T, _ = target.shape
    states = np.empty((B, T), dtype=np.int32)
    cb = cb_f32.astype(np.float32)  # [2048, 4]
    for b in range(B):
        xb = target[b]
        wb = w[b]
        bps = np.empty((T - 1, 8), dtype=np.int32)
        cost_a = np.empty(2048, dtype=np.float32)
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
                cost_a[s0:s0 + 256] = dist0[s0:s0 + 256]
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


# ---------- Codebook EM Training & AIE2P vldb.4x32 LUT Packing ----------
def run_so4_viterbi(
    x: np.ndarray,
    w: np.ndarray,
    cb_f32: np.ndarray,
    seam_qtip: int = 1,
    use_c: bool = True,
):
    """Run SO4-3.00 Viterbi on x, w [B, T, 4] -> (rec [B, T, 4], states [B, T], neg [B, T, 4])."""
    B, T, V = x.shape
    neg = x < 0.0
    target = np.ascontiguousarray(np.abs(x), dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    cb_c = np.ascontiguousarray(cb_f32, dtype=np.float32)
    lib = _load_c_accelerator() if use_c else None
    if lib is not None and V == 4 and T <= 64:
        states = np.empty((B, T), dtype=np.int32)
        lib.viterbi_batch(
            target.ctypes.data, w_c.ctypes.data, cb_c.ctypes.data,
            B, T, V, L_BITS, K_SHIFT, int(seam_qtip), states.ctypes.data,
        )
    else:
        states = _viterbi_batch_numpy(target, w_c, cb_c, seam_qtip=int(seam_qtip))
    rec = cb_f32[states]
    rec = np.where(neg, -rec, rec)
    return rec, states, neg


def build_vldb4x32_lut(cb_i8: np.ndarray) -> np.ndarray:
    """Pack [2048, 4] int8 codebook into 16,384 B AIE2P vldb.4x32 duplicated-bank LUT."""
    S = cb_i8.shape[0]
    lut = np.zeros((S // 8, 2, 8, 4), dtype=np.int8)
    blocks = cb_i8.reshape(S // 8, 8, 4)
    lut[:, 0] = blocks
    lut[:, 1] = blocks
    return np.ascontiguousarray(lut.reshape(-1))


def train_or_load_codebook(cb_path: Optional[str] = None, n_iters: int = 22, batch: int = 4096) -> np.ndarray:
    """Load an existing [2048, 4] int8 codebook or train one via deterministic Viterbi-EM."""
    if cb_path and os.path.exists(cb_path):
        cb_i8 = np.load(cb_path)
        if cb_i8.shape != (S_STATES, V_DIM) or cb_i8.dtype != np.int8:
            raise ValueError(f"Expected codebook shape {(S_STATES, V_DIM)} int8, got {cb_i8.shape} {cb_i8.dtype}")
        return cb_i8

    print(f"[Codebook] Training SO4-3.00 L={L_BITS} T={T_RING} int8 codebook ({n_iters}-iter Viterbi-EM)...", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261202)
    cb = np.abs(rng.standard_normal((S_STATES, V_DIM)).astype(np.float32))
    x_tr = np.abs(rng.standard_normal((batch, T_RING, V_DIM)).astype(np.float32))
    w_tr = np.ones_like(x_tr)
    for it in range(n_iters):
        _, states, _ = run_so4_viterbi(x_tr, w_tr, cb, seam_qtip=(1 if it >= 10 else 0))
        st_flat = states.reshape(-1)
        x_flat = x_tr.reshape(-1, V_DIM)
        counts = np.bincount(st_flat, minlength=S_STATES).astype(np.float32)
        sums = np.zeros((S_STATES, V_DIM), dtype=np.float32)
        np.add.at(sums, st_flat, x_flat)
        alive = counts > 0
        cb[alive] = sums[alive] / counts[alive, None]
        dead = ~alive
        if dead.any():
            idx = rng.integers(0, len(x_flat), size=int(dead.sum()))
            cb[dead] = x_flat[idx] + rng.uniform(0, 0.02, size=(int(dead.sum()), V_DIM)).astype(np.float32)
        if it >= max(n_iters - 4, 1):
            cb_i8 = np.clip(np.rint(cb * S_CB), 0, 127).astype(np.int8)
            cb = cb_i8.astype(np.float32) / S_CB
    cb_i8 = np.clip(np.rint(cb * S_CB), 0, 127).astype(np.int8)
    cb_f = cb_i8.astype(np.float32) / S_CB
    x_val = rng.standard_normal((min(2048, batch), T_RING, V_DIM)).astype(np.float32)
    rec_v, _, _ = run_so4_viterbi(x_val, np.ones_like(x_val), cb_f, seam_qtip=1)
    mse = float(np.mean((x_val - rec_v) ** 2))
    print(f"[Codebook] Trained in {time.perf_counter() - t0:.1f}s | Held-out Gaussian MSE={mse:.5f} | SQNR={-10 * math.log10(mse):.2f} dB", flush=True)
    if cb_path:
        parent = os.path.dirname(os.path.abspath(cb_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.save(cb_path, cb_i8)
    return cb_i8


# ---------- Streaming Safetensors Reader (zero torch/GPU needed) ----------
class SafeTensorsReader:
    def __init__(self, model_dir: str):
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            self.files = {fn: os.path.join(model_dir, fn) for fn in set(wmap.values())}
            self.key_to_file = wmap
        else:
            p = os.path.join(model_dir, "model.safetensors")
            self.files = {"model.safetensors": p}
            self.key_to_file = None
        self.headers = {}
        self.data_starts = {}
        for fn, path in self.files.items():
            with open(path, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                self.headers[fn] = json.loads(f.read(hl))
                self.data_starts[fn] = 8 + hl
        if self.key_to_file is None:
            self.key_to_file = {k: "model.safetensors" for k in self.headers["model.safetensors"] if k != "__metadata__"}

    def has(self, name: str) -> bool:
        return name in self.key_to_file

    def keys(self):
        return list(self.key_to_file.keys())

    def load_raw(self, name: str):
        fn = self.key_to_file[name]
        info = self.headers[fn][name]
        off0, off1 = info["data_offsets"]
        with open(self.files[fn], "rb") as f:
            f.seek(self.data_starts[fn] + off0)
            raw = f.read(off1 - off0)
        return raw, info["dtype"], info["shape"]

    def load_f32(self, name: str) -> np.ndarray:
        raw, dt, shape = self.load_raw(name)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def load_embed_rows_f32(self, name: str, token_ids: np.ndarray) -> np.ndarray:
        fn = self.key_to_file[name]
        info = self.headers[fn][name]
        _, D = info["shape"]
        dt = info["dtype"]
        bpe = 2 if dt in ("BF16", "F16") else 4
        off0 = self.data_starts[fn] + info["data_offsets"][0]
        uniq, inv = np.unique(token_ids, return_inverse=True)
        rows = np.empty((len(uniq), D), dtype=np.float32)
        with open(self.files[fn], "rb") as f:
            for i, tid in enumerate(uniq):
                f.seek(off0 + int(tid) * D * bpe)
                raw = f.read(D * bpe)
                if dt == "BF16":
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    rows[i] = (u16.astype(np.uint32) << 16).view(np.float32)
                elif dt == "F16":
                    rows[i] = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
                else:
                    rows[i] = np.frombuffer(raw, dtype=np.float32)
        return rows[inv].reshape(token_ids.shape + (D,))


# ---------- Core SO4-3.00 Encoding, Unified Slab Packing & Exact Decoding ----------
def apply_gptaq_shift(
    W: np.ndarray,
    H_hat: np.ndarray,
    cross_delta: Optional[np.ndarray],
    beta: float = 0.5,
    damp: float = 0.01,
) -> np.ndarray:
    if beta == 0.0 or cross_delta is None:
        return W
    N, K = W.shape
    Hd = 0.5 * (H_hat.astype(np.float64) + H_hat.astype(np.float64).T)
    dead = np.diag(Hd) <= 0.0
    if dead.any():
        Hd[dead, dead] = 1.0
    reg = damp * max(float(np.mean(np.diag(Hd))), 1e-12)
    Hd[np.diag_indices_from(Hd)] += reg
    cd = cross_delta.astype(np.float32).copy()
    if dead.any():
        cd[:, dead] = 0.0
    L = np.ascontiguousarray(np.linalg.cholesky(Hd), dtype=np.float32)
    B = np.ascontiguousarray(W @ cd, dtype=np.float32)
    lib = _load_c_accelerator()
    if lib is not None:
        lib.chol_solve_rows_f32(L.ctypes.data, B.ctypes.data, N, K)
    else:
        # Solve B @ (L @ L^T)^-1 = (L^-T @ L^-1 @ B^T)^T
        Y = np.linalg.solve(L, B.T)
        B = np.linalg.solve(L.T, Y).T.astype(np.float32)
    return (W + float(beta) * B).astype(np.float32)


def pack_so4_unified_slab(all_states: np.ndarray, all_negs: np.ndarray, N: int, K: int) -> np.ndarray:
    """Pack states [K//8, N//32, 64] and negs [K//8, N//32, 64, 4] into the unified AIE2P slab:
    [col(8), np(N//512), burst_g(n_bursts), row_r(4), burst_kt, nh(2), kp(4), 192B].
    Each 192B pair = [64B b_even, 64B b_odd, 32B sgn_even, 32B sgn_odd].
    """
    n_passes = N // 512
    k_tiles = K // 64
    q = k_tiles // 4
    burst_kt = 8 if (q % 8 == 0) else (6 if (q % 6 == 0) else (4 if (q % 4 == 0) else (2 if (q % 2 == 0) else 1)))
    n_bursts = q // burst_kt
    slab = np.empty((8, n_passes, n_bursts, 4, burst_kt, 2, 4, 192), dtype=np.uint8)

    b_all = (all_states & 0xFF).astype(np.uint8)
    sgn_all = np.packbits(all_negs.reshape(K // 8, N // 32, 256).astype(np.uint8), axis=2, bitorder="little")

    for bg in range(n_bursts):
        for r in range(4):
            for bkt in range(burst_kt):
                kt = r * q + bg * burst_kt + bkt
                for kp in range(4):
                    kb0 = kt * 8 + kp * 2 + 0
                    kb1 = kt * 8 + kp * 2 + 1
                    b0 = b_all[kb0].reshape(n_passes, 8, 2, 64).transpose(1, 0, 2, 3)
                    b1 = b_all[kb1].reshape(n_passes, 8, 2, 64).transpose(1, 0, 2, 3)
                    s0 = sgn_all[kb0].reshape(n_passes, 8, 2, 32).transpose(1, 0, 2, 3)
                    s1 = sgn_all[kb1].reshape(n_passes, 8, 2, 32).transpose(1, 0, 2, 3)
                    slab[:, :, bg, r, bkt, :, kp, 0:64] = b0
                    slab[:, :, bg, r, bkt, :, kp, 64:128] = b1
                    slab[:, :, bg, r, bkt, :, kp, 128:160] = s0
                    slab[:, :, bg, r, bkt, :, kp, 160:192] = s1
    return np.ascontiguousarray(slab.reshape(-1))


def decode_so4_unified_slab(
    slab: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    rs: np.ndarray,
    cb_i8: np.ndarray,
    N: int,
    K: int,
) -> np.ndarray:
    """Reference decoder for a packed unified AIE2P SO4-3.00 weight slab -> float32 [N, K]."""
    n_passes = N // 512
    k_tiles = K // 64
    q = k_tiles // 4
    burst_kt = 8 if (q % 8 == 0) else (6 if (q % 6 == 0) else (4 if (q % 4 == 0) else (2 if (q % 2 == 0) else 1)))
    n_bursts = q // burst_kt
    s5 = slab.reshape(8, n_passes, n_bursts, 4, burst_kt, 2, 4, 192)
    mask = (1 << (L_BITS - 8)) - 1
    Q_rec = np.empty((N, K), dtype=np.float32)
    for col in range(8):
        for np_i in range(n_passes):
            n0_col = np_i * 512 + col * 64
            for bg in range(n_bursts):
                for r in range(4):
                    for bkt in range(burst_kt):
                        kt = r * q + bg * burst_kt + bkt
                        for nh in range(2):
                            n0_h = n0_col + nh * 32
                            for kp in range(4):
                                pr = s5[col, np_i, bg, r, bkt, nh, kp]
                                for hi, (b64, sgn32) in enumerate([(pr[0:64], pr[128:160]), (pr[64:128], pr[160:192])]):
                                    kb = kt * 8 + kp * 2 + hi
                                    b_prev = np.roll(b64, 1)
                                    st = ((b_prev.astype(np.int32) & mask) << 8) | b64.astype(np.int32)
                                    mags = cb_i8[st].reshape(4, 64).astype(np.float32) / S_CB
                                    for ns in range(4):
                                        bits = np.unpackbits(sgn32[ns * 8:(ns + 1) * 8], bitorder="little")
                                        tile = np.where(bits == 1, -mags[ns], mags[ns]).reshape(8, 8)
                                        Q_rec[n0_h + ns * 8:n0_h + (ns + 1) * 8, kb * 8:(kb + 1) * 8] = tile.T
    Q_rec *= rs[:, None]
    return (blk_had_cols(blk_had_rows(Q_rec)) * sv[:, None] * su[None, :]).astype(np.float32)


def verify_slab_exact(slab, su, sv, rs, What, cb_i8, N, K) -> float:
    What_dec = decode_so4_unified_slab(slab, su, sv, rs, cb_i8, N, K)
    err = float(np.max(np.abs(What_dec - What)))
    if err >= 1e-4:
        raise AssertionError(f"SLAB VERIFY FAILED: max_abs_err = {err}")
    return err


def make_layer_expert_su(K: int, seed: int) -> np.ndarray:
    """Draw a deterministic layer-wide +-1 RHT input sign vector shared across all routed experts."""
    return np.random.default_rng(int(seed)).choice([-1.0, 1.0], size=K).astype(np.float32)


def encode_matrix_so4(
    W: np.ndarray,
    H_hat: np.ndarray,
    cross_delta: Optional[np.ndarray],
    cb_i8: np.ndarray,
    seed: int,
    beta: float = 0.5,
    damp: float = 0.01,
    shared_su: Optional[np.ndarray] = None,
    use_c: bool = True,
) -> dict:
    """Encode one [N, K] linear matrix to SO4-3.00 (requires N % 512 == 0, K % 256 == 0)."""
    N, K = W.shape
    if N % 512 != 0 or K % 256 != 0:
        raise ValueError(f"SO4-3.00 requires N % 512 == 0 and K % 256 == 0, got {(N, K)}")
    cb_f = cb_i8.astype(np.float32) / S_CB
    lib = _load_c_accelerator() if use_c else None

    W_eff = apply_gptaq_shift(W, H_hat, cross_delta, beta=beta, damp=damp)

    rng = np.random.default_rng(seed)
    su = shared_su if shared_su is not None else rng.choice([-1.0, 1.0], size=K).astype(np.float32)
    sv = rng.choice([-1.0, 1.0], size=N).astype(np.float32)

    Wt = blk_had_rows(blk_had_cols(W_eff * sv[:, None] * su[None, :]))
    Ht = blk_had_rows(blk_had_cols(H_hat.astype(np.float32) * su[:, None] * su[None, :])).astype(np.float64)
    Ht = 0.5 * (Ht + Ht.T)
    dead = np.diag(Ht) <= 0.0
    if dead.any():
        Ht[dead, dead] = 1.0
        Wt[:, dead] = 0.0
    Ht[np.diag_indices_from(Ht)] += damp * max(float(np.mean(np.diag(Ht))), 1e-12)

    nb16 = K // 16
    nb8 = K // 8
    C = np.linalg.cholesky(Ht).astype(np.float32)
    Cblk = np.stack([C[16 * k:16 * k + 16, 16 * k:16 * k + 16] for k in range(nb16)], axis=0)
    Binv = np.linalg.inv(Cblk).astype(np.float32)
    Lb = (C.reshape(K, nb16, 16).transpose(1, 0, 2) @ Binv).transpose(1, 0, 2).reshape(K, K).copy()
    c_diag2 = (np.diagonal(Cblk, axis1=1, axis2=2) ** 2).clip(min=1e-12).astype(np.float32)
    del C, Cblk, Binv, Ht

    rs = np.sqrt(np.mean(Wt ** 2, axis=1) + 1e-12).astype(np.float32)

    Q = np.zeros_like(Wt)
    F = np.zeros_like(Wt)
    all_states = np.empty((nb8, N // 32, 64), dtype=np.int32)
    all_negs = np.empty((nb8, N // 32, 64, 4), dtype=np.bool_)

    n32 = N // 32
    for k16 in range(nb16 - 1, -1, -1):
        sl = slice(16 * k16, 16 * k16 + 16)
        tgt = Wt[:, sl] + F[:, sl]
        tgt_2 = tgt.reshape(n32, 4, 8, 2, 8).transpose(3, 0, 1, 4, 2)
        rs_2 = rs.reshape(n32, 4, 8)[None, :, :, None, :]
        x_norm = (tgt_2 / rs_2).reshape(2 * n32, 64, 4)
        cd_2 = c_diag2[k16].reshape(2, 1, 1, 8, 1)
        w_curv = ((rs_2 ** 2) * cd_2).reshape(2 * n32, 64, 4)
        w_curv /= np.mean(w_curv, axis=(1, 2), keepdims=True)

        rec, states, negs = run_so4_viterbi(x_norm, w_curv, cb_f, seam_qtip=1, use_c=use_c)
        st_2 = states.reshape(2, n32, 64)
        ng_2 = negs.reshape(2, n32, 64, 4)
        all_states[2 * k16 + 0] = st_2[0]
        all_states[2 * k16 + 1] = st_2[1]
        all_negs[2 * k16 + 0] = ng_2[0]
        all_negs[2 * k16 + 1] = ng_2[1]

        q_2 = rec.reshape(2, n32, 4, 8, 8) * rs_2
        q = q_2.transpose(1, 2, 4, 0, 3).reshape(N, 16)
        Q[:, sl] = q
        if k16 > 0:
            Ek = np.ascontiguousarray(Wt[:, sl] - q, dtype=np.float32)
            Lb_sl = np.ascontiguousarray(Lb[sl, :], dtype=np.float32)
            if lib is not None:
                lib.ldlq_fb_update_16(F.ctypes.data, Ek.ctypes.data, Lb_sl.ctypes.data, N, K, 16 * k16)
            else:
                F[:, :16 * k16] += Ek @ Lb_sl[:, :16 * k16]

    slab = pack_so4_unified_slab(all_states, all_negs, N, K)
    What = blk_had_cols(blk_had_rows(Q)) * sv[:, None] * su[None, :]

    E = W - What
    Hf = H_hat.astype(np.float32)
    num, den = 0.0, 0.0
    for r0 in range(0, N, 2048):
        r1 = min(N, r0 + 2048)
        Ec = E[r0:r1]
        Wc = W[r0:r1]
        num += float(np.sum((Ec @ Hf).astype(np.float64) * Ec.astype(np.float64)))
        den += float(np.sum((Wc @ Hf).astype(np.float64) * Wc.astype(np.float64)))
    rel_H = num / max(den, 1e-12)

    del Wt, Lb, Q, F, all_states, all_negs, E
    return dict(slab=slab, su=su, sv=sv, rs=rs, What=What, rel_H=rel_H)


# ---------- CPU Forward Helpers for Streaming Calibration ----------
def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


# Abramowitz & Stegun 7.1.26 erf approximation (max abs err 1.5e-7), vectorized for GeGLU calibration.
_ERF_P = 0.3275911
_ERF_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def erf_approx(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    t = 1.0 / (1.0 + _ERF_P * ax)
    poly = ((((_ERF_A[4] * t + _ERF_A[3]) * t + _ERF_A[2]) * t + _ERF_A[1]) * t + _ERF_A[0]) * t
    y = 1.0 - poly * np.exp(-ax * ax)
    return np.copysign(y, x)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865476))


def mlp_activation(x: np.ndarray, act: str) -> np.ndarray:
    if act == "gelu":
        return gelu(x)
    return silu(x)


def make_rope_tables(seq_len: int, head_dim: int, theta: float, partial_factor: float = 1.0,
                     rope_style: str = "proportional"):
    pos = np.arange(seq_len, dtype=np.float32)
    if rope_style == "slice":
        rope_dim = int(partial_factor * head_dim)
        rope_dim -= rope_dim % 2
        inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
        freqs = np.outer(pos, inv_freq)
        emb = np.concatenate([freqs, freqs], axis=-1)
        return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
    half = head_dim // 2
    n_rot = int(partial_factor * head_dim) // 2
    inv_freq = np.zeros(half, dtype=np.float32)
    inv_freq[:n_rot] = 1.0 / (theta ** (np.arange(0, n_rot * 2, 2, dtype=np.float32) / head_dim))
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, rope_style: str = "proportional") -> np.ndarray:
    if rope_style == "slice":
        rd = cos.shape[-1]
        rh = rd // 2
        xr = x[..., :rd]
        rot = np.concatenate([-xr[..., rh:], xr[..., :rh]], axis=-1)
        out = xr * cos[None, None, :, :] + rot * sin[None, None, :, :]
        if rd < x.shape[-1]:
            out = np.concatenate([out, x[..., rd:]], axis=-1)
        return out
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[None, None, :, :] + rot * sin[None, None, :, :]


def run_conv_op(x_norm, W_in, conv_w, W_out):
    B, S, D = x_norm.shape
    BCx = x_norm @ W_in.T
    Bm, Cm, xm = BCx[:, :, :D], BCx[:, :, D:2 * D], BCx[:, :, 2 * D:3 * D]
    bx = Bm * xm
    cw = conv_w.reshape(D, -1)
    K_c = cw.shape[1]
    padded = np.pad(bx, ((0, 0), (K_c - 1, 0), (0, 0)), mode="constant")
    conv_out = np.zeros_like(bx)
    for tap in range(K_c):
        conv_out += padded[:, tap:tap + S, :] * cw[:, tap][None, None, :]
    pre_out = Cm * conv_out
    return pre_out @ W_out.T, pre_out


def run_attn_op(x_norm, W_qkv, q_nw, k_nw, gate_w, W_o, cos, sin, n_heads, n_kv, head_dim, eps, sliding_window,
                rope_style: str = "proportional"):
    B, S, _ = x_norm.shape
    qkv = x_norm @ W_qkv.T
    qd = n_heads * head_dim
    kvd = n_kv * head_dim
    q = qkv[:, :, :qd].reshape(B, S, n_heads, head_dim)
    k = qkv[:, :, qd:qd + kvd].reshape(B, S, n_kv, head_dim)
    if q_nw is not None:
        q = rmsnorm(q, q_nw, eps)
    if k_nw is not None:
        k = rmsnorm(k, k_nw, eps)
    q = apply_rope(q.transpose(0, 2, 1, 3), cos, sin, rope_style=rope_style)
    k = apply_rope(k.transpose(0, 2, 1, 3), cos, sin, rope_style=rope_style)
    v = qkv[:, :, qd + kvd:].reshape(B, S, n_kv, head_dim).transpose(0, 2, 1, 3)
    rep = n_heads // n_kv
    k = np.repeat(k, rep, axis=1)
    v = np.repeat(v, rep, axis=1)
    scale = 1.0 / math.sqrt(head_dim)
    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
    idx = np.arange(S)
    mask = idx[:, None] < idx[None, :]
    if sliding_window is not None:
        mask = mask | ((idx[:, None] - idx[None, :]) >= sliding_window)
    scores = np.where(mask[None, None, :, :], -1e9, scores)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ctx = np.matmul(probs, v).transpose(0, 2, 1, 3)
    if gate_w is not None:
        gate = 1.0 / (1.0 + np.exp(-np.clip(x_norm @ gate_w.T, -40.0, 40.0)))
        pre_o = (ctx * gate[:, :, :, None]).reshape(B, S, qd)
    else:
        pre_o = ctx.reshape(B, S, qd)
    return pre_o @ W_o.T, pre_o


def _first_present(reader: SafeTensorsReader, *candidates: str) -> Optional[str]:
    for c in candidates:
        if reader.has(c):
            return c
    return None


def export_unified_companion_files(model_dir: str, out_dir: str, llm_prefix: str) -> None:
    """Copy tokenizer/config/license/d1/audio_tokenizer files and extract non-LLM weights to omni_mm.safetensors."""
    for fname in (
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "processor_config.json", "chat_template.jinja", "LICENSE",
        "calibration.json", "generation_config.json",
    ):
        src = os.path.join(model_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))

    # Copy pure-Python d1 decision modules if present
    for fn in os.listdir(model_dir):
        if fn.endswith(".py"):
            shutil.copy2(os.path.join(model_dir, fn), os.path.join(out_dir, fn))

    # Copy audio_tokenizer subdir if present
    at_src = os.path.join(model_dir, "audio_tokenizer")
    if os.path.isdir(at_src):
        shutil.copytree(at_src, os.path.join(out_dir, "audio_tokenizer"), dirs_exist_ok=True)

    # Extract non-LLM multimodal tensors (vision_tower, audio_encoder, projectors, depth_decoder, etc.)
    reader = SafeTensorsReader(model_dir)
    mm_keys = [
        k for k in reader.keys()
        if not k.startswith(llm_prefix) and k != "lm_head.weight" and not k.startswith("language_model.")
    ]
    if mm_keys:
        from safetensors import safe_open
        from safetensors.torch import save_file
        mm_tensors = {}
        by_file = {}
        for k in mm_keys:
            by_file.setdefault(reader.key_to_file[k], []).append(k)
        for fn, ks in by_file.items():
            with safe_open(reader.files[fn], framework="pt", device="cpu") as f:
                for k in ks:
                    mm_tensors[k] = f.get_tensor(k)
        mm_path = os.path.join(out_dir, "omni_mm.safetensors")
        save_file(mm_tensors, mm_path)
        print(f"  [Unified] Exported {len(mm_tensors)} non-LLM tensors -> {mm_path} ({os.path.getsize(mm_path) / (1024**2):.1f} MiB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="htr-quantize-xdna",
        description="Quantize LFM3 / standard Transformer checkpoints to HTR-XDNA SO4-3.00 (3.000 BPW).",
    )
    ap.add_argument("--model", required=True, help="Input Hugging Face safetensors model directory")
    ap.add_argument("--out", required=True, help="Output SO4-3.00 checkpoint directory")
    ap.add_argument("--calib", default=None, help="Plain-text calibration corpus (e.g. WikiText-2 train.raw)")
    ap.add_argument("--synthetic-calib", action="store_true", help="Use deterministic synthetic token IDs (smoke tests only)")
    ap.add_argument("--codebook", default=None, help="Path to existing [2048,4] int8 codebook .npy (trained if missing)")
    ap.add_argument("--n-seq", type=int, default=16, help="Number of calibration sequences (default: 16)")
    ap.add_argument("--seq-len", type=int, default=256, help="Calibration sequence length (default: 256)")
    ap.add_argument("--beta", type=float, default=0.5, help="GPTAQ asymmetric compensation weight (default: 0.5)")
    ap.add_argument("--skip-lmhead", action="store_true", help="Skip quantizing lm_head")
    ap.add_argument("--export-unified", action="store_true", help="Also copy tokenizer/config/d1 files and extract omni_mm.safetensors")
    ap.add_argument("--rope-style", choices=["auto", "proportional", "slice"], default="auto",
                    help="RoPE rotation style: auto-detect (Spark=slice), proportional (LFM3), or slice")
    args = ap.parse_args()

    if not args.calib and not args.synthetic_calib:
        ap.error("Provide --calib <path_to_text_corpus> (e.g. WikiText-2 train.raw) or --synthetic-calib for smoke tests.")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.model, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tcfg = cfg.get("text_config", cfg)
    n_layers = int(tcfg["num_hidden_layers"])
    D = int(tcfg["hidden_size"])
    I = int(tcfg["intermediate_size"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv = int(tcfg.get("num_key_value_heads", n_heads))
    head_dim = int(tcfg.get("head_dim", D // n_heads))
    eps = float(tcfg.get("norm_eps", tcfg.get("rms_norm_eps", 1e-5)))
    layer_types = list(tcfg.get("layer_types", ["full_attention"] * n_layers))
    use_sandwich = bool(tcfg.get("use_sandwich_norm", False))
    sliding_window = tcfg.get("sliding_window", None)
    rope_params = tcfg.get("rope_parameters", {})
    mlp_act = str(tcfg.get("hidden_act", "silu"))
    archs = tcfg.get("architectures") or cfg.get("architectures") or []
    model_type = str(tcfg.get("model_type", cfg.get("model_type", "")))
    auto_slice = any("spark" in str(a).lower() for a in archs) or "spark" in model_type.lower()
    rope_style = args.rope_style if args.rope_style != "auto" else ("slice" if auto_slice else "proportional")

    print(f"=== HTR-XDNA SO4-3.00 Quantizing {args.model} -> {args.out} ===", flush=True)
    print(f"  Arch: {n_layers}L, D={D}, I={I}, H={n_heads}/{n_kv}, Dh={head_dim}, sandwich={use_sandwich}, "
          f"act={mlp_act}, rope={rope_style}, beta={args.beta}", flush=True)

    cb_path = args.codebook or os.path.join(args.out, "codebook_i8.npy")
    cb_i8 = train_or_load_codebook(cb_path)
    lut_bin = build_vldb4x32_lut(cb_i8)
    with open(os.path.join(args.out, "lut_vldb4x32.bin"), "wb") as f:
        f.write(lut_bin.tobytes())
    np.save(os.path.join(args.out, "codebook_i8.npy"), cb_i8)

    B, S = args.n_seq, args.seq_len
    if args.synthetic_calib:
        rng = np.random.default_rng(12345)
        vocab = int(tcfg.get("vocab_size", 32000))
        tok_mat = rng.integers(10, min(vocab, 32000), size=(B, S), dtype=np.int64)
        print(f"  Calibration tokens: {B} x {S} = {B * S} synthetic tokens", flush=True)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
        with open(args.calib, "r", encoding="utf-8") as f:
            raw_text = f.read()
        step = max(len(raw_text) // 20, 8000)
        chunks = [raw_text[i:i + 8000] for i in range(0, min(len(raw_text), step * 20), step)]
        ids = tok.encode("\n".join(chunks)).ids
        if len(ids) < B * S:
            raise ValueError(f"Not enough calibration tokens: {len(ids)} < {B * S}")
        tok_mat = np.array(ids[:B * S], dtype=np.int64).reshape(B, S)
        print(f"  Calibration tokens: {B} x {S} = {B * S} tokens from {os.path.basename(args.calib)}", flush=True)

    reader = SafeTensorsReader(args.model)
    prefix = "model."
    if not (reader.has("model.embed_tokens.weight") or reader.has("model.embedding.weight")):
        for cand in ("language_model.model.", "model.language_model.", "llm.model."):
            if reader.has(cand + "embed_tokens.weight") or reader.has(cand + "embedding.weight"):
                prefix = cand
                break
    print(f"  Weight prefix: '{prefix}'", flush=True)

    w1_k0 = _first_present(reader, f"{prefix}layers.0.feed_forward.w1.weight", f"{prefix}layers.0.mlp.gate_proj.weight")
    if w1_k0 is not None:
        fn0 = reader.key_to_file[w1_k0]
        I_actual = int(reader.headers[fn0][w1_k0]["shape"][0])
        if I_actual != I:
            print(f"  [Auto-FF] Adjusted intermediate_size: config={I} -> actual weight={I_actual}", flush=True)
            I = I_actual
            tcfg = dict(tcfg)
            tcfg["intermediate_size"] = I

    rope_cache = {}
    rope_rot_by_type = {}
    for lt in set(layer_types):
        if lt != "conv":
            if isinstance(rope_params, dict) and lt in rope_params and isinstance(rope_params[lt], dict):
                rp = rope_params[lt]
            elif isinstance(rope_params, dict) and "rope_theta" in rope_params:
                rp = rope_params
            else:
                rp = {"rope_theta": tcfg.get("rope_theta", 1000000.0), "partial_rotary_factor": 1.0}
            pf = float(rp.get("partial_rotary_factor", 1.0))
            rope_cache[lt] = make_rope_tables(S, head_dim, float(rp["rope_theta"]), pf, rope_style=rope_style)
            rope_rot_by_type[lt] = int(rope_cache[lt][0].shape[-1])

    embed_key = _first_present(reader, prefix + "embed_tokens.weight", prefix + "embedding.weight")
    if embed_key is None:
        raise KeyError(f"Could not find embedding weight under prefix '{prefix}' (tried embed_tokens.weight, embedding.weight)")
    X_fp = reader.load_embed_rows_f32(embed_key, tok_mat)
    X_q = X_fp.copy()

    w_bin_path = os.path.join(args.out, "weights_so4.bin")
    w_file = open(w_bin_path, "wb")
    manifest = {
        "format": "HTR-XDNA-SO4-3.00",
        "L": L_BITS, "K_shift": K_SHIFT, "V": V_DIM, "T": T_RING, "S_cb": S_CB,
        "htr_recipe": {
            "version": "0.3.0", "gptaq_beta": args.beta, "both_side_rht128": True,
            "block_ldlq_cols": 16, "curvetq": True, "seam": "qtip", "scale_refit": False,
        },
        "config": tcfg,
        "mlp_act": mlp_act,
        "rope_style": rope_style,
        "rope_rot": rope_rot_by_type,
        "matrices": {},
    }
    params = {}
    offset = 0
    verified_once = False
    t_start = time.perf_counter()

    def write_matrix(mkey, res, shape):
        nonlocal offset, verified_once
        if not verified_once:
            err = verify_slab_exact(res["slab"], res["su"], res["sv"], res["rs"], res["What"], cb_i8, shape[0], shape[1])
            print(f"  [SLAB BIT-EXACT SELF-CHECK PASSED] max_abs_err = {err:.2e}", flush=True)
            verified_once = True
        b = res["slab"].tobytes()
        w_file.write(b)
        manifest["matrices"][mkey] = {
            "offset": offset, "nbytes": len(b), "shape": list(shape), "rel_H": round(res["rel_H"], 6),
        }
        offset += len(b)
        params[f"{mkey}.su"] = res["su"]
        params[f"{mkey}.sv"] = res["sv"]
        params[f"{mkey}.rs"] = res["rs"]

    def stats_2d(Xf, Xq):
        Nf = Xf.shape[0] * Xf.shape[1]
        a = Xf.reshape(Nf, -1).astype(np.float64)
        b = Xq.reshape(Nf, -1).astype(np.float64)
        return (b.T @ b) / Nf, ((a - b).T @ b) / Nf

    all_sqnrs = []
    for li in range(n_layers):
        t_l = time.perf_counter()
        lp = f"{prefix}layers.{li}."
        lt = layer_types[li]

        op_nw = reader.load_f32(_first_present(reader, lp + "operator_norm.weight", lp + "input_layernorm.weight"))
        ffn_nw = reader.load_f32(_first_present(reader, lp + "ffn_norm.weight", lp + "post_attention_layernorm.weight"))
        params[f"L{li}.operator_norm"] = op_nw
        params[f"L{li}.ffn_norm"] = ffn_nw
        if use_sandwich:
            post_op_nw = reader.load_f32(lp + "post_operator_norm.weight")
            post_ffn_nw = reader.load_f32(lp + "post_ffn_norm.weight")
            params[f"L{li}.post_operator_norm"] = post_op_nw
            params[f"L{li}.post_ffn_norm"] = post_ffn_nw

        x_op_fp = rmsnorm(X_fp, op_nw, eps)
        x_op_q = rmsnorm(X_q, op_nw, eps)
        H_op, cd_op = stats_2d(x_op_fp, x_op_q)

        layer_sqnrs = []
        if lt == "conv":
            W_in = reader.load_f32(lp + "conv.in_proj.weight")
            conv_w = reader.load_f32(lp + "conv.conv.weight")
            W_out = reader.load_f32(lp + "conv.out_proj.weight")
            params[f"L{li}.conv_w"] = conv_w

            res_in = encode_matrix_so4(W_in, H_op, cd_op, cb_i8, seed=10000 + li * 10 + 1, beta=args.beta)
            write_matrix(f"L{li}.in_proj", res_in, W_in.shape)
            layer_sqnrs.append(("in", -10 * math.log10(max(res_in["rel_H"], 1e-12))))

            y_op_fp, pre_fp = run_conv_op(x_op_fp, W_in, conv_w, W_out)
            _, pre_q = run_conv_op(x_op_q, res_in["What"], conv_w, W_out)
            H_out, cd_out = stats_2d(pre_fp, pre_q)

            res_out = encode_matrix_so4(W_out, H_out, cd_out, cb_i8, seed=10000 + li * 10 + 2, beta=args.beta)
            write_matrix(f"L{li}.out_proj", res_out, W_out.shape)
            layer_sqnrs.append(("out", -10 * math.log10(max(res_out["rel_H"], 1e-12))))
            y_op_q = pre_q @ res_out["What"].T
            del W_in, W_out, res_in, res_out, pre_fp, pre_q, H_out, cd_out
        else:
            qkv_key = _first_present(reader, lp + "self_attn.q_k_v_proj.weight")
            if qkv_key is not None:
                W_qkv = reader.load_f32(qkv_key)
            else:
                W_q = reader.load_f32(lp + "self_attn.q_proj.weight")
                W_k = reader.load_f32(lp + "self_attn.k_proj.weight")
                W_v = reader.load_f32(lp + "self_attn.v_proj.weight")
                W_qkv = np.concatenate([W_q, W_k, W_v], axis=0)
                del W_q, W_k, W_v
            W_o = reader.load_f32(_first_present(reader, lp + "self_attn.o_proj.weight", lp + "self_attn.out_proj.weight"))
            q_nw_k = _first_present(reader, lp + "self_attn.q_norm.weight", lp + "self_attn.q_layernorm.weight")
            k_nw_k = _first_present(reader, lp + "self_attn.k_norm.weight", lp + "self_attn.k_layernorm.weight")
            q_nw = reader.load_f32(q_nw_k) if q_nw_k else None
            k_nw = reader.load_f32(k_nw_k) if k_nw_k else None
            gate_key = _first_present(reader, lp + "self_attn.gate_proj.weight", lp + "self_attn.g_proj.weight")
            gate_w = reader.load_f32(gate_key) if gate_key else None
            if q_nw is not None:
                params[f"L{li}.q_norm"] = q_nw
            if k_nw is not None:
                params[f"L{li}.k_norm"] = k_nw
            if gate_w is not None:
                params[f"L{li}.gate_proj"] = gate_w

            res_qkv = encode_matrix_so4(W_qkv, H_op, cd_op, cb_i8, seed=10000 + li * 10 + 1, beta=args.beta)
            write_matrix(f"L{li}.qkv", res_qkv, W_qkv.shape)
            layer_sqnrs.append(("qkv", -10 * math.log10(max(res_qkv["rel_H"], 1e-12))))

            cos, sin = rope_cache[lt]
            sw = sliding_window if lt == "sliding_attention" else None
            y_op_fp, pre_fp = run_attn_op(x_op_fp, W_qkv, q_nw, k_nw, gate_w, W_o, cos, sin, n_heads, n_kv, head_dim, eps, sw, rope_style=rope_style)
            _, pre_q = run_attn_op(x_op_q, res_qkv["What"], q_nw, k_nw, gate_w, W_o, cos, sin, n_heads, n_kv, head_dim, eps, sw, rope_style=rope_style)
            H_o, cd_o = stats_2d(pre_fp, pre_q)

            res_o = encode_matrix_so4(W_o, H_o, cd_o, cb_i8, seed=10000 + li * 10 + 2, beta=args.beta)
            write_matrix(f"L{li}.o_proj", res_o, W_o.shape)
            layer_sqnrs.append(("o", -10 * math.log10(max(res_o["rel_H"], 1e-12))))
            y_op_q = pre_q @ res_o["What"].T
            del W_qkv, W_o, res_qkv, res_o, pre_fp, pre_q, H_o, cd_o

        del H_op, cd_op, x_op_fp, x_op_q
        if use_sandwich:
            y_op_fp = rmsnorm(y_op_fp, post_op_nw, eps)
            y_op_q = rmsnorm(y_op_q, post_op_nw, eps)
        X_fp = X_fp + y_op_fp
        X_q = X_q + y_op_q
        del y_op_fp, y_op_q

        x_ff_fp = rmsnorm(X_fp, ffn_nw, eps)
        x_ff_q = rmsnorm(X_q, ffn_nw, eps)
        H_ff, cd_ff = stats_2d(x_ff_fp, x_ff_q)

        W_1 = reader.load_f32(_first_present(reader, lp + "feed_forward.w1.weight", lp + "mlp.gate_proj.weight"))
        W_3 = reader.load_f32(_first_present(reader, lp + "feed_forward.w3.weight", lp + "mlp.up_proj.weight"))
        W_13 = np.concatenate([W_1, W_3], axis=0)
        del W_1, W_3
        res_13 = encode_matrix_so4(W_13, H_ff, cd_ff, cb_i8, seed=10000 + li * 10 + 3, beta=args.beta)
        write_matrix(f"L{li}.w13", res_13, W_13.shape)
        layer_sqnrs.append(("w13", -10 * math.log10(max(res_13["rel_H"], 1e-12))))

        h13_fp = x_ff_fp @ W_13.T
        mid_fp = mlp_activation(h13_fp[:, :, :I], mlp_act) * h13_fp[:, :, I:]
        del h13_fp, W_13
        h13_q = x_ff_q @ res_13["What"].T
        mid_q = mlp_activation(h13_q[:, :, :I], mlp_act) * h13_q[:, :, I:]
        del h13_q, res_13, H_ff, cd_ff, x_ff_fp, x_ff_q

        H_w2, cd_w2 = stats_2d(mid_fp, mid_q)
        W_2 = reader.load_f32(_first_present(reader, lp + "feed_forward.w2.weight", lp + "mlp.down_proj.weight"))
        res_2 = encode_matrix_so4(W_2, H_w2, cd_w2, cb_i8, seed=10000 + li * 10 + 4, beta=args.beta)
        write_matrix(f"L{li}.w2", res_2, W_2.shape)
        layer_sqnrs.append(("w2", -10 * math.log10(max(res_2["rel_H"], 1e-12))))

        y_ff_fp = mid_fp @ W_2.T
        y_ff_q = mid_q @ res_2["What"].T
        del W_2, res_2, mid_fp, mid_q, H_w2, cd_w2

        if use_sandwich:
            y_ff_fp = rmsnorm(y_ff_fp, post_ffn_nw, eps)
            y_ff_q = rmsnorm(y_ff_q, post_ffn_nw, eps)
        X_fp = X_fp + y_ff_fp
        X_q = X_q + y_ff_q
        del y_ff_fp, y_ff_q
        gc.collect()

        cos_l = float(np.sum(X_fp * X_q) / (np.linalg.norm(X_fp) * np.linalg.norm(X_q) + 1e-12))
        sq_str = " | ".join(f"{k}={v:.2f}dB" for k, v in layer_sqnrs)
        all_sqnrs.extend([v for _, v in layer_sqnrs])
        print(f"  [L{li:02d} {lt[:4]}] {sq_str} | hid_cos={cos_l:.5f} | {time.perf_counter() - t_l:.1f}s", flush=True)

    emb_nw = reader.load_f32(_first_present(reader, prefix + "embedding_norm.weight", prefix + "norm.weight"))
    params["embedding_norm"] = emb_nw
    X_fin_fp = rmsnorm(X_fp, emb_nw, eps)
    X_fin_q = rmsnorm(X_q, emb_nw, eps)
    cos_fin = float(np.sum(X_fin_fp * X_fin_q) / (np.linalg.norm(X_fin_fp) * np.linalg.norm(X_fin_q) + 1e-12))
    print(f"  [FINAL HIDDEN] cos(BF16, SO4-3.00) = {cos_fin:.5f} | mean layer SQNR_H = {np.mean(all_sqnrs):.2f} dB", flush=True)

    if not args.skip_lmhead:
        t_lm = time.perf_counter()
        H_lm, cd_lm = stats_2d(X_fin_fp, X_fin_q)
        lm_key = "lm_head.weight" if reader.has("lm_head.weight") else embed_key
        W_lm = reader.load_f32(lm_key)
        V_orig = W_lm.shape[0]
        V_pad = ((V_orig + 511) // 512) * 512
        if V_pad != V_orig:
            W_lm_p = np.zeros((V_pad, D), dtype=np.float32)
            W_lm_p[:V_orig] = W_lm
            W_lm = W_lm_p
        res_lm = encode_matrix_so4(W_lm, H_lm, cd_lm, cb_i8, seed=99999, beta=args.beta)
        write_matrix("lm_head", res_lm, W_lm.shape)
        lg_fp = X_fin_fp.reshape(-1, D)[-64:] @ W_lm[:V_orig].T
        lg_q = X_fin_q.reshape(-1, D)[-64:] @ res_lm["What"][:V_orig].T
        cos_lg = float(np.sum(lg_fp * lg_q) / (np.linalg.norm(lg_fp) * np.linalg.norm(lg_q) + 1e-12))
        top1 = float(np.mean(np.argmax(lg_fp, axis=-1) == np.argmax(lg_q, axis=-1)))
        print(f"  [lm_head {W_lm.shape}] SQNR_H={-10 * math.log10(res_lm['rel_H']):.2f}dB | logit_cos={cos_lg:.5f} | top1={top1 * 100:.1f}% | {time.perf_counter() - t_lm:.1f}s", flush=True)
        del W_lm, res_lm, H_lm, cd_lm

    w_file.close()
    np.savez(os.path.join(args.out, "params_so4.npz"), **params)
    with open(os.path.join(args.out, "manifest_so4.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    emb_out = os.path.join(args.out, "embed_tokens.bf16.bin")
    if not os.path.exists(emb_out):
        fn = reader.key_to_file[embed_key]
        info = reader.headers[fn][embed_key]
        off0, off1 = info["data_offsets"]
        with open(reader.files[fn], "rb") as fs, open(emb_out, "wb") as fd:
            fs.seek(reader.data_starts[fn] + off0)
            rem = off1 - off0
            while rem > 0:
                chunk = fs.read(min(rem, 16 * 1024 * 1024))
                fd.write(chunk)
                rem -= len(chunk)

    if args.export_unified:
        export_unified_companion_files(args.model, args.out, prefix)

    total_mb = offset / (1024 * 1024)
    print(f"=== DONE! Total unified weights_so4.bin = {total_mb:.1f} MiB | Wall time = {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
