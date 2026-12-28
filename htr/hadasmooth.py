"""Codec-agnostic HadaSmooth (BellXP/IncoherentFeedback, arXiv:2612.31016) QAT & offline weight folding.

Breaks the final-layer AdamW / residual-bus basis alignment loop (Links 1-3) during pretraining,
SFT, QAT, or logit-KL refit, cutting massive outlier channel energy by 54x-207x before folding
offline (`W_deploy <- W @ H`, FP64-accumulated, 0 runtime ops, 0 wire changes) for BOTH:
  - HTR-W1 / HTR-W1.1 (`rdna24` / `rdna24u` on gfx1151, helping close `HTR_SUDOT4=1` A8 vs A15)
  - HTR-SO4 (`SO4-3.00` / `SO4-5.00` on XDNA2 / CPU)

Supports:
  - Exact Sylvester Hadamard (d = 2^k)
  - Exact Paley Type-I (x) Sylvester Kronecker Hadamard (d = (q + 1) * 2^k for prime q == 3 mod 4;
    natively covers d = 768, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144, ...)
  - Exact block-diagonal H_128 fallback for any remaining d % 128 == 0 (e.g. d = 2304, 3584, 7168)
  - Untied lm_head (`HadaSmoothLinear`) and tied embeddings (`DualHadamardEmbedding`) with exact
    non-symmetric Paley-I transpose consistency (`H^T` on lookup, `H` on head -> identical `W @ H`).
"""
from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

# Primes q == 3 (mod 4) yielding Paley Type-I Hadamard atoms of order p = q + 1 (<= 108)
_PALEY1_PRIMES = (3, 7, 11, 19, 23, 31, 43, 47, 59, 67, 71, 79, 83, 103, 107)


def _sylvester_unnorm(n: int, dtype: torch.dtype = torch.float64, device=None) -> torch.Tensor:
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester order must be a power of 2, got {n}")
    H = torch.ones((1, 1), dtype=dtype, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


def _paley_type1_unnorm(p: int, dtype: torch.dtype = torch.float64, device=None) -> torch.Tensor:
    """Construct exact Paley Type-I Hadamard matrix of order p = q + 1 (q prime, q == 3 mod 4)."""
    q = p - 1
    if q not in _PALEY1_PRIMES:
        raise ValueError(f"Unsupported Paley-I order p={p} (q={q} not in supported primes == 3 mod 4)")
    # Legendre symbol chi(a) for a in 0..q-1
    qr = {(x * x) % q for x in range(1, q)}
    Q = torch.zeros((q, q), dtype=dtype, device=device)
    for i in range(q):
        for j in range(q):
            diff = (i - j) % q
            if diff != 0:
                Q[i, j] = 1.0 if diff in qr else -1.0
    # H = [[1, 1^T], [-1, Q + I]] -> H^T H = (q + 1) I = p I
    H = torch.empty((p, p), dtype=dtype, device=device)
    H[0, 0] = 1.0
    H[0, 1:] = 1.0
    H[1:, 0] = -1.0
    H[1:, 1:] = Q + torch.eye(q, dtype=dtype, device=device)
    return H


def factorize_hadamard_dim(dim: int, block_size: Optional[int] = None) -> tuple[str, int, int]:
    """Choose exact orthonormal Hadamard factorization for `dim`.

    Returns `(mode, p, q)`:
      - `("sylvester", 1, dim)` when dim is a power of 2 (and block_size is None)
      - `("kronecker", p, q)` when dim = p * q with Paley-I order p and power-of-2 q
      - `("block", dim // b, b)` using exact block-diagonal Sylvester H_b (default b=128)
    """
    if dim < 2:
        raise ValueError(f"Hadamard dim must be >= 2, got {dim}")
    if block_size is not None:
        if block_size < 2 or (block_size & (block_size - 1)) != 0 or (dim % block_size) != 0:
            raise ValueError(f"block_size={block_size} must be a power of 2 dividing dim={dim}")
        return ("block", dim // block_size, block_size)

    if (dim & (dim - 1)) == 0:
        return ("sylvester", 1, dim)

    # Extract largest power-of-2 factor q_pow so dim = odd * q_pow
    # Then test Paley-I orders p = (q_prime + 1) dividing dim where dim // p is a power of 2.
    best = None
    for q_prime in _PALEY1_PRIMES:
        p = q_prime + 1
        if dim % p == 0:
            q = dim // p
            if q >= 1 and (q & (q - 1)) == 0:
                best = ("kronecker", p, q)
                break
    if best is not None:
        return best

    # Fallback: largest power-of-2 block size <= 128 dividing dim (matches HTR's 128-wide RHT tiles!)
    for b in (128, 64, 32, 16, 8, 4, 2):
        if dim % b == 0:
            return ("block", dim // b, b)
    raise ValueError(f"dim={dim} is not divisible by any power-of-2 Hadamard block size >= 2")


class HadamardRotator(nn.Module):
    """Memory-efficient exact orthonormal Hadamard operator `H` (`H^T H = H H^T = I_d`).

    Applies:
      - `rotate_act(x)`    = `x @ H^T`  (column-vector form `H x`, used before `lm_head`)
      - `rotate_weight(W)` = `W @ H`    (row-vector form `w H`, used for offline folding & tied embed)
    so that `F.linear(rotate_act(x), W) == F.linear(x, rotate_weight(W))` to machine precision,
    even for skew-symmetric Paley-I atoms where `H^T != H`.
    """

    def __init__(self, dim: int, block_size: Optional[int] = None, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.dim = int(dim)
        self.mode, self.p, self.q = factorize_hadamard_dim(self.dim, block_size=block_size)
        if self.mode == "sylvester":
            # Factor large powers of 2 as Kronecker (p_s x q_s) to keep factor buffers tiny (< 1 MB)
            # e.g. 4096 = 64 x 64 -> two 64x64 buffers instead of one 4096x4096 (64 MB)!
            if self.q > 128:
                bits = int(round(math.log2(self.q)))
                b1 = bits // 2
                self.p = 1 << b1
                self.q = 1 << (bits - b1)
                hp = _sylvester_unnorm(self.p, torch.float64) / math.sqrt(self.p)
                hq = _sylvester_unnorm(self.q, torch.float64) / math.sqrt(self.q)
                self.mode = "kronecker"
                self.register_buffer("H_p", hp.to(dtype), persistent=False)
                self.register_buffer("H_q", hq.to(dtype), persistent=False)
            else:
                hq = _sylvester_unnorm(self.q, torch.float64) / math.sqrt(self.q)
                self.register_buffer("H_p", torch.ones((1, 1), dtype=dtype), persistent=False)
                self.register_buffer("H_q", hq.to(dtype), persistent=False)
        elif self.mode == "kronecker":
            hp = _paley_type1_unnorm(self.p, torch.float64) / math.sqrt(self.p)
            hq = _sylvester_unnorm(self.q, torch.float64) / math.sqrt(self.q)
            self.register_buffer("H_p", hp.to(dtype), persistent=False)
            self.register_buffer("H_q", hq.to(dtype), persistent=False)
        else:
            # Block-diagonal H_q repeated p = dim // q times
            hq = _sylvester_unnorm(self.q, torch.float64) / math.sqrt(self.q)
            self.register_buffer("H_p", torch.ones((1, 1), dtype=dtype), persistent=False)
            self.register_buffer("H_q", hq.to(dtype), persistent=False)

    def _factors_for(self, x: torch.Tensor, acc_dtype: Optional[torch.dtype] = None):
        dt = acc_dtype or x.dtype
        hp = self.H_p.to(device=x.device, dtype=dt)
        hq = self.H_q.to(device=x.device, dtype=dt)
        return hp, hq

    def rotate_act(self, x: torch.Tensor) -> torch.Tensor:
        """Compute `x @ H^T` (i.e. `H x` in column-vector notation) for `[..., dim]`."""
        orig_shape = x.shape
        assert orig_shape[-1] == self.dim
        hp, hq = self._factors_for(x)
        if self.mode == "sylvester":
            return (x.reshape(-1, self.dim) @ hq.T).reshape(orig_shape)
        if self.mode == "block":
            return (x.reshape(-1, self.p, self.q) @ hq.T).reshape(orig_shape)
        # Kronecker H = H_p (x) H_q: (H x)_{a,b} = (H_p X H_q^T)_{a,b}
        X = x.reshape(-1, self.p, self.q)
        Y = torch.matmul(X, hq.T)
        Y = torch.matmul(hp, Y)
        return Y.reshape(orig_shape)

    def rotate_weight(self, W: torch.Tensor, *, fp64: bool = False) -> torch.Tensor:
        """Compute `W @ H` for `[..., dim]` (exact deploy fold & tied-embedding dual transform)."""
        orig_shape = W.shape
        orig_dt = W.dtype
        assert orig_shape[-1] == self.dim
        acc_dt = torch.float64 if fp64 else orig_dt
        Wf = W.to(acc_dt)
        hp, hq = self._factors_for(Wf, acc_dtype=acc_dt)
        if self.mode == "sylvester":
            out = (Wf.reshape(-1, self.dim) @ hq).reshape(orig_shape)
        elif self.mode == "block":
            out = (Wf.reshape(-1, self.p, self.q) @ hq).reshape(orig_shape)
        else:
            # Kronecker H = H_p (x) H_q: row-major (W H)_{c,e} = (H_p^T W_r H_q)_{c,e}
            Wr = Wf.reshape(-1, self.p, self.q)
            Y = torch.matmul(Wr, hq)
            out = torch.matmul(hp.T, Y).reshape(orig_shape)
        return out.to(orig_dt) if fp64 else out

    @torch.no_grad()
    def to_dense(self, dtype: torch.dtype = torch.float64, device=None) -> torch.Tensor:
        """Materialize full `[dim, dim]` matrix `H` (for unit tests / small dims)."""
        eye = torch.eye(self.dim, dtype=dtype, device=device or self.H_q.device)
        return self.rotate_weight(eye, fp64=(dtype == torch.float64)).to(dtype)


def build_hadamard(dim: int, device=None, dtype: torch.dtype = torch.float64, block_size: Optional[int] = None) -> torch.Tensor:
    """Return materialized orthonormal `[dim, dim]` Hadamard matrix `H` (`H^T H = I`)."""
    rot = HadamardRotator(dim, block_size=block_size, dtype=torch.float64)
    return rot.to_dense(dtype=dtype, device=device)


class HadaSmoothLinear(nn.Module):
    """Training wrapper for `lm_head` (or any linear) inserting fixed orthonormal `H` before `W`."""

    def __init__(self, linear: nn.Linear, block_size: Optional[int] = None):
        super().__init__()
        self.linear = linear
        self.rotator = HadamardRotator(linear.in_features, block_size=block_size, dtype=torch.float64)

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> Optional[nn.Parameter]:
        return self.linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.rotator.rotate_act(x))

    @torch.no_grad()
    def fold(self, row_chunk: int = 16384) -> nn.Linear:
        """Fold `W_deploy <- W @ H` in row-chunked FP64 accumulation (low VRAM) and return unwrapped `nn.Linear`."""
        W = self.linear.weight.data
        for lo in range(0, W.shape[0], row_chunk):
            hi = min(W.shape[0], lo + row_chunk)
            W[lo:hi].copy_(self.rotator.rotate_weight(W[lo:hi], fp64=True))
        return self.linear


class DualHadamardEmbedding(nn.Module):
    """Symmetric Dual-Hadamard wrapper for tied input embeddings (`E_deploy <- W @ H`)."""

    def __init__(self, embedding: nn.Embedding, rotator: HadamardRotator):
        super().__init__()
        self.embedding = embedding
        self.rotator = rotator

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.rotator.rotate_weight(self.embedding(input_ids), fp64=False)

    @torch.no_grad()
    def fold(self, already_folded_shared_weight: bool = False) -> nn.Embedding:
        """Fold `E_deploy <- E @ H` unless weight is tied with an already-folded `HadaSmoothLinear`."""
        if not already_folded_shared_weight:
            e_folded = self.rotator.rotate_weight(self.embedding.weight.data, fp64=True)
            self.embedding.weight.data.copy_(e_folded)
        return self.embedding


def _get_submod(root: nn.Module, dotted: str) -> nn.Module:
    cur = root
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def _set_submod(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], mod)


def _find_lm_head_name(model: nn.Module, explicit: Optional[str] = None) -> str:
    if explicit is not None:
        return explicit
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if out_emb is not None:
        for nm, mod in model.named_modules():
            if mod is out_emb:
                return nm
    for cand in ("lm_head", "head", "output"):
        if hasattr(model, cand) and isinstance(getattr(model, cand), nn.Linear):
            return cand
    raise ValueError("Could not locate output lm_head Linear module; pass lm_head_name explicitly")


def _find_final_norm_module(model: nn.Module) -> Optional[nn.Module]:
    for cand in ("model.norm", "transformer.ln_f", "backbone.norm_f", "norm", "ln_f"):
        try:
            m = _get_submod(model, cand)
            if hasattr(m, "weight") and isinstance(m.weight, nn.Parameter) and m.weight.ndim == 1:
                return m
        except AttributeError:
            continue
    return None


def apply_hadasmooth(
    model: nn.Module,
    *,
    freeze_final_norm: bool = False,
    block_size: Optional[int] = None,
    lm_head_name: Optional[str] = None,
    pre_rotate: bool = False,
) -> nn.Module:
    """Wrap `lm_head` (and tied input embedding, if weight-tied) with HadaSmooth for QAT/SFT/refit.

    Args:
        model: CausalLM or custom nn.Module.
        freeze_final_norm: If True, locks final RMSNorm/LayerNorm gamma (`requires_grad=False`)
            for the `Frozen-gamma` outlier-suppression bonus (arXiv:2612.31016).
        block_size: Optional explicit power-of-2 block size (e.g. 128); default auto-selects
            full-dim Sylvester or Paley-I (x) Sylvester.
        lm_head_name: Optional dotted path to output head linear.
    """
    head_name = _find_lm_head_name(model, lm_head_name)
    head_mod = _get_submod(model, head_name)
    if isinstance(head_mod, HadaSmoothLinear):
        return model
    if not isinstance(head_mod, nn.Linear):
        raise TypeError(f"{head_name} must be an uncompressed nn.Linear, got {type(head_mod).__name__}")

    wrapped_head = HadaSmoothLinear(head_mod, block_size=block_size)
    if pre_rotate:
        # Pretrained QAT/kl_refit exact step-0 equivalence: W_train <- W_orig @ H^T in chunked FP64!
        # Guarantees both HadaSmoothLinear `(x @ H^T) @ W_train^T == x @ W_orig^T` AND tied
        # DualHadamardEmbedding `W_train[ids] @ H == W_orig[ids]` with 0 step-0 shock!
        with torch.no_grad():
            W = head_mod.weight.data
            for lo in range(0, W.shape[0], 16384):
                hi = min(W.shape[0], lo + 16384)
                W[lo:hi].copy_(wrapped_head.rotator.rotate_act(W[lo:hi].to(torch.float64)).to(W.dtype))
    _set_submod(model, head_name, wrapped_head)

    # Detect weight-tied input embedding and wrap with exact DualHadamardEmbedding
    head_ptr = head_mod.weight.data_ptr()
    for nm, mod in list(model.named_modules()):
        if isinstance(mod, nn.Embedding) and mod.weight.data_ptr() == head_ptr:
            _set_submod(model, nm, DualHadamardEmbedding(mod, wrapped_head.rotator))

    if freeze_final_norm:
        fnorm = _find_final_norm_module(model)
        if fnorm is not None:
            fnorm.weight.requires_grad_(False)

    return model


@torch.no_grad()
def fold_hadamard_weights(model: nn.Module) -> nn.Module:
    """Offline-fold all `HadaSmoothLinear` / `DualHadamardEmbedding` wrappers (`W_deploy <- W @ H`).

    Unwraps modules back to standard `nn.Linear` / `nn.Embedding` with 0 runtime ops and
    exact tied-weight preservation ready for HTR-W1.1 (`rdna24`/`rdna24u`) or HTR-SO4 encoding.
    """
    folded_ptrs: set[int] = set()
    for nm, mod in list(model.named_modules()):
        if isinstance(mod, HadaSmoothLinear):
            ptr = mod.linear.weight.data_ptr()
            unwrapped = mod.fold()
            folded_ptrs.add(ptr)
            _set_submod(model, nm, unwrapped)

    for nm, mod in list(model.named_modules()):
        if isinstance(mod, DualHadamardEmbedding):
            ptr = mod.embedding.weight.data_ptr()
            unwrapped = mod.fold(already_folded_shared_weight=(ptr in folded_ptrs))
            folded_ptrs.add(ptr)
            _set_submod(model, nm, unwrapped)

    return model


@torch.no_grad()
def compute_mvf(x: torch.Tensor) -> float:
    """Mean-Vector Energy Fraction (arXiv:2612.31016 Eq. 1): `||E[x]||^2 / E[||x||^2]`."""
    xf = x.float().reshape(-1, x.shape[-1])
    mean_e = xf.mean(dim=0).pow(2).sum().item()
    tot_e = xf.pow(2).sum(dim=-1).mean().item()
    return float(mean_e / max(tot_e, 1e-12))
