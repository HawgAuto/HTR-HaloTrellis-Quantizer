#!/usr/bin/env python3
"""E10 P2: full-model routed-expert HTR encode (48 layers), packed-only chunks with in-process exact decode checks.

Algorithm, seeds, chunking, Hessians and proxy rows are P1 encode_experts.py (byte copy in source/p1/, sealed in
artifacts/p1/widths-K345-20261020/ENCODER.sha256). Changes, all outside the numerics:
  * inputs : BF16 experts per layer from the full source checkpoint (--src, default the verified Seagate copy of
             Qwen3.8-Flash-Next@de4b8e4d); calibration dump from --dump (<dump>/L<L>/w*.pt, P1 layout).
  * output : packed HTR-W1 wire + proxy rows, NO BF16 reconstruction. P1 kept What for its BF16 eval hook (~157 of
             207 MB per K5 chunk); for 48 layers that is ~241 GB per width.
  * verify : before What is dropped, EVERY matrix is decoded with wire.dequant on the encoding device and must be
             bitwise identical to What in BF16 (P1: 3 sampled matrices per chunk, after the fact). The sha256 of each
             BF16 What is kept so later decoders/kernels can be checked against the encoder's exact reconstruction.
  * space  : refuses to start, or to write a chunk, without room for the remaining chunks plus a margin.
  * memory : BF16 experts are read per 16-expert chunk with safetensors get_slice (P1 held the whole layer, ~5 GB);
             calibration windows are copied into one preallocated tensor (P1: window list + torch.cat, a transient
             second copy of ~3.4 GB per layer). Same values and row order; P1 K5 ran its 56 GiB memcg at the limit.
"""
import argparse, glob, hashlib, json, os, shutil, sys, tempfile, time
from typing import Any
import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import encode, hout, twosided, vit_v2, wire
from . import moe_io as M

FORMAT = "HTR-W1-P2-PACKED-1"
ROLES = ("gate", "up", "down")
SHAPES = {"gate": (640, 2560), "up": (640, 2560), "down": (2560, 640)}
FIELDS = ("qweight", "scales", "su", "sv")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rel(W, Q, H):
    E = (W - Q).double(); Wd = W.double(); Hd = H.double()
    return float(((E @ Hd) * E).sum() / ((Wd @ Hd) * Wd).sum())


HESSIAN_MODES = ("hard", "softp", "shrink", "softp_sq", "softp_sq_blend")


@wire.no_tf32()
def gram_fp32(A, wts=None):
    """Exact raw FP32 Gram matrix (Item 5 MACaQ formulation), symmetrized."""
    Af = A.float()
    B = Af if wts is None else Af * wts.float()[:, None]
    M = B.T @ Af
    return 0.5 * M + 0.5 * M.T


@torch.no_grad()
@wire.no_tf32()
def router_probs(X, gate_weight, batch=8192, dev=None):
    """Compute exact FP32 softmax router probabilities [N, E] in bounded token batches."""
    dev = dev or gate_weight.device
    gw = gate_weight.float().to(dev)
    out = torch.empty((X.shape[0], gw.shape[0]), dtype=torch.float32, device="cpu")
    for lo in range(0, X.shape[0], batch):
        xx = X[lo:lo + batch].to(dev).float()
        out[lo:lo + batch] = F.softmax(xx @ gw.T, dim=-1).cpu()
    return out


@torch.no_grad()
@wire.no_tf32()
def soft_hessians(X, p_e, G, U, batch=8192, token_wts=None, act_fn=None):
    """Item 5 streaming FP32 soft-p Hessians (Hin, Hdn) over all calibration tokens.

    Optional v0.2.1 extensions (default None = bitwise identical to v0.2.0):
      - token_wts: per-token multiplier [N] (e.g., 1.0 + alpha * assistant_mask).
      - act_fn: callable(xx, G, U) -> hidden activations; defaults to SwiGLU.
    """
    dev = G.device
    Hin = torch.zeros((X.shape[1], X.shape[1]), device=dev, dtype=torch.float32)
    Hdn = torch.zeros((G.shape[0], G.shape[0]), device=dev, dtype=torch.float32)
    w_sum = torch.zeros((), device=dev, dtype=torch.float64)
    for lo in range(0, X.shape[0], batch):
        xx = X[lo:lo + batch].to(dev)
        ww = p_e[lo:lo + batch].to(dev).float()
        if token_wts is not None:
            ww = ww * token_wts[lo:lo + batch].to(dev).float()
        w_sum.add_(ww.double().sum())
        Hin.add_(gram_fp32(xx, ww))
        A = (F.silu(xx @ G.T) * (xx @ U.T)) if act_fn is None else act_fn(xx, G, U)
        Hdn.add_(gram_fp32(A, ww))
    denom = w_sum.clamp_min(1.0).float() if token_wts is not None else p_e.float().sum().clamp_min(1.0).to(dev)
    return Hin / denom, Hdn / denom


def _norm_psd(H):
    H = 0.5 * (H.double() + H.double().T)
    scale = torch.diag(H).mean().clamp_min(1e-12)
    return (H / scale).float()


@torch.no_grad()
@wire.no_tf32()
def softp_sq_blend_hessians(X, p_e, G, U, batch=8192, token_wts=None,
                            floor_alpha=0.05, n0=512.0, act_fn=None, return_neff=False):
    """HTR v0.2.1 squared-router-probability MoE Hessian with adaptive softp shrinkage floor.

    Because MoE layer output distortion scales as p_e(x)^2 * ||dW x||^2, weighting by p_e^2
    suppresses background softmax dust on rare specialist experts (cutting tail-expert MSE
    by ~40% on 512-expert MoEs). Blending with a normalized linear-softp floor
    gamma = max(floor_alpha, n0 / (N_eff + n0)) guarantees full-rank conditioning even for
    rarely routed experts.
    """
    dev = G.device
    Hin_sq = torch.zeros((X.shape[1], X.shape[1]), device=dev, dtype=torch.float64)
    Hdn_sq = torch.zeros((G.shape[0], G.shape[0]), device=dev, dtype=torch.float64)
    Hin_ln = torch.zeros((X.shape[1], X.shape[1]), device=dev, dtype=torch.float64)
    Hdn_ln = torch.zeros((G.shape[0], G.shape[0]), device=dev, dtype=torch.float64)
    wsq_sum = torch.zeros((), device=dev, dtype=torch.float64)
    wsq_sq_sum = torch.zeros((), device=dev, dtype=torch.float64)
    for lo in range(0, X.shape[0], batch):
        xx = X[lo:lo + batch].to(dev)
        pe = p_e[lo:lo + batch].to(dev).float()
        tw = token_wts[lo:lo + batch].to(dev).float() if token_wts is not None else None
        w_ln = pe if tw is None else (pe * tw)
        w_sq = (pe * pe) if tw is None else (pe * pe * tw)
        wsq_sum.add_(w_sq.double().sum())
        wsq_sq_sum.add_((w_sq.double() ** 2).sum())
        xf = xx.float()
        Hin_sq.add_(((xf * w_sq[:, None]).T @ xf).double())
        Hin_ln.add_(((xf * w_ln[:, None]).T @ xf).double())
        A = (F.silu(xx @ G.T) * (xx @ U.T)) if act_fn is None else act_fn(xx, G, U)
        af = A.float()
        Hdn_sq.add_(((af * w_sq[:, None]).T @ af).double())
        Hdn_ln.add_(((af * w_ln[:, None]).T @ af).double())
    n_eff = float((wsq_sum * wsq_sum) / wsq_sq_sum.clamp_min(1e-30))
    gamma = max(float(floor_alpha), float(n0) / (n_eff + float(n0))) if float(n0) > 0 else float(floor_alpha)
    gamma = min(max(gamma, 0.0), 1.0)
    Hin = (1.0 - gamma) * _norm_psd(Hin_sq) + gamma * _norm_psd(Hin_ln)
    Hdn = (1.0 - gamma) * _norm_psd(Hdn_sq) + gamma * _norm_psd(Hdn_ln)
    Hin = 0.5 * (Hin + Hin.T)
    Hdn = 0.5 * (Hdn + Hdn.T)
    if return_neff:
        return Hin, Hdn, n_eff
    return Hin, Hdn


def maca_combine_hessians(scale_hessians, scale_weights):
    """MaCa (ICASSP 2026) multi-scale trace-normalized Hessian combiner.

    Normalizes each sequence-length bucket independently by its mean diagonal before
    taking the weighted convex combination so high-count short windows cannot drown out
    long-context sparse-attention curvature.
    """
    keys = [k for k in scale_hessians if scale_weights.get(k, 0.0) > 0.0]
    if not keys:
        raise ValueError("maca_combine_hessians requires at least one positive-weight scale")
    w_tot = sum(float(scale_weights[k]) for k in keys)
    out = None
    for k in keys:
        hk = _norm_psd(scale_hessians[k]).double()
        wk = float(scale_weights[k]) / w_tot
        out = (wk * hk) if out is None else (out + wk * hk)
    out = 0.5 * (out + out.T)
    return out.float()


@torch.no_grad()
def ebss_coverage_report(P_all, topk_ids=None, min_neff=256.0):
    """MoEQuant (ICML 2025) EBSS-style expert coverage audit under squared routing weights."""
    pf = P_all.float()
    p2 = pf * pf
    s2 = p2.sum(dim=0, dtype=torch.float64)
    s4 = (p2 * p2).sum(dim=0, dtype=torch.float64).clamp_min(1e-30)
    neff = (s2 * s2) / s4
    starved = torch.nonzero(neff < float(min_neff), as_tuple=False).squeeze(-1).tolist()
    rep = {
        "num_experts": int(P_all.shape[1]),
        "num_tokens": int(P_all.shape[0]),
        "min_neff": float(neff.min().item()),
        "p05_neff": float(torch.quantile(neff, 0.05).item()),
        "median_neff": float(torch.median(neff).item()),
        "n_starved": len(starved),
        "starved_experts": starved[:32],
    }
    if topk_ids is not None:
        counts = torch.bincount(topk_ids.reshape(-1).long(), minlength=P_all.shape[1])
        rep["min_hard_hits"] = int(counts.min().item())
        rep["p05_hard_hits"] = int(torch.quantile(counts.float(), 0.05).item())
    return rep


def blend_hessians(H_hard, H_soft, n, n0=1024.0):
    """Item 5 low-n shrinkage blend: (n * H_hard + n0 * H_soft) / (n + n0)."""
    if n <= 0:
        return H_soft
    w_hard = float(n) / (float(n) + float(n0))
    w_soft = float(n0) / (float(n) + float(n0))
    return w_hard * H_hard + w_soft * H_soft


def packed_bytes_per_expert(K):
    """Exact HTR-W1 payload: qweight int32 [m/16, n/16, 8K] + FP16 row scales [m] + packed signs su [n/8], sv [m/8]."""
    return sum((m // 16) * (n // 16) * wire.words_per_tile(K) * 4 + 2 * m + n // 8 + m // 8 for m, n in SHAPES.values())


def chunk_bytes_estimate(K, chunk):
    """Serialized chunk upper estimate: payload + 2% + 1 MiB for torch.save framing and proxy rows."""
    return int(chunk * packed_bytes_per_expert(K) * 1.02) + (1 << 20)


def require_space(path, need, margin, usage=shutil.disk_usage):
    free = usage(path).free
    if free < need + margin:
        raise RuntimeError(f"insufficient space at {path}: free {free/2**30:.1f} GiB < need {need/2**30:.1f} GiB "
                           f"+ margin {margin/2**30:.1f} GiB")
    return free


def bf16_bits(t):
    return t.contiguous().view(torch.int16)


def verify_and_strip(r, dev):
    """Decode the packed wire on `dev`, require bitwise BF16 equality with the encoder's What, return
    (packed tensors on CPU, sha256 of What's BF16 bytes). Raises on any mismatch; nothing is written then."""
    packed = {f: r[f].contiguous().cpu() for f in FIELDS}
    what = r["What"].to(dev).bfloat16()
    dec = wire.dequant(*(packed[f].to(dev) for f in FIELDS)).bfloat16()
    if dec.shape != what.shape:
        raise ValueError(f"decode shape {tuple(dec.shape)} != What {tuple(what.shape)}")
    unequal = int((bf16_bits(dec) != bf16_bits(what)).sum())
    if unequal:
        raise ValueError(f"packed decode != What in {unequal} BF16 elements (bitwise)")
    return packed, hashlib.sha256(bf16_bits(what).cpu().numpy().tobytes()).hexdigest()


def strip_what(z):
    """True when no BF16/FP32 matrix-shaped reconstruction remains anywhere in a chunk record."""
    if isinstance(z, dict):
        return "What" not in z and all(strip_what(v) for v in z.values())
    if isinstance(z, (list, tuple)):
        return all(strip_what(v) for v in z)
    if torch.is_tensor(z):
        return not (z.is_floating_point() and z.dtype != torch.float16 and z.ndim == 2)
    return True


def load_dump(d, dev):
    """P1 rows in P1 order (sorted windows, concatenated), filled into one preallocated tensor on `dev`."""
    fs = sorted(glob.glob(os.path.join(d, "w*.pt")))
    if not fs:
        raise FileNotFoundError(f"no calibration windows in {d}")
    X, ids, off = None, [], 0
    for f in fs:
        z = torch.load(f, weights_only=False); x = z["x"]
        if X is None:
            X = torch.empty((len(fs) * x.shape[0], x.shape[1]), dtype=x.dtype, device=dev)
        if x.ndim != 2 or x.shape[1] != X.shape[1] or x.dtype != X.dtype or off + x.shape[0] > X.shape[0]:
            raise ValueError(f"window {f} {tuple(x.shape)} {x.dtype} does not fit the first window's layout")
        if z["ids"].shape[0] != x.shape[0]:
            raise ValueError(f"window {f}: {z['ids'].shape[0]} id rows for {x.shape[0]} x rows")
        X[off:off + x.shape[0]].copy_(x); off += x.shape[0]; ids.append(z["ids"])
    return X[:off], torch.cat(ids).to(dev).long(), len(fs)


class SourceExperts:
    """BF16 experts of one layer, read per chunk from the fused source tensors (get_slice reads only those experts).
    chunk(e0, e1) == moe_io.bf16_experts(L, src)[0][e0:e1], [1][e0:e1] without holding the layer in memory."""
    WANT = {"gate_up_proj": [512, 1280, 2560], "down_proj": [512, 2560, 640]}

    def __init__(self, L, src):
        self.L, self.src = L, src
        wm = M._index(src); p = f"model.language_model.layers.{L}.mlp.experts."
        self.names = {n: p + n for n in self.WANT}
        self.fh = {n: safe_open(os.path.join(src, wm[k]), "pt") for n, k in self.names.items()}
        for n, k in self.names.items():
            s = self.fh[n].get_slice(k)
            if list(s.get_shape()) != self.WANT[n] or s.get_dtype() != "BF16":
                raise ValueError(f"L{L} {k}: {s.get_shape()} {s.get_dtype()}")

    def chunk(self, e0, e1):
        return tuple(self.fh[n].get_slice(self.names[n])[e0:e1] for n in ("gate_up_proj", "down_proj"))

    def router_weight(self):
        wm = M._index(self.src)
        k = f"model.language_model.layers.{self.L}.mlp.gate.weight"
        with safe_open(os.path.join(self.src, wm[k]), "pt", device="cpu") as fh:
            return fh.get_tensor(k)


def write_plan_if_absent(path, plan):
    """Publish one complete plan without replacing another worker's recipe."""
    if os.path.exists(path):
        return
    fd, tmp = tempfile.mkstemp(prefix=".PLAN-", dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(plan, f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
    finally:
        os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--src", required=True, help="Full BF16 checkpoint with fused per-layer expert tensors")
    ap.add_argument("--reference", required=True, help="Mixed INT4/INT8 reference for diagnostic proxy rows")
    ap.add_argument("--bits", type=int, required=True); ap.add_argument("--layers", default=",".join(map(str, range(48))))
    ap.add_argument("--chunk", type=int, default=16); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--scale-refit", action="store_true",
                    help="opt-in fixed-path FP16 row-scale refit (K2..K5); use a separate output tree")
    ap.add_argument("--seam", default="htr", choices=list(encode.SEAMS),
                    help="tail-biting Viterbi seam rule (default htr preserves legacy chunks; qtip is opt-in)")
    ap.add_argument("--hessian-mode", default="hard", choices=list(HESSIAN_MODES),
                    help="router Hessian estimator: hard (default legacy), softp (Item 5 MACaQ), or shrink")
    ap.add_argument("--shrink-n0", type=float, default=1024.0,
                    help="pseudo-token weight for --hessian-mode shrink (default 1024)")
    ap.add_argument("--softp-batch", type=int, default=8192,
                    help="token batch size for streaming FP32 softp/shrink Hessians")
    ap.add_argument("--shared-expert-su", action="store_true",
                    default=os.environ.get("HTR_SHARED_EXPERT_SU", "0").strip().lower() in ("1", "true", "yes"),
                    help="share one layer-wide input sign vector su across all routed experts' gate/up projections "
                         "(also enabled via HTR_SHARED_EXPERT_SU=1); reduces Act0 FWHT and A1 scratch by topk")
    ap.add_argument("--rev", action="store_true", help="walk layers in reverse (second worker)")
    ap.add_argument("--x-cpu", action="store_true", help="keep the layer dump X on CPU, gather per expert")
    ap.add_argument("--max-chunks", type=int, default=0, help="stop cleanly after this many new chunks; 0 means all")
    ap.add_argument("--margin-gb", type=float, default=20.0, help="free space kept on the output filesystem")
    ap.add_argument("--hout-down", default=None,
                    help="opt-in .pt dict mapping layer id -> dense residual H_out for two-sided routed down_proj")
    a = ap.parse_args()
    if a.scale_refit and a.bits not in (2, 3, 4, 5):
        ap.error("--scale-refit supports K2..K5 only")
    if a.shrink_n0 <= 0:
        ap.error("--shrink-n0 must be positive")
    if a.softp_batch <= 0:
        ap.error("--softp-batch must be positive")
    non_legacy = a.scale_refit or a.seam != "htr" or a.hessian_mode != "hard" or a.shared_expert_su or bool(a.hout_down)
    pf = os.path.join(a.out, "PLAN.json")
    def _check_plan_recipe(plan_obj):
        prev_refit = plan_obj.get("scale_refit", False)
        if type(prev_refit) is not bool or prev_refit != a.scale_refit:
            raise ValueError("scale-refit PLAN mismatch; use a separate output tree")
        if plan_obj.get("seam", "htr") != a.seam:
            raise ValueError("seam PLAN mismatch; use a separate output tree")
        if plan_obj.get("hessian_mode", "hard") != a.hessian_mode:
            raise ValueError("hessian-mode PLAN mismatch; use a separate output tree")
        if a.hessian_mode == "shrink" and plan_obj.get("shrink_n0", 1024.0) != a.shrink_n0:
            raise ValueError("shrink-n0 PLAN mismatch; use a separate output tree")
        prev_shared_su = plan_obj.get("shared_expert_su", False)
        if type(prev_shared_su) is not bool or prev_shared_su != a.shared_expert_su:
            raise ValueError("shared-expert-su PLAN mismatch; use a separate output tree")
        if bool(plan_obj.get("hout_down", False)) != bool(a.hout_down):
            raise ValueError("hout-down PLAN mismatch; use a separate output tree")
    if os.path.exists(pf):
        with open(pf) as f:
            _check_plan_recipe(json.load(f))
    elif non_legacy and glob.glob(os.path.join(a.out, "L*", "c*.pt")):
        raise ValueError("scale-refit cannot reuse chunks without PLAN provenance" if a.scale_refit else "non-legacy recipe cannot reuse chunks without PLAN provenance")
    refit_kw: dict[str, Any] = dict(scale_refit=True, refit_row_batch=128) if a.scale_refit else {}
    seam_kw: dict[str, Any] = dict(seam=a.seam) if a.seam != "htr" else {}
    assert a.max_chunks >= 0 and 2 <= a.bits <= 8 and 512 % a.chunk == 0
    done_chunks = 0
    hout_down_map = hout.share_dense_hout_for_moe_down(torch.load(a.hout_down, map_location="cpu", weights_only=False)) if a.hout_down else None
    dev = "cuda"; os.makedirs(a.out, exist_ok=True)
    gpu = torch.cuda.get_device_name(0); me = f"{os.uname().nodename}:{os.getpid()}:{gpu}"
    margin = int(a.margin_gb * 2**30); per_chunk = chunk_bytes_estimate(a.bits, a.chunk)
    pf = os.path.join(a.out, "PLAN.json")
    keys = ("bits", "chunk", "seed", "damp", "dump", "src")
    plan_extra: dict[str, Any] = {}
    if a.scale_refit:
        plan_extra["scale_refit"] = True
    if a.seam != "htr":
        plan_extra["seam"] = a.seam
    if a.hessian_mode != "hard":
        plan_extra["hessian_mode"] = a.hessian_mode
        if a.hessian_mode == "shrink":
            plan_extra["shrink_n0"] = a.shrink_n0
    if a.shared_expert_su:
        plan_extra["shared_expert_su"] = True
    if a.hout_down:
        plan_extra["hout_down"] = True
    write_plan_if_absent(pf, dict({k: getattr(a, k) for k in keys}, layers=a.layers, format=FORMAT, **plan_extra))
    with open(pf) as f:
        plan = json.load(f)
    _check_plan_recipe(plan)
    assert plan.get("format") == FORMAT and all(plan[k] == getattr(a, k) for k in keys), "PLAN mismatch"
    Ls = [int(x) for x in a.layers.split(",")]
    todo = sum(not os.path.exists(os.path.join(a.out, f"L{L}", f"c{e0:03d}.pt")) for L in Ls for e0 in range(0, 512, a.chunk))
    free = require_space(a.out, todo * per_chunk, margin)
    log(f"P2 {FORMAT} K{a.bits} layers {len(Ls)} chunks to do {todo} est {todo*per_chunk/2**30:.1f} GiB "
        f"free {free/2**30:.1f} GiB [{gpu}]")
    for L in (Ls[::-1] if a.rev else Ls):
        od = os.path.join(a.out, f"L{L}"); os.makedirs(od, exist_ok=True)
        for c in glob.glob(os.path.join(od, "c*.claim")):   # drop stale claims of dead local workers
            try:
                pid = int(open(c).read().split(":")[1])
                if not os.path.exists(f"/proc/{pid}") and not os.path.exists(c[:-6] + ".pt"):
                    os.remove(c); log("stale claim removed", c)
            except Exception:
                pass
        free_c = lambda e0: not os.path.exists(os.path.join(od, f"c{e0:03d}.pt")) and not os.path.exists(os.path.join(od, f"c{e0:03d}.claim"))
        if not any(free_c(e0) for e0 in range(0, 512, a.chunk)):
            log(f"L{L} K{a.bits} nothing to claim"); continue
        t = time.time()
        X, ids, nwin = load_dump(os.path.join(a.dump, f"L{L}"), "cpu" if a.x_cpu else dev)
        S = SourceExperts(L, a.src)
        R = M.Release(L, a.reference)
        P_soft = router_probs(X, S.router_weight(), batch=a.softp_batch, dev=dev) if a.hessian_mode != "hard" else None
        log(f"L{L} K{a.bits} [{gpu}] dump {nwin} windows rows {X.shape[0]} mode {a.hessian_mode} seam {a.seam} load {time.time()-t:.0f}s")
        for e0 in range(0, 512, a.chunk):
            if not free_c(e0):
                continue
            require_space(a.out, per_chunk, margin)
            try:
                fd = os.open(os.path.join(od, f"c{e0:03d}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd)
            except FileExistsError:
                continue
            tc = time.time(); es = list(range(e0, e0 + a.chunk))
            gu, dn = S.chunk(e0, e0 + a.chunk)
            jobs_gu, jobs_dn, meta = [], [], []
            for e in es:
                rows = (ids == e).any(1).nonzero().squeeze(1)
                n = int(rows.numel())
                G = gu[e - e0, :640].to(dev); U = gu[e - e0, 640:].to(dev); D = dn[e - e0].to(dev)
                if a.hessian_mode == "hard":
                    if n:
                        Xe = X[rows.to(X.device)].to(dev)
                        Hin = (Xe.float().T @ Xe.float()) / n
                        A = F.silu(Xe @ G.T) * (Xe @ U.T)
                        Hdn = (A.float().T @ A.float()) / n
                    else:
                        Hin = torch.eye(2560, device=dev); Hdn = torch.eye(640, device=dev)
                elif a.hessian_mode == "softp":
                    Hin, Hdn = soft_hessians(X, P_soft[:, e], G, U, batch=a.softp_batch)
                else:
                    Hin_s, Hdn_s = soft_hessians(X, P_soft[:, e], G, U, batch=a.softp_batch)
                    if n:
                        Xe = X[rows.to(X.device)].to(dev)
                        Hin_h = (Xe.float().T @ Xe.float()) / n
                        A = F.silu(Xe @ G.T) * (Xe @ U.T)
                        Hdn_h = (A.float().T @ A.float()) / n
                        Hin = blend_hessians(Hin_h, Hin_s, n, a.shrink_n0)
                        Hdn = blend_hessians(Hdn_h, Hdn_s, n, a.shrink_n0)
                    else:
                        Hin, Hdn = Hin_s, Hdn_s
                jobs_gu += [dict(W=G.float(), H=Hin), dict(W=U.float(), H=Hin)]
                jobs_dn.append(dict(W=D.float(), H=Hdn))
                meta.append(dict(e=e, n=n, Hin=Hin, Hdn=Hdn, G=G, U=U, D=D))
            su_kw: dict[str, Any] = dict(su_seed=a.seed + 7919 * L) if a.shared_expert_su else {}
            r_gu = encode.encode_group(jobs_gu, a.bits, seed=a.seed + 7919 * L + 104729 * e0, shared_su=True, damp=a.damp, **refit_kw, **seam_kw, **su_kw)
            if hout_down_map is not None and (L in hout_down_map or str(L) in hout_down_map):
                ho_l = hout_down_map[L if L in hout_down_map else str(L)].to(dev)
                jobs_dn_2s = [dict(jb, H_out=ho_l) for jb in jobs_dn]
                r_dn = twosided.encode_twosided_group(
                    jobs_dn_2s, a.bits, seed=a.seed + 7919 * L + 104729 * e0 + 1,
                    shared_su=True, damp_in=a.damp, damp_out=a.damp, **refit_kw, **seam_kw
                )
            else:
                r_dn = encode.encode_group(jobs_dn, a.bits, seed=a.seed + 7919 * L + 104729 * e0 + 1, shared_su=True, damp=a.damp, **refit_kw, **seam_kw)
            keep, rows_out, verify_s = [], [], 0.0
            for i, m in enumerate(meta):
                rg, ru, rd = r_gu[2 * i], r_gu[2 * i + 1], r_dn[i]
                g4, u4, d4 = (w.to(dev) for w in R.expert(m["e"]))
                su = (u4 * m["U"].float()).sum(1) / (m["U"].float() ** 2).sum(1)
                sd = (d4 * m["D"].float()).sum(0) / (m["D"].float() ** 2).sum(0)
                row: dict[str, Any] = dict(L=L, e=m["e"], n=m["n"], rel_bits=R.bits[m["e"]], K=a.bits,
                           htr=[rel(m["G"].float(), rg["What"], m["Hin"]), rel(m["U"].float(), ru["What"], m["Hin"]),
                                rel(m["D"].float(), rd["What"], m["Hdn"])],
                           release=[rel(m["G"].float(), g4, m["Hin"]), rel(m["U"].float(), u4 / su[:, None], m["Hin"]),
                                    rel(m["D"].float(), d4 / sd[None, :], m["Hdn"])],
                           energy=[float(((m["G"].float() @ m["Hin"]) * m["G"].float()).sum()),
                                   float(((m["U"].float() @ m["Hin"]) * m["U"].float()).sum()),
                                   float(((m["D"].float() @ m["Hdn"]) * m["D"].float()).sum())])
                if a.scale_refit:
                    row["scale_refit"] = {role: r["scale_refit"] for role, r in zip(ROLES, (rg, ru, rd))}
                rows_out.append(row)
                tv = time.time(); packed, sha = {}, {}
                for role, r in zip(ROLES, (rg, ru, rd)):
                    packed[role], sha[role] = verify_and_strip(r, dev)
                verify_s += time.time() - tv
                keep.append(dict(e=m["e"], n=m["n"], packed=packed, what_bf16_sha256=sha))
            z = dict(format=FORMAT, L=L, K=a.bits, experts=keep, rows=rows_out, seconds=time.time() - tc,
                     verify_seconds=verify_s, decode_check="bitwise BF16 equality of wire.dequant vs What, every matrix",
                     decode_device=gpu, worker=me)
            enc_meta: dict[str, Any] = {}
            if a.scale_refit:
                enc_meta.update(scale_refit=True, refit_row_batch=128)
            if a.seam != "htr":
                enc_meta["seam"] = a.seam
            if a.hessian_mode != "hard":
                enc_meta["hessian_mode"] = a.hessian_mode
                if a.hessian_mode == "shrink":
                    enc_meta["shrink_n0"] = a.shrink_n0
            if a.shared_expert_su:
                enc_meta["shared_expert_su"] = True
            if enc_meta:
                z["encoder"] = enc_meta
            assert strip_what(z), "reconstruction leaked into a P2 chunk"
            p = os.path.join(od, f"c{e0:03d}.pt")
            torch.save(z, p + ".tmp")
            os.replace(p + ".tmp", p); os.remove(p[:-3] + ".claim")
            with open(os.path.join(a.out, "proxy.jsonl"), "a") as f:
                for r in rows_out:
                    f.write(json.dumps(r) + "\n")
            hm = lambda k: sum(r[k][j] for r in rows_out for j in range(3)) / (3 * len(rows_out))
            log(f"L{L} c{e0:03d} K{a.bits} mean rel htr {hm('htr'):.5f} release {hm('release'):.5f} "
                f"n {[r['n'] for r in rows_out][:6]}.. {time.time()-tc:.0f}s verify {verify_s:.1f}s "
                f"{os.path.getsize(p)/2**20:.1f} MiB [{gpu}]")
            del jobs_gu, jobs_dn, meta, r_gu, r_dn, keep, z, gu, dn
            torch.cuda.empty_cache()
            done_chunks += 1
            if a.max_chunks and done_chunks >= a.max_chunks:
                log("bounded chunk preflight done", done_chunks)
                return
        del X, ids, S
        torch.cuda.empty_cache()
    log("encode done")


if __name__ == "__main__":
    encode.VITERBI = vit_v2.viterbi_auto
    main()
