"""HTR-W1 / HTR-W1.1 wire: bit packing (integer + fractional K), MoE variable-K pools, sign packing, reference decoder."""
from contextlib import contextmanager
import math
import torch


@contextmanager
def no_tf32():
    """Disable CUDA TF32 matmul/cuDNN during FP32 Hessian/Cholesky/refit linear algebra."""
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

L = 16
S = 1 << L
GEN_A, GEN_B = 0xDF6ADF, 0x34983
# Ungerboeck-tuned RDNA 3.5 generator (rdna24u): h = s*A + B; h += h << 20 (1x v_mad_u32_u24 + 1x v_lshl_add_u32, +0 VGPRs)
GEN_RDNA24U_A, GEN_RDNA24U_B, GEN_RDNA24U_SH = 0xEA4397, 0x6AFD260B, 20
VALID_GENERATORS = ("rdna24", "rdna24u")

# HTR-W1.1 periodic 4-step bit-shift schedules keyed by k4 = round(4 * K_avg).
# Integer rates K in 2..8 produce bit-identical streams to HTR-W1 v1.
K4_SCHED = {
    4:  (1, 1, 1, 1),  # K1.00 ->  8 u32 words/tile ( 32 B)
    5:  (1, 1, 1, 2),  # K1.25 -> 10 u32 words/tile ( 40 B)
    6:  (1, 2, 1, 2),  # K1.50 -> 12 u32 words/tile ( 48 B)
    7:  (1, 2, 2, 2),  # K1.75 -> 14 u32 words/tile ( 56 B)
    8:  (2, 2, 2, 2),  # K2.00 -> 16 u32 words/tile ( 64 B) [W1 K2]
    10: (2, 3, 2, 3),  # K2.50 -> 20 u32 words/tile ( 80 B)
    12: (3, 3, 3, 3),  # K3.00 -> 24 u32 words/tile ( 96 B) [W1 K3]
    14: (3, 4, 3, 4),  # K3.50 -> 28 u32 words/tile (112 B)
    16: (4, 4, 4, 4),  # K4.00 -> 32 u32 words/tile (128 B) [W1 K4]
    20: (5, 5, 5, 5),  # K5.00 -> 40 u32 words/tile (160 B) [W1 K5]
    24: (6, 6, 6, 6),  # K6.00 -> 48 u32 words/tile (192 B) [W1 K6]
    28: (7, 7, 7, 7),  # K7.00 -> 56 u32 words/tile (224 B) [W1 K7]
    32: (8, 8, 8, 8),  # K8.00 -> 64 u32 words/tile (256 B) [W1 K8]
}

CODEC_HTR_W11 = 0
CODEC_SO4_K3 = 1
CODEC_SO4_K5 = 2
CODEC_SO4_K2 = 3
CODEC_SO8_K1 = 4

FLAG_SHARED_LAYER_SU = 1 << 0


def resolve_k4(K):
    """Map integer or fractional K (e.g. 1, 1.25, 1.5, 2, 2.5, 3, 4, 5) to canonical k4 = round(4 * K)."""
    if isinstance(K, bool):
        raise ValueError(f"invalid K={K!r}")
    if isinstance(K, int):
        k4 = 4 * K
    elif isinstance(K, float):
        rk4 = round(4.0 * K)
        if abs(4.0 * K - rk4) > 1e-6:
            raise ValueError(f"unsupported fractional K={K!r}")
        k4 = int(rk4)
    else:
        raise ValueError(f"unsupported K type: {K!r}")
    if k4 not in K4_SCHED:
        raise ValueError(f"unsupported rate K={K!r} (k4={k4}); valid k4={sorted(K4_SCHED)}")
    return k4


def is_fractional_k4(k4):
    """True for non-integer rates (k4 % 4 != 0) or K1.00 (k4 == 4)."""
    return (k4 % 4 != 0) or (k4 == 4)


def words_per_tile(K):
    """Number of int32 words per 16x16 (256-weight) tile for rate K."""
    return 2 * resolve_k4(K)


def step_schedule(K, T=256):
    """Per-step shift widths k_t for t = 0..T-1."""
    sched = K4_SCHED[resolve_k4(K)]
    return tuple(sched[t & 3] for t in range(T))


def gen_values(states, generator="rdna24"):
    """Integer codebook value v(s) in [-510, 510] for int64 states (any shape)."""
    if generator == "rdna24":
        x = (states.long() * GEN_A + GEN_B) & 0xFFFFFFFF
    elif generator == "rdna24u":
        x = (states.long() * GEN_RDNA24U_A + GEN_RDNA24U_B) & 0xFFFFFFFF
        x = (x + ((x << GEN_RDNA24U_SH) & 0xFFFFFFFF)) & 0xFFFFFFFF
    else:
        raise ValueError(f"unsupported generator={generator!r}; expected one of {VALID_GENERATORS}")
    return ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)) - 510


_CB = {}


def codebook_f32(device="cpu", generator="rdna24"):
    """cb[s] unit-RMS codebook for 'rdna24' (HTR-W1 default) or 'rdna24u' (Ungerboeck HTR-W1.1): float32(v / rms64)."""
    key = (str(device), str(generator))
    if key not in _CB:
        v = gen_values(torch.arange(S, dtype=torch.int64), generator=generator).double()
        _CB[key] = (v / v.pow(2).mean().sqrt()).float().to(device)
    return _CB[key]


def cbscale(generator="rdna24"):
    v = gen_values(torch.arange(S, dtype=torch.int64), generator=generator).double()
    return float(1.0 / v.pow(2).mean().sqrt())


def pack_states_k4(states, k4):
    """states int64 [B, 256] (tail-biting trellis path) -> int32 words [B, 2*k4]."""
    B, T = states.shape
    if k4 not in K4_SCHED:
        raise ValueError(f"unsupported k4={k4}")
    assert T == 256
    sched = K4_SCHED[k4]
    if sched[0] == sched[1] == sched[2] == sched[3]:
        K = sched[0]
        b = (states & ((1 << K) - 1)).long()                                # [B,256] new K bits per step
        sh = torch.arange(K - 1, -1, -1, device=states.device)
        bits = ((b[:, :, None] >> sh) & 1).reshape(B, 256 * K)              # MSB-first stream
    else:
        # Pack each 4-step group (total k4 <= 16 bits) into one int64, then emit MSB-first bits.
        s4 = states.long().reshape(B, 64, 4)
        k0, k1, k2, k3 = sched
        b0 = s4[:, :, 0] & ((1 << k0) - 1)
        b1 = s4[:, :, 1] & ((1 << k1) - 1)
        b2 = s4[:, :, 2] & ((1 << k2) - 1)
        b3 = s4[:, :, 3] & ((1 << k3) - 1)
        g = (((((b0 << k1) | b1) << k2) | b2) << k3) | b3                   # [B, 64] k4-bit groups
        gsh = torch.arange(k4 - 1, -1, -1, device=states.device)
        bits = ((g[:, :, None] >> gsh) & 1).reshape(B, 64 * k4)
    w = bits.view(B, 2 * k4, 32)
    wsh = torch.arange(31, -1, -1, device=states.device)
    words = (w << wsh).sum(-1)                                              # uint32 value in int64
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def pack_states(states, K):
    """states int64 [B, 256] (tail-biting trellis path) -> int32 words [B, 2*k4] (= [B, 8*K] for integer K)."""
    return pack_states_k4(states, resolve_k4(K))


def stream_bits(words):
    """int32 [B, W] -> bits int64 [B, W*32]."""
    B, W = words.shape
    u = words.long() & 0xFFFFFFFF
    wsh = torch.arange(31, -1, -1, device=words.device)
    return ((u[:, :, None] >> wsh) & 1).reshape(B, W * 32)


def unpack_states_k4(words, k4):
    """Reference state extraction from circular HTR-W1.1 stream: s_t = 16 bits ending at cumulative bit end_t - 1."""
    if k4 not in K4_SCHED:
        raise ValueError(f"unsupported k4={k4}")
    assert words.shape[1] == 2 * k4, f"expected {2 * k4} words for k4={k4}, got {words.shape[1]}"
    bits = stream_bits(words)
    NB = 64 * k4
    sched = K4_SCHED[k4]
    end_bits = []
    acc = 0
    for t in range(256):
        acc += sched[t & 3]
        end_bits.append(acc)
    end_t = torch.tensor(end_bits, dtype=torch.int64, device=words.device)
    pos = (end_t[:, None] - 16 + torch.arange(16, device=words.device)[None, :]) % NB  # [256, 16]
    sel = bits[:, pos]                                                                 # [B, 256, 16]
    wts = (1 << torch.arange(15, -1, -1, device=words.device))
    return (sel * wts).sum(-1)


def unpack_states(words, K):
    """Reference state extraction for integer or fractional K."""
    return unpack_states_k4(words, resolve_k4(K))


def pack_signs(s):
    """±1 float vector [N] (N%8==0) -> uint8 [N/8], LSB-first, bit set = -1."""
    neg = (s < 0).to(torch.uint8).view(-1, 8)
    return (neg << torch.arange(8, dtype=torch.uint8, device=s.device)).sum(-1).to(torch.uint8)


def unpack_signs(u8, N):
    bits = (u8.view(-1, 1).long() >> torch.arange(8, device=u8.device)) & 1
    return (1.0 - 2.0 * bits.reshape(-1)[:N].float())


_HC = {}


def hadamard(n, device):
    key = (n, str(device))
    if key not in _HC:
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HC[key] = (h / math.sqrt(n)).float().to(device)
    return _HC[key]


def blk_had_cols_T(W, bs=128):
    m, n = W.shape
    return (W.reshape(m, n // bs, bs) @ hadamard(bs, W.device)).reshape(m, n)


def dequant_Q(qweight, scales, generator="rdna24"):
    """Rotated-domain Q [m, n] float32 (reference; supports integer & fractional HTR-W1.1)."""
    mt, nt, W = qweight.shape
    assert W % 2 == 0 and (W // 2) in K4_SCHED, f"invalid qweight tile width W={W}"
    k4 = W // 2
    st = unpack_states_k4(qweight.reshape(-1, W), k4)                       # [mt*nt, 256]
    cb = codebook_f32(qweight.device, generator=generator)
    R = cb[st].reshape(mt, nt, 16, 16).permute(0, 2, 1, 3).reshape(mt * 16, nt * 16)
    return R * scales.float()[:, None]


def dequant(qweight, scales, su8, sv8, generator="rdna24"):
    """Original-basis W [m, n] float32 (same op order as htrq.rht_inverse)."""
    Q = dequant_Q(qweight, scales, generator=generator)
    m, n = Q.shape
    su = unpack_signs(su8, n).to(Q.device)
    sv = unpack_signs(sv8, m).to(Q.device)
    W = blk_had_cols_T(Q.T.contiguous()).T
    W = blk_had_cols_T(W.contiguous())
    return (W * sv[:, None] * su[None, :]).contiguous()


def pack_moe_pool(qweights, k4_list=None, codec_ids=None, flags_list=None):
    """Pack E per-expert qweights (variable k4) into one 16B-aligned int32 pool + uint64 meta [E, 2].

    meta[e, 0] = uint64 word_offset (multiple of 4 -> 16-byte aligned)
    meta[e, 1] = k4 | (codec_id << 8) | (flags << 16)
    """
    E = len(qweights)
    assert E > 0
    dev = qweights[0].device
    chunks = []
    meta = torch.zeros((E, 2), dtype=torch.int64, device="cpu")
    offset = 0
    for e, qw in enumerate(qweights):
        assert qw.dtype == torch.int32 and qw.ndim == 3
        W = qw.shape[2]
        k4 = W // 2 if k4_list is None else int(k4_list[e])
        assert W == 2 * k4 and k4 in K4_SCHED
        codec = CODEC_HTR_W11 if codec_ids is None else int(codec_ids[e])
        flags = 0 if flags_list is None else int(flags_list[e])
        flat = qw.contiguous().view(-1)
        nwords = flat.numel()
        pad = (-nwords) & 3  # 16-byte alignment (4 int32 words)
        meta[e, 0] = offset
        meta[e, 1] = k4 | (codec << 8) | (flags << 16)
        chunks.append(flat)
        if pad:
            chunks.append(torch.zeros(pad, dtype=torch.int32, device=dev))
        offset += nwords + pad
    pool = torch.cat(chunks, dim=0).contiguous()
    return pool, meta.to(dev)


def parse_moe_meta(meta_row):
    """Decode one row of meta [2] -> (word_offset, k4, codec_id, flags)."""
    off = int(meta_row[0].item())
    packed = int(meta_row[1].item())
    return off, packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFFFFFFFF


def slice_moe_expert_qweight(qweight_pool, meta, expert_id, mt, nt):
    """Return [mt, nt, 2*k4] int32 view of expert `expert_id` from a packed MoE pool."""
    off, k4, codec, _ = parse_moe_meta(meta[expert_id])
    assert codec == CODEC_HTR_W11, f"expert {expert_id} uses codec {codec}, expected HTR_W11"
    W = 2 * k4
    nwords = mt * nt * W
    return qweight_pool[off : off + nwords].view(mt, nt, W)


def dequant_moe_expert(qweight_pool, meta, scales, su8, sv8, expert_id, m, n, generator="rdna24"):
    """Reference dequantization of one expert from a variable-K HTR-W1.1-MoE pool."""
    _, _, _, flags = parse_moe_meta(meta[expert_id])
    qw = slice_moe_expert_qweight(qweight_pool, meta, expert_id, m // 16, n // 16)
    su_e = su8 if (flags & FLAG_SHARED_LAYER_SU) or su8.ndim == 1 else su8[expert_id]
    return dequant(qw, scales[expert_id], su_e, sv8[expert_id], generator=generator)
