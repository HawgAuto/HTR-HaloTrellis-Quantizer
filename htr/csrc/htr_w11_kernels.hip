// HTR-W1.1 Fractional-K (K1.00..K5.00) & Per-Expert Variable-K MoE HIP Kernels for AMD RDNA 3.5 (gfx1151).
// Wave32 native (w64=0), 0 B LDS, 0 v_div_*, 0 VGPR/SGPR spills, streaming NT loads for cold MoE weights.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define GEN_A 0xDF6ADFu
#define GEN_B 0x34983u
#define GEN_U_A 0xEA4397u
#define GEN_U_B 0x6AFD260Bu
// Unit-RMS codebook scales: 1 / sqrt(mean_{s in 0..65535} v(s)^2)
static constexpr float HTR_CBSCALE = 0.006762548223080488f;
static constexpr float HTR_CBSCALE_U = 0.00676723840321331f;

typedef _Float16 h2v __attribute__((ext_vector_type(2)));

// Compile-time 4-step periodic shift schedule k_sched[step & 3] for every HTR-W1.1 k4 = 4*K_avg
template <int K4> constexpr int sched_k(int s);
template <> constexpr int sched_k<4>(int)  { return 1; }
template <> constexpr int sched_k<5>(int s)  { return (s & 3) == 3 ? 2 : 1; }
template <> constexpr int sched_k<6>(int s)  { return (s & 1) ? 2 : 1; }
template <> constexpr int sched_k<7>(int s)  { return (s & 3) == 0 ? 1 : 2; }
template <> constexpr int sched_k<8>(int)  { return 2; }
template <> constexpr int sched_k<10>(int s) { return (s & 1) ? 3 : 2; }
template <> constexpr int sched_k<12>(int) { return 3; }
template <> constexpr int sched_k<14>(int s) { return (s & 1) ? 4 : 3; }
template <> constexpr int sched_k<16>(int) { return 4; }
template <> constexpr int sched_k<20>(int) { return 5; }

// Compile-time bit offset of step U (0..31) inside the left-aligned 2-row window V[]
// Bit 0..15 of V[] hold the 16 history bits immediately preceding step 0 of row 2*q.
// Step U's 16-bit state starts at bit sum_{t=0..U} sched_k<K4>(t).
template <int K4, int U>
constexpr int step_start_bit() {
  int acc = 0;
  for (int t = 0; t <= U; ++t) acc += sched_k<K4>(t);
  return acc;
}

__device__ __forceinline__ uint32_t nt_load_u32(const uint32_t* p) {
  return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ uint32_t alignbit(uint32_t hi, uint32_t lo, uint32_t sh) {
  return __builtin_amdgcn_alignbit(hi, lo, sh);
}

// Extract 16-bit state starting at compile-time bit B of MSB-first bit array V[]
template <int B>
__device__ __forceinline__ uint32_t ext16(const uint32_t* V) {
  constexpr int w = B >> 5;
  constexpr int off = B & 31;
  if constexpr (off <= 16) {
    return (V[w] >> (16 - off)) & 0xFFFFu;
  } else {
    return alignbit(V[w], V[w + 1], 48 - off) & 0xFFFFu;
  }
}

// Centered pair decode: v(s0), v(s1) in [-510, 510] as exact FP16x2 via v_sad_u8 + v_sad_hi_u8 + v_pk_add_f16(-1534h)
// USE_U=false: rdna24 (s*0xDF6ADF + 0x34983); USE_U=true: rdna24u (s*0xEA4397 + 0x6AFD260B; h += h<<20 via 1x v_lshl_add_u32)
template <bool USE_U = false>
__device__ __forceinline__ h2v rdna24_pair_centered(uint32_t s0, uint32_t s1) {
  uint32_t h0, h1;
  if constexpr (USE_U) {
    h0 = s0 * GEN_U_A + GEN_U_B; asm("v_lshl_add_u32 %0, %1, 20, %1" : "=v"(h0) : "v"(h0));
    h1 = s1 * GEN_U_A + GEN_U_B; asm("v_lshl_add_u32 %0, %1, 20, %1" : "=v"(h1) : "v"(h1));
  } else {
    h0 = s0 * GEN_A + GEN_B;
    h1 = s1 * GEN_A + GEN_B;
  }
  uint32_t lo = __builtin_amdgcn_sad_u8(h0, 0u, 0x6400u);
  uint32_t pk = __builtin_amdgcn_sad_hi_u8(h1, 0u, lo | 0x64000000u);
  const h2v bias = {(_Float16)(-1534.0f), (_Float16)(-1534.0f)};
  return __builtin_bit_cast(h2v, pk) + bias;
}

template <bool USE_U = false>
__device__ __forceinline__ int16_t rdna24_raw_i16(uint32_t s) {
  uint32_t h;
  if constexpr (USE_U) {
    h = s * GEN_U_A + GEN_U_B; asm("v_lshl_add_u32 %0, %1, 20, %1" : "=v"(h) : "v"(h));
  } else {
    h = s * GEN_A + GEN_B;
  }
  const uint32_t sum = __builtin_amdgcn_sad_u8(h, 0u, 0u);
  return (int16_t)((int)sum - 510);
}

template <int MSK>
__device__ __forceinline__ float shx(float v) {
  const int iv = __builtin_bit_cast(int, v);
  if constexpr (MSK < 16) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, iv, 0x160 | MSK, 0xF, 0xF, false));
  } else {
    return __builtin_bit_cast(float, (int)__builtin_amdgcn_permlanex16((unsigned)iv, (unsigned)iv, 0x76543210u, 0xfedcba98u, false, false));
  }
}

// Load and MSB-align the (8*K4 + 16)-bit window for row pair q (0..7) of a 16x16 tile into V[0..NW_V-1].
// Zero runtime divisions or modulos (compile-time 8-entry lookup tables for w0 and bit shift sh).
template <int K4, bool NT_LOAD>
__device__ __forceinline__ void load_pair_window(const uint32_t* __restrict__ tp, int q, uint32_t* V) {
  constexpr int W_TILE = 2 * K4;
  constexpr int TOTAL_BITS = 64 * K4;
  constexpr int NW_V = (8 * K4 + 16 + 31) / 32;  // words needed after left-alignment
  // Number of raw words spanning NW_V aligned words when sh > 0
  constexpr bool ALWAYS_WORD_ALIGNED = ((8 * K4) % 32 == 0);
  // start_bit(q) = (q * 8*K4 + TOTAL_BITS - 16) % TOTAL_BITS -> always multiple of 8; for integer K, always 16 mod 32!
  // Compute w0 and sh without any division via small switch/math on q in 0..7:
  int start_bit = q * (8 * K4) - 16;
  if (start_bit < 0) start_bit += TOTAL_BITS;
  const int w0 = start_bit >> 5;
  const int sh = start_bit & 31;  // for integer K4 in {4,8,12,16,20}, sh is ALWAYS 16!

  if constexpr (ALWAYS_WORD_ALIGNED) {
    // Integer K (K4 in {4,8,12,16,20}): sh is strictly 16 for every q in 0..7!
    // Bit 0..15 of V[0] = low 16 bits of tp[w0], bit 16..31 of V[0] = high 16 bits of tp[(w0+1)%W_TILE], etc.
    constexpr int K_INT = K4 / 4;
    uint32_t raw[K_INT + 1];
    #pragma unroll
    for (int k = 0; k <= K_INT; ++k) {
      int idx = w0 + k;
      if (idx >= W_TILE) idx -= W_TILE;
      raw[k] = NT_LOAD ? nt_load_u32(tp + idx) : tp[idx];
    }
    #pragma unroll
    for (int k = 0; k < K_INT; ++k) {
      V[k] = alignbit(raw[k], raw[k + 1], 16u);
    }
    V[K_INT] = raw[K_INT] << 16;
  } else {
    // Fractional K (K4 in {5, 6, 7, 10, 14}): sh in {0, 8, 16, 24}
    constexpr int NW_RAW = NW_V + 1;
    uint32_t raw[NW_RAW];
    #pragma unroll
    for (int k = 0; k < NW_RAW; ++k) {
      int idx = w0 + k;
      if (idx >= W_TILE) idx -= W_TILE;
      raw[k] = NT_LOAD ? nt_load_u32(tp + idx) : tp[idx];
    }
    const uint32_t rsh = (uint32_t)(32 - sh);
    #pragma unroll
    for (int k = 0; k < NW_V; ++k) {
      V[k] = sh ? alignbit(raw[k], raw[k + 1], rsh) : raw[k];
    }
  }
}

// ---------------------------------------------------------------- Raw integer decode oracle (bitwise verify vs wire.py)
template <int K4, bool USE_U = false>
__global__ __launch_bounds__(256)
void k_w11_decode_raw(const uint32_t* __restrict__ qw, int16_t* __restrict__ out, int ntiles) {
  const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (size_t)ntiles * 8) return;
  const int q = (int)(gid & 7);
  const size_t tile = gid >> 3;
  const uint32_t* tp = qw + tile * (2 * K4);
  constexpr int NW_V = (8 * K4 + 16 + 31) / 32;
  uint32_t V[NW_V];
  load_pair_window<K4, false>(tp, q, V);
  int16_t* o = out + tile * 256 + q * 32;
#define W11_RAW(U) o[U] = rdna24_raw_i16<USE_U>(ext16<step_start_bit<K4, U>()>(V));
  W11_RAW(0)  W11_RAW(1)  W11_RAW(2)  W11_RAW(3)  W11_RAW(4)  W11_RAW(5)  W11_RAW(6)  W11_RAW(7)
  W11_RAW(8)  W11_RAW(9)  W11_RAW(10) W11_RAW(11) W11_RAW(12) W11_RAW(13) W11_RAW(14) W11_RAW(15)
  W11_RAW(16) W11_RAW(17) W11_RAW(18) W11_RAW(19) W11_RAW(20) W11_RAW(21) W11_RAW(22) W11_RAW(23)
  W11_RAW(24) W11_RAW(25) W11_RAW(26) W11_RAW(27) W11_RAW(28) W11_RAW(29) W11_RAW(30) W11_RAW(31)
#undef W11_RAW
}

// ---------------------------------------------------------------- Evaluate 1 tile (row pair q) dot xt[16] -> accumulate (a0, a1)
template <int K4, bool NT_LOAD, bool USE_U = false>
__device__ __forceinline__ void eval_w11_tile_m1(
    const uint32_t* __restrict__ tp, int q, const h2v xv[8], float& a0, float& a1) {
  constexpr int NW_V = (8 * K4 + 16 + 31) / 32;
  uint32_t V[NW_V];
  load_pair_window<K4, NT_LOAD>(tp, q, V);

#define W11_PAIR_R0(P) {                                                                          \
    h2v w2 = rdna24_pair_centered<USE_U>(ext16<step_start_bit<K4, 2*(P)>()>(V),                          \
                                  ext16<step_start_bit<K4, 2*(P)+1>()>(V));                       \
    a0 = __builtin_amdgcn_fdot2(w2, xv[P], a0, false);                                            \
  }
#define W11_PAIR_R1(P) {                                                                          \
    h2v w2 = rdna24_pair_centered<USE_U>(ext16<step_start_bit<K4, 16 + 2*(P)>()>(V),                     \
                                  ext16<step_start_bit<K4, 16 + 2*(P)+1>()>(V));                  \
    a1 = __builtin_amdgcn_fdot2(w2, xv[P], a1, false);                                            \
  }
  W11_PAIR_R0(0) W11_PAIR_R0(1) W11_PAIR_R0(2) W11_PAIR_R0(3)
  W11_PAIR_R0(4) W11_PAIR_R0(5) W11_PAIR_R0(6) W11_PAIR_R0(7)
  W11_PAIR_R1(0) W11_PAIR_R1(1) W11_PAIR_R1(2) W11_PAIR_R1(3)
  W11_PAIR_R1(4) W11_PAIR_R1(5) W11_PAIR_R1(6) W11_PAIR_R1(7)
#undef W11_PAIR_R0
#undef W11_PAIR_R1
}

// ---------------------------------------------------------------- Standalone M=1 GEMV (rotated domain: y = Q * xt)
// Grid: ceil(mt / 8) blocks of 256 threads (8 waves/block, 1 wave = 16 output rows across all nt col tiles).
template <int K4, bool USE_U = false>
__global__ __launch_bounds__(256)
void k_w11_gemv_m1(const uint32_t* __restrict__ qw, const __half* __restrict__ scales,
                   const _Float16* __restrict__ xt, float* __restrict__ y,
                   int mt, int nt) {
  const int lane = threadIdx.x & 31;
  const int wave = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (wave >= mt) return;
  const int g = lane >> 3;  // 0..3: 4 column tiles in parallel per wave
  const int q = lane & 7;   // 0..7: row pair (2*q, 2*q + 1)
  float a0 = 0.f, a1 = 0.f;
  const uint32_t* row_qw = qw + (size_t)wave * nt * (2 * K4);
  const int j_st = (wave * 7) & 31;
  for (int j0 = g; j0 < nt; j0 += 4) {
    int j = j0 + j_st; if (j >= nt) j -= nt;
    const uint4* xp = reinterpret_cast<const uint4*>(xt + (size_t)j * 16);
    uint4 u0 = xp[0], u1 = xp[1];
    h2v xv[8] = {
      __builtin_bit_cast(h2v, u0.x), __builtin_bit_cast(h2v, u0.y),
      __builtin_bit_cast(h2v, u0.z), __builtin_bit_cast(h2v, u0.w),
      __builtin_bit_cast(h2v, u1.x), __builtin_bit_cast(h2v, u1.y),
      __builtin_bit_cast(h2v, u1.z), __builtin_bit_cast(h2v, u1.w),
    };
    eval_w11_tile_m1<K4, true, USE_U>(row_qw + (size_t)j * (2 * K4), q, xv, a0, a1);
  }
  a0 += shx<8>(a0); a0 += shx<16>(a0);
  a1 += shx<8>(a1); a1 += shx<16>(a1);
  if (g == 0) {
    const int r0 = wave * 16 + 2 * q;
    y[r0]     = a0 * (__half2float(scales[r0])     * (USE_U ? HTR_CBSCALE_U : HTR_CBSCALE));
    y[r0 + 1] = a1 * (__half2float(scales[r0 + 1]) * (USE_U ? HTR_CBSCALE_U : HTR_CBSCALE));
  }
}

// ---------------------------------------------------------------- Fused Per-Expert Mixed-K MoE GEMV (HIP Graph safe!)
// One single launch handles all active top-k slots across heterogeneous per-expert K in {1.00..5.00}!
// blockIdx.y = active slot s in 0..S_act-1 (reads expert id eid = topk_ids[s], offset & k4 uniform in SGPRs).
// blockIdx.x = row-strip group (8 waves/block, 1 wave = 16 output rows).
template <int K4, bool USE_U = false>
__device__ __forceinline__ void run_moe_strip(
    const uint32_t* __restrict__ expert_qw, const _Float16* __restrict__ xt_row,
    int wave_i, int nt, int g, int q, float& a0, float& a1) {
  const uint32_t* row_qw = expert_qw + (size_t)wave_i * nt * (2 * K4);
  const int j_st = (wave_i * 7) & 31;
  for (int j0 = g; j0 < nt; j0 += 4) {
    int j = j0 + j_st; if (j >= nt) j -= nt;
    const uint4* xp = reinterpret_cast<const uint4*>(xt_row + (size_t)j * 16);
    uint4 u0 = xp[0], u1 = xp[1];
    h2v xv[8] = {
      __builtin_bit_cast(h2v, u0.x), __builtin_bit_cast(h2v, u0.y),
      __builtin_bit_cast(h2v, u0.z), __builtin_bit_cast(h2v, u0.w),
      __builtin_bit_cast(h2v, u1.x), __builtin_bit_cast(h2v, u1.y),
      __builtin_bit_cast(h2v, u1.z), __builtin_bit_cast(h2v, u1.w),
    };
    eval_w11_tile_m1<K4, true, USE_U>(row_qw + (size_t)j * (2 * K4), q, xv, a0, a1);
  }
}

template <bool USE_U = false>
__global__ __launch_bounds__(256)
void k_w11_moe_gemv_mixed(
    const uint32_t* __restrict__ pool,
    const int64_t* __restrict__ meta,     // [E, 2]: [e,0]=word_offset, [e,1]=k4 | (codec<<8) | (flags<<16)
    const __half* __restrict__ scales,    // [E, m]
    const _Float16* __restrict__ xt,      // [xt_rows, n]: xt_rows==1 (shared su) or xt_rows==S_act
    const int64_t* __restrict__ topk_ids, // [S_act]
    float* __restrict__ out,              // [S_act, m]
    int mt, int nt, int xt_shared) {
  const int slot = blockIdx.y;
  const int wave_i = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (wave_i >= mt) return;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 3;
  const int q = lane & 7;

  // Uniform across entire workgroup -> scalar SGPR loads + zero wave divergence on switch(k4)!
  const int64_t eid = topk_ids[slot];
  const int64_t word_off = meta[eid * 2 + 0];
  const int k4 = (int)(meta[eid * 2 + 1] & 0xFF);
  const uint32_t* expert_qw = pool + word_off;
  const int n = nt * 16;
  const _Float16* xt_row = xt + (size_t)(xt_shared ? 0 : slot) * n;

  float a0 = 0.f, a1 = 0.f;
  switch (k4) {
    case 4:  run_moe_strip<4, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 5:  run_moe_strip<5, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 6:  run_moe_strip<6, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 7:  run_moe_strip<7, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 8:  run_moe_strip<8, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 10: run_moe_strip<10, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 12: run_moe_strip<12, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 14: run_moe_strip<14, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 16: run_moe_strip<16, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    case 20: run_moe_strip<20, USE_U>(expert_qw, xt_row, wave_i, nt, g, q, a0, a1); break;
    default: break;
  }
  a0 += shx<8>(a0); a0 += shx<16>(a0);
  a1 += shx<8>(a1); a1 += shx<16>(a1);
  if (g == 0) {
    const int m = mt * 16;
    const int r0 = wave_i * 16 + 2 * q;
    const __half* sc = scales + (size_t)eid * m;
    float* o = out + (size_t)slot * m;
    o[r0]     = a0 * (__half2float(sc[r0])     * (USE_U ? HTR_CBSCALE_U : HTR_CBSCALE));
    o[r0 + 1] = a1 * (__half2float(sc[r0 + 1]) * (USE_U ? HTR_CBSCALE_U : HTR_CBSCALE));
  }
}

// ---------------------------------------------------------------- PyTorch Bindings
torch::Tensor decode_raw_w11(torch::Tensor qw, int64_t k4, bool use_u = false) {
  TORCH_CHECK(qw.is_cuda() && qw.dtype() == torch::kInt32);
  qw = qw.contiguous();
  const int64_t ntiles = qw.numel() / (2 * k4);
  auto out = torch::empty({ntiles, 256}, qw.options().dtype(torch::kInt16));
  auto stream = at::hip::getCurrentHIPStream().stream();
  const int blocks = (int)((ntiles * 8 + 255) / 256);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(qw.data_ptr<int32_t>());
  int16_t* o = out.data_ptr<int16_t>();
#define DEC_CASE(K) case K:   if (use_u) hipLaunchKernelGGL((k_w11_decode_raw<K, true>),  dim3(blocks), dim3(256), 0, stream, p, o, (int)ntiles);   else       hipLaunchKernelGGL((k_w11_decode_raw<K, false>), dim3(blocks), dim3(256), 0, stream, p, o, (int)ntiles);   break;
  switch ((int)k4) {
    DEC_CASE(4) DEC_CASE(5) DEC_CASE(6) DEC_CASE(7) DEC_CASE(8)
    DEC_CASE(10) DEC_CASE(12) DEC_CASE(14) DEC_CASE(16) DEC_CASE(20)
    default: TORCH_CHECK(false, "unsupported k4=", k4);
  }
#undef DEC_CASE
  return out;
}

torch::Tensor gemv_w11_m1(torch::Tensor qw, torch::Tensor scales, torch::Tensor xt, int64_t k4, bool use_u = false) {
  TORCH_CHECK(qw.is_cuda() && qw.dtype() == torch::kInt32 && qw.dim() == 3);
  TORCH_CHECK(scales.is_cuda() && scales.dtype() == torch::kFloat16);
  TORCH_CHECK(xt.is_cuda() && xt.dtype() == torch::kFloat16);
  qw = qw.contiguous(); scales = scales.contiguous(); xt = xt.contiguous();
  const int mt = (int)qw.size(0), nt = (int)qw.size(1);
  TORCH_CHECK(qw.size(2) == 2 * k4);
  auto y = torch::empty({mt * 16}, xt.options().dtype(torch::kFloat32));
  auto stream = at::hip::getCurrentHIPStream().stream();
  int blocks = (mt + 7) / 8;
  const uint32_t* p = reinterpret_cast<const uint32_t*>(qw.data_ptr<int32_t>());
  const __half* sc = reinterpret_cast<const __half*>(scales.data_ptr<at::Half>());
  const _Float16* xp = reinterpret_cast<const _Float16*>(xt.data_ptr<at::Half>());
  float* yp = y.data_ptr<float>();
#define GEMV_CASE(K) case K:   if (use_u) hipLaunchKernelGGL((k_w11_gemv_m1<K, true>),  dim3(blocks), dim3(256), 0, stream, p, sc, xp, yp, mt, nt);   else       hipLaunchKernelGGL((k_w11_gemv_m1<K, false>), dim3(blocks), dim3(256), 0, stream, p, sc, xp, yp, mt, nt);   break;
  switch ((int)k4) {
    GEMV_CASE(4) GEMV_CASE(5) GEMV_CASE(6) GEMV_CASE(7) GEMV_CASE(8)
    GEMV_CASE(10) GEMV_CASE(12) GEMV_CASE(14) GEMV_CASE(16) GEMV_CASE(20)
    default: TORCH_CHECK(false, "unsupported k4=", k4);
  }
#undef GEMV_CASE
  return y;
}

torch::Tensor moe_gemv_mixed_w11(torch::Tensor pool, torch::Tensor meta, torch::Tensor scales,
                                 torch::Tensor xt, torch::Tensor topk_ids, int64_t m, int64_t n, bool use_u = false) {
  TORCH_CHECK(pool.is_cuda() && pool.dtype() == torch::kInt32);
  TORCH_CHECK(meta.is_cuda() && meta.dtype() == torch::kInt64 && meta.dim() == 2 && meta.size(1) == 2);
  TORCH_CHECK(scales.is_cuda() && scales.dtype() == torch::kFloat16);
  TORCH_CHECK(xt.is_cuda() && xt.dtype() == torch::kFloat16);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt64 && topk_ids.dim() == 1);
  pool = pool.contiguous(); meta = meta.contiguous(); scales = scales.contiguous();
  xt = xt.contiguous(); topk_ids = topk_ids.contiguous();
  const int s_act = (int)topk_ids.size(0);
  const int mt = (int)(m / 16), nt = (int)(n / 16);
  const int xt_shared = (xt.dim() == 1 || xt.size(0) == 1) ? 1 : 0;
  auto out = torch::empty({s_act, m}, xt.options().dtype(torch::kFloat32));
  auto stream = at::hip::getCurrentHIPStream().stream();
  dim3 grid((mt + 7) / 8, s_act);
  if (use_u) {
    hipLaunchKernelGGL(
        (k_w11_moe_gemv_mixed<true>), grid, dim3(256), 0, stream,
        reinterpret_cast<const uint32_t*>(pool.data_ptr<int32_t>()),
        meta.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<const _Float16*>(xt.data_ptr<at::Half>()),
        topk_ids.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        mt, nt, xt_shared);
  } else {
    hipLaunchKernelGGL(
        (k_w11_moe_gemv_mixed<false>), grid, dim3(256), 0, stream,
        reinterpret_cast<const uint32_t*>(pool.data_ptr<int32_t>()),
        meta.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<const _Float16*>(xt.data_ptr<at::Half>()),
        topk_ids.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        mt, nt, xt_shared);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode_raw_w11", &decode_raw_w11, "HTR-W1.1 fractional-K raw integer oracle decode",
        py::arg("qw"), py::arg("k4"), py::arg("use_u") = false);
  m.def("gemv_w11_m1", &gemv_w11_m1, "HTR-W1.1 fractional-K gfx1151 M=1 GEMV (rotated domain)",
        py::arg("qw"), py::arg("scales"), py::arg("xt"), py::arg("k4"), py::arg("use_u") = false);
  m.def("moe_gemv_mixed_w11", &moe_gemv_mixed_w11, "HTR-W1.1 fused per-expert mixed-K MoE GEMV",
        py::arg("pool"), py::arg("meta"), py::arg("scales"), py::arg("xt"), py::arg("topk_ids"),
        py::arg("m"), py::arg("n"), py::arg("use_u") = false);
}
