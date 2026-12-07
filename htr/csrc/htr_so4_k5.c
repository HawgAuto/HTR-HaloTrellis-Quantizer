// Fast AVX-512 + OpenMP C accelerator (with portable scalar fallback) for HTR-XDNA SO4-K5.0 (5.000 BPW):
//   - Format: L=11 (2048 states), K_shift=8 (byte-aligned), V=2 weights/step, T=64 circular rings
//   - 2 rings per kb block (256 weights = 128B states + 32B signs = 160B -> exact 5.000 BPW)
//   - 2 kb blocks per kp pair (512 weights = 256B states + 64B signs = 320B -> exact 5x64B AIE2P loads!)
//   - 16 KiB bank-duplicated vldb.4x32 LUT (same hardware table footprint as SO4-3.00)
//
// Exports:
//   1. viterbi_k5_batch        : SoA AVX-512 Viterbi (L=11, K=8, V=2, T<=64, QTIP tail-biting seam)
//   2. ldlq_fb_update_16       : Zero-copy in-place 16-col Block-LDLQ feedback update
//   3. pack_so4_k5_unified_c   : Pack [nb8, n32, 2, 64] states + [nb8, n32, 2, 64, 2] negs -> unified AIE2P K5 slab
//   4. wsum_k5_unified_c       : Precompute exact sum_k W_i8[n, k] directly from unified K5 slab + cb_u16[2048]
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int pick_burst_kt_k5(int q) {
    // 1 K-tile (64x64) = 2560 B; burst_kt * 2560 <= 12288 => max burst_kt = 4 (10,240 B)
    const int cands[4] = {4, 3, 2, 1};
    for (int i = 0; i < 4; ++i) {
        if (q % cands[i] == 0) return cands[i];
    }
    return 1;
}

#if defined(__AVX512F__)
static void viterbi_so4_k5_L11_impl(
    const float* __restrict__ x,      // [T, 2]
    const float* __restrict__ w,      // [T, 2]
    const float* __restrict__ cb0,    // [2048] aligned 64
    const float* __restrict__ cb1,    // [2048] aligned 64
    int T, int seam_qtip,
    int32_t* __restrict__ out_states)
{
    float cost_a[2048] __attribute__((aligned(64)));
    float cost_b[2048] __attribute__((aligned(64)));
    uint16_t bps[64 * 8] __attribute__((aligned(64)));

    for (int pass = 0; pass < 2; ++pass) {
        int roll = (pass == 0 && seam_qtip) ? (T / 2) : 0;
        int j0 = -1;
        if (pass == 1) {
            int best_s = 0;
            float best_c = FLT_MAX;
            for (int s = 0; s < 2048; ++s) {
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            if (seam_qtip) {
                int s = best_s, h = T / 2;
                for (int t = T - 1; t > h; --t) {
                    int low = s >> 8;
                    int top = bps[(t - 1) * 8 + low];
                    s = (top << 3) | low;
                }
                j0 = s >> 8;
            } else {
                j0 = best_s & 7;
            }
        }

        int t0 = (0 - roll + T) % T;
        __m512 vx0 = _mm512_set1_ps(x[t0 * 2 + 0]);
        __m512 vx1 = _mm512_set1_ps(x[t0 * 2 + 1]);
        __m512 vw0 = _mm512_set1_ps(w[t0 * 2 + 0]);
        __m512 vw1 = _mm512_set1_ps(w[t0 * 2 + 1]);

        if (j0 < 0) {
            for (int s = 0; s < 2048; s += 16) {
                __m512 d0 = _mm512_sub_ps(vx0, _mm512_load_ps(cb0 + s));
                __m512 d1 = _mm512_sub_ps(vx1, _mm512_load_ps(cb1 + s));
                __m512 dist = _mm512_fmadd_ps(vw0, _mm512_mul_ps(d0, d0),
                                              _mm512_mul_ps(vw1, _mm512_mul_ps(d1, d1)));
                _mm512_store_ps(cost_a + s, dist);
            }
        } else {
            __m512 vinf = _mm512_set1_ps(1e30f);
            for (int s = 0; s < 2048; s += 16) _mm512_store_ps(cost_a + s, vinf);
            int s0 = j0 << 8;
            for (int s = s0; s < s0 + 256; s += 16) {
                __m512 d0 = _mm512_sub_ps(vx0, _mm512_load_ps(cb0 + s));
                __m512 d1 = _mm512_sub_ps(vx1, _mm512_load_ps(cb1 + s));
                __m512 dist = _mm512_fmadd_ps(vw0, _mm512_mul_ps(d0, d0),
                                              _mm512_mul_ps(vw1, _mm512_mul_ps(d1, d1)));
                _mm512_store_ps(cost_a + s, dist);
            }
        }

        for (int t = 1; t < T; ++t) {
            __m256 vmin = _mm256_load_ps(cost_a);
            __m256i varg = _mm256_setzero_si256();
            for (int top = 1; top < 256; ++top) {
                __m256 vc = _mm256_load_ps(cost_a + top * 8);
                __m256 cmp = _mm256_cmp_ps(vc, vmin, _CMP_LT_OQ);
                vmin = _mm256_blendv_ps(vmin, vc, cmp);
                varg = _mm256_blendv_epi8(varg, _mm256_set1_epi32(top), _mm256_castps_si256(cmp));
            }
            float min_low[8] __attribute__((aligned(32)));
            int32_t arg_low[8] __attribute__((aligned(32)));
            _mm256_store_ps(min_low, vmin);
            _mm256_store_si256((__m256i*)arg_low, varg);
            uint16_t* bp_row = bps + (t - 1) * 8;
            for (int low = 0; low < 8; ++low) bp_row[low] = (uint16_t)arg_low[low];

            int tr = (t - roll + T) % T;
            vx0 = _mm512_set1_ps(x[tr * 2 + 0]);
            vx1 = _mm512_set1_ps(x[tr * 2 + 1]);
            vw0 = _mm512_set1_ps(w[tr * 2 + 0]);
            vw1 = _mm512_set1_ps(w[tr * 2 + 1]);

            for (int low = 0; low < 8; ++low) {
                __m512 vbase = _mm512_set1_ps(min_low[low]);
                int s0 = low << 8;
                for (int s = s0; s < s0 + 256; s += 16) {
                    __m512 d0 = _mm512_sub_ps(vx0, _mm512_load_ps(cb0 + s));
                    __m512 d1 = _mm512_sub_ps(vx1, _mm512_load_ps(cb1 + s));
                    __m512 dist = _mm512_fmadd_ps(vw0, _mm512_mul_ps(d0, d0),
                                  _mm512_fmadd_ps(vw1, _mm512_mul_ps(d1, d1), vbase));
                    _mm512_store_ps(cost_b + s, dist);
                }
            }
            memcpy(cost_a, cost_b, 2048 * sizeof(float));
        }

        if (pass == 1) {
            int best_s = j0;
            float best_c = 1e30f;
            for (int top = 0; top < 256; ++top) {
                int s = (top << 3) | j0;
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            int s = best_s;
            out_states[T - 1] = s;
            for (int t = T - 1; t > 0; --t) {
                int low = s >> 8;
                int top = bps[(t - 1) * 8 + low];
                s = (top << 3) | low;
                out_states[t - 1] = s;
            }
        }
    }
}
#else
static void viterbi_so4_k5_L11_impl(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ cb0,
    const float* __restrict__ cb1,
    int T, int seam_qtip,
    int32_t* __restrict__ out_states)
{
    float cost_a[2048];
    float cost_b[2048];
    uint16_t bps[64 * 8];

    for (int pass = 0; pass < 2; ++pass) {
        int roll = (pass == 0 && seam_qtip) ? (T / 2) : 0;
        int j0 = -1;
        if (pass == 1) {
            int best_s = 0;
            float best_c = FLT_MAX;
            for (int s = 0; s < 2048; ++s) {
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            if (seam_qtip) {
                int s = best_s, h = T / 2;
                for (int t = T - 1; t > h; --t) {
                    int low = s >> 8;
                    int top = bps[(t - 1) * 8 + low];
                    s = (top << 3) | low;
                }
                j0 = s >> 8;
            } else {
                j0 = best_s & 7;
            }
        }

        int t0 = (0 - roll + T) % T;
        float x0 = x[t0 * 2 + 0], x1 = x[t0 * 2 + 1];
        float w0 = w[t0 * 2 + 0], w1 = w[t0 * 2 + 1];
        if (j0 < 0) {
            for (int s = 0; s < 2048; ++s) {
                float d0 = x0 - cb0[s], d1 = x1 - cb1[s];
                cost_a[s] = w0 * d0 * d0 + w1 * d1 * d1;
            }
        } else {
            for (int s = 0; s < 2048; ++s) cost_a[s] = 1e30f;
            int s0 = j0 << 8;
            for (int s = s0; s < s0 + 256; ++s) {
                float d0 = x0 - cb0[s], d1 = x1 - cb1[s];
                cost_a[s] = w0 * d0 * d0 + w1 * d1 * d1;
            }
        }

        for (int t = 1; t < T; ++t) {
            float min_low[8];
            uint16_t* bp_row = bps + (t - 1) * 8;
            for (int low = 0; low < 8; ++low) {
                float best = cost_a[low];
                uint16_t arg = 0;
                for (int top = 1; top < 256; ++top) {
                    float c = cost_a[top * 8 + low];
                    if (c < best) { best = c; arg = (uint16_t)top; }
                }
                min_low[low] = best;
                bp_row[low] = arg;
            }
            int tr = (t - roll + T) % T;
            x0 = x[tr * 2 + 0]; x1 = x[tr * 2 + 1];
            w0 = w[tr * 2 + 0]; w1 = w[tr * 2 + 1];
            for (int low = 0; low < 8; ++low) {
                float base = min_low[low];
                int s0 = low << 8;
                for (int s = s0; s < s0 + 256; ++s) {
                    float d0 = x0 - cb0[s], d1 = x1 - cb1[s];
                    cost_b[s] = base + w0 * d0 * d0 + w1 * d1 * d1;
                }
            }
            memcpy(cost_a, cost_b, 2048 * sizeof(float));
        }

        if (pass == 1) {
            int best_s = j0;
            float best_c = 1e30f;
            for (int top = 0; top < 256; ++top) {
                int s = (top << 3) | j0;
                if (cost_a[s] < best_c) { best_c = cost_a[s]; best_s = s; }
            }
            int s = best_s;
            out_states[T - 1] = s;
            for (int t = T - 1; t > 0; --t) {
                int low = s >> 8;
                int top = bps[(t - 1) * 8 + low];
                s = (top << 3) | low;
                out_states[t - 1] = s;
            }
        }
    }
}
#endif

void viterbi_k5_batch(
    const float* x,      // [B, T, 2]
    const float* w,      // [B, T, 2]
    const float* cb,     // [2048, 2]
    int B, int T, int seam_qtip,
    int32_t* out_states) // [B, T]
{
    float cb0[2048] __attribute__((aligned(64)));
    float cb1[2048] __attribute__((aligned(64)));
    for (int s = 0; s < 2048; ++s) {
        cb0[s] = cb[s * 2 + 0];
        cb1[s] = cb[s * 2 + 1];
    }

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int b = 0; b < B; ++b) {
        viterbi_so4_k5_L11_impl(
            x + (size_t)b * T * 2,
            w + (size_t)b * T * 2,
            cb0, cb1, T, seam_qtip,
            out_states + (size_t)b * T);
    }
}

void ldlq_fb_update_16(
    float* __restrict__ F,
    const float* __restrict__ Ek,      // [N, 16]
    const float* __restrict__ Lb_sl,   // [16, K]
    int N, int K, int k_end)
{
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int n = 0; n < N; ++n) {
        float* fn = F + (size_t)n * K;
        const float* en = Ek + (size_t)n * 16;
#if defined(__AVX512F__)
        __m512 e0  = _mm512_set1_ps(en[0]),  e1  = _mm512_set1_ps(en[1]);
        __m512 e2  = _mm512_set1_ps(en[2]),  e3  = _mm512_set1_ps(en[3]);
        __m512 e4  = _mm512_set1_ps(en[4]),  e5  = _mm512_set1_ps(en[5]);
        __m512 e6  = _mm512_set1_ps(en[6]),  e7  = _mm512_set1_ps(en[7]);
        __m512 e8  = _mm512_set1_ps(en[8]),  e9  = _mm512_set1_ps(en[9]);
        __m512 e10 = _mm512_set1_ps(en[10]), e11 = _mm512_set1_ps(en[11]);
        __m512 e12 = _mm512_set1_ps(en[12]), e13 = _mm512_set1_ps(en[13]);
        __m512 e14 = _mm512_set1_ps(en[14]), e15 = _mm512_set1_ps(en[15]);
        const float* l0  = Lb_sl + (size_t)0  * K; const float* l1  = Lb_sl + (size_t)1  * K;
        const float* l2  = Lb_sl + (size_t)2  * K; const float* l3  = Lb_sl + (size_t)3  * K;
        const float* l4  = Lb_sl + (size_t)4  * K; const float* l5  = Lb_sl + (size_t)5  * K;
        const float* l6  = Lb_sl + (size_t)6  * K; const float* l7  = Lb_sl + (size_t)7  * K;
        const float* l8  = Lb_sl + (size_t)8  * K; const float* l9  = Lb_sl + (size_t)9  * K;
        const float* l10 = Lb_sl + (size_t)10 * K; const float* l11 = Lb_sl + (size_t)11 * K;
        const float* l12 = Lb_sl + (size_t)12 * K; const float* l13 = Lb_sl + (size_t)13 * K;
        const float* l14 = Lb_sl + (size_t)14 * K; const float* l15 = Lb_sl + (size_t)15 * K;
        for (int c = 0; c < k_end; c += 16) {
            __m512 acc = _mm512_loadu_ps(fn + c);
            acc = _mm512_fmadd_ps(e0,  _mm512_loadu_ps(l0  + c), acc);
            acc = _mm512_fmadd_ps(e1,  _mm512_loadu_ps(l1  + c), acc);
            acc = _mm512_fmadd_ps(e2,  _mm512_loadu_ps(l2  + c), acc);
            acc = _mm512_fmadd_ps(e3,  _mm512_loadu_ps(l3  + c), acc);
            acc = _mm512_fmadd_ps(e4,  _mm512_loadu_ps(l4  + c), acc);
            acc = _mm512_fmadd_ps(e5,  _mm512_loadu_ps(l5  + c), acc);
            acc = _mm512_fmadd_ps(e6,  _mm512_loadu_ps(l6  + c), acc);
            acc = _mm512_fmadd_ps(e7,  _mm512_loadu_ps(l7  + c), acc);
            acc = _mm512_fmadd_ps(e8,  _mm512_loadu_ps(l8  + c), acc);
            acc = _mm512_fmadd_ps(e9,  _mm512_loadu_ps(l9  + c), acc);
            acc = _mm512_fmadd_ps(e10, _mm512_loadu_ps(l10 + c), acc);
            acc = _mm512_fmadd_ps(e11, _mm512_loadu_ps(l11 + c), acc);
            acc = _mm512_fmadd_ps(e12, _mm512_loadu_ps(l12 + c), acc);
            acc = _mm512_fmadd_ps(e13, _mm512_loadu_ps(l13 + c), acc);
            acc = _mm512_fmadd_ps(e14, _mm512_loadu_ps(l14 + c), acc);
            acc = _mm512_fmadd_ps(e15, _mm512_loadu_ps(l15 + c), acc);
            _mm512_storeu_ps(fn + c, acc);
        }
#else
        for (int c = 0; c < k_end; ++c) {
            float acc = fn[c];
            for (int j = 0; j < 16; ++j) acc += en[j] * Lb_sl[(size_t)j * K + c];
            fn[c] = acc;
        }
#endif
    }
}

// Pack all_states [nb8, n32, 2, 64] (int32) and all_negs [nb8, n32, 2, 64, 2] (uint8 0/1)
// into unified AIE2P SO4-K5.0 slab [col(8), np(N/512), bg(n_bursts), r(4), bkt(burst_kt), nh(2), kp(4), 320]
// Layout of each 320B kp pair (5 x 64B vector loads):
//   [  0.. 63]: kb0 ring0 states (ns=0,1)
//   [ 64..127]: kb0 ring1 states (ns=2,3)
//   [128..191]: kb1 ring0 states (ns=0,1)
//   [192..255]: kb1 ring1 states (ns=2,3)
//   [256..287]: kb0 packed sign bits (32B -> 4x 64-bit predicates)
//   [288..319]: kb1 packed sign bits (32B -> 4x 64-bit predicates)
void pack_so4_k5_unified_c(
    const int32_t* all_states,
    const uint8_t* all_negs,
    uint8_t* slab_out,
    int N, int K)
{
    int n_passes = N / 512;
    int n32 = N / 32;
    int k_tiles = K / 64;
    int q = k_tiles / 4;
    int burst_kt = pick_burst_kt_k5(q);
    int n_bursts = q / burst_kt;

    size_t s_kp  = 320;
    size_t s_nh  = 4 * s_kp;           // 1280 B
    size_t s_bkt = 2 * s_nh;           // 2560 B (exact 64x64 K-tile @ 5.000 BPW!)
    size_t s_r   = (size_t)burst_kt * s_bkt;
    size_t s_bg  = 4 * s_r;
    size_t s_np  = (size_t)n_bursts * s_bg;
    size_t s_col = (size_t)n_passes * s_np;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(3) schedule(static)
    #endif
    for (int np_i = 0; np_i < n_passes; ++np_i) {
        for (int bg = 0; bg < n_bursts; ++bg) {
            for (int r = 0; r < 4; ++r) {
                for (int bkt = 0; bkt < burst_kt; ++bkt) {
                    int kt = r * q + bg * burst_kt + bkt;
                    for (int kp = 0; kp < 4; ++kp) {
                        int kb0 = kt * 8 + kp * 2 + 0;
                        int kb1 = kt * 8 + kp * 2 + 1;
                        for (int col = 0; col < 8; ++col) {
                            for (int nh = 0; nh < 2; ++nh) {
                                int n32_idx = np_i * 16 + col * 2 + nh;
                                uint8_t* dst = slab_out
                                    + (size_t)col * s_col
                                    + (size_t)np_i * s_np
                                    + (size_t)bg * s_bg
                                    + (size_t)r * s_r
                                    + (size_t)bkt * s_bkt
                                    + (size_t)nh * s_nh
                                    + (size_t)kp * s_kp;
                                const int32_t* st0 = all_states + ((size_t)kb0 * n32 + n32_idx) * 128;
                                const int32_t* st1 = all_states + ((size_t)kb1 * n32 + n32_idx) * 128;
                                const uint8_t* ng0 = all_negs   + ((size_t)kb0 * n32 + n32_idx) * 256;
                                const uint8_t* ng1 = all_negs   + ((size_t)kb1 * n32 + n32_idx) * 256;
                                for (int i = 0; i < 128; ++i) {
                                    dst[i]       = (uint8_t)(st0[i] & 0xFF);
                                    dst[128 + i] = (uint8_t)(st1[i] & 0xFF);
                                }
                                for (int b = 0; b < 32; ++b) {
                                    uint8_t m0 = 0, m1 = 0;
                                    for (int bit = 0; bit < 8; ++bit) {
                                        m0 |= (uint8_t)((ng0[b * 8 + bit] & 1) << bit);
                                        m1 |= (uint8_t)((ng1[b * 8 + bit] & 1) << bit);
                                    }
                                    dst[256 + b] = m0;
                                    dst[288 + b] = m1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Precompute exact sum_k W_i8[n, k] for unified AIE2P SO4-K5.0 slab [N, K]
// cb_u16[2048]: each entry packs 2 unsigned int8 magnitudes: byte0 = m0, byte1 = m1
void wsum_k5_unified_c(
    const uint8_t* slab,
    const uint16_t* cb_u16,
    int32_t* w_sum,
    int N, int K)
{
    int n_passes = N / 512;
    int k_tiles = K / 64;
#if defined(__AVX512F__)
    const __m512i vzero = _mm512_setzero_si512();
#endif

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int blk = 0; blk < 16 * n_passes; ++blk) {
        int col_i = blk >> 1;
        int nh = blk & 1;
        int col = col_i / n_passes;
        int np = col_i % n_passes;
        int col_np = col * n_passes + np;
        int n_base = (np * 8 + col) * 64 + nh * 32;
        const uint8_t* p_col_np = slab + (size_t)col_np * (size_t)k_tiles * 2560;
        int32_t sums[32];
        memset(sums, 0, sizeof(sums));

        for (int io = 0; io < k_tiles; ++io) {
            const uint8_t* p_nh = p_col_np + ((size_t)io * 2 + (size_t)nh) * 1280;
            for (int kp = 0; kp < 4; ++kp) {
                const uint8_t* p = p_nh + (size_t)kp * 320;
                for (int hi = 0; hi < 2; ++hi) {
                    const uint8_t* b128 = p + hi * 128;
                    const uint8_t* sgn32 = p + 256 + hi * 32;
                    for (int rg = 0; rg < 2; ++rg) {
                        const uint8_t* b64 = b128 + rg * 64;
                        uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
                        for (int h = 0; h < 2; ++h) {
                            int ns = rg * 2 + h;
                            uint16_t tmp[32] __attribute__((aligned(64)));
                            const uint8_t* bp = b64 + h * 32;
                            for (int t = 0; t < 32; ++t) {
                                uint32_t cur = (uint32_t)bp[t];
                                tmp[t] = cb_u16[prev | cur];
                                prev = (cur & 7u) << 8;
                            }
                            uint64_t m64;
                            memcpy(&m64, sgn32 + ns * 8, 8);
                            int8_t wb[64] __attribute__((aligned(64)));
#if defined(__AVX512F__)
                            __m512i w0 = _mm512_load_si512((const void*)tmp);
                            __m512i w  = _mm512_mask_sub_epi8(w0, (__mmask64)m64, vzero, w0);
                            _mm512_store_si512((void*)wb, w);
#else
                            const uint8_t* raw = (const uint8_t*)tmp;
                            for (int i = 0; i < 64; ++i) {
                                int v = (int)raw[i];
                                wb[i] = (int8_t)(((m64 >> i) & 1ULL) ? -v : v);
                            }
#endif
                            for (int k8 = 0; k8 < 8; ++k8)
                                for (int n8 = 0; n8 < 8; ++n8)
                                    sums[ns * 8 + n8] += (int32_t)wb[k8 * 8 + n8];
                        }
                    }
                }
            }
        }
        memcpy(w_sum + n_base, sums, 32 * sizeof(int32_t));
    }
}
