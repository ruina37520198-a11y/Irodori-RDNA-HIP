// ============================================================================
// Parameterized AVX2 + FMA Kernel Implementation (Included by 2 isolated TUs):
//   - ird_kernels_avx2_vnni.cpp : IRD_HAS_AVX_VNNI = 1 (Intel 12/13/14th Gen & Core Ultra!)
//   - ird_kernels_avx2.cpp      : IRD_HAS_AVX_VNNI = 0 (Ryzen 1000-5000 Zen 1-3, Intel Haswell-10th)
//   - Zero-spill 4x16 register blocking (<= 14 of 16 YMM registers peak!)
//   - Bit-exact saturation-free AVX2 W8A8 via xor(0x80) + abs_epi8 + sign_epi8 + maddubs!
// ============================================================================

#include "ird_cpu_ops.hpp"
#include <immintrin.h>

namespace ird_cpu {
namespace {

// TU-private 64B-aligned scratch RAII buffer (internal linkage: ZERO STL COMDAT leakage!)
struct LocalF32Buf {
    float* ptr = nullptr;
    size_t cap = 0;
    LocalF32Buf() = default;
    LocalF32Buf(const LocalF32Buf&) = delete;
    LocalF32Buf& operator=(const LocalF32Buf&) = delete;
    ~LocalF32Buf() { free_buf(); }
    float* alloc(size_t n) {
        if (n <= cap && ptr) return ptr;
        constexpr size_t MAX_SZ = (std::numeric_limits<size_t>::max)();
        if (n > (MAX_SZ - 63u) / sizeof(float)) throw_bad_alloc_scalar();
        size_t bytes = ((n * sizeof(float) + 63u) & ~size_t(63u));
        if (bytes == 0) bytes = 64;
#ifdef _WIN32
        float* np = static_cast<float*>(_aligned_malloc(bytes, 64));
#else
        float* np = static_cast<float*>(std::aligned_alloc(64, bytes));
#endif
        if (!np) throw_bad_alloc_scalar();
        free_buf();
        ptr = np;
        cap = bytes / sizeof(float);
        return ptr;
    }
private:
    void free_buf() noexcept {
        if (!ptr) return;
#ifdef _WIN32
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        cap = 0;
    }
};

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 v_min    = _mm256_set1_ps(-87.3365f);
    const __m256 v_max    = _mm256_set1_ps(88.3762f);
    const __m256 v_log2e  = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_one    = _mm256_set1_ps(1.0f);
    const __m256 v_c2     = _mm256_set1_ps(0.5f);
    const __m256 v_c3     = _mm256_set1_ps(0.1666666716337204f);
    const __m256 v_c4     = _mm256_set1_ps(0.0416666679084301f);
    const __m256 v_c5     = _mm256_set1_ps(0.008333333767950535f);
    const __m256 v_c6     = _mm256_set1_ps(0.0013888889225199819f);
    const __m256i v_127   = _mm256_set1_epi32(127);

    x = _mm256_min_ps(v_max, _mm256_max_ps(v_min, x));
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(kf, v_ln2_hi, x);
    r         = _mm256_fnmadd_ps(kf, v_ln2_lo, r);
    __m256 p = _mm256_fmadd_ps(v_c6, r, v_c5);
    p = _mm256_fmadd_ps(p, r, v_c4);
    p = _mm256_fmadd_ps(p, r, v_c3);
    p = _mm256_fmadd_ps(p, r, v_c2);
    p = _mm256_fmadd_ps(p, r, v_one);
    p = _mm256_fmadd_ps(p, r, v_one);
    __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), v_127), 23));
    return _mm256_mul_ps(p, pow2);
}

static inline __m256 fast_silu_mul_avx2(__m256 a, __m256 b) {
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_neg = _mm256_set1_ps(-1.0f);
    __m256 sig = _mm256_div_ps(v_one, _mm256_add_ps(v_one, fast_exp_avx2(_mm256_mul_ps(a, v_neg))));
    return _mm256_mul_ps(_mm256_mul_ps(a, sig), b);
}

static inline __m256i cvt16ps_bf16_avx2(const float* src) {
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_bias = _mm256_set1_epi32(0x7FFF);
    __m256i u0 = _mm256_castps_si256(_mm256_loadu_ps(src));
    __m256i u1 = _mm256_castps_si256(_mm256_loadu_ps(src + 8));
    __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u0, v_bias), _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one)), 16);
    __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u1, v_bias), _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one)), 16);
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
}

static void pack_a_bf16_block8_avx2(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel,
        int m0, int M, int K, int K_pairs) {
    alignas(32) uint32_t row_tmp[8][8];
    const int mr = std::min(8, M - m0);
    int kp = 0;
    for (; kp + 7 < K_pairs && (kp * 2 + 15) < K; kp += 8) {
        int k = kp * 2;
        for (int r = 0; r < mr; ++r) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(row_tmp[r]), cvt16ps_bf16_avx2(X + (size_t)(m0 + r) * K + k));
        }
        for (int r = mr; r < 8; ++r) _mm256_store_si256(reinterpret_cast<__m256i*>(row_tmp[r]), _mm256_setzero_si256());
        for (int j = 0; j < 8; ++j) {
            uint32_t* out = dst_panel + (size_t)(kp + j) * 8;
            out[0] = row_tmp[0][j]; out[1] = row_tmp[1][j]; out[2] = row_tmp[2][j]; out[3] = row_tmp[3][j];
            out[4] = row_tmp[4][j]; out[5] = row_tmp[5][j]; out[6] = row_tmp[6][j]; out[7] = row_tmp[7][j];
        }
    }
    for (; kp < K_pairs; ++kp) {
        int k = kp * 2;
        uint32_t* out = dst_panel + (size_t)kp * 8;
        for (int r = 0; r < mr; ++r) {
            const float* src = X + (size_t)(m0 + r) * K;
            uint16_t b0 = (k < K)     ? f32_to_bf16_rne(src[k])     : 0;
            uint16_t b1 = (k + 1 < K) ? f32_to_bf16_rne(src[k + 1]) : 0;
            out[r] = (uint32_t)b0 | ((uint32_t)b1 << 16);
        }
        for (int r = mr; r < 8; ++r) out[r] = 0;
    }
}

static void pack_a_u8_block8_avx2(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel, float* __restrict__ x_scale,
        int m0, int M, int K, int K_quads) {
    const __m256i v_abs = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256  v_min = _mm256_set1_ps(-127.0f);
    const __m256  v_max = _mm256_set1_ps(127.0f);
    const __m256i v_128 = _mm256_set1_epi32(128);
    const int mr = std::min(8, M - m0);
    float inv_sc[8] = {};

    for (int r = 0; r < mr; ++r) {
        const float* src = X + (size_t)(m0 + r) * K;
        __m256 vmax = _mm256_setzero_ps();
        int k = 0;
        for (; k + 7 < K; k += 8) {
            __m256 v = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(src + k)), v_abs));
            vmax = _mm256_max_ps(vmax, v);
        }
        float amax = hmax256_ps(vmax);
        for (; k < K; ++k) amax = std::max(amax, std::abs(src[k]));
        float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
        x_scale[m0 + r] = sc;
        inv_sc[r] = 1.0f / sc;
    }
    for (int r = mr; r < 8; ++r) x_scale[m0 + r] = 0.0f;

    alignas(32) uint32_t row_tmp[8][4];
    int kq = 0;
    for (; kq + 3 < K_quads && (kq * 4 + 15) < K; kq += 4) {
        int k = kq * 4;
        for (int r = 0; r < mr; ++r) {
            const float* src = X + (size_t)(m0 + r) * K + k;
            __m256 vis = _mm256_set1_ps(inv_sc[r]);
            __m256i q0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_loadu_ps(src + 0), vis)))), v_128);
            __m256i q1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_loadu_ps(src + 8), vis)))), v_128);
            __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q1), 0xD8);
            __m128i u8  = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
            _mm_store_si128(reinterpret_cast<__m128i*>(row_tmp[r]), u8);
        }
        for (int r = mr; r < 8; ++r) row_tmp[r][0] = row_tmp[r][1] = row_tmp[r][2] = row_tmp[r][3] = 0x80808080u;
        for (int j = 0; j < 4; ++j) {
            uint32_t* out = dst_panel + (size_t)(kq + j) * 8;
            out[0] = row_tmp[0][j]; out[1] = row_tmp[1][j]; out[2] = row_tmp[2][j]; out[3] = row_tmp[3][j];
            out[4] = row_tmp[4][j]; out[5] = row_tmp[5][j]; out[6] = row_tmp[6][j]; out[7] = row_tmp[7][j];
        }
    }
    for (; kq < K_quads; ++kq) {
        int k = kq * 4;
        uint32_t* out = dst_panel + (size_t)kq * 8;
        for (int r = 0; r < mr; ++r) {
            const float* src = X + (size_t)(m0 + r) * K;
            uint32_t pack = 0;
            for (int b = 0; b < 4; ++b) {
                uint8_t u = 128;
                if (k + b < K) {
                    int q = (int)std::lrintf(std::max(-127.0f, std::min(127.0f, src[k + b] * inv_sc[r])));
                    u = (uint8_t)(q + 128);
                }
                pack |= ((uint32_t)u << (b * 8));
            }
            out[r] = pack;
        }
        for (int r = mr; r < 8; ++r) out[r] = 0x80808080u;
    }
}

static void pack_a_u8_g80_block8_avx2(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel, float* __restrict__ x_scale_g,
        int m0, int M, int K, int n_groups) {
    const __m256i v_abs = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256  v_min = _mm256_set1_ps(-127.0f);
    const __m256  v_max = _mm256_set1_ps(127.0f);
    const __m256i v_128 = _mm256_set1_epi32(128);
    const int mr = std::min(8, M - m0);
    alignas(32) uint32_t row_tmp[8][4];

    for (int g = 0; g < n_groups; ++g) {
        const int k_beg = g * 80;
        const int k_end = std::min(K, k_beg + 80);
        const int k_len = k_end - k_beg;
        float inv_sc[8] = {};

        for (int r = 0; r < mr; ++r) {
            const float* src = X + (size_t)(m0 + r) * K + k_beg;
            float amax = 0.0f;
            if (k_len == 80) {
                __m256 vm = _mm256_setzero_ps();
                for (int k = 0; k < 80; k += 8) {
                    vm = _mm256_max_ps(vm, _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(src + k)), v_abs)));
                }
                amax = hmax256_ps(vm);
            } else {
                for (int k = 0; k < k_len; ++k) amax = std::max(amax, std::abs(src[k]));
            }
            float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
            x_scale_g[(size_t)(m0 + r) * n_groups + g] = sc;
            inv_sc[r] = 1.0f / sc;
        }
        for (int r = mr; r < 8; ++r) x_scale_g[(size_t)(m0 + r) * n_groups + g] = 0.0f;

        if (k_len == 80) {
            for (int blk = 0; blk < 5; ++blk) {
                int k = k_beg + blk * 16;
                int kq_base = g * 20 + blk * 4;
                for (int r = 0; r < mr; ++r) {
                    const float* src = X + (size_t)(m0 + r) * K + k;
                    __m256 vis = _mm256_set1_ps(inv_sc[r]);
                    __m256i q0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_loadu_ps(src + 0), vis)))), v_128);
                    __m256i q1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_loadu_ps(src + 8), vis)))), v_128);
                    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q1), 0xD8);
                    __m128i u8  = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
                    _mm_store_si128(reinterpret_cast<__m128i*>(row_tmp[r]), u8);
                }
                for (int r = mr; r < 8; ++r) row_tmp[r][0] = row_tmp[r][1] = row_tmp[r][2] = row_tmp[r][3] = 0x80808080u;
                for (int j = 0; j < 4; ++j) {
                    uint32_t* out = dst_panel + (size_t)(kq_base + j) * 8;
                    out[0] = row_tmp[0][j]; out[1] = row_tmp[1][j]; out[2] = row_tmp[2][j]; out[3] = row_tmp[3][j];
                    out[4] = row_tmp[4][j]; out[5] = row_tmp[5][j]; out[6] = row_tmp[6][j]; out[7] = row_tmp[7][j];
                }
            }
        } else {
            for (int qg = 0; qg < 20; ++qg) {
                int k = k_beg + qg * 4;
                uint32_t* out = dst_panel + (size_t)(g * 20 + qg) * 8;
                for (int r = 0; r < mr; ++r) {
                    const float* src = X + (size_t)(m0 + r) * K;
                    uint32_t pack = 0;
                    for (int b = 0; b < 4; ++b) {
                        uint8_t u = 128;
                        if (k + b < K) {
                            int q = (int)std::lrintf(std::max(-127.0f, std::min(127.0f, src[k + b] * inv_sc[r])));
                            u = (uint8_t)(q + 128);
                        }
                        pack |= ((uint32_t)u << (b * 8));
                    }
                    out[r] = pack;
                }
                for (int r = mr; r < 8; ++r) out[r] = 0x80808080u;
            }
        }
    }
}

static inline void store_tile8_avx2(
        float* __restrict__ dst, __m256 v, const float* __restrict__ bias,
        int n0, int N, float beta) {
    int rem = N - n0;
    if (rem >= 8) {
        if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + n0));
        if (beta == 1.0f) v = _mm256_add_ps(v, _mm256_loadu_ps(dst));
        else if (beta != 0.0f) v = _mm256_fmadd_ps(_mm256_set1_ps(beta), _mm256_loadu_ps(dst), v);
        _mm256_storeu_ps(dst, v);
    } else if (rem > 0) {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, v);
        for (int i = 0; i < rem; ++i) {
            float val = tmp[i] + (bias ? bias[n0 + i] : 0.0f);
            dst[i] = (beta == 0.0f) ? val : (dst[i] * beta + val);
        }
    }
}

// ============================================================================
// 1. AVX2 + FMA BF16 4x16 GEMM (ZERO spills, zero repacking!)
// ============================================================================
static void gemm_bf16_pack16_avx2(
        const uint32_t* __restrict__ Ap, const uint16_t* __restrict__ W,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int K_pairs, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K_pairs * 32;
    const size_t ap_stride    = (size_t)K_pairs * 8;
    const __m256i v_hi16      = _mm256_set1_epi32((int)0xFFFF0000u);

    for (int s = s_beg; s < s_end; ++s) {
        const uint16_t* wp = W + (size_t)s * strip_stride;
        const int n0 = s * 16;

        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m_base = mb * 8;
            for (int half_r = 0; half_r < 8; half_r += 4) {
                const int m0 = m_base + half_r;
                if (m0 >= M) break;
                const int mr = std::min(4, M - m0);

                __m256 c00=_mm256_setzero_ps(), c01=_mm256_setzero_ps();
                __m256 c10=_mm256_setzero_ps(), c11=_mm256_setzero_ps();
                __m256 c20=_mm256_setzero_ps(), c21=_mm256_setzero_ps();
                __m256 c30=_mm256_setzero_ps(), c31=_mm256_setzero_ps();

                for (int kp = 0; kp < K_pairs; ++kp) {
                    const uint32_t* a = ap + (size_t)kp * 8 + half_r;
                    __m256i wr0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kp * 32 + 0));
                    __m256 b0 = _mm256_castsi256_ps(_mm256_slli_epi32(wr0, 16));
                    __m256 b1 = _mm256_castsi256_ps(_mm256_and_si256(wr0, v_hi16));
                    __m256 a0_0 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[0] << 16)));
                    __m256 a0_1 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[0] & 0xFFFF0000u)));
                    __m256 a1_0 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[1] << 16)));
                    __m256 a1_1 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[1] & 0xFFFF0000u)));
                    c00 = _mm256_fmadd_ps(a0_0, b0, c00); c00 = _mm256_fmadd_ps(a0_1, b1, c00);
                    c10 = _mm256_fmadd_ps(a1_0, b0, c10); c10 = _mm256_fmadd_ps(a1_1, b1, c10);

                    __m256 a2_0 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[2] << 16)));
                    __m256 a2_1 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[2] & 0xFFFF0000u)));
                    __m256 a3_0 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[3] << 16)));
                    __m256 a3_1 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(a[3] & 0xFFFF0000u)));
                    c20 = _mm256_fmadd_ps(a2_0, b0, c20); c20 = _mm256_fmadd_ps(a2_1, b1, c20);
                    c30 = _mm256_fmadd_ps(a3_0, b0, c30); c30 = _mm256_fmadd_ps(a3_1, b1, c30);

                    __m256i wr1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kp * 32 + 16));
                    b0 = _mm256_castsi256_ps(_mm256_slli_epi32(wr1, 16));
                    b1 = _mm256_castsi256_ps(_mm256_and_si256(wr1, v_hi16));
                    c01 = _mm256_fmadd_ps(a0_0, b0, c01); c01 = _mm256_fmadd_ps(a0_1, b1, c01);
                    c11 = _mm256_fmadd_ps(a1_0, b0, c11); c11 = _mm256_fmadd_ps(a1_1, b1, c11);
                    c21 = _mm256_fmadd_ps(a2_0, b0, c21); c21 = _mm256_fmadd_ps(a2_1, b1, c21);
                    c31 = _mm256_fmadd_ps(a3_0, b0, c31); c31 = _mm256_fmadd_ps(a3_1, b1, c31);
                }
                if (mr > 0) { store_tile8_avx2(Y+(size_t)(m0+0)*N+n0, c00, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m0+0)*N+n0+8, c01, bias, n0+8, N, beta); }
                if (mr > 1) { store_tile8_avx2(Y+(size_t)(m0+1)*N+n0, c10, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m0+1)*N+n0+8, c11, bias, n0+8, N, beta); }
                if (mr > 2) { store_tile8_avx2(Y+(size_t)(m0+2)*N+n0, c20, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m0+2)*N+n0+8, c21, bias, n0+8, N, beta); }
                if (mr > 3) { store_tile8_avx2(Y+(size_t)(m0+3)*N+n0, c30, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m0+3)*N+n0+8, c31, bias, n0+8, N, beta); }
            }
        }
    }
}

// ============================================================================
// 2. AVX2 W8A8 4x16 GEMM:
//    - IRD_HAS_AVX_VNNI == 1: VEX 256-bit vpdpbusd (_mm256_dpbusd_avx_epi32)
//    - IRD_HAS_AVX_VNNI == 0: Bit-exact saturation-free xor(0x80)+abs+sign+maddubs!
// ============================================================================
#if !IRD_HAS_AVX_VNNI
static inline __m256i i8_dot4_avx2_exact(__m256i acc, __m256i va_i8, __m256i va_abs, __m256i b, __m256i v_ones16) {
    __m256i sb  = _mm256_sign_epi8(b, va_i8);
    __m256i p16 = _mm256_maddubs_epi16(va_abs, sb);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, v_ones16));
}
#endif

static void gemm_i8_pack16_avx2(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale, const int32_t* __restrict__ w_rowsum,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int K_quads, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
#if !IRD_HAS_AVX_VNNI
    (void)w_rowsum;
    const __m256i v_80     = _mm256_set1_epi8((char)0x80);
    const __m256i v_ones16 = _mm256_set1_epi16(1);
#endif

    for (int s = s_beg; s < s_end; ++s) {
        const int8_t* wp = W + (size_t)s * strip_stride;
        const int n0 = s * 16;
        const __m256 ws0 = _mm256_loadu_ps(w_scale + n0);
        const __m256 ws1 = _mm256_loadu_ps(w_scale + n0 + 8);
#if IRD_HAS_AVX_VNNI
        const __m256i zp0 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_rowsum + n0)), 7);
        const __m256i zp1 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_rowsum + n0 + 8)), 7);
#endif

        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m_base = mb * 8;
            for (int half_r = 0; half_r < 8; half_r += 4) {
                const int m0 = m_base + half_r;
                if (m0 >= M) break;
                const int mr = std::min(4, M - m0);

                __m256i c00=_mm256_setzero_si256(), c01=_mm256_setzero_si256();
                __m256i c10=_mm256_setzero_si256(), c11=_mm256_setzero_si256();
                __m256i c20=_mm256_setzero_si256(), c21=_mm256_setzero_si256();
                __m256i c30=_mm256_setzero_si256(), c31=_mm256_setzero_si256();

                for (int kq = 0; kq < K_quads; ++kq) {
                    const uint32_t* a = ap + (size_t)kq * 8 + half_r;
                    __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kq * 64 + 0));
                    __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kq * 64 + 32));
#if IRD_HAS_AVX_VNNI
                    __m256i va;
                    va = _mm256_set1_epi32((int)a[0]); c00 = _mm256_dpbusd_avx_epi32(c00, va, b0); c01 = _mm256_dpbusd_avx_epi32(c01, va, b1);
                    va = _mm256_set1_epi32((int)a[1]); c10 = _mm256_dpbusd_avx_epi32(c10, va, b0); c11 = _mm256_dpbusd_avx_epi32(c11, va, b1);
                    va = _mm256_set1_epi32((int)a[2]); c20 = _mm256_dpbusd_avx_epi32(c20, va, b0); c21 = _mm256_dpbusd_avx_epi32(c21, va, b1);
                    va = _mm256_set1_epi32((int)a[3]); c30 = _mm256_dpbusd_avx_epi32(c30, va, b0); c31 = _mm256_dpbusd_avx_epi32(c31, va, b1);
#else
                    #define IRD_I8_ROW(r, cA, cB) do { \
                        __m256i vi = _mm256_xor_si256(_mm256_set1_epi32((int)a[r]), v_80); \
                        __m256i va = _mm256_abs_epi8(vi); \
                        cA = i8_dot4_avx2_exact(cA, vi, va, b0, v_ones16); \
                        cB = i8_dot4_avx2_exact(cB, vi, va, b1, v_ones16); \
                    } while (0)
                    IRD_I8_ROW(0, c00, c01);
                    IRD_I8_ROW(1, c10, c11);
                    IRD_I8_ROW(2, c20, c21);
                    IRD_I8_ROW(3, c30, c31);
                    #undef IRD_I8_ROW
#endif
                }
                auto st = [&](int r, __m256i v0, __m256i v1) {
                    __m256 xs = _mm256_set1_ps(x_scale[m0 + r]);
                    float* ym = Y + (size_t)(m0 + r) * N;
#if IRD_HAS_AVX_VNNI
                    __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v0, zp0)), _mm256_mul_ps(xs, ws0));
                    __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v1, zp1)), _mm256_mul_ps(xs, ws1));
#else
                    __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(v0), _mm256_mul_ps(xs, ws0));
                    __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(v1), _mm256_mul_ps(xs, ws1));
#endif
                    store_tile8_avx2(ym + n0,     f0, bias, n0,     N, beta);
                    store_tile8_avx2(ym + n0 + 8, f1, bias, n0 + 8, N, beta);
                };
                if (mr > 0) st(0, c00, c01);
                if (mr > 1) st(1, c10, c11);
                if (mr > 2) st(2, c20, c21);
                if (mr > 3) st(3, c30, c31);
            }
        }
    }
}

// ============================================================================
// 2a. Spill-Free AVX2 Group-80 W8A8 4x16 GEMM (Both AVX2_VNNI & AVX2_FMA!)
//     Full 4x16 inner loop (8 YMM INT32 accs, 0 inner spills, 2x less Ap &
//     x_scale_g reads!) accumulating FP32 into L1-hot 256B buffer per group.
// ============================================================================
static void gemm_i8_g80_pack16_avx2(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale_g,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale_g, const int32_t* __restrict__ w_rowsum_g,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int n_groups, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    const int K_quads = n_groups * 20;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    const size_t sc_stride    = (size_t)n_groups * 16;
#if !IRD_HAS_AVX_VNNI
    (void)w_rowsum_g;
    const __m256i v_80     = _mm256_set1_epi8((char)0x80);
    const __m256i v_ones16 = _mm256_set1_epi16(1);
#endif

    alignas(32) float f_acc[4][2][8];
    for (int s = s_beg; s < s_end; ++s) {
        const int8_t*  wp   = W + (size_t)s * strip_stride;
        const float*   ws_b = w_scale_g  + (size_t)s * sc_stride;
#if IRD_HAS_AVX_VNNI
        const int32_t* wr_b = w_rowsum_g + (size_t)s * sc_stride;
#endif
        const int n0 = s * 16;
        const int n1 = n0 + 8;

        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            for (int half_r = 0; half_r < 8; half_r += 4) {
                const int m0 = mb * 8 + half_r;
                if (m0 >= M) break;
                const int mr = std::min(4, M - m0);

                // Zero-init f_acc once before g loop (eliminates 8x if(g==0) branches & shadow stack double-stores!)
                for (int r = 0; r < 4; ++r) {
                    _mm256_store_ps(f_acc[r][0], _mm256_setzero_ps());
                    _mm256_store_ps(f_acc[r][1], _mm256_setzero_ps());
                }
                for (int g = 0; g < n_groups; ++g) {
                    __m256i c00=_mm256_setzero_si256(), c01=_mm256_setzero_si256();
                    __m256i c10=_mm256_setzero_si256(), c11=_mm256_setzero_si256();
                    __m256i c20=_mm256_setzero_si256(), c21=_mm256_setzero_si256();
                    __m256i c30=_mm256_setzero_si256(), c31=_mm256_setzero_si256();
                    const int kq0 = g * 20;
                    for (int qg = 0; qg < 20; ++qg) {
                        const int kq = kq0 + qg;
                        const uint32_t* a = ap + (size_t)kq * 8 + half_r;
                        __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kq * 64 + 0));
                        __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kq * 64 + 32));
#if IRD_HAS_AVX_VNNI
                        __m256i va;
                        va = _mm256_set1_epi32((int)a[0]); c00 = _mm256_dpbusd_avx_epi32(c00, va, b0); c01 = _mm256_dpbusd_avx_epi32(c01, va, b1);
                        va = _mm256_set1_epi32((int)a[1]); c10 = _mm256_dpbusd_avx_epi32(c10, va, b0); c11 = _mm256_dpbusd_avx_epi32(c11, va, b1);
                        va = _mm256_set1_epi32((int)a[2]); c20 = _mm256_dpbusd_avx_epi32(c20, va, b0); c21 = _mm256_dpbusd_avx_epi32(c21, va, b1);
                        va = _mm256_set1_epi32((int)a[3]); c30 = _mm256_dpbusd_avx_epi32(c30, va, b0); c31 = _mm256_dpbusd_avx_epi32(c31, va, b1);
#else
                        #define IRD_G80_AVX2(r, cA, cB) do { \
                            __m256i vi = _mm256_xor_si256(_mm256_set1_epi32((int)a[r]), v_80); \
                            __m256i va = _mm256_abs_epi8(vi); \
                            cA = i8_dot4_avx2_exact(cA, vi, va, b0, v_ones16); \
                            cB = i8_dot4_avx2_exact(cB, vi, va, b1, v_ones16); \
                        } while (0)
                        IRD_G80_AVX2(0, c00, c01); IRD_G80_AVX2(1, c10, c11);
                        IRD_G80_AVX2(2, c20, c21); IRD_G80_AVX2(3, c30, c31);
                        #undef IRD_G80_AVX2
#endif
                    }
                    const __m256 ws0 = _mm256_loadu_ps(ws_b + (size_t)g * 16 + 0);
                    const __m256 ws1 = _mm256_loadu_ps(ws_b + (size_t)g * 16 + 8);
#if IRD_HAS_AVX_VNNI
                    const __m256i zp0 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr_b + (size_t)g * 16 + 0)), 7);
                    const __m256i zp1 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr_b + (size_t)g * 16 + 8)), 7);
                    c00 = _mm256_sub_epi32(c00, zp0); c01 = _mm256_sub_epi32(c01, zp1);
                    c10 = _mm256_sub_epi32(c10, zp0); c11 = _mm256_sub_epi32(c11, zp1);
                    c20 = _mm256_sub_epi32(c20, zp0); c21 = _mm256_sub_epi32(c21, zp1);
                    c30 = _mm256_sub_epi32(c30, zp0); c31 = _mm256_sub_epi32(c31, zp1);
#endif
                    auto acc_r = [&](int r, __m256i v0, __m256i v1) {
                        __m256 xs = _mm256_set1_ps(x_scale_g[(size_t)(m0 + r) * n_groups + g]);
                        _mm256_store_ps(f_acc[r][0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(v0), _mm256_mul_ps(xs, ws0), _mm256_load_ps(f_acc[r][0])));
                        _mm256_store_ps(f_acc[r][1], _mm256_fmadd_ps(_mm256_cvtepi32_ps(v1), _mm256_mul_ps(xs, ws1), _mm256_load_ps(f_acc[r][1])));
                    };
                    if (mr > 0) acc_r(0, c00, c01);
                    if (mr > 1) acc_r(1, c10, c11);
                    if (mr > 2) acc_r(2, c20, c21);
                    if (mr > 3) acc_r(3, c30, c31);
                }
                for (int r = 0; r < mr; ++r) {
                    float* ym = Y + (size_t)(m0 + r) * N;
                    store_tile8_avx2(ym + n0, _mm256_load_ps(f_acc[r][0]), bias, n0, N, beta);
                    if (n1 < N) store_tile8_avx2(ym + n1, _mm256_load_ps(f_acc[r][1]), bias, n1, N, beta);
                }
            }
        }
    }
}

// ============================================================================
// 2b. Zero-m13 Fused W13 + SwiGLU (AVX2 BF16 & W8A8)
// ============================================================================
static void gemm_bf16_w13_swiglu_avx2(
        const uint32_t* __restrict__ Ap, const uint16_t* __restrict__ W,
        float* __restrict__ Swi, int M, int FF, int K_pairs, int s_beg, int s_end) {
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const size_t strip_stride = (size_t)K_pairs * 32;
    const size_t ap_stride    = (size_t)K_pairs * 8;
    const __m256i v_hi16      = _mm256_set1_epi32((int)0xFFFF0000u);

    for (int s = s_beg; s < s_end; ++s) {
        const uint16_t* wp1 = W + (size_t)s * strip_stride;
        const uint16_t* wp3 = W + (size_t)(s + n_ff_strips) * strip_stride;
        for (int half_n = 0; half_n < 2; ++half_n) {
            const int n0 = s * 16 + half_n * 8;
            const size_t w_off = (size_t)half_n * 16;
            for (int mb = 0; mb < M_blocks; ++mb) {
                const uint32_t* ap = Ap + (size_t)mb * ap_stride;
                for (int half_r = 0; half_r < 8; half_r += 4) {
                    const int m0 = mb * 8 + half_r;
                    if (m0 >= M) break;
                    const int mr = std::min(4, M - m0);
                    __m256 a0=_mm256_setzero_ps(), b0=_mm256_setzero_ps();
                    __m256 a1=_mm256_setzero_ps(), b1=_mm256_setzero_ps();
                    __m256 a2=_mm256_setzero_ps(), b2=_mm256_setzero_ps();
                    __m256 a3=_mm256_setzero_ps(), b3=_mm256_setzero_ps();
                    for (int kp = 0; kp < K_pairs; ++kp) {
                        const uint32_t* x = ap + (size_t)kp * 8 + half_r;
                        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp1 + (size_t)kp * 32 + w_off));
                        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp3 + (size_t)kp * 32 + w_off));
                        __m256 w1_0 = _mm256_castsi256_ps(_mm256_slli_epi32(r1, 16));
                        __m256 w1_1 = _mm256_castsi256_ps(_mm256_and_si256(r1, v_hi16));
                        __m256 w3_0 = _mm256_castsi256_ps(_mm256_slli_epi32(r3, 16));
                        __m256 w3_1 = _mm256_castsi256_ps(_mm256_and_si256(r3, v_hi16));
                        #define IRD_SWI2_BF(r, cA, cB) do { \
                            __m256 x0 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(x[r] << 16))); \
                            __m256 x1 = _mm256_castsi256_ps(_mm256_set1_epi32((int)(x[r] & 0xFFFF0000u))); \
                            cA = _mm256_fmadd_ps(x0, w1_0, cA); cA = _mm256_fmadd_ps(x1, w1_1, cA); \
                            cB = _mm256_fmadd_ps(x0, w3_0, cB); cB = _mm256_fmadd_ps(x1, w3_1, cB); \
                        } while (0)
                        IRD_SWI2_BF(0, a0, b0); IRD_SWI2_BF(1, a1, b1);
                        IRD_SWI2_BF(2, a2, b2); IRD_SWI2_BF(3, a3, b3);
                        #undef IRD_SWI2_BF
                    }
                    if (mr > 0) _mm256_storeu_ps(Swi + (size_t)(m0 + 0) * FF + n0, fast_silu_mul_avx2(a0, b0));
                    if (mr > 1) _mm256_storeu_ps(Swi + (size_t)(m0 + 1) * FF + n0, fast_silu_mul_avx2(a1, b1));
                    if (mr > 2) _mm256_storeu_ps(Swi + (size_t)(m0 + 2) * FF + n0, fast_silu_mul_avx2(a2, b2));
                    if (mr > 3) _mm256_storeu_ps(Swi + (size_t)(m0 + 3) * FF + n0, fast_silu_mul_avx2(a3, b3));
                }
            }
        }
    }
}

static void gemm_i8_w13_swiglu_avx2(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale, const int32_t* __restrict__ w_rowsum,
        float* __restrict__ Swi, int M, int FF, int K_quads, int s_beg, int s_end) {
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
#if !IRD_HAS_AVX_VNNI
    (void)w_rowsum;
    const __m256i v_80     = _mm256_set1_epi8((char)0x80);
    const __m256i v_ones16 = _mm256_set1_epi16(1);
#endif

    for (int s = s_beg; s < s_end; ++s) {
        const int8_t* wp1 = W + (size_t)s * strip_stride;
        const int8_t* wp3 = W + (size_t)(s + n_ff_strips) * strip_stride;
        for (int half_n = 0; half_n < 2; ++half_n) {
            const int n0 = s * 16 + half_n * 8;
            const int n3 = n0 + FF;
            const size_t w_off = (size_t)half_n * 32;
            const __m256 ws1 = _mm256_loadu_ps(w_scale + n0);
            const __m256 ws3 = _mm256_loadu_ps(w_scale + n3);
#if IRD_HAS_AVX_VNNI
            const __m256i zp1 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_rowsum + n0)), 7);
            const __m256i zp3 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_rowsum + n3)), 7);
#endif
            for (int mb = 0; mb < M_blocks; ++mb) {
                const uint32_t* ap = Ap + (size_t)mb * ap_stride;
                for (int half_r = 0; half_r < 8; half_r += 4) {
                    const int m0 = mb * 8 + half_r;
                    if (m0 >= M) break;
                    const int mr = std::min(4, M - m0);
                    __m256i a0=_mm256_setzero_si256(), b0=_mm256_setzero_si256();
                    __m256i a1=_mm256_setzero_si256(), b1=_mm256_setzero_si256();
                    __m256i a2=_mm256_setzero_si256(), b2=_mm256_setzero_si256();
                    __m256i a3=_mm256_setzero_si256(), b3=_mm256_setzero_si256();
                    for (int kq = 0; kq < K_quads; ++kq) {
                        const uint32_t* x = ap + (size_t)kq * 8 + half_r;
                        __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp1 + (size_t)kq * 64 + w_off));
                        __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp3 + (size_t)kq * 64 + w_off));
#if IRD_HAS_AVX_VNNI
                        __m256i vx;
                        vx = _mm256_set1_epi32((int)x[0]); a0 = _mm256_dpbusd_avx_epi32(a0, vx, w1); b0 = _mm256_dpbusd_avx_epi32(b0, vx, w3);
                        vx = _mm256_set1_epi32((int)x[1]); a1 = _mm256_dpbusd_avx_epi32(a1, vx, w1); b1 = _mm256_dpbusd_avx_epi32(b1, vx, w3);
                        vx = _mm256_set1_epi32((int)x[2]); a2 = _mm256_dpbusd_avx_epi32(a2, vx, w1); b2 = _mm256_dpbusd_avx_epi32(b2, vx, w3);
                        vx = _mm256_set1_epi32((int)x[3]); a3 = _mm256_dpbusd_avx_epi32(a3, vx, w1); b3 = _mm256_dpbusd_avx_epi32(b3, vx, w3);
#else
                        #define IRD_SWI2_I8(r, cA, cB) do { \
                            __m256i vi = _mm256_xor_si256(_mm256_set1_epi32((int)x[r]), v_80); \
                            __m256i va = _mm256_abs_epi8(vi); \
                            cA = i8_dot4_avx2_exact(cA, vi, va, w1, v_ones16); \
                            cB = i8_dot4_avx2_exact(cB, vi, va, w3, v_ones16); \
                        } while (0)
                        IRD_SWI2_I8(0, a0, b0); IRD_SWI2_I8(1, a1, b1);
                        IRD_SWI2_I8(2, a2, b2); IRD_SWI2_I8(3, a3, b3);
                        #undef IRD_SWI2_I8
#endif
                    }
                    auto st = [&](int r, __m256i va, __m256i vb) {
                        __m256 xs = _mm256_set1_ps(x_scale[m0 + r]);
#if IRD_HAS_AVX_VNNI
                        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(va, zp1)), _mm256_mul_ps(xs, ws1));
                        __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(vb, zp3)), _mm256_mul_ps(xs, ws3));
#else
                        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(va), _mm256_mul_ps(xs, ws1));
                        __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(vb), _mm256_mul_ps(xs, ws3));
#endif
                        _mm256_storeu_ps(Swi + (size_t)(m0 + r) * FF + n0, fast_silu_mul_avx2(f1, f3));
                    };
                    if (mr > 0) st(0, a0, b0);
                    if (mr > 1) st(1, a1, b1);
                    if (mr > 2) st(2, a2, b2);
                    if (mr > 3) st(3, a3, b3);
                }
            }
        }
    }
}

static void gemm_i8_g80_w13_swiglu_avx2(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale_g,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale_g, const int32_t* __restrict__ w_rowsum_g,
        float* __restrict__ Swi, int M, int FF, int n_groups, int s_beg, int s_end) {
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const int K_quads = n_groups * 20;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    const size_t sc_stride    = (size_t)n_groups * 16;
#if !IRD_HAS_AVX_VNNI
    (void)w_rowsum_g;
    const __m256i v_80     = _mm256_set1_epi8((char)0x80);
    const __m256i v_ones16 = _mm256_set1_epi16(1);
#endif

    alignas(32) float fa[4][8], fb[4][8];
    for (int s = s_beg; s < s_end; ++s) {
        const int8_t*  wp1   = W + (size_t)s * strip_stride;
        const int8_t*  wp3   = W + (size_t)(s + n_ff_strips) * strip_stride;
        const float*   ws1_b = w_scale_g  + (size_t)s * sc_stride;
        const float*   ws3_b = w_scale_g  + (size_t)(s + n_ff_strips) * sc_stride;
#if IRD_HAS_AVX_VNNI
        const int32_t* wr1_b = w_rowsum_g + (size_t)s * sc_stride;
        const int32_t* wr3_b = w_rowsum_g + (size_t)(s + n_ff_strips) * sc_stride;
#endif

        for (int half_n = 0; half_n < 2; ++half_n) {
            const int n0 = s * 16 + half_n * 8;
            const size_t w_off = (size_t)half_n * 32;
            const int sc_off   = half_n * 8;

            for (int mb = 0; mb < M_blocks; ++mb) {
                const uint32_t* ap = Ap + (size_t)mb * ap_stride;
                for (int half_r = 0; half_r < 8; half_r += 4) {
                    const int m0 = mb * 8 + half_r;
                    if (m0 >= M) break;
                    const int mr = std::min(4, M - m0);

                    for (int r = 0; r < 4; ++r) {
                        _mm256_store_ps(fa[r], _mm256_setzero_ps());
                        _mm256_store_ps(fb[r], _mm256_setzero_ps());
                    }
                    for (int g = 0; g < n_groups; ++g) {
                        __m256i a0=_mm256_setzero_si256(), b0=_mm256_setzero_si256();
                        __m256i a1=_mm256_setzero_si256(), b1=_mm256_setzero_si256();
                        __m256i a2=_mm256_setzero_si256(), b2=_mm256_setzero_si256();
                        __m256i a3=_mm256_setzero_si256(), b3=_mm256_setzero_si256();
                        const int kq0 = g * 20;
                        for (int qg = 0; qg < 20; ++qg) {
                            const int kq = kq0 + qg;
                            const uint32_t* x = ap + (size_t)kq * 8 + half_r;
                            __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp1 + (size_t)kq * 64 + w_off));
                            __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp3 + (size_t)kq * 64 + w_off));
#if IRD_HAS_AVX_VNNI
                            __m256i vx;
                            vx = _mm256_set1_epi32((int)x[0]); a0 = _mm256_dpbusd_avx_epi32(a0, vx, w1); b0 = _mm256_dpbusd_avx_epi32(b0, vx, w3);
                            vx = _mm256_set1_epi32((int)x[1]); a1 = _mm256_dpbusd_avx_epi32(a1, vx, w1); b1 = _mm256_dpbusd_avx_epi32(b1, vx, w3);
                            vx = _mm256_set1_epi32((int)x[2]); a2 = _mm256_dpbusd_avx_epi32(a2, vx, w1); b2 = _mm256_dpbusd_avx_epi32(b2, vx, w3);
                            vx = _mm256_set1_epi32((int)x[3]); a3 = _mm256_dpbusd_avx_epi32(a3, vx, w1); b3 = _mm256_dpbusd_avx_epi32(b3, vx, w3);
#else
                            #define IRD_SWI2_G80(r, cA, cB) do { \
                                __m256i vi = _mm256_xor_si256(_mm256_set1_epi32((int)x[r]), v_80); \
                                __m256i va = _mm256_abs_epi8(vi); \
                                cA = i8_dot4_avx2_exact(cA, vi, va, w1, v_ones16); \
                                cB = i8_dot4_avx2_exact(cB, vi, va, w3, v_ones16); \
                            } while (0)
                            IRD_SWI2_G80(0, a0, b0); IRD_SWI2_G80(1, a1, b1);
                            IRD_SWI2_G80(2, a2, b2); IRD_SWI2_G80(3, a3, b3);
                            #undef IRD_SWI2_G80
#endif
                        }
                        const __m256 ws1 = _mm256_loadu_ps(ws1_b + (size_t)g * 16 + sc_off);
                        const __m256 ws3 = _mm256_loadu_ps(ws3_b + (size_t)g * 16 + sc_off);
#if IRD_HAS_AVX_VNNI
                        const __m256i zp1 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr1_b + (size_t)g * 16 + sc_off)), 7);
                        const __m256i zp3 = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr3_b + (size_t)g * 16 + sc_off)), 7);
                        a0 = _mm256_sub_epi32(a0, zp1); b0 = _mm256_sub_epi32(b0, zp3);
                        a1 = _mm256_sub_epi32(a1, zp1); b1 = _mm256_sub_epi32(b1, zp3);
                        a2 = _mm256_sub_epi32(a2, zp1); b2 = _mm256_sub_epi32(b2, zp3);
                        a3 = _mm256_sub_epi32(a3, zp1); b3 = _mm256_sub_epi32(b3, zp3);
#endif
                        auto acc_r = [&](int r, __m256i va, __m256i vb) {
                            __m256 xs = _mm256_set1_ps(x_scale_g[(size_t)(m0 + r) * n_groups + g]);
                            _mm256_store_ps(fa[r], _mm256_fmadd_ps(_mm256_cvtepi32_ps(va), _mm256_mul_ps(xs, ws1), _mm256_load_ps(fa[r])));
                            _mm256_store_ps(fb[r], _mm256_fmadd_ps(_mm256_cvtepi32_ps(vb), _mm256_mul_ps(xs, ws3), _mm256_load_ps(fb[r])));
                        };
                        if (mr > 0) acc_r(0, a0, b0);
                        if (mr > 1) acc_r(1, a1, b1);
                        if (mr > 2) acc_r(2, a2, b2);
                        if (mr > 3) acc_r(3, a3, b3);
                    }
                    for (int r = 0; r < mr; ++r) {
                        _mm256_storeu_ps(Swi + (size_t)(m0 + r) * FF + n0,
                                         fast_silu_mul_avx2(_mm256_load_ps(fa[r]), _mm256_load_ps(fb[r])));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Direct AVX2 FP32 4x16 GEMM + Small Unpacked FP32
// ============================================================================
static void gemm_f32_pack16_direct_avx2(
        const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
        float* __restrict__ Y, int M, int N, int K, int m_beg, int m_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K * 16;
    for (int s = s_beg; s < s_end; ++s) {
        const float* wp = W + (size_t)s * strip_stride;
        const int n0 = s * 16;
        int m = m_beg;
        for (; m + 3 < m_end; m += 4) {
            const float *a0=X+(size_t)(m+0)*K, *a1=X+(size_t)(m+1)*K, *a2=X+(size_t)(m+2)*K, *a3=X+(size_t)(m+3)*K;
            __m256 c00=_mm256_setzero_ps(), c01=_mm256_setzero_ps();
            __m256 c10=_mm256_setzero_ps(), c11=_mm256_setzero_ps();
            __m256 c20=_mm256_setzero_ps(), c21=_mm256_setzero_ps();
            __m256 c30=_mm256_setzero_ps(), c31=_mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 b0 = _mm256_load_ps(wp + (size_t)k * 16 + 0);
                __m256 b1 = _mm256_load_ps(wp + (size_t)k * 16 + 8);
                __m256 va;
                va = _mm256_set1_ps(a0[k]); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
                va = _mm256_set1_ps(a1[k]); c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
                va = _mm256_set1_ps(a2[k]); c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
                va = _mm256_set1_ps(a3[k]); c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
            }
            store_tile8_avx2(Y+(size_t)(m+0)*N+n0, c00, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m+0)*N+n0+8, c01, bias, n0+8, N, beta);
            store_tile8_avx2(Y+(size_t)(m+1)*N+n0, c10, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m+1)*N+n0+8, c11, bias, n0+8, N, beta);
            store_tile8_avx2(Y+(size_t)(m+2)*N+n0, c20, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m+2)*N+n0+8, c21, bias, n0+8, N, beta);
            store_tile8_avx2(Y+(size_t)(m+3)*N+n0, c30, bias, n0, N, beta); store_tile8_avx2(Y+(size_t)(m+3)*N+n0+8, c31, bias, n0+8, N, beta);
        }
        for (; m < m_end; ++m) {
            const float* a0 = X + (size_t)m * K;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 va = _mm256_set1_ps(a0[k]);
                c0 = _mm256_fmadd_ps(va, _mm256_load_ps(wp + (size_t)k * 16 + 0), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_load_ps(wp + (size_t)k * 16 + 8), c1);
            }
            store_tile8_avx2(Y+(size_t)m*N+n0, c0, bias, n0, N, beta);
            store_tile8_avx2(Y+(size_t)m*N+n0+8, c1, bias, n0+8, N, beta);
        }
    }
}

static void gemm_f32_raw_rows_avx2(
        const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
        float* __restrict__ Y, int M, int N, int K, int n_beg, int n_end, float beta) {
    for (int n = n_beg; n < n_end; ++n) {
        const float* wn = W + (size_t)n * K;
        const float bv = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            __m256 acc = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), _mm256_loadu_ps(wn + k), acc);
            float s = hsum256_ps(acc);
            for (; k < K; ++k) s += xm[k] * wn[k];
            s += bv;
            float& dst = Y[(size_t)m * N + n];
            dst = (beta == 0.0f) ? s : (dst * beta + s);
        }
    }
}

// ============================================================================
// 4. AVX2 Norms, Activations & Fused DiT / LFM Loops
// ============================================================================
static void rmsnorm_row_avx2(const float* __restrict__ x, const float* __restrict__ w,
                             float* __restrict__ y, int D, float eps) {
    __m256 ss = _mm256_setzero_ps();
    int d = 0;
    for (; d + 7 < D; d += 8) { __m256 v = _mm256_loadu_ps(x + d); ss = _mm256_fmadd_ps(v, v, ss); }
    float s = hsum256_ps(ss);
    for (; d < D; ++d) s += x[d] * x[d];
    float inv = 1.0f / std::sqrt(s / (float)D + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    d = 0;
    if (w) {
        for (; d + 7 < D; d += 8) _mm256_storeu_ps(y + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + d), vinv), _mm256_loadu_ps(w + d)));
        for (; d < D; ++d) y[d] = x[d] * inv * w[d];
    } else {
        for (; d + 7 < D; d += 8) _mm256_storeu_ps(y + d, _mm256_mul_ps(_mm256_loadu_ps(x + d), vinv));
        for (; d < D; ++d) y[d] = x[d] * inv;
    }
}

static void layernorm_nobias_row_avx2(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ y, int D, float eps) {
    __m256 sum = _mm256_setzero_ps();
    int d = 0;
    for (; d + 7 < D; d += 8) sum = _mm256_add_ps(sum, _mm256_loadu_ps(x + d));
    float mean = hsum256_ps(sum);
    for (; d < D; ++d) mean += x[d];
    mean /= (float)D;
    __m256 vmean = _mm256_set1_ps(mean);
    __m256 vss = _mm256_setzero_ps();
    d = 0;
    for (; d + 7 < D; d += 8) { __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + d), vmean); vss = _mm256_fmadd_ps(diff, diff, vss); }
    float var = hsum256_ps(vss);
    for (; d < D; ++d) { float diff = x[d] - mean; var += diff * diff; }
    float inv = 1.0f / std::sqrt(var / (float)D + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    d = 0;
    for (; d + 7 < D; d += 8) {
        __m256 nrm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + d), vmean), vinv);
        _mm256_storeu_ps(y + d, _mm256_mul_ps(nrm, _mm256_loadu_ps(w + d)));
    }
    for (; d < D; ++d) y[d] = (x[d] - mean) * inv * w[d];
}

static void swiglu_fused_rows_avx2(ThreadPool& pool, const float* __restrict__ w13,
                                   float* __restrict__ dst, int M, int FF) {
    auto run_range = [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* a = w13 + (size_t)m * (2 * FF);
            const float* b = a + FF;
            float* y = dst + (size_t)m * FF;
            int c = 0;
            for (; c + 7 < FF; c += 8)
                _mm256_storeu_ps(y + c, fast_silu_mul_avx2(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c)));
            for (; c < FF; ++c) { float va = a[c]; y[c] = (va / (1.0f + std::exp(-va))) * b[c]; }
        }
    };
    if (M >= 16) pool.parallel_for(M, run_range);
    else run_range(0, 0, M);
}

static void geglu_erf_rows_avx2(ThreadPool& pool, const float* __restrict__ wi,
                                float* __restrict__ dst, int M, int FF) {
    const __m256 v_inv_sqrt2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 v_half      = _mm256_set1_ps(0.5f);
    const __m256 v_one       = _mm256_set1_ps(1.0f);
    const __m256 v_p         = _mm256_set1_ps(0.3275911f);
    const __m256 v_a1        = _mm256_set1_ps(0.254829592f);
    const __m256 v_a2        = _mm256_set1_ps(-0.284496736f);
    const __m256 v_a3        = _mm256_set1_ps(1.421413741f);
    const __m256 v_a4        = _mm256_set1_ps(-1.453152027f);
    const __m256 v_a5        = _mm256_set1_ps(1.061405429f);
    const __m256i v_sign_m   = _mm256_set1_epi32((int)0x80000000u);
    const __m256i v_abs_m    = _mm256_set1_epi32(0x7FFFFFFF);

    auto run_range = [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* row = wi + (size_t)m * (2 * FF);
            float* y = dst + (size_t)m * FF;
            int c = 0;
            for (; c + 7 < FF; c += 8) {
                __m256 x    = _mm256_loadu_ps(row + c);
                __m256 gate = _mm256_loadu_ps(row + FF + c);
                __m256 z    = _mm256_mul_ps(x, v_inv_sqrt2);
                __m256i zi  = _mm256_castps_si256(z);
                __m256 sign = _mm256_castsi256_ps(_mm256_and_si256(zi, v_sign_m));
                __m256 az   = _mm256_castsi256_ps(_mm256_and_si256(zi, v_abs_m));
                __m256 t    = _mm256_div_ps(v_one, _mm256_fmadd_ps(v_p, az, v_one));
                __m256 poly = _mm256_fmadd_ps(v_a5, t, v_a4);
                poly = _mm256_fmadd_ps(poly, t, v_a3);
                poly = _mm256_fmadd_ps(poly, t, v_a2);
                poly = _mm256_fmadd_ps(poly, t, v_a1);
                poly = _mm256_mul_ps(poly, t);
                __m256 ex   = fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(az, az)));
                __m256 erf_abs = _mm256_fnmadd_ps(poly, ex, v_one);
                __m256 erf_v   = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(erf_abs), _mm256_castps_si256(sign)));
                __m256 gelu    = _mm256_mul_ps(_mm256_mul_ps(v_half, x), _mm256_add_ps(v_one, erf_v));
                _mm256_storeu_ps(y + c, _mm256_mul_ps(gelu, gate));
            }
            for (; c < FF; ++c) {
                float xv = row[c];
                y[c] = 0.5f * xv * (1.0f + std::erff(xv * 0.7071067811865475f)) * row[FF + c];
            }
        }
    };
    if (M >= 16) pool.parallel_for(M, run_range);
    else run_range(0, 0, M);
}

// ============================================================================
// 5. AVX2 + FMA Tiled FlashAttention (Zero Spills, Zero Extra Memory!)
// ============================================================================
static inline void attn_qk_4x16_f32_avx2(
        const float* __restrict__ Qh, int q0, int qr, int HD,
        const float* __restrict__ Kt, int kb_beg, int kb_end,
        float* __restrict__ S_buf, int S_stride, int col_off) {
    const float* q0p = Qh + (size_t)(q0 + 0) * HD;
    const float* q1p = Qh + (size_t)(q0 + std::min(1, qr - 1)) * HD;
    const float* q2p = Qh + (size_t)(q0 + std::min(2, qr - 1)) * HD;
    const float* q3p = Qh + (size_t)(q0 + std::min(3, qr - 1)) * HD;
    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const float* ktb = Kt + (size_t)kb * HD * 16;
        __m256 s00=_mm256_setzero_ps(), s01=_mm256_setzero_ps();
        __m256 s10=_mm256_setzero_ps(), s11=_mm256_setzero_ps();
        __m256 s20=_mm256_setzero_ps(), s21=_mm256_setzero_ps();
        __m256 s30=_mm256_setzero_ps(), s31=_mm256_setzero_ps();
        for (int d = 0; d < HD; ++d) {
            __m256 k0 = _mm256_load_ps(ktb + (size_t)d * 16 + 0);
            __m256 k1 = _mm256_load_ps(ktb + (size_t)d * 16 + 8);
            __m256 vq;
            vq = _mm256_set1_ps(q0p[d]); s00 = _mm256_fmadd_ps(vq, k0, s00); s01 = _mm256_fmadd_ps(vq, k1, s01);
            vq = _mm256_set1_ps(q1p[d]); s10 = _mm256_fmadd_ps(vq, k0, s10); s11 = _mm256_fmadd_ps(vq, k1, s11);
            vq = _mm256_set1_ps(q2p[d]); s20 = _mm256_fmadd_ps(vq, k0, s20); s21 = _mm256_fmadd_ps(vq, k1, s21);
            vq = _mm256_set1_ps(q3p[d]); s30 = _mm256_fmadd_ps(vq, k0, s30); s31 = _mm256_fmadd_ps(vq, k1, s31);
        }
        int c = col_off + kb * 16;
        _mm256_storeu_ps(S_buf + 0 * S_stride + c + 0, s00); _mm256_storeu_ps(S_buf + 0 * S_stride + c + 8, s01);
        if (qr > 1) { _mm256_storeu_ps(S_buf + 1 * S_stride + c + 0, s10); _mm256_storeu_ps(S_buf + 1 * S_stride + c + 8, s11); }
        if (qr > 2) { _mm256_storeu_ps(S_buf + 2 * S_stride + c + 0, s20); _mm256_storeu_ps(S_buf + 2 * S_stride + c + 8, s21); }
        if (qr > 3) { _mm256_storeu_ps(S_buf + 3 * S_stride + c + 0, s30); _mm256_storeu_ps(S_buf + 3 * S_stride + c + 8, s31); }
    }
}

static inline float attn_exp_row_avx2(float* __restrict__ row, int j_beg, int j_end) {
    __m256 vmax = _mm256_set1_ps(-1e30f);
    int j = j_beg;
    for (; j + 7 < j_end; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + j));
    float mx = hmax256_ps(vmax);
    for (; j < j_end; ++j) if (row[j] > mx) mx = row[j];

    __m256 vmx  = _mm256_set1_ps(mx);
    __m256 vsum = _mm256_setzero_ps();
    j = j_beg;
    for (; j + 7 < j_end; j += 8) {
        __m256 p = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + j), vmx));
        _mm256_storeu_ps(row + j, p);
        vsum = _mm256_add_ps(vsum, p);
    }
    float sum = hsum256_ps(vsum);
    for (; j < j_end; ++j) { float p = std::exp(row[j] - mx); row[j] = p; sum += p; }
    return (sum > 0.0f) ? (1.0f / sum) : 0.0f;
}

template <int HD>
static inline void attn_pv_rows_avx2(
        const float* __restrict__ S_buf, int S_stride,
        const float* __restrict__ V0, int j0_beg, int j0_end, int col0,
        const float* __restrict__ V1, int j1_end, int col1,
        const float inv_sum[4],
        const float* __restrict__ gate_base, int gate_stride, int h_off,
        float* __restrict__ Out, int D_out, int q0, int qr) {
    constexpr int NV = HD / 8;
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_neg = _mm256_set1_ps(-1.0f);

    for (int r = 0; r < qr; ++r) {
        __m256 o[NV];
        for (int v = 0; v < NV; ++v) o[v] = _mm256_setzero_ps();

        auto accum = [&](const float* Vh, int jb, int je, int col) {
            if (!Vh || jb >= je) return;
            const float* pr = S_buf + (size_t)r * S_stride + col;
            for (int j = jb; j < je; ++j) {
                __m256 w = _mm256_set1_ps(pr[j]);
                const float* vj = Vh + (size_t)j * HD;
                for (int v = 0; v < NV; ++v) o[v] = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + v * 8), o[v]);
            }
        };
        accum(V0, j0_beg, j0_end, col0);
        if (V1 && j1_end > 0) accum(V1, 0, j1_end, col1);

        __m256 vis = _mm256_set1_ps(inv_sum[r]);
        float* dst = Out + (size_t)(q0 + r) * D_out + h_off;
        if (gate_base) {
            const float* g = gate_base + (size_t)(q0 + r) * gate_stride + h_off;
            for (int v = 0; v < NV; ++v) {
                __m256 gv  = _mm256_loadu_ps(g + v * 8);
                __m256 sig = _mm256_div_ps(v_one, _mm256_add_ps(v_one, fast_exp_avx2(_mm256_mul_ps(gv, v_neg))));
                _mm256_storeu_ps(dst + v * 8, _mm256_mul_ps(_mm256_mul_ps(o[v], vis), sig));
            }
        } else {
            for (int v = 0; v < NV; ++v) _mm256_storeu_ps(dst + v * 8, _mm256_mul_ps(o[v], vis));
        }
    }
}

static void sdpa_f32_avx2(
        ThreadPool& pool,
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ Kt_buf, bool k_is_prepacked,
        float* __restrict__ Out, int Sq, int Sk, int H_q, int H_kv, int HD, int window_half) {
    const float scale = 1.0f / std::sqrt((float)HD);
    const int gqa_rep = H_q / H_kv;
    const int D_out   = H_q * HD;
    const int n_kb    = (Sk + 15) / 16;
    const int Sk_pad  = n_kb * 16;

    float* Kt = Kt_buf;
    if (!k_is_prepacked) {
        pool.parallel_for(H_kv, [&](int, int hk0, int hk1) {
            for (int hk = hk0; hk < hk1; ++hk)
                pack_k_head_t16_f32(K + (size_t)hk * Sk * HD, Kt + (size_t)hk * n_kb * HD * 16, Sk, HD, scale);
        });
    }

    const int Q_TASK  = 24;
    const int n_qtask = (Sq + Q_TASK - 1) / Q_TASK;
    pool.parallel_for(H_q * n_qtask, [&](int, int t0, int t1) {
        alignas(32) float S_stack[4 * 1024];
        LocalF32Buf S_heap;
        float* S_buf = (Sk_pad <= 1024) ? S_stack : S_heap.alloc((size_t)4 * Sk_pad);

        for (int task = t0; task < t1; ++task) {
            int h = task / n_qtask, qt = task % n_qtask;
            int qb_beg = qt * Q_TASK, qb_end = std::min(Sq, qb_beg + Q_TASK);
            int hk = h / gqa_rep;
            const float* Qh  = Q  + (size_t)h  * Sq * HD;
            const float* Kth = Kt + (size_t)hk * n_kb * HD * 16;
            const float* Vh  = V  + (size_t)hk * Sk * HD;

            for (int q0 = qb_beg; q0 < qb_end; q0 += 4) {
                int qr = std::min(4, qb_end - q0);
                int j_ub = (window_half > 0) ? std::max(0, q0 - window_half) : 0;
                int j_ue = (window_half > 0) ? std::min(Sk, q0 + qr - 1 + window_half + 1) : Sk;
                attn_qk_4x16_f32_avx2(Qh, q0, qr, HD, Kth, j_ub / 16, (j_ue + 15) / 16, S_buf, Sk_pad, 0);

                float inv_sum[4] = {};
                if (window_half > 0) {
                    for (int r = 0; r < qr; ++r) {
                        int i = q0 + r;
                        int jb = std::max(0, i - window_half), je = std::min(Sk, i + window_half + 1);
                        float* sr = S_buf + (size_t)r * Sk_pad;
                        for (int j = j_ub; j < jb; ++j) sr[j] = 0.0f;
                        inv_sum[r] = attn_exp_row_avx2(sr, jb, je);
                        for (int j = je; j < j_ue; ++j) sr[j] = 0.0f;
                    }
                } else {
                    for (int r = 0; r < qr; ++r) inv_sum[r] = attn_exp_row_avx2(S_buf + (size_t)r * Sk_pad, 0, Sk);
                }
                if (HD == 64) {
                    attn_pv_rows_avx2<64>(S_buf, Sk_pad, Vh, j_ub, j_ue, 0, nullptr, 0, 0, inv_sum, nullptr, 0, h * 64, Out, D_out, q0, qr);
                } else {
                    attn_pv_rows_avx2<32>(S_buf, Sk_pad, Vh, j_ub, j_ue, 0, nullptr, 0, 0, inv_sum, nullptr, 0, h * 32, Out, D_out, q0, qr);
                }
            }
        }
    });
}

static void mb_qkv_rope_packk_avx2(
        ThreadPool& pool,
        const float* __restrict__ qkv,
        const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab,
        float* __restrict__ Q,
        float* __restrict__ Kt_f32,
        float* __restrict__ V,
        int S, int HEADS) {
    constexpr int HD = 64;
    const int H_DIM = HEADS * HD;
    const int n_kb  = (S + 15) / 16;
    pool.parallel_for(HEADS, [&](int, int h0, int h1) {
        alignas(32) float k_blk[16][64];
        const __m256 v_scale = _mm256_set1_ps(0.125f);
        for (int h = h0; h < h1; ++h) {
            float* Qh  = Q      + (size_t)h * S * HD;
            float* Kth = Kt_f32 + (size_t)h * n_kb * HD * 16;
            float* Vh  = V      + (size_t)h * S * HD;
            for (int kb = 0; kb < n_kb; ++kb) {
                const int s0 = kb * 16, jn = std::min(16, S - s0);
                float* kdst = Kth + (size_t)kb * HD * 16;
                for (int j = 0; j < jn; ++j) {
                    const int s = s0 + j;
                    const float* row = qkv + (size_t)s * (3 * H_DIM);
                    const float* rq  = row + 0 * H_DIM + h * HD;
                    const float* rk  = row + 1 * H_DIM + h * HD;
                    const float* rv  = row + 2 * H_DIM + h * HD;
                    const float* cs  = cos_tab + (size_t)s * 32;
                    const float* sn  = sin_tab + (size_t)s * 32;
                    float* dq = Qh + (size_t)s * HD;
                    float* dv = Vh + (size_t)s * HD;
                    float* dk = k_blk[j];

                    for (int d = 0; d < 32; d += 8) {
                        __m256 cv = _mm256_loadu_ps(cs + d);
                        __m256 sv = _mm256_loadu_ps(sn + d);
                        __m256 q0 = _mm256_loadu_ps(rq + d), q1 = _mm256_loadu_ps(rq + d + 32);
                        _mm256_storeu_ps(dq + d,      _mm256_fnmadd_ps(q1, sv, _mm256_mul_ps(q0, cv)));
                        _mm256_storeu_ps(dq + d + 32, _mm256_fmadd_ps (q0, sv, _mm256_mul_ps(q1, cv)));
                        __m256 k0 = _mm256_loadu_ps(rk + d), k1 = _mm256_loadu_ps(rk + d + 32);
                        _mm256_store_ps(dk + d,      _mm256_mul_ps(_mm256_fnmadd_ps(k1, sv, _mm256_mul_ps(k0, cv)), v_scale));
                        _mm256_store_ps(dk + d + 32, _mm256_mul_ps(_mm256_fmadd_ps (k0, sv, _mm256_mul_ps(k1, cv)), v_scale));
                    }
                    for (int d = 0; d < 64; d += 8) {
                        _mm256_storeu_ps(dv + d, _mm256_loadu_ps(rv + d));
                    }
                }
                if (jn < 16) {
                    __m256 vz = _mm256_setzero_ps();
                    for (int j = jn; j < 16; ++j)
                        for (int d = 0; d < 64; d += 8) _mm256_store_ps(k_blk[j] + d, vz);
                }
                for (int d = 0; d < HD; ++d) {
                    float* out = kdst + (size_t)d * 16;
                    for (int j = 0; j < 16; ++j) out[j] = k_blk[j][d];
                }
            }
        }
    });
}

static void dit_qkv_rope_packk_avx2(
        ThreadPool& pool,
        const float* __restrict__ qkvg,
        const float* __restrict__ q_norm,
        const float* __restrict__ k_norm,
        const float* __restrict__ rope_cos,
        const float* __restrict__ rope_sin,
        float* __restrict__ Q,
        float* __restrict__ Kt_self_f32,
        float* __restrict__ V_self,
        int S, int HEADS) {
    constexpr int HD = 64;
    const int DIM    = HEADS * HD;
    const int n_kb_s = (S + 15) / 16;
    pool.parallel_for(HEADS, [&](int, int h0, int h1) {
        alignas(32) float k_blk[16][64];
        const __m256i idx_lo = _mm256_setr_epi32(0,0,1,1,2,2,3,3);
        const __m256i idx_hi = _mm256_setr_epi32(4,4,5,5,6,6,7,7);
        for (int hh = h0; hh < h1; ++hh) {
            float* Qh  = Q           + (size_t)hh * S * HD;
            float* Kth = Kt_self_f32 + (size_t)hh * n_kb_s * HD * 16;
            float* Vh  = V_self      + (size_t)hh * S * HD;
            const float* qnw = q_norm + hh * HD;
            const float* knw = k_norm + hh * HD;
            const bool do_rope = (hh < (HEADS >> 1));

            for (int kb = 0; kb < n_kb_s; ++kb) {
                const int s0 = kb * 16;
                const int jn = std::min(16, S - s0);
                float* kdst = Kth + (size_t)kb * HD * 16;
                for (int j = 0; j < jn; ++j) {
                    const int s = s0 + j;
                    const float* row = qkvg + (size_t)s * (4 * DIM);
                    const float* rq = row + 0 * DIM + hh * HD;
                    const float* rk = row + 1 * DIM + hh * HD;
                    const float* rv = row + 2 * DIM + hh * HD;
                    float* dq = Qh + (size_t)s * HD;
                    float* dv = Vh + (size_t)s * HD;
                    float* dk = k_blk[j];

                    __m256 qss = _mm256_setzero_ps(), kss = _mm256_setzero_ps();
                    for (int d = 0; d < 64; d += 8) {
                        __m256 qv = _mm256_loadu_ps(rq + d); qss = _mm256_fmadd_ps(qv, qv, qss);
                        __m256 kv = _mm256_loadu_ps(rk + d); kss = _mm256_fmadd_ps(kv, kv, kss);
                    }
                    __m256 qinv = _mm256_set1_ps(1.0f   / std::sqrt(hsum256_ps(qss) * (1.0f / 64.0f) + 1e-5f));
                    __m256 kinv = _mm256_set1_ps(0.125f / std::sqrt(hsum256_ps(kss) * (1.0f / 64.0f) + 1e-5f));
                    const float* cp = rope_cos + (size_t)s * 32;
                    const float* sp = rope_sin + (size_t)s * 32;

                    for (int d = 0; d < 64; d += 16) {
                        __m256 qa = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(rq + d + 0), qinv), _mm256_loadu_ps(qnw + d + 0));
                        __m256 qb = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(rq + d + 8), qinv), _mm256_loadu_ps(qnw + d + 8));
                        __m256 ka = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(rk + d + 0), kinv), _mm256_loadu_ps(knw + d + 0));
                        __m256 kbv = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(rk + d + 8), kinv), _mm256_loadu_ps(knw + d + 8));
                        if (do_rope) {
                            __m256 c8 = _mm256_loadu_ps(cp + (d >> 1));
                            __m256 s8 = _mm256_loadu_ps(sp + (d >> 1));
                            __m256 vc0 = _mm256_permutevar8x32_ps(c8, idx_lo), vs0 = _mm256_permutevar8x32_ps(s8, idx_lo);
                            __m256 vc1 = _mm256_permutevar8x32_ps(c8, idx_hi), vs1 = _mm256_permutevar8x32_ps(s8, idx_hi);
                            qa  = _mm256_fmaddsub_ps(qa,  vc0, _mm256_mul_ps(_mm256_permute_ps(qa,  0xB1), vs0));
                            ka  = _mm256_fmaddsub_ps(ka,  vc0, _mm256_mul_ps(_mm256_permute_ps(ka,  0xB1), vs0));
                            qb  = _mm256_fmaddsub_ps(qb,  vc1, _mm256_mul_ps(_mm256_permute_ps(qb,  0xB1), vs1));
                            kbv = _mm256_fmaddsub_ps(kbv, vc1, _mm256_mul_ps(_mm256_permute_ps(kbv, 0xB1), vs1));
                        }
                        _mm256_storeu_ps(dq + d + 0, qa);  _mm256_storeu_ps(dq + d + 8, qb);
                        _mm256_store_ps (dk + d + 0, ka);  _mm256_store_ps (dk + d + 8, kbv);
                        _mm256_storeu_ps(dv + d + 0, _mm256_loadu_ps(rv + d + 0));
                        _mm256_storeu_ps(dv + d + 8, _mm256_loadu_ps(rv + d + 8));
                    }
                }
                if (jn < 16) {
                    __m256 vz = _mm256_setzero_ps();
                    for (int j = jn; j < 16; ++j)
                        for (int d = 0; d < 64; d += 8) _mm256_store_ps(k_blk[j] + d, vz);
                }
                for (int d = 0; d < HD; ++d) {
                    float* out = kdst + (size_t)d * 16;
                    for (int j = 0; j < 16; ++j) out[j] = k_blk[j][d];
                }
            }
        }
    });
}

static void sdpa_dit_zerocopy_gated_avx2(
        CpuOpsCtx& ops,
        const float* __restrict__ Q,
        const float* __restrict__ Kt_self_f32,
        const float* __restrict__ V_self,
        const float* __restrict__ Kt_ctx_f32,
        const float* __restrict__ V_ctx,
        const float* __restrict__ qkvg,
        float*       __restrict__ Out,
        int Sq, int Sk_ctx, int H) {
    constexpr int HD = 64;
    const int D_out    = H * HD;
    const int n_kb_s   = (Sq + 15) / 16;
    const int n_kb_c   = (Sk_ctx + 15) / 16;
    const int Sq_pad   = n_kb_s * 16;
    const int S_stride = Sq_pad + n_kb_c * 16;

    const int Q_TASK  = 24;
    const int n_qtask = (Sq + Q_TASK - 1) / Q_TASK;
    ops.pool.parallel_for(H * n_qtask, [&](int, int t0, int t1) {
        alignas(32) float S_stack[4 * 2048];
        LocalF32Buf S_heap;
        float* S_buf = (S_stride <= 2048) ? S_stack : S_heap.alloc((size_t)4 * S_stride);

        for (int task = t0; task < t1; ++task) {
            int h = task / n_qtask, qt = task % n_qtask;
            int qb_beg = qt * Q_TASK, qb_end = std::min(Sq, qb_beg + Q_TASK);

            const float* Qh  = Q           + (size_t)h * Sq * HD;
            const float* Kts = Kt_self_f32 + (size_t)h * n_kb_s * HD * 16;
            const float* Vs  = V_self      + (size_t)h * Sq * HD;
            const float* Ktc = Kt_ctx_f32 ? (Kt_ctx_f32 + (size_t)h * n_kb_c * HD * 16) : nullptr;
            const float* Vc  = V_ctx      ? (V_ctx      + (size_t)h * Sk_ctx * HD) : nullptr;

            for (int q0 = qb_beg; q0 < qb_end; q0 += 4) {
                int qr = std::min(4, qb_end - q0);
                attn_qk_4x16_f32_avx2(Qh, q0, qr, HD, Kts, 0, n_kb_s, S_buf, S_stride, 0);
                if (Sk_ctx > 0) attn_qk_4x16_f32_avx2(Qh, q0, qr, HD, Ktc, 0, n_kb_c, S_buf, S_stride, Sq_pad);

                float inv_sum[4] = {};
                for (int r = 0; r < qr; ++r) {
                    float* sr = S_buf + (size_t)r * S_stride;
                    __m256 vmax = _mm256_set1_ps(-1e30f);
                    int j = 0;
                    for (; j + 7 < Sq; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(sr + j));
                    float mx = hmax256_ps(vmax);
                    for (; j < Sq; ++j) if (sr[j] > mx) mx = sr[j];
                    if (Sk_ctx > 0) {
                        __m256 vmax2 = _mm256_set1_ps(mx);
                        int k = 0;
                        for (; k + 7 < Sk_ctx; k += 8) vmax2 = _mm256_max_ps(vmax2, _mm256_loadu_ps(sr + Sq_pad + k));
                        mx = hmax256_ps(vmax2);
                        for (; k < Sk_ctx; ++k) if (sr[Sq_pad + k] > mx) mx = sr[Sq_pad + k];
                    }
                    __m256 vmx = _mm256_set1_ps(mx);
                    __m256 vsum = _mm256_setzero_ps();
                    j = 0;
                    for (; j + 7 < Sq; j += 8) {
                        __m256 p = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sr + j), vmx));
                        _mm256_storeu_ps(sr + j, p);
                        vsum = _mm256_add_ps(vsum, p);
                    }
                    float sum = hsum256_ps(vsum);
                    for (; j < Sq; ++j) { float p = std::exp(sr[j] - mx); sr[j] = p; sum += p; }
                    if (Sk_ctx > 0) {
                        __m256 vsum2 = _mm256_setzero_ps();
                        int k = 0;
                        for (; k + 7 < Sk_ctx; k += 8) {
                            __m256 p = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sr + Sq_pad + k), vmx));
                            _mm256_storeu_ps(sr + Sq_pad + k, p);
                            vsum2 = _mm256_add_ps(vsum2, p);
                        }
                        sum += hsum256_ps(vsum2);
                        for (; k < Sk_ctx; ++k) { float p = std::exp(sr[Sq_pad + k] - mx); sr[Sq_pad + k] = p; sum += p; }
                    }
                    inv_sum[r] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                }

                attn_pv_rows_avx2<64>(
                    S_buf, S_stride, Vs, 0, Sq, 0, Vc, Sk_ctx, Sq_pad,
                    inv_sum, qkvg + 3 * D_out, 4 * D_out, h * 64, Out, D_out, q0, qr);
            }
        }
    });
}

// ============================================================================
// 6. DiT Fused AdaLN & LFM Fast-Decoder AVX2 Loops
// ============================================================================
static void dit_apply_adaln_avx2(
        ThreadPool& pool, const float* src, const float* shift, const float* scale,
        float* dst, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        const __m256 v_one = _mm256_set1_ps(1.0f);
        for (int s = s0; s < s1; ++s) {
            const float* xr = src + (size_t)s * DIM;
            float* yr = dst + (size_t)s * DIM;
            __m256 ss = _mm256_setzero_ps();
            for (int d = 0; d < DIM; d += 8) { __m256 v = _mm256_loadu_ps(xr + d); ss = _mm256_fmadd_ps(v, v, ss); }
            float inv = 1.0f / std::sqrt(hsum256_ps(ss) * (1.0f / (float)DIM) + 1e-5f);
            __m256 vinv = _mm256_set1_ps(inv);
            for (int d = 0; d < DIM; d += 8) {
                __m256 nrm = _mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv);
                __m256 sc  = _mm256_add_ps(v_one, _mm256_loadu_ps(scale + d));
                _mm256_storeu_ps(yr + d, _mm256_fmadd_ps(nrm, sc, _mm256_loadu_ps(shift + d)));
            }
        }
    });
}

static void dit_fused_res_next_adaln_avx2(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, float* h, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        const __m256 v_one = _mm256_set1_ps(1.0f);
        for (int s = s0; s < s1; ++s) {
            float* xr       = x   + (size_t)s * DIM;
            const float* sr = sub + (size_t)s * DIM;
            float* yr       = h   + (size_t)s * DIM;
            __m256 ss = _mm256_setzero_ps();
            for (int d = 0; d < DIM; d += 8) {
                __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(gate + d), _mm256_loadu_ps(sr + d), _mm256_loadu_ps(xr + d));
                _mm256_storeu_ps(xr + d, v);
                ss = _mm256_fmadd_ps(v, v, ss);
            }
            float inv = 1.0f / std::sqrt(hsum256_ps(ss) * (1.0f / (float)DIM) + 1e-5f);
            __m256 vinv = _mm256_set1_ps(inv);
            for (int d = 0; d < DIM; d += 8) {
                __m256 nrm = _mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv);
                __m256 sc  = _mm256_add_ps(v_one, _mm256_loadu_ps(scale + d));
                _mm256_storeu_ps(yr + d, _mm256_fmadd_ps(nrm, sc, _mm256_loadu_ps(shift + d)));
            }
        }
    });
}

static void dit_fused_res_out_norm_avx2(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* nw, float* h, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            float* xr       = x   + (size_t)s * DIM;
            const float* sr = sub + (size_t)s * DIM;
            float* yr       = h   + (size_t)s * DIM;
            __m256 ss = _mm256_setzero_ps();
            for (int d = 0; d < DIM; d += 8) {
                __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(gate + d), _mm256_loadu_ps(sr + d), _mm256_loadu_ps(xr + d));
                _mm256_storeu_ps(xr + d, v);
                ss = _mm256_fmadd_ps(v, v, ss);
            }
            float inv = 1.0f / std::sqrt(hsum256_ps(ss) * (1.0f / (float)DIM) + 1e-5f);
            __m256 vinv = _mm256_set1_ps(inv);
            for (int d = 0; d < DIM; d += 8) {
                _mm256_storeu_ps(yr + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv), _mm256_loadu_ps(nw + d)));
            }
        }
    });
}

template <bool HasRes>
static void dit_adaln_pack_bf16_impl_avx2(
        ThreadPool& pool, float* __restrict__ x, const float* __restrict__ sub, const float* __restrict__ gate,
        const float* __restrict__ shift, const float* __restrict__ scale,
        uint32_t* __restrict__ dst_ap, int S, int DIM) {
    const int M_blocks = (S + 7) / 8;
    const int K_pairs  = (DIM + 1) >> 1;
    pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
        const __m256  v_one  = _mm256_set1_ps(1.0f);
        const __m256i v_i1   = _mm256_set1_epi32(1);
        const __m256i v_bias = _mm256_set1_epi32(0x7FFF);
        alignas(32) uint32_t row_tmp[8][8];
        for (int mb = b0; mb < b1; ++mb) {
            const int m0 = mb * 8, mr = std::min(8, S - m0);
            float inv[8] = {};
            for (int r = 0; r < mr; ++r) {
                float* xr = x + (size_t)(m0 + r) * DIM;
                __m256 ss = _mm256_setzero_ps();
                int d = 0;
                if constexpr (HasRes) {
                    const float* sr = sub + (size_t)(m0 + r) * DIM;
                    for (; d + 7 < DIM; d += 8) {
                        __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(gate + d), _mm256_loadu_ps(sr + d), _mm256_loadu_ps(xr + d));
                        _mm256_storeu_ps(xr + d, v);
                        ss = _mm256_fmadd_ps(v, v, ss);
                    }
                    float ssum = hsum256_ps(ss);
                    for (; d < DIM; ++d) { float v = xr[d] + gate[d] * sr[d]; xr[d] = v; ssum += v * v; }
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                } else {
                    for (; d + 7 < DIM; d += 8) {
                        __m256 v = _mm256_loadu_ps(xr + d);
                        ss = _mm256_fmadd_ps(v, v, ss);
                    }
                    float ssum = hsum256_ps(ss);
                    for (; d < DIM; ++d) ssum += xr[d] * xr[d];
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                }
            }
            uint32_t* dst_panel = dst_ap + (size_t)mb * K_pairs * 8;
            int kp = 0;
            for (; kp + 7 < K_pairs && (kp * 2 + 15) < DIM; kp += 8) {
                int k = kp * 2;
                __m256 sc0 = _mm256_add_ps(v_one, _mm256_loadu_ps(scale + k + 0));
                __m256 sh0 = _mm256_loadu_ps(shift + k + 0);
                __m256 sc1 = _mm256_add_ps(v_one, _mm256_loadu_ps(scale + k + 8));
                __m256 sh1 = _mm256_loadu_ps(shift + k + 8);
                for (int r = 0; r < mr; ++r) {
                    const float* xr = x + (size_t)(m0 + r) * DIM + k;
                    __m256 vinv = _mm256_set1_ps(inv[r]);
                    __m256i u0 = _mm256_castps_si256(_mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + 0), vinv), sc0, sh0));
                    __m256i u1 = _mm256_castps_si256(_mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + 8), vinv), sc1, sh1));
                    __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u0, v_bias), _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_i1)), 16);
                    __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u1, v_bias), _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_i1)), 16);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(row_tmp[r]), _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8));
                }
                for (int r = mr; r < 8; ++r) _mm256_store_si256(reinterpret_cast<__m256i*>(row_tmp[r]), _mm256_setzero_si256());
                for (int j = 0; j < 8; ++j) {
                    uint32_t* out = dst_panel + (size_t)(kp + j) * 8;
                    out[0] = row_tmp[0][j]; out[1] = row_tmp[1][j]; out[2] = row_tmp[2][j]; out[3] = row_tmp[3][j];
                    out[4] = row_tmp[4][j]; out[5] = row_tmp[5][j]; out[6] = row_tmp[6][j]; out[7] = row_tmp[7][j];
                }
            }
            for (; kp < K_pairs; ++kp) {
                int k = kp * 2;
                uint32_t* out = dst_panel + (size_t)kp * 8;
                for (int r = 0; r < mr; ++r) {
                    const float* xr = x + (size_t)(m0 + r) * DIM;
                    uint16_t b0v = (k < DIM)     ? f32_to_bf16_rne((xr[k]     * inv[r]) * (1.0f + scale[k])     + shift[k])     : 0;
                    uint16_t b1v = (k + 1 < DIM) ? f32_to_bf16_rne((xr[k + 1] * inv[r]) * (1.0f + scale[k + 1]) + shift[k + 1]) : 0;
                    out[r] = (uint32_t)b0v | ((uint32_t)b1v << 16);
                }
                for (int r = mr; r < 8; ++r) out[r] = 0;
            }
        }
    });
}

template <bool HasRes>
static void dit_adaln_pack_g80_impl_avx2(
        ThreadPool& pool, float* __restrict__ x, const float* __restrict__ sub, const float* __restrict__ gate,
        const float* __restrict__ shift, const float* __restrict__ scale,
        uint32_t* __restrict__ dst_ap, float* __restrict__ dst_scale_g,
        int S, int DIM, int n_groups) {
    const int M_blocks = (S + 7) / 8;
    const int K_quads  = n_groups * 20;
    pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
        const __m256  v_one = _mm256_set1_ps(1.0f);
        const __m256i v_abs = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256  v_min = _mm256_set1_ps(-127.0f);
        const __m256  v_max = _mm256_set1_ps(127.0f);
        const __m256i v_128 = _mm256_set1_epi32(128);
        alignas(32) float htmp[80];
        alignas(32) uint32_t row_tmp[8][20];
        for (int mb = b0; mb < b1; ++mb) {
            const int m0 = mb * 8, mr = std::min(8, S - m0);
            float inv[8] = {};
            for (int r = 0; r < mr; ++r) {
                float* xr = x + (size_t)(m0 + r) * DIM;
                __m256 ss = _mm256_setzero_ps();
                int d = 0;
                if constexpr (HasRes) {
                    const float* sr = sub + (size_t)(m0 + r) * DIM;
                    for (; d + 7 < DIM; d += 8) {
                        __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(gate + d), _mm256_loadu_ps(sr + d), _mm256_loadu_ps(xr + d));
                        _mm256_storeu_ps(xr + d, v);
                        ss = _mm256_fmadd_ps(v, v, ss);
                    }
                    float ssum = hsum256_ps(ss);
                    for (; d < DIM; ++d) { float v = xr[d] + gate[d] * sr[d]; xr[d] = v; ssum += v * v; }
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                } else {
                    for (; d + 7 < DIM; d += 8) {
                        __m256 v = _mm256_loadu_ps(xr + d);
                        ss = _mm256_fmadd_ps(v, v, ss);
                    }
                    float ssum = hsum256_ps(ss);
                    for (; d < DIM; ++d) ssum += xr[d] * xr[d];
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                }
            }
            uint32_t* dst_panel = dst_ap + (size_t)mb * K_quads * 8;
            for (int g = 0; g < n_groups; ++g) {
                const int k_beg = g * 80;
                const int k_len = std::min(80, DIM - k_beg);
                if (k_len == 80) {
                    for (int r = 0; r < mr; ++r) {
                        const float* src = x + (size_t)(m0 + r) * DIM + k_beg;
                        __m256 vinv = _mm256_set1_ps(inv[r]);
                        __m256 vm = _mm256_setzero_ps();
                        for (int k = 0; k < 80; k += 8) {
                            __m256 v = _mm256_fmadd_ps(
                                _mm256_mul_ps(_mm256_loadu_ps(src + k), vinv),
                                _mm256_add_ps(v_one, _mm256_loadu_ps(scale + k_beg + k)),
                                _mm256_loadu_ps(shift + k_beg + k));
                            _mm256_store_ps(htmp + k, v);
                            vm = _mm256_max_ps(vm, _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), v_abs)));
                        }
                        float amax = hmax256_ps(vm);
                        float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
                        dst_scale_g[(size_t)(m0 + r) * n_groups + g] = sc;
                        __m256 vis = _mm256_set1_ps(1.0f / sc);
                        for (int blk = 0; blk < 5; ++blk) {
                            int k = blk * 16;
                            __m256i q0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_load_ps(htmp + k + 0), vis)))), v_128);
                            __m256i q1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_min_ps(v_max, _mm256_max_ps(v_min, _mm256_mul_ps(_mm256_load_ps(htmp + k + 8), vis)))), v_128);
                            __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q1), 0xD8);
                            __m128i u8  = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
                            _mm_store_si128(reinterpret_cast<__m128i*>(row_tmp[r] + blk * 4), u8);
                        }
                    }
                    for (int r = mr; r < 8; ++r) {
                        dst_scale_g[(size_t)(m0 + r) * n_groups + g] = 0.0f;
                        for (int qg = 0; qg < 20; ++qg) row_tmp[r][qg] = 0x80808080u;
                    }
                    uint32_t* base = dst_panel + (size_t)g * 20 * 8;
                    for (int qg = 0; qg < 20; ++qg) {
                        uint32_t* out = base + (size_t)qg * 8;
                        out[0] = row_tmp[0][qg]; out[1] = row_tmp[1][qg]; out[2] = row_tmp[2][qg]; out[3] = row_tmp[3][qg];
                        out[4] = row_tmp[4][qg]; out[5] = row_tmp[5][qg]; out[6] = row_tmp[6][qg]; out[7] = row_tmp[7][qg];
                    }
                } else {
                    for (int r = 0; r < mr; ++r) {
                        const float* src = x + (size_t)(m0 + r) * DIM + k_beg;
                        float amax = 0.0f;
                        for (int k = 0; k < k_len; ++k) {
                            float v = (src[k] * inv[r]) * (1.0f + scale[k_beg + k]) + shift[k_beg + k];
                            htmp[k] = v;
                            amax = std::max(amax, std::abs(v));
                        }
                        float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
                        dst_scale_g[(size_t)(m0 + r) * n_groups + g] = sc;
                        float isc = 1.0f / sc;
                        for (int qg = 0; qg < 20; ++qg) {
                            uint32_t pack = 0;
                            for (int b = 0; b < 4; ++b) {
                                int k = qg * 4 + b;
                                uint8_t u = 128;
                                if (k < k_len) {
                                    int q = (int)std::lrintf(std::max(-127.0f, std::min(127.0f, htmp[k] * isc)));
                                    u = (uint8_t)(q + 128);
                                }
                                pack |= ((uint32_t)u << (b * 8));
                            }
                            dst_panel[(size_t)(g * 20 + qg) * 8 + r] = pack;
                        }
                    }
                    for (int r = mr; r < 8; ++r) {
                        dst_scale_g[(size_t)(m0 + r) * n_groups + g] = 0.0f;
                        for (int qg = 0; qg < 20; ++qg) dst_panel[(size_t)(g * 20 + qg) * 8 + r] = 0x80808080u;
                    }
                }
            }
        }
    });
}

static void dit_adaln_pack_bf16_avx2(
        ThreadPool& pool, const float* x, const float* shift, const float* scale,
        uint32_t* dst_ap, int S, int DIM) {
    dit_adaln_pack_bf16_impl_avx2<false>(pool, const_cast<float*>(x), nullptr, nullptr, shift, scale, dst_ap, S, DIM);
}

static void dit_adaln_pack_g80_avx2(
        ThreadPool& pool, const float* x, const float* shift, const float* scale,
        uint32_t* dst_ap, float* dst_scale_g, int S, int DIM, int n_groups) {
    dit_adaln_pack_g80_impl_avx2<false>(pool, const_cast<float*>(x), nullptr, nullptr, shift, scale, dst_ap, dst_scale_g, S, DIM, n_groups);
}

static void dit_res_adaln_pack_bf16_avx2(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, uint32_t* dst_ap, int S, int DIM) {
    dit_adaln_pack_bf16_impl_avx2<true>(pool, x, sub, gate, shift, scale, dst_ap, S, DIM);
}

static void dit_res_adaln_pack_g80_avx2(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, uint32_t* dst_ap, float* dst_scale_g,
        int S, int DIM, int n_groups) {
    dit_adaln_pack_g80_impl_avx2<true>(pool, x, sub, gate, shift, scale, dst_ap, dst_scale_g, S, DIM, n_groups);
}

static void lfm_add_post_norm_avx2(
        ThreadPool& pool, const float* __restrict__ src, const float* __restrict__ nw,
        float* __restrict__ dst, int T, int DIM) {
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* sr = src + (size_t)t * DIM;
            float*       xr = dst + (size_t)t * DIM;
            __m256 ss = _mm256_setzero_ps();
            int d = 0;
            for (; d + 7 < DIM; d += 8) {
                __m256 v = _mm256_loadu_ps(sr + d);
                ss = _mm256_fmadd_ps(v, v, ss);
            }
            float s = hsum256_ps(ss);
            for (; d < DIM; ++d) s += sr[d] * sr[d];
            float inv = 1.0f / std::sqrt(s / (float)DIM + 1e-5f);
            __m256 vinv = _mm256_set1_ps(inv);
            d = 0;
            for (; d + 7 < DIM; d += 8) {
                __m256 nrm = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(sr + d), vinv), _mm256_loadu_ps(nw + d));
                _mm256_storeu_ps(xr + d, _mm256_add_ps(_mm256_loadu_ps(xr + d), nrm));
            }
            for (; d < DIM; ++d) xr[d] += sr[d] * inv * nw[d];
        }
    });
}

static void lfm_shortconv_dw7_avx2(
        ThreadPool& pool, const float* bch, const float* dw, float* bh, float* cv, int T, int DIM) {
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* rb = bch + (size_t)t * (3 * DIM);
            const float* rh = rb + 2 * DIM;
            float* dst = bh + (size_t)t * DIM;
            for (int d = 0; d < DIM; d += 8)
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(rb + d), _mm256_loadu_ps(rh + d)));
        }
    });
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* rc = bch + (size_t)t * (3 * DIM) + DIM;
            float* dst = cv + (size_t)t * DIM;
            for (int d = 0; d < DIM; d += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < 7; ++k) {
                    int ts = t + k - 3;
                    if (ts >= 0 && ts < T) {
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(bh + (size_t)ts * DIM + d),
                                              _mm256_loadu_ps(dw + (size_t)k * DIM + d), acc);
                    }
                }
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(acc, _mm256_loadu_ps(rc + d)));
            }
        }
    });
}

static void lfm_ola_accum_avx2(
        const float* frames, const float* hann_sq, float* ola, float* env, int T, int HOP, int N_FFT) {
    for (int t = 0; t < T; ++t) {
        const float* fr = frames + (size_t)t * N_FFT;
        float* oa = ola + (size_t)t * HOP;
        float* ev = env + (size_t)t * HOP;
        for (int n = 0; n < N_FFT; n += 8) {
            _mm256_storeu_ps(oa + n, _mm256_add_ps(_mm256_loadu_ps(oa + n), _mm256_loadu_ps(fr + n)));
            _mm256_storeu_ps(ev + n, _mm256_add_ps(_mm256_loadu_ps(ev + n), _mm256_loadu_ps(hann_sq + n)));
        }
    }
}

static void snake1d_avx2(
        ThreadPool& pool, const float* __restrict__ in, const float* __restrict__ alpha,
        const float* __restrict__ inv_alpha, float* __restrict__ out, int T, int C) {
    const __m256 v_inv_pio2 = _mm256_set1_ps(0.63661977236758134308f);
    const __m256 v_pio2_1   = _mm256_set1_ps(1.5707962512969970703125f);
    const __m256 v_pio2_2   = _mm256_set1_ps(7.54978941586159635335e-8f);
    const __m256 v_pio2_3   = _mm256_set1_ps(5.39030252995776476554e-15f);
    const __m256 v_one      = _mm256_set1_ps(1.0f);
    const __m256 v_s3       = _mm256_set1_ps(-1.6666666666666666e-1f);
    const __m256 v_s5       = _mm256_set1_ps( 8.3333333333333332e-3f);
    const __m256 v_s7       = _mm256_set1_ps(-1.9841269841269841e-4f);
    const __m256 v_s9       = _mm256_set1_ps( 2.7557319223985893e-6f);

    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* xr = in  + (size_t)t * C;
            float*       yr = out + (size_t)t * C;
            int c = 0;
            for (; c + 7 < C; c += 8) {
                __m256 x  = _mm256_loadu_ps(xr + c);
                __m256 a  = _mm256_loadu_ps(alpha + c);
                __m256 ia = _mm256_loadu_ps(inv_alpha + c);
                __m256 u  = _mm256_mul_ps(x, a);
                __m256 kf = _mm256_round_ps(_mm256_mul_ps(u, v_inv_pio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256i ki = _mm256_cvtps_epi32(kf);
                __m256 r  = _mm256_fnmadd_ps(kf, v_pio2_1, u);
                r         = _mm256_fnmadd_ps(kf, v_pio2_2, r);
                r         = _mm256_fnmadd_ps(kf, v_pio2_3, r);
                __m256 r2 = _mm256_mul_ps(r, r);
                __m256 p  = _mm256_fmadd_ps(v_s9, r2, v_s7);
                p = _mm256_fmadd_ps(p, r2, v_s5);
                p = _mm256_fmadd_ps(p, r2, v_s3);
                __m256 sr = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), p, r);
                __m256 s2 = _mm256_mul_ps(sr, sr);
                __m256 odd_mask = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 31));
                s2 = _mm256_blendv_ps(s2, _mm256_sub_ps(v_one, s2), odd_mask);
                _mm256_storeu_ps(yr + c, _mm256_fmadd_ps(s2, ia, x));
            }
            for (; c < C; ++c) {
                float s = std::sin(xr[c] * alpha[c]);
                yr[c] = xr[c] + s * s * inv_alpha[c];
            }
        }
    });
}

} // anonymous namespace

const KernelTable* IRD_AVX2_GETTER_NAME() {
    static const KernelTable tbl = {
#if IRD_HAS_AVX_VNNI
        "AVX2_VNNI",
#else
        "AVX2_FMA",
#endif
        pack_a_bf16_block8_avx2,
        pack_a_u8_block8_avx2,
        pack_a_u8_g80_block8_avx2,
        gemm_bf16_pack16_avx2,
        gemm_i8_pack16_avx2,
        gemm_i8_g80_pack16_avx2,
        gemm_bf16_w13_swiglu_avx2,
        gemm_i8_w13_swiglu_avx2,
        gemm_i8_g80_w13_swiglu_avx2,
        gemm_f32_pack16_direct_avx2,
        gemm_f32_raw_rows_avx2,
        rmsnorm_row_avx2,
        layernorm_nobias_row_avx2,
        swiglu_fused_rows_avx2,
        geglu_erf_rows_avx2,
        sdpa_f32_avx2,
        mb_qkv_rope_packk_avx2,
        dit_qkv_rope_packk_avx2,
        sdpa_dit_zerocopy_gated_avx2,
        dit_apply_adaln_avx2,
        dit_fused_res_next_adaln_avx2,
        dit_fused_res_out_norm_avx2,
        dit_adaln_pack_bf16_avx2,
        dit_adaln_pack_g80_avx2,
        dit_res_adaln_pack_bf16_avx2,
        dit_res_adaln_pack_g80_avx2,
        lfm_add_post_norm_avx2,
        lfm_shortconv_dw7_avx2,
        lfm_ola_accum_avx2,
        snake1d_avx2,
    };
    return &tbl;
}

} // namespace ird_cpu
