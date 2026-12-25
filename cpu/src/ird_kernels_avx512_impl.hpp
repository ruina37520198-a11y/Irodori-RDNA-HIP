// ============================================================================
// Parameterized AVX-512 Kernel Implementation (Included by 2 isolated TUs):
//   - ird_kernels_avx512_full.cpp : IRD_HAS_AVX512_BF16 = 1 (Zen 4/5, Sapphire Rapids)
//   - ird_kernels_avx512_vnni.cpp : IRD_HAS_AVX512_BF16 = 0 (Intel Ice/Tiger/Rocket Lake)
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

static inline __m512 fast_exp_avx512(__m512 x) {
    const __m512 v_min    = _mm512_set1_ps(-88.0f);
    const __m512 v_max    = _mm512_set1_ps(88.0f);
    const __m512 v_log2e  = _mm512_set1_ps(1.4426950408889634f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 v_ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 v_one    = _mm512_set1_ps(1.0f);
    const __m512 v_c2     = _mm512_set1_ps(0.5f);
    const __m512 v_c3     = _mm512_set1_ps(0.1666666716337204f);
    const __m512 v_c4     = _mm512_set1_ps(0.0416666679084301f);
    const __m512 v_c5     = _mm512_set1_ps(0.008333333767950535f);
    const __m512 v_c6     = _mm512_set1_ps(0.0013888889225199819f);

    x = _mm512_min_ps(v_max, _mm512_max_ps(v_min, x));
    __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(kf, v_ln2_hi, x);
    r         = _mm512_fnmadd_ps(kf, v_ln2_lo, r);
    __m512 p = _mm512_fmadd_ps(v_c6, r, v_c5);
    p = _mm512_fmadd_ps(p, r, v_c4);
    p = _mm512_fmadd_ps(p, r, v_c3);
    p = _mm512_fmadd_ps(p, r, v_c2);
    p = _mm512_fmadd_ps(p, r, v_one);
    p = _mm512_fmadd_ps(p, r, v_one);
    return _mm512_scalef_ps(p, kf);
}

static inline __m512 fast_silu_mul_avx512(__m512 a, __m512 b) {
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_neg = _mm512_set1_ps(-1.0f);
    __m512 sig = _mm512_div_ps(v_one, _mm512_add_ps(v_one, fast_exp_avx512(_mm512_mul_ps(a, v_neg))));
    return _mm512_mul_ps(_mm512_mul_ps(a, sig), b);
}

#if !IRD_HAS_AVX512_BF16
// Exact IEEE RNE FP32x32 -> BF16x32 using AVX-512BW (for CPUs without AVX512_BF16!)
static inline __m512i cvt2ps_bf16_emul(__m512 hi, __m512 lo) {
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_bias = _mm512_set1_epi32(0x7FFF);
    __m512i ulo = _mm512_castps_si512(lo);
    __m512i uhi = _mm512_castps_si512(hi);
    __m512i rlo = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(ulo, v_bias), _mm512_and_si512(_mm512_srli_epi32(ulo, 16), v_one)), 16);
    __m512i rhi = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(uhi, v_bias), _mm512_and_si512(_mm512_srli_epi32(uhi, 16), v_one)), 16);
    __m256i blo = _mm512_cvtepi32_epi16(rlo);
    __m256i bhi = _mm512_cvtepi32_epi16(rhi);
    return _mm512_inserti64x4(_mm512_castsi256_si512(blo), bhi, 1);
}
#endif

static void pack_a_bf16_block8_avx512(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel,
        int m0, int M, int K, int K_pairs) {
    alignas(64) uint32_t row_tmp[8][16];
    const int mr = std::min(8, M - m0);
    int kp = 0;
    for (; kp + 15 < K_pairs && (kp * 2 + 31) < K; kp += 16) {
        int k = kp * 2;
        for (int r = 0; r < mr; ++r) {
            const float* src = X + (size_t)(m0 + r) * K + k;
            __m512 lo = _mm512_loadu_ps(src);
            __m512 hi = _mm512_loadu_ps(src + 16);
#if IRD_HAS_AVX512_BF16
            _mm512_store_si512(row_tmp[r], (__m512i)_mm512_cvtne2ps_pbh(hi, lo));
#else
            _mm512_store_si512(row_tmp[r], cvt2ps_bf16_emul(hi, lo));
#endif
        }
        for (int r = mr; r < 8; ++r) _mm512_store_si512(row_tmp[r], _mm512_setzero_si512());
        for (int j = 0; j < 16; ++j) {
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

static void pack_a_u8_block8_avx512(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel, float* __restrict__ x_scale,
        int m0, int M, int K, int K_quads) {
    const __m512i v_abs = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512  v_min = _mm512_set1_ps(-127.0f);
    const __m512  v_max = _mm512_set1_ps(127.0f);
    const __m512i v_128 = _mm512_set1_epi32(128);
    const int mr = std::min(8, M - m0);
    float inv_sc[8] = {};

    for (int r = 0; r < mr; ++r) {
        const float* src = X + (size_t)(m0 + r) * K;
        __m512 vmax = _mm512_setzero_ps();
        int k = 0;
        for (; k + 15 < K; k += 16) {
            __m512 v = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(src + k)), v_abs));
            vmax = _mm512_max_ps(vmax, v);
        }
        float amax = _mm512_reduce_max_ps(vmax);
        for (; k < K; ++k) amax = std::max(amax, std::abs(src[k]));
        float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
        x_scale[m0 + r] = sc;
        inv_sc[r] = 1.0f / sc;
    }
    for (int r = mr; r < 8; ++r) x_scale[m0 + r] = 0.0f;

    alignas(64) uint32_t row_tmp[8][4];
    int kq = 0;
    for (; kq + 3 < K_quads && (kq * 4 + 15) < K; kq += 4) {
        int k = kq * 4;
        for (int r = 0; r < mr; ++r) {
            const float* src = X + (size_t)(m0 + r) * K + k;
            __m512 qf = _mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(_mm512_loadu_ps(src), _mm512_set1_ps(inv_sc[r]))));
            __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), v_128);
            _mm_store_si128(reinterpret_cast<__m128i*>(row_tmp[r]), _mm512_cvtusepi32_epi8(qi));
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

static void pack_a_u8_g80_block8_avx512(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel, float* __restrict__ x_scale_g,
        int m0, int M, int K, int n_groups) {
    const __m512i v_abs = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512  v_min = _mm512_set1_ps(-127.0f);
    const __m512  v_max = _mm512_set1_ps(127.0f);
    const __m512i v_128 = _mm512_set1_epi32(128);
    const int mr = std::min(8, M - m0);
    alignas(64) uint32_t row_tmp[8][20];

    for (int g = 0; g < n_groups; ++g) {
        const int k_beg = g * 80;
        const int k_end = std::min(K, k_beg + 80);
        const int k_len = k_end - k_beg;

        if (k_len == 80) {
            // Single-pass 5-ZMM register-resident amax + quantize (ZERO second read of X!)
            for (int r = 0; r < mr; ++r) {
                const float* src = X + (size_t)(m0 + r) * K + k_beg;
                __m512 v0 = _mm512_loadu_ps(src +  0);
                __m512 v1 = _mm512_loadu_ps(src + 16);
                __m512 v2 = _mm512_loadu_ps(src + 32);
                __m512 v3 = _mm512_loadu_ps(src + 48);
                __m512 v4 = _mm512_loadu_ps(src + 64);
                __m512 vm = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), v_abs));
                vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), v_abs)));
                vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v2), v_abs)));
                vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v3), v_abs)));
                vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v4), v_abs)));
                float amax = _mm512_reduce_max_ps(vm);
                float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
                x_scale_g[(size_t)(m0 + r) * n_groups + g] = sc;
                __m512 vis = _mm512_set1_ps(1.0f / sc);
                uint32_t* rt = row_tmp[r];
                _mm_store_si128(reinterpret_cast<__m128i*>(rt +  0), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v0, vis)))), v_128)));
                _mm_store_si128(reinterpret_cast<__m128i*>(rt +  4), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v1, vis)))), v_128)));
                _mm_store_si128(reinterpret_cast<__m128i*>(rt +  8), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v2, vis)))), v_128)));
                _mm_store_si128(reinterpret_cast<__m128i*>(rt + 12), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v3, vis)))), v_128)));
                _mm_store_si128(reinterpret_cast<__m128i*>(rt + 16), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v4, vis)))), v_128)));
            }
            for (int r = mr; r < 8; ++r) {
                x_scale_g[(size_t)(m0 + r) * n_groups + g] = 0.0f;
                for (int qg = 0; qg < 20; ++qg) row_tmp[r][qg] = 0x80808080u;
            }
            uint32_t* base = dst_panel + (size_t)g * 20 * 8;
            for (int qg = 0; qg < 20; ++qg) {
                uint32_t* out = base + (size_t)qg * 8;
                out[0] = row_tmp[0][qg]; out[1] = row_tmp[1][qg]; out[2] = row_tmp[2][qg]; out[3] = row_tmp[3][qg];
                out[4] = row_tmp[4][qg]; out[5] = row_tmp[5][qg]; out[6] = row_tmp[6][qg]; out[7] = row_tmp[7][qg];
            }
        } else {
            float inv_sc[8] = {};
            for (int r = 0; r < mr; ++r) {
                const float* src = X + (size_t)(m0 + r) * K + k_beg;
                float amax = 0.0f;
                for (int k = 0; k < k_len; ++k) amax = std::max(amax, std::abs(src[k]));
                float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
                x_scale_g[(size_t)(m0 + r) * n_groups + g] = sc;
                inv_sc[r] = 1.0f / sc;
            }
            for (int r = mr; r < 8; ++r) x_scale_g[(size_t)(m0 + r) * n_groups + g] = 0.0f;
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

static inline void store_tile16(
        float* __restrict__ dst, __m512 v, const float* __restrict__ bias,
        int n0, int N, float beta) {
    int rem = N - n0;
    if (rem >= 16) {
        if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + n0));
        if (beta == 1.0f) v = _mm512_add_ps(v, _mm512_loadu_ps(dst));
        else if (beta != 0.0f) v = _mm512_fmadd_ps(_mm512_set1_ps(beta), _mm512_loadu_ps(dst), v);
        _mm512_storeu_ps(dst, v);
    } else if (rem > 0) {
        __mmask16 mk = (uint16_t)((1u << rem) - 1u);
        if (bias) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, bias + n0));
        if (beta == 1.0f) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(mk, dst));
        else if (beta != 0.0f) v = _mm512_fmadd_ps(_mm512_set1_ps(beta), _mm512_maskz_loadu_ps(mk, dst), v);
        _mm512_mask_storeu_ps(dst, mk, v);
    }
}

// ============================================================================
// 1. Spill-Free AVX-512 BF16 GEMM (8x48 native vdpbf16ps, or 8x32 F32-upcast FMA)
// ============================================================================
static void gemm_bf16_pack16_avx512(
        const uint32_t* __restrict__ Ap, const uint16_t* __restrict__ W,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int K_pairs, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K_pairs * 32;
    const size_t ap_stride    = (size_t)K_pairs * 8;
    int s = s_beg;

#if IRD_HAS_AVX512_BF16
    for (; s + 2 < s_end; s += 3) {
        const uint16_t* wp0 = W + (size_t)(s + 0) * strip_stride;
        const uint16_t* wp1 = W + (size_t)(s + 1) * strip_stride;
        const uint16_t* wp2 = W + (size_t)(s + 2) * strip_stride;
        const int n0 = s * 16, n1 = n0 + 16, n2 = n0 + 32;

        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c02=_mm512_setzero_ps();
            __m512 c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps(), c12=_mm512_setzero_ps();
            __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c22=_mm512_setzero_ps();
            __m512 c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps(), c32=_mm512_setzero_ps();
            __m512 c40=_mm512_setzero_ps(), c41=_mm512_setzero_ps(), c42=_mm512_setzero_ps();
            __m512 c50=_mm512_setzero_ps(), c51=_mm512_setzero_ps(), c52=_mm512_setzero_ps();
            __m512 c60=_mm512_setzero_ps(), c61=_mm512_setzero_ps(), c62=_mm512_setzero_ps();
            __m512 c70=_mm512_setzero_ps(), c71=_mm512_setzero_ps(), c72=_mm512_setzero_ps();

            for (int kp = 0; kp < K_pairs; ++kp) {
                __m512bh b0 = (__m512bh)_mm512_load_si512(wp0 + (size_t)kp * 32);
                __m512bh b1 = (__m512bh)_mm512_load_si512(wp1 + (size_t)kp * 32);
                __m512bh b2 = (__m512bh)_mm512_load_si512(wp2 + (size_t)kp * 32);
                const uint32_t* a = ap + (size_t)kp * 8;
                __m512bh va;
                va=(__m512bh)_mm512_set1_epi32((int)a[0]); c00=_mm512_dpbf16_ps(c00,va,b0); c01=_mm512_dpbf16_ps(c01,va,b1); c02=_mm512_dpbf16_ps(c02,va,b2);
                va=(__m512bh)_mm512_set1_epi32((int)a[1]); c10=_mm512_dpbf16_ps(c10,va,b0); c11=_mm512_dpbf16_ps(c11,va,b1); c12=_mm512_dpbf16_ps(c12,va,b2);
                va=(__m512bh)_mm512_set1_epi32((int)a[2]); c20=_mm512_dpbf16_ps(c20,va,b0); c21=_mm512_dpbf16_ps(c21,va,b1); c22=_mm512_dpbf16_ps(c22,va,b2);
                va=(__m512bh)_mm512_set1_epi32((int)a[3]); c30=_mm512_dpbf16_ps(c30,va,b0); c31=_mm512_dpbf16_ps(c31,va,b1); c32=_mm512_dpbf16_ps(c32,va,b2);
                va=(__m512bh)_mm512_set1_epi32((int)a[4]); c40=_mm512_dpbf16_ps(c40,va,b0); c41=_mm512_dpbf16_ps(c41,va,b1); c42=_mm512_dpbf16_ps(c42,va,b2);
                va=(__m512bh)_mm512_set1_epi32((int)a[5]); c50=_mm512_dpbf16_ps(c50,va,b0); c51=_mm512_dpbf16_ps(c51,va,b1); c52=_mm512_dpbf16_ps(c52,va,b2);
                va=(__m512bh)_mm512_set1_epi32((int)a[6]); c60=_mm512_dpbf16_ps(c60,va,b0); c61=_mm512_dpbf16_ps(c61,va,b1); c62=_mm512_dpbf16_ps(c62,va,b2);
                va=(__m512bh)_mm512_set1_epi32((int)a[7]); c70=_mm512_dpbf16_ps(c70,va,b0); c71=_mm512_dpbf16_ps(c71,va,b1); c72=_mm512_dpbf16_ps(c72,va,b2);
            }
            auto st = [&](int r, __m512 v0, __m512 v1, __m512 v2) {
                float* ym = Y + (size_t)(m0 + r) * N;
                store_tile16(ym + n0, v0, bias, n0, N, beta);
                store_tile16(ym + n1, v1, bias, n1, N, beta);
                store_tile16(ym + n2, v2, bias, n2, N, beta);
            };
            if (mr == 8) { st(0,c00,c01,c02); st(1,c10,c11,c12); st(2,c20,c21,c22); st(3,c30,c31,c32); st(4,c40,c41,c42); st(5,c50,c51,c52); st(6,c60,c61,c62); st(7,c70,c71,c72); }
            else { if (mr>0) st(0,c00,c01,c02); if (mr>1) st(1,c10,c11,c12); if (mr>2) st(2,c20,c21,c22); if (mr>3) st(3,c30,c31,c32); if (mr>4) st(4,c40,c41,c42); if (mr>5) st(5,c50,c51,c52); if (mr>6) st(6,c60,c61,c62); }
        }
    }
#else
    const __m512i v_hi16 = _mm512_set1_epi32((int)0xFFFF0000u);
#endif

    for (; s + 1 < s_end; s += 2) {
        const uint16_t* wp0 = W + (size_t)(s + 0) * strip_stride;
        const uint16_t* wp1 = W + (size_t)(s + 1) * strip_stride;
        const int n0 = s * 16, n1 = n0 + 16;
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps();
            __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps();
            __m512 c40=_mm512_setzero_ps(), c41=_mm512_setzero_ps(), c50=_mm512_setzero_ps(), c51=_mm512_setzero_ps();
            __m512 c60=_mm512_setzero_ps(), c61=_mm512_setzero_ps(), c70=_mm512_setzero_ps(), c71=_mm512_setzero_ps();
            for (int kp = 0; kp < K_pairs; ++kp) {
                const uint32_t* a = ap + (size_t)kp * 8;
#if IRD_HAS_AVX512_BF16
                __m512bh b0 = (__m512bh)_mm512_load_si512(wp0 + (size_t)kp * 32);
                __m512bh b1 = (__m512bh)_mm512_load_si512(wp1 + (size_t)kp * 32);
                __m512bh va;
                va=(__m512bh)_mm512_set1_epi32((int)a[0]); c00=_mm512_dpbf16_ps(c00,va,b0); c01=_mm512_dpbf16_ps(c01,va,b1);
                va=(__m512bh)_mm512_set1_epi32((int)a[1]); c10=_mm512_dpbf16_ps(c10,va,b0); c11=_mm512_dpbf16_ps(c11,va,b1);
                va=(__m512bh)_mm512_set1_epi32((int)a[2]); c20=_mm512_dpbf16_ps(c20,va,b0); c21=_mm512_dpbf16_ps(c21,va,b1);
                va=(__m512bh)_mm512_set1_epi32((int)a[3]); c30=_mm512_dpbf16_ps(c30,va,b0); c31=_mm512_dpbf16_ps(c31,va,b1);
                va=(__m512bh)_mm512_set1_epi32((int)a[4]); c40=_mm512_dpbf16_ps(c40,va,b0); c41=_mm512_dpbf16_ps(c41,va,b1);
                va=(__m512bh)_mm512_set1_epi32((int)a[5]); c50=_mm512_dpbf16_ps(c50,va,b0); c51=_mm512_dpbf16_ps(c51,va,b1);
                va=(__m512bh)_mm512_set1_epi32((int)a[6]); c60=_mm512_dpbf16_ps(c60,va,b0); c61=_mm512_dpbf16_ps(c61,va,b1);
                va=(__m512bh)_mm512_set1_epi32((int)a[7]); c70=_mm512_dpbf16_ps(c70,va,b0); c71=_mm512_dpbf16_ps(c71,va,b1);
#else
                __m512i w0raw = _mm512_load_si512(wp0 + (size_t)kp * 32);
                __m512i w1raw = _mm512_load_si512(wp1 + (size_t)kp * 32);
                __m512 b0_0 = _mm512_castsi512_ps(_mm512_slli_epi32(w0raw, 16));
                __m512 b1_0 = _mm512_castsi512_ps(_mm512_slli_epi32(w1raw, 16));
                __m512 b0_1 = _mm512_castsi512_ps(_mm512_and_si512(w0raw, v_hi16));
                __m512 b1_1 = _mm512_castsi512_ps(_mm512_and_si512(w1raw, v_hi16));
                __m512 va0, va1;
                #define IRD_BF_FMA2(r, cA, cB) \
                    va0 = _mm512_castsi512_ps(_mm512_set1_epi32((int)(a[r] << 16))); \
                    va1 = _mm512_castsi512_ps(_mm512_set1_epi32((int)(a[r] & 0xFFFF0000u))); \
                    cA = _mm512_fmadd_ps(va0, b0_0, cA); cB = _mm512_fmadd_ps(va0, b1_0, cB); \
                    cA = _mm512_fmadd_ps(va1, b0_1, cA); cB = _mm512_fmadd_ps(va1, b1_1, cB);
                IRD_BF_FMA2(0,c00,c01); IRD_BF_FMA2(1,c10,c11); IRD_BF_FMA2(2,c20,c21); IRD_BF_FMA2(3,c30,c31);
                IRD_BF_FMA2(4,c40,c41); IRD_BF_FMA2(5,c50,c51); IRD_BF_FMA2(6,c60,c61); IRD_BF_FMA2(7,c70,c71);
                #undef IRD_BF_FMA2
#endif
            }
            auto st = [&](int r, __m512 v0, __m512 v1) {
                float* ym = Y + (size_t)(m0 + r) * N;
                store_tile16(ym + n0, v0, bias, n0, N, beta);
                store_tile16(ym + n1, v1, bias, n1, N, beta);
            };
            if (mr == 8) { st(0,c00,c01); st(1,c10,c11); st(2,c20,c21); st(3,c30,c31); st(4,c40,c41); st(5,c50,c51); st(6,c60,c61); st(7,c70,c71); }
            else { if (mr>0) st(0,c00,c01); if (mr>1) st(1,c10,c11); if (mr>2) st(2,c20,c21); if (mr>3) st(3,c30,c31); if (mr>4) st(4,c40,c41); if (mr>5) st(5,c50,c51); if (mr>6) st(6,c60,c61); }
        }
    }
    for (; s < s_end; ++s) {
        const uint16_t* wp0 = W + (size_t)s * strip_stride;
        const int n0 = s * 16;
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512 c0=_mm512_setzero_ps(), c1=_mm512_setzero_ps(), c2=_mm512_setzero_ps(), c3=_mm512_setzero_ps();
            __m512 c4=_mm512_setzero_ps(), c5=_mm512_setzero_ps(), c6=_mm512_setzero_ps(), c7=_mm512_setzero_ps();
            for (int kp = 0; kp < K_pairs; ++kp) {
                const uint32_t* a = ap + (size_t)kp * 8;
#if IRD_HAS_AVX512_BF16
                __m512bh b0 = (__m512bh)_mm512_load_si512(wp0 + (size_t)kp * 32);
                c0=_mm512_dpbf16_ps(c0,(__m512bh)_mm512_set1_epi32((int)a[0]),b0); c1=_mm512_dpbf16_ps(c1,(__m512bh)_mm512_set1_epi32((int)a[1]),b0);
                c2=_mm512_dpbf16_ps(c2,(__m512bh)_mm512_set1_epi32((int)a[2]),b0); c3=_mm512_dpbf16_ps(c3,(__m512bh)_mm512_set1_epi32((int)a[3]),b0);
                c4=_mm512_dpbf16_ps(c4,(__m512bh)_mm512_set1_epi32((int)a[4]),b0); c5=_mm512_dpbf16_ps(c5,(__m512bh)_mm512_set1_epi32((int)a[5]),b0);
                c6=_mm512_dpbf16_ps(c6,(__m512bh)_mm512_set1_epi32((int)a[6]),b0); c7=_mm512_dpbf16_ps(c7,(__m512bh)_mm512_set1_epi32((int)a[7]),b0);
#else
                __m512i w0raw = _mm512_load_si512(wp0 + (size_t)kp * 32);
                __m512 b0_0 = _mm512_castsi512_ps(_mm512_slli_epi32(w0raw, 16));
                __m512 b0_1 = _mm512_castsi512_ps(_mm512_and_si512(w0raw, v_hi16));
                #define IRD_BF_FMA1(r, cA) \
                    cA = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_set1_epi32((int)(a[r] << 16))), b0_0, cA); \
                    cA = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_set1_epi32((int)(a[r] & 0xFFFF0000u))), b0_1, cA);
                IRD_BF_FMA1(0,c0); IRD_BF_FMA1(1,c1); IRD_BF_FMA1(2,c2); IRD_BF_FMA1(3,c3);
                IRD_BF_FMA1(4,c4); IRD_BF_FMA1(5,c5); IRD_BF_FMA1(6,c6); IRD_BF_FMA1(7,c7);
                #undef IRD_BF_FMA1
#endif
            }
            if (mr>0) store_tile16(Y+(size_t)(m0+0)*N+n0,c0,bias,n0,N,beta); if (mr>1) store_tile16(Y+(size_t)(m0+1)*N+n0,c1,bias,n0,N,beta);
            if (mr>2) store_tile16(Y+(size_t)(m0+2)*N+n0,c2,bias,n0,N,beta); if (mr>3) store_tile16(Y+(size_t)(m0+3)*N+n0,c3,bias,n0,N,beta);
            if (mr>4) store_tile16(Y+(size_t)(m0+4)*N+n0,c4,bias,n0,N,beta); if (mr>5) store_tile16(Y+(size_t)(m0+5)*N+n0,c5,bias,n0,N,beta);
            if (mr>6) store_tile16(Y+(size_t)(m0+6)*N+n0,c6,bias,n0,N,beta); if (mr>7) store_tile16(Y+(size_t)(m0+7)*N+n0,c7,bias,n0,N,beta);
        }
    }
}

// ============================================================================
// 2. Spill-Free AVX-512 VNNI W8A8 8x48 Packed-A GEMM (Both AVX512_FULL & AVX512_VNNI!)
// ============================================================================
static void gemm_i8_pack16_avx512(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale, const int32_t* __restrict__ w_rowsum,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int K_quads, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;

    int s = s_beg;
    for (; s + 2 < s_end; s += 3) {
        const int8_t* wp0 = W + (size_t)(s + 0) * strip_stride;
        const int8_t* wp1 = W + (size_t)(s + 1) * strip_stride;
        const int8_t* wp2 = W + (size_t)(s + 2) * strip_stride;
        const int n0 = s * 16, n1 = n0 + 16, n2 = n0 + 32;

        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512i c00=_mm512_setzero_si512(), c01=_mm512_setzero_si512(), c02=_mm512_setzero_si512();
            __m512i c10=_mm512_setzero_si512(), c11=_mm512_setzero_si512(), c12=_mm512_setzero_si512();
            __m512i c20=_mm512_setzero_si512(), c21=_mm512_setzero_si512(), c22=_mm512_setzero_si512();
            __m512i c30=_mm512_setzero_si512(), c31=_mm512_setzero_si512(), c32=_mm512_setzero_si512();
            __m512i c40=_mm512_setzero_si512(), c41=_mm512_setzero_si512(), c42=_mm512_setzero_si512();
            __m512i c50=_mm512_setzero_si512(), c51=_mm512_setzero_si512(), c52=_mm512_setzero_si512();
            __m512i c60=_mm512_setzero_si512(), c61=_mm512_setzero_si512(), c62=_mm512_setzero_si512();
            __m512i c70=_mm512_setzero_si512(), c71=_mm512_setzero_si512(), c72=_mm512_setzero_si512();

            for (int kq = 0; kq < K_quads; ++kq) {
                __m512i b0 = _mm512_load_si512(wp0 + (size_t)kq * 64);
                __m512i b1 = _mm512_load_si512(wp1 + (size_t)kq * 64);
                __m512i b2 = _mm512_load_si512(wp2 + (size_t)kq * 64);
                const uint32_t* a = ap + (size_t)kq * 8;
                __m512i va;
                va=_mm512_set1_epi32((int)a[0]); c00=_mm512_dpbusd_epi32(c00,va,b0); c01=_mm512_dpbusd_epi32(c01,va,b1); c02=_mm512_dpbusd_epi32(c02,va,b2);
                va=_mm512_set1_epi32((int)a[1]); c10=_mm512_dpbusd_epi32(c10,va,b0); c11=_mm512_dpbusd_epi32(c11,va,b1); c12=_mm512_dpbusd_epi32(c12,va,b2);
                va=_mm512_set1_epi32((int)a[2]); c20=_mm512_dpbusd_epi32(c20,va,b0); c21=_mm512_dpbusd_epi32(c21,va,b1); c22=_mm512_dpbusd_epi32(c22,va,b2);
                va=_mm512_set1_epi32((int)a[3]); c30=_mm512_dpbusd_epi32(c30,va,b0); c31=_mm512_dpbusd_epi32(c31,va,b1); c32=_mm512_dpbusd_epi32(c32,va,b2);
                va=_mm512_set1_epi32((int)a[4]); c40=_mm512_dpbusd_epi32(c40,va,b0); c41=_mm512_dpbusd_epi32(c41,va,b1); c42=_mm512_dpbusd_epi32(c42,va,b2);
                va=_mm512_set1_epi32((int)a[5]); c50=_mm512_dpbusd_epi32(c50,va,b0); c51=_mm512_dpbusd_epi32(c51,va,b1); c52=_mm512_dpbusd_epi32(c52,va,b2);
                va=_mm512_set1_epi32((int)a[6]); c60=_mm512_dpbusd_epi32(c60,va,b0); c61=_mm512_dpbusd_epi32(c61,va,b1); c62=_mm512_dpbusd_epi32(c62,va,b2);
                va=_mm512_set1_epi32((int)a[7]); c70=_mm512_dpbusd_epi32(c70,va,b0); c71=_mm512_dpbusd_epi32(c71,va,b1); c72=_mm512_dpbusd_epi32(c72,va,b2);
            }
            const __m512i zp0 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n0), 7);
            const __m512i zp1 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n1), 7);
            const __m512i zp2 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n2), 7);
            const __m512  ws0 = _mm512_loadu_ps(w_scale + n0);
            const __m512  ws1 = _mm512_loadu_ps(w_scale + n1);
            const __m512  ws2 = _mm512_loadu_ps(w_scale + n2);
            auto st = [&](int r, __m512i v0, __m512i v1, __m512i v2) {
                __m512 xs = _mm512_set1_ps(x_scale[m0 + r]);
                float* ym = Y + (size_t)(m0 + r) * N;
                store_tile16(ym + n0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(v0, zp0)), _mm512_mul_ps(xs, ws0)), bias, n0, N, beta);
                store_tile16(ym + n1, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(v1, zp1)), _mm512_mul_ps(xs, ws1)), bias, n1, N, beta);
                store_tile16(ym + n2, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(v2, zp2)), _mm512_mul_ps(xs, ws2)), bias, n2, N, beta);
            };
            if (mr == 8) { st(0,c00,c01,c02); st(1,c10,c11,c12); st(2,c20,c21,c22); st(3,c30,c31,c32); st(4,c40,c41,c42); st(5,c50,c51,c52); st(6,c60,c61,c62); st(7,c70,c71,c72); }
            else { if (mr>0) st(0,c00,c01,c02); if (mr>1) st(1,c10,c11,c12); if (mr>2) st(2,c20,c21,c22); if (mr>3) st(3,c30,c31,c32); if (mr>4) st(4,c40,c41,c42); if (mr>5) st(5,c50,c51,c52); if (mr>6) st(6,c60,c61,c62); }
        }
    }
    for (; s + 1 < s_end; s += 2) {
        const int8_t* wp0 = W + (size_t)(s + 0) * strip_stride;
        const int8_t* wp1 = W + (size_t)(s + 1) * strip_stride;
        const int n0 = s * 16, n1 = n0 + 16;
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512i c00=_mm512_setzero_si512(), c01=_mm512_setzero_si512(), c10=_mm512_setzero_si512(), c11=_mm512_setzero_si512();
            __m512i c20=_mm512_setzero_si512(), c21=_mm512_setzero_si512(), c30=_mm512_setzero_si512(), c31=_mm512_setzero_si512();
            __m512i c40=_mm512_setzero_si512(), c41=_mm512_setzero_si512(), c50=_mm512_setzero_si512(), c51=_mm512_setzero_si512();
            __m512i c60=_mm512_setzero_si512(), c61=_mm512_setzero_si512(), c70=_mm512_setzero_si512(), c71=_mm512_setzero_si512();
            for (int kq = 0; kq < K_quads; ++kq) {
                __m512i b0 = _mm512_load_si512(wp0 + (size_t)kq * 64);
                __m512i b1 = _mm512_load_si512(wp1 + (size_t)kq * 64);
                const uint32_t* a = ap + (size_t)kq * 8;
                __m512i va;
                va=_mm512_set1_epi32((int)a[0]); c00=_mm512_dpbusd_epi32(c00,va,b0); c01=_mm512_dpbusd_epi32(c01,va,b1);
                va=_mm512_set1_epi32((int)a[1]); c10=_mm512_dpbusd_epi32(c10,va,b0); c11=_mm512_dpbusd_epi32(c11,va,b1);
                va=_mm512_set1_epi32((int)a[2]); c20=_mm512_dpbusd_epi32(c20,va,b0); c21=_mm512_dpbusd_epi32(c21,va,b1);
                va=_mm512_set1_epi32((int)a[3]); c30=_mm512_dpbusd_epi32(c30,va,b0); c31=_mm512_dpbusd_epi32(c31,va,b1);
                va=_mm512_set1_epi32((int)a[4]); c40=_mm512_dpbusd_epi32(c40,va,b0); c41=_mm512_dpbusd_epi32(c41,va,b1);
                va=_mm512_set1_epi32((int)a[5]); c50=_mm512_dpbusd_epi32(c50,va,b0); c51=_mm512_dpbusd_epi32(c51,va,b1);
                va=_mm512_set1_epi32((int)a[6]); c60=_mm512_dpbusd_epi32(c60,va,b0); c61=_mm512_dpbusd_epi32(c61,va,b1);
                va=_mm512_set1_epi32((int)a[7]); c70=_mm512_dpbusd_epi32(c70,va,b0); c71=_mm512_dpbusd_epi32(c71,va,b1);
            }
            const __m512i zp0 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n0), 7);
            const __m512i zp1 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n1), 7);
            const __m512  ws0 = _mm512_loadu_ps(w_scale + n0);
            const __m512  ws1 = _mm512_loadu_ps(w_scale + n1);
            auto st = [&](int r, __m512i v0, __m512i v1) {
                __m512 xs = _mm512_set1_ps(x_scale[m0 + r]);
                float* ym = Y + (size_t)(m0 + r) * N;
                store_tile16(ym + n0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(v0, zp0)), _mm512_mul_ps(xs, ws0)), bias, n0, N, beta);
                store_tile16(ym + n1, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(v1, zp1)), _mm512_mul_ps(xs, ws1)), bias, n1, N, beta);
            };
            if (mr == 8) { st(0,c00,c01); st(1,c10,c11); st(2,c20,c21); st(3,c30,c31); st(4,c40,c41); st(5,c50,c51); st(6,c60,c61); st(7,c70,c71); }
            else { if (mr>0) st(0,c00,c01); if (mr>1) st(1,c10,c11); if (mr>2) st(2,c20,c21); if (mr>3) st(3,c30,c31); if (mr>4) st(4,c40,c41); if (mr>5) st(5,c50,c51); if (mr>6) st(6,c60,c61); }
        }
    }
    for (; s < s_end; ++s) {
        const int8_t* wp0 = W + (size_t)s * strip_stride;
        const int n0 = s * 16;
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512i c0=_mm512_setzero_si512(), c1=_mm512_setzero_si512(), c2=_mm512_setzero_si512(), c3=_mm512_setzero_si512();
            __m512i c4=_mm512_setzero_si512(), c5=_mm512_setzero_si512(), c6=_mm512_setzero_si512(), c7=_mm512_setzero_si512();
            for (int kq = 0; kq < K_quads; ++kq) {
                __m512i b0 = _mm512_load_si512(wp0 + (size_t)kq * 64);
                const uint32_t* a = ap + (size_t)kq * 8;
                c0=_mm512_dpbusd_epi32(c0,_mm512_set1_epi32((int)a[0]),b0); c1=_mm512_dpbusd_epi32(c1,_mm512_set1_epi32((int)a[1]),b0);
                c2=_mm512_dpbusd_epi32(c2,_mm512_set1_epi32((int)a[2]),b0); c3=_mm512_dpbusd_epi32(c3,_mm512_set1_epi32((int)a[3]),b0);
                c4=_mm512_dpbusd_epi32(c4,_mm512_set1_epi32((int)a[4]),b0); c5=_mm512_dpbusd_epi32(c5,_mm512_set1_epi32((int)a[5]),b0);
                c6=_mm512_dpbusd_epi32(c6,_mm512_set1_epi32((int)a[6]),b0); c7=_mm512_dpbusd_epi32(c7,_mm512_set1_epi32((int)a[7]),b0);
            }
            const __m512i zp0 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n0), 7);
            const __m512  ws0 = _mm512_loadu_ps(w_scale + n0);
            auto st = [&](int r, __m512i v0) {
                __m512 xs = _mm512_set1_ps(x_scale[m0 + r]);
                store_tile16(Y+(size_t)(m0+r)*N+n0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(v0, zp0)), _mm512_mul_ps(xs, ws0)), bias, n0, N, beta);
            };
            if (mr>0) st(0,c0); if (mr>1) st(1,c1); if (mr>2) st(2,c2); if (mr>3) st(3,c3);
            if (mr>4) st(4,c4); if (mr>5) st(5,c5); if (mr>6) st(6,c6); if (mr>7) st(7,c7);
        }
    }
}

// ============================================================================
// 2a. Spill-Free AVX-512 VNNI Group-80 W8A8 4x48 GEMM (Zero-Collapse INT8!)
//     100% register-resident (12 FP32 + 12 INT32 accs = 24 ZMMs, 0 stack f_acc
//     loads/stores, 0 per-group branches!) — optimal on BOTH Zen 4 (single
//     256-bit store pipe, 32 KiB L1D) and Zen 5!
// ============================================================================
static void gemm_i8_g80_pack16_avx512(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale_g,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale_g, const int32_t* __restrict__ w_rowsum_g,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int n_groups, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    const int K_quads = n_groups * 20;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    const size_t sc_stride    = (size_t)n_groups * 16;

    int s = s_beg;
    for (; s + 2 < s_end; s += 3) {
        const int8_t*  wp0 = W + (size_t)(s + 0) * strip_stride;
        const int8_t*  wp1 = W + (size_t)(s + 1) * strip_stride;
        const int8_t*  wp2 = W + (size_t)(s + 2) * strip_stride;
        const float*   ws0_b = w_scale_g  + (size_t)(s + 0) * sc_stride;
        const float*   ws1_b = w_scale_g  + (size_t)(s + 1) * sc_stride;
        const float*   ws2_b = w_scale_g  + (size_t)(s + 2) * sc_stride;
        const int32_t* wr0_b = w_rowsum_g + (size_t)(s + 0) * sc_stride;
        const int32_t* wr1_b = w_rowsum_g + (size_t)(s + 1) * sc_stride;
        const int32_t* wr2_b = w_rowsum_g + (size_t)(s + 2) * sc_stride;
        const int n0 = s * 16, n1 = n0 + 16, n2 = n0 + 32;

        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            for (int half_r = 0; half_r < 8; half_r += 4) {
                const int m0 = mb * 8 + half_r;
                if (m0 >= M) break;
                const int mr = std::min(4, M - m0);
                __m512 f00=_mm512_setzero_ps(), f01=_mm512_setzero_ps(), f02=_mm512_setzero_ps();
                __m512 f10=_mm512_setzero_ps(), f11=_mm512_setzero_ps(), f12=_mm512_setzero_ps();
                __m512 f20=_mm512_setzero_ps(), f21=_mm512_setzero_ps(), f22=_mm512_setzero_ps();
                __m512 f30=_mm512_setzero_ps(), f31=_mm512_setzero_ps(), f32=_mm512_setzero_ps();

                for (int g = 0; g < n_groups; ++g) {
                    __m512i c00=_mm512_setzero_si512(), c01=_mm512_setzero_si512(), c02=_mm512_setzero_si512();
                    __m512i c10=_mm512_setzero_si512(), c11=_mm512_setzero_si512(), c12=_mm512_setzero_si512();
                    __m512i c20=_mm512_setzero_si512(), c21=_mm512_setzero_si512(), c22=_mm512_setzero_si512();
                    __m512i c30=_mm512_setzero_si512(), c31=_mm512_setzero_si512(), c32=_mm512_setzero_si512();
                    const int kq0 = g * 20;
                    for (int qg = 0; qg < 20; ++qg) {
                        const int kq = kq0 + qg;
                        __m512i b0 = _mm512_load_si512(wp0 + (size_t)kq * 64);
                        __m512i b1 = _mm512_load_si512(wp1 + (size_t)kq * 64);
                        __m512i b2 = _mm512_load_si512(wp2 + (size_t)kq * 64);
                        const uint32_t* a = ap + (size_t)kq * 8 + half_r;
                        __m512i va;
                        va=_mm512_set1_epi32((int)a[0]); c00=_mm512_dpbusd_epi32(c00,va,b0); c01=_mm512_dpbusd_epi32(c01,va,b1); c02=_mm512_dpbusd_epi32(c02,va,b2);
                        va=_mm512_set1_epi32((int)a[1]); c10=_mm512_dpbusd_epi32(c10,va,b0); c11=_mm512_dpbusd_epi32(c11,va,b1); c12=_mm512_dpbusd_epi32(c12,va,b2);
                        va=_mm512_set1_epi32((int)a[2]); c20=_mm512_dpbusd_epi32(c20,va,b0); c21=_mm512_dpbusd_epi32(c21,va,b1); c22=_mm512_dpbusd_epi32(c22,va,b2);
                        va=_mm512_set1_epi32((int)a[3]); c30=_mm512_dpbusd_epi32(c30,va,b0); c31=_mm512_dpbusd_epi32(c31,va,b1); c32=_mm512_dpbusd_epi32(c32,va,b2);
                    }
                    // Strip-by-strip epilogue keeps peak register usage at 27 ZMMs (ZERO spills!)
                    const float xs0 = x_scale_g[(size_t)(m0 + 0) * n_groups + g];
                    const float xs1 = x_scale_g[(size_t)(m0 + 1) * n_groups + g];
                    const float xs2 = x_scale_g[(size_t)(m0 + 2) * n_groups + g];
                    const float xs3 = x_scale_g[(size_t)(m0 + 3) * n_groups + g];
                    {
                        const __m512i zp = _mm512_slli_epi32(_mm512_loadu_si512(wr0_b + (size_t)g * 16), 7);
                        const __m512  ws = _mm512_loadu_ps(ws0_b + (size_t)g * 16);
                        f00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c00, zp)), _mm512_mul_ps(_mm512_set1_ps(xs0), ws), f00);
                        f10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c10, zp)), _mm512_mul_ps(_mm512_set1_ps(xs1), ws), f10);
                        f20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c20, zp)), _mm512_mul_ps(_mm512_set1_ps(xs2), ws), f20);
                        f30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c30, zp)), _mm512_mul_ps(_mm512_set1_ps(xs3), ws), f30);
                    }
                    {
                        const __m512i zp = _mm512_slli_epi32(_mm512_loadu_si512(wr1_b + (size_t)g * 16), 7);
                        const __m512  ws = _mm512_loadu_ps(ws1_b + (size_t)g * 16);
                        f01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c01, zp)), _mm512_mul_ps(_mm512_set1_ps(xs0), ws), f01);
                        f11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c11, zp)), _mm512_mul_ps(_mm512_set1_ps(xs1), ws), f11);
                        f21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c21, zp)), _mm512_mul_ps(_mm512_set1_ps(xs2), ws), f21);
                        f31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c31, zp)), _mm512_mul_ps(_mm512_set1_ps(xs3), ws), f31);
                    }
                    {
                        const __m512i zp = _mm512_slli_epi32(_mm512_loadu_si512(wr2_b + (size_t)g * 16), 7);
                        const __m512  ws = _mm512_loadu_ps(ws2_b + (size_t)g * 16);
                        f02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c02, zp)), _mm512_mul_ps(_mm512_set1_ps(xs0), ws), f02);
                        f12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c12, zp)), _mm512_mul_ps(_mm512_set1_ps(xs1), ws), f12);
                        f22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c22, zp)), _mm512_mul_ps(_mm512_set1_ps(xs2), ws), f22);
                        f32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c32, zp)), _mm512_mul_ps(_mm512_set1_ps(xs3), ws), f32);
                    }
                }
                auto st = [&](int r, __m512 v0, __m512 v1, __m512 v2) {
                    float* ym = Y + (size_t)(m0 + r) * N;
                    store_tile16(ym + n0, v0, bias, n0, N, beta);
                    store_tile16(ym + n1, v1, bias, n1, N, beta);
                    store_tile16(ym + n2, v2, bias, n2, N, beta);
                };
                if (mr > 0) st(0, f00, f01, f02);
                if (mr > 1) st(1, f10, f11, f12);
                if (mr > 2) st(2, f20, f21, f22);
                if (mr > 3) st(3, f30, f31, f32);
            }
        }
    }
    for (; s < s_end; ++s) {
        const int8_t*  wp0   = W + (size_t)s * strip_stride;
        const float*   ws0_b = w_scale_g  + (size_t)s * sc_stride;
        const int32_t* wr0_b = w_rowsum_g + (size_t)s * sc_stride;
        const int n0 = s * 16;
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512 f0=_mm512_setzero_ps(), f1=_mm512_setzero_ps(), f2=_mm512_setzero_ps(), f3=_mm512_setzero_ps();
            __m512 f4=_mm512_setzero_ps(), f5=_mm512_setzero_ps(), f6=_mm512_setzero_ps(), f7=_mm512_setzero_ps();
            for (int g = 0; g < n_groups; ++g) {
                __m512i c0=_mm512_setzero_si512(), c1=_mm512_setzero_si512(), c2=_mm512_setzero_si512(), c3=_mm512_setzero_si512();
                __m512i c4=_mm512_setzero_si512(), c5=_mm512_setzero_si512(), c6=_mm512_setzero_si512(), c7=_mm512_setzero_si512();
                const int kq0 = g * 20;
                for (int qg = 0; qg < 20; ++qg) {
                    const int kq = kq0 + qg;
                    __m512i b0 = _mm512_load_si512(wp0 + (size_t)kq * 64);
                    const uint32_t* a = ap + (size_t)kq * 8;
                    c0 = _mm512_dpbusd_epi32(c0, _mm512_set1_epi32((int)a[0]), b0);
                    c1 = _mm512_dpbusd_epi32(c1, _mm512_set1_epi32((int)a[1]), b0);
                    c2 = _mm512_dpbusd_epi32(c2, _mm512_set1_epi32((int)a[2]), b0);
                    c3 = _mm512_dpbusd_epi32(c3, _mm512_set1_epi32((int)a[3]), b0);
                    c4 = _mm512_dpbusd_epi32(c4, _mm512_set1_epi32((int)a[4]), b0);
                    c5 = _mm512_dpbusd_epi32(c5, _mm512_set1_epi32((int)a[5]), b0);
                    c6 = _mm512_dpbusd_epi32(c6, _mm512_set1_epi32((int)a[6]), b0);
                    c7 = _mm512_dpbusd_epi32(c7, _mm512_set1_epi32((int)a[7]), b0);
                }
                const __m512i zp0 = _mm512_slli_epi32(_mm512_loadu_si512(wr0_b + (size_t)g * 16), 7);
                const __m512  ws0 = _mm512_loadu_ps(ws0_b + (size_t)g * 16);
                f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+0)*n_groups+g]), ws0), f0);
                f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+1)*n_groups+g]), ws0), f1);
                f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+2)*n_groups+g]), ws0), f2);
                f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+3)*n_groups+g]), ws0), f3);
                f4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+4)*n_groups+g]), ws0), f4);
                f5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c5, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+5)*n_groups+g]), ws0), f5);
                f6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c6, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+6)*n_groups+g]), ws0), f6);
                f7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c7, zp0)), _mm512_mul_ps(_mm512_set1_ps(x_scale_g[(size_t)(m0+7)*n_groups+g]), ws0), f7);
            }
            if (mr > 0) store_tile16(Y + (size_t)(m0+0)*N + n0, f0, bias, n0, N, beta);
            if (mr > 1) store_tile16(Y + (size_t)(m0+1)*N + n0, f1, bias, n0, N, beta);
            if (mr > 2) store_tile16(Y + (size_t)(m0+2)*N + n0, f2, bias, n0, N, beta);
            if (mr > 3) store_tile16(Y + (size_t)(m0+3)*N + n0, f3, bias, n0, N, beta);
            if (mr > 4) store_tile16(Y + (size_t)(m0+4)*N + n0, f4, bias, n0, N, beta);
            if (mr > 5) store_tile16(Y + (size_t)(m0+5)*N + n0, f5, bias, n0, N, beta);
            if (mr > 6) store_tile16(Y + (size_t)(m0+6)*N + n0, f6, bias, n0, N, beta);
            if (mr > 7) store_tile16(Y + (size_t)(m0+7)*N + n0, f7, bias, n0, N, beta);
        }
    }
}

// ============================================================================
// 2b. Zero-m13 Fused W13 + SwiGLU (BF16 & W8A8 VNNI)
// ============================================================================
static void gemm_bf16_w13_swiglu_avx512(
        const uint32_t* __restrict__ Ap, const uint16_t* __restrict__ W,
        float* __restrict__ Swi, int M, int FF, int K_pairs, int s_beg, int s_end) {
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const size_t strip_stride = (size_t)K_pairs * 32;
    const size_t ap_stride    = (size_t)K_pairs * 8;
#if !IRD_HAS_AVX512_BF16
    const __m512i v_hi16 = _mm512_set1_epi32((int)0xFFFF0000u);
#endif

    for (int s = s_beg; s < s_end; ++s) {
        const uint16_t* wp1 = W + (size_t)s * strip_stride;
        const uint16_t* wp3 = W + (size_t)(s + n_ff_strips) * strip_stride;
        const int n0 = s * 16;
        for (int mb = 0; mb < M_blocks; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512 a0=_mm512_setzero_ps(), b0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), b1=_mm512_setzero_ps();
            __m512 a2=_mm512_setzero_ps(), b2=_mm512_setzero_ps(), a3=_mm512_setzero_ps(), b3=_mm512_setzero_ps();
            __m512 a4=_mm512_setzero_ps(), b4=_mm512_setzero_ps(), a5=_mm512_setzero_ps(), b5=_mm512_setzero_ps();
            __m512 a6=_mm512_setzero_ps(), b6=_mm512_setzero_ps(), a7=_mm512_setzero_ps(), b7=_mm512_setzero_ps();
            for (int kp = 0; kp < K_pairs; ++kp) {
                const uint32_t* x = ap + (size_t)kp * 8;
#if IRD_HAS_AVX512_BF16
                __m512bh w1 = (__m512bh)_mm512_load_si512(wp1 + (size_t)kp * 32);
                __m512bh w3 = (__m512bh)_mm512_load_si512(wp3 + (size_t)kp * 32);
                __m512bh vx;
                vx=(__m512bh)_mm512_set1_epi32((int)x[0]); a0=_mm512_dpbf16_ps(a0,vx,w1); b0=_mm512_dpbf16_ps(b0,vx,w3);
                vx=(__m512bh)_mm512_set1_epi32((int)x[1]); a1=_mm512_dpbf16_ps(a1,vx,w1); b1=_mm512_dpbf16_ps(b1,vx,w3);
                vx=(__m512bh)_mm512_set1_epi32((int)x[2]); a2=_mm512_dpbf16_ps(a2,vx,w1); b2=_mm512_dpbf16_ps(b2,vx,w3);
                vx=(__m512bh)_mm512_set1_epi32((int)x[3]); a3=_mm512_dpbf16_ps(a3,vx,w1); b3=_mm512_dpbf16_ps(b3,vx,w3);
                vx=(__m512bh)_mm512_set1_epi32((int)x[4]); a4=_mm512_dpbf16_ps(a4,vx,w1); b4=_mm512_dpbf16_ps(b4,vx,w3);
                vx=(__m512bh)_mm512_set1_epi32((int)x[5]); a5=_mm512_dpbf16_ps(a5,vx,w1); b5=_mm512_dpbf16_ps(b5,vx,w3);
                vx=(__m512bh)_mm512_set1_epi32((int)x[6]); a6=_mm512_dpbf16_ps(a6,vx,w1); b6=_mm512_dpbf16_ps(b6,vx,w3);
                vx=(__m512bh)_mm512_set1_epi32((int)x[7]); a7=_mm512_dpbf16_ps(a7,vx,w1); b7=_mm512_dpbf16_ps(b7,vx,w3);
#else
                __m512i w1r = _mm512_load_si512(wp1 + (size_t)kp * 32);
                __m512i w3r = _mm512_load_si512(wp3 + (size_t)kp * 32);
                __m512 w1_0 = _mm512_castsi512_ps(_mm512_slli_epi32(w1r, 16));
                __m512 w3_0 = _mm512_castsi512_ps(_mm512_slli_epi32(w3r, 16));
                __m512 w1_1 = _mm512_castsi512_ps(_mm512_and_si512(w1r, v_hi16));
                __m512 w3_1 = _mm512_castsi512_ps(_mm512_and_si512(w3r, v_hi16));
                __m512 vx0, vx1;
                #define IRD_SWI_BF(r, cA, cB) \
                    vx0 = _mm512_castsi512_ps(_mm512_set1_epi32((int)(x[r] << 16))); \
                    vx1 = _mm512_castsi512_ps(_mm512_set1_epi32((int)(x[r] & 0xFFFF0000u))); \
                    cA = _mm512_fmadd_ps(vx0, w1_0, cA); cB = _mm512_fmadd_ps(vx0, w3_0, cB); \
                    cA = _mm512_fmadd_ps(vx1, w1_1, cA); cB = _mm512_fmadd_ps(vx1, w3_1, cB);
                IRD_SWI_BF(0,a0,b0); IRD_SWI_BF(1,a1,b1); IRD_SWI_BF(2,a2,b2); IRD_SWI_BF(3,a3,b3);
                IRD_SWI_BF(4,a4,b4); IRD_SWI_BF(5,a5,b5); IRD_SWI_BF(6,a6,b6); IRD_SWI_BF(7,a7,b7);
                #undef IRD_SWI_BF
#endif
            }
            if (mr == 8) {
                _mm512_storeu_ps(Swi+(size_t)(m0+0)*FF+n0, fast_silu_mul_avx512(a0,b0));
                _mm512_storeu_ps(Swi+(size_t)(m0+1)*FF+n0, fast_silu_mul_avx512(a1,b1));
                _mm512_storeu_ps(Swi+(size_t)(m0+2)*FF+n0, fast_silu_mul_avx512(a2,b2));
                _mm512_storeu_ps(Swi+(size_t)(m0+3)*FF+n0, fast_silu_mul_avx512(a3,b3));
                _mm512_storeu_ps(Swi+(size_t)(m0+4)*FF+n0, fast_silu_mul_avx512(a4,b4));
                _mm512_storeu_ps(Swi+(size_t)(m0+5)*FF+n0, fast_silu_mul_avx512(a5,b5));
                _mm512_storeu_ps(Swi+(size_t)(m0+6)*FF+n0, fast_silu_mul_avx512(a6,b6));
                _mm512_storeu_ps(Swi+(size_t)(m0+7)*FF+n0, fast_silu_mul_avx512(a7,b7));
            } else {
                if (mr>0) _mm512_storeu_ps(Swi+(size_t)(m0+0)*FF+n0, fast_silu_mul_avx512(a0,b0));
                if (mr>1) _mm512_storeu_ps(Swi+(size_t)(m0+1)*FF+n0, fast_silu_mul_avx512(a1,b1));
                if (mr>2) _mm512_storeu_ps(Swi+(size_t)(m0+2)*FF+n0, fast_silu_mul_avx512(a2,b2));
                if (mr>3) _mm512_storeu_ps(Swi+(size_t)(m0+3)*FF+n0, fast_silu_mul_avx512(a3,b3));
                if (mr>4) _mm512_storeu_ps(Swi+(size_t)(m0+4)*FF+n0, fast_silu_mul_avx512(a4,b4));
                if (mr>5) _mm512_storeu_ps(Swi+(size_t)(m0+5)*FF+n0, fast_silu_mul_avx512(a5,b5));
                if (mr>6) _mm512_storeu_ps(Swi+(size_t)(m0+6)*FF+n0, fast_silu_mul_avx512(a6,b6));
            }
        }
    }
}

static void gemm_i8_w13_swiglu_avx512(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale, const int32_t* __restrict__ w_rowsum,
        float* __restrict__ Swi, int M, int FF, int K_quads, int s_beg, int s_end) {
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;

    for (int s = s_beg; s < s_end; ++s) {
        const int8_t* wp1 = W + (size_t)s * strip_stride;
        const int8_t* wp3 = W + (size_t)(s + n_ff_strips) * strip_stride;
        const int n0 = s * 16;
        const int n3 = n0 + FF;
        const __m512i zp1 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n0), 7);
        const __m512i zp3 = _mm512_slli_epi32(_mm512_loadu_si512(w_rowsum + n3), 7);
        const __m512  ws1 = _mm512_loadu_ps(w_scale + n0);
        const __m512  ws3 = _mm512_loadu_ps(w_scale + n3);

        for (int mb = 0; mb < M_blocks; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            __m512i a0=_mm512_setzero_si512(), b0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), b1=_mm512_setzero_si512();
            __m512i a2=_mm512_setzero_si512(), b2=_mm512_setzero_si512(), a3=_mm512_setzero_si512(), b3=_mm512_setzero_si512();
            __m512i a4=_mm512_setzero_si512(), b4=_mm512_setzero_si512(), a5=_mm512_setzero_si512(), b5=_mm512_setzero_si512();
            __m512i a6=_mm512_setzero_si512(), b6=_mm512_setzero_si512(), a7=_mm512_setzero_si512(), b7=_mm512_setzero_si512();
            for (int kq = 0; kq < K_quads; ++kq) {
                __m512i w1 = _mm512_load_si512(wp1 + (size_t)kq * 64);
                __m512i w3 = _mm512_load_si512(wp3 + (size_t)kq * 64);
                const uint32_t* x = ap + (size_t)kq * 8;
                __m512i vx;
                vx=_mm512_set1_epi32((int)x[0]); a0=_mm512_dpbusd_epi32(a0,vx,w1); b0=_mm512_dpbusd_epi32(b0,vx,w3);
                vx=_mm512_set1_epi32((int)x[1]); a1=_mm512_dpbusd_epi32(a1,vx,w1); b1=_mm512_dpbusd_epi32(b1,vx,w3);
                vx=_mm512_set1_epi32((int)x[2]); a2=_mm512_dpbusd_epi32(a2,vx,w1); b2=_mm512_dpbusd_epi32(b2,vx,w3);
                vx=_mm512_set1_epi32((int)x[3]); a3=_mm512_dpbusd_epi32(a3,vx,w1); b3=_mm512_dpbusd_epi32(b3,vx,w3);
                vx=_mm512_set1_epi32((int)x[4]); a4=_mm512_dpbusd_epi32(a4,vx,w1); b4=_mm512_dpbusd_epi32(b4,vx,w3);
                vx=_mm512_set1_epi32((int)x[5]); a5=_mm512_dpbusd_epi32(a5,vx,w1); b5=_mm512_dpbusd_epi32(b5,vx,w3);
                vx=_mm512_set1_epi32((int)x[6]); a6=_mm512_dpbusd_epi32(a6,vx,w1); b6=_mm512_dpbusd_epi32(b6,vx,w3);
                vx=_mm512_set1_epi32((int)x[7]); a7=_mm512_dpbusd_epi32(a7,vx,w1); b7=_mm512_dpbusd_epi32(b7,vx,w3);
            }
            auto st = [&](int r, __m512i va, __m512i vb) {
                __m512 xs = _mm512_set1_ps(x_scale[m0 + r]);
                __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(va, zp1)), _mm512_mul_ps(xs, ws1));
                __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(vb, zp3)), _mm512_mul_ps(xs, ws3));
                _mm512_storeu_ps(Swi + (size_t)(m0 + r) * FF + n0, fast_silu_mul_avx512(f1, f3));
            };
            if (mr == 8) { st(0,a0,b0); st(1,a1,b1); st(2,a2,b2); st(3,a3,b3); st(4,a4,b4); st(5,a5,b5); st(6,a6,b6); st(7,a7,b7); }
            else { if (mr>0) st(0,a0,b0); if (mr>1) st(1,a1,b1); if (mr>2) st(2,a2,b2); if (mr>3) st(3,a3,b3); if (mr>4) st(4,a4,b4); if (mr>5) st(5,a5,b5); if (mr>6) st(6,a6,b6); }
        }
    }
}

// 100% register-resident 6x(16+16) Group-80 W13+SwiGLU micro-kernel (27 ZMM peak, ZERO spills!)
// CntA == 6: all 6 rows in apA[0..5] (caller pre-adds offA);
// CntA == 2: rows 0..1 in apA[6..7], rows 2..5 in apB[0..3];
// CntA == 4: rows 0..3 in apA[4..7], rows 4..5 in apB[0..1].
template <int CntA>
static inline void gemm_i8_g80_w13_6row_tile_avx512(
        const uint32_t* __restrict__ apA,
        const uint32_t* __restrict__ apB,
        const float* __restrict__ x_scale_g,
        const int8_t* __restrict__ wp1,
        const int8_t* __restrict__ wp3,
        const float* __restrict__ ws1_b,
        const float* __restrict__ ws3_b,
        const int32_t* __restrict__ wr1_b,
        const int32_t* __restrict__ wr3_b,
        float* __restrict__ Swi,
        int m0, int mr, int FF, int n0, int n_groups) {
    // 12 FP32 accumulators (fa0..fa5, fb0..fb5)
    __m512 fa0=_mm512_setzero_ps(), fb0=_mm512_setzero_ps();
    __m512 fa1=_mm512_setzero_ps(), fb1=_mm512_setzero_ps();
    __m512 fa2=_mm512_setzero_ps(), fb2=_mm512_setzero_ps();
    __m512 fa3=_mm512_setzero_ps(), fb3=_mm512_setzero_ps();
    __m512 fa4=_mm512_setzero_ps(), fb4=_mm512_setzero_ps();
    __m512 fa5=_mm512_setzero_ps(), fb5=_mm512_setzero_ps();

    const size_t ng = (size_t)n_groups;
    const float* xs_row0 = x_scale_g + (size_t)m0 * ng;

    for (int g = 0; g < n_groups; ++g) {
        // 12 INT32 accumulators (a0..a5, b0..b5) + 12 FP32 + w1 + w3 + vx = 27 ZMMs <= 32!
        __m512i a0=_mm512_setzero_si512(), b0=_mm512_setzero_si512();
        __m512i a1=_mm512_setzero_si512(), b1=_mm512_setzero_si512();
        __m512i a2=_mm512_setzero_si512(), b2=_mm512_setzero_si512();
        __m512i a3=_mm512_setzero_si512(), b3=_mm512_setzero_si512();
        __m512i a4=_mm512_setzero_si512(), b4=_mm512_setzero_si512();
        __m512i a5=_mm512_setzero_si512(), b5=_mm512_setzero_si512();
        const int kq0 = g * 20;
        #pragma clang loop unroll(disable)
        for (int qg = 0; qg < 20; ++qg) {
            const int kq = kq0 + qg;
            __m512i w1 = _mm512_load_si512(wp1 + (size_t)kq * 64);
            __m512i w3 = _mm512_load_si512(wp3 + (size_t)kq * 64);
            const uint32_t* xA = apA + (size_t)kq * 8;
            __m512i vx;
            if constexpr (CntA == 6) {
                vx = _mm512_set1_epi32((int)xA[0]); a0 = _mm512_dpbusd_epi32(a0, vx, w1); b0 = _mm512_dpbusd_epi32(b0, vx, w3);
                vx = _mm512_set1_epi32((int)xA[1]); a1 = _mm512_dpbusd_epi32(a1, vx, w1); b1 = _mm512_dpbusd_epi32(b1, vx, w3);
                vx = _mm512_set1_epi32((int)xA[2]); a2 = _mm512_dpbusd_epi32(a2, vx, w1); b2 = _mm512_dpbusd_epi32(b2, vx, w3);
                vx = _mm512_set1_epi32((int)xA[3]); a3 = _mm512_dpbusd_epi32(a3, vx, w1); b3 = _mm512_dpbusd_epi32(b3, vx, w3);
                vx = _mm512_set1_epi32((int)xA[4]); a4 = _mm512_dpbusd_epi32(a4, vx, w1); b4 = _mm512_dpbusd_epi32(b4, vx, w3);
                vx = _mm512_set1_epi32((int)xA[5]); a5 = _mm512_dpbusd_epi32(a5, vx, w1); b5 = _mm512_dpbusd_epi32(b5, vx, w3);
            } else if constexpr (CntA == 2) {
                const uint32_t* xB = apB + (size_t)kq * 8;
                vx = _mm512_set1_epi32((int)xA[6]); a0 = _mm512_dpbusd_epi32(a0, vx, w1); b0 = _mm512_dpbusd_epi32(b0, vx, w3);
                vx = _mm512_set1_epi32((int)xA[7]); a1 = _mm512_dpbusd_epi32(a1, vx, w1); b1 = _mm512_dpbusd_epi32(b1, vx, w3);
                vx = _mm512_set1_epi32((int)xB[0]); a2 = _mm512_dpbusd_epi32(a2, vx, w1); b2 = _mm512_dpbusd_epi32(b2, vx, w3);
                vx = _mm512_set1_epi32((int)xB[1]); a3 = _mm512_dpbusd_epi32(a3, vx, w1); b3 = _mm512_dpbusd_epi32(b3, vx, w3);
                vx = _mm512_set1_epi32((int)xB[2]); a4 = _mm512_dpbusd_epi32(a4, vx, w1); b4 = _mm512_dpbusd_epi32(b4, vx, w3);
                vx = _mm512_set1_epi32((int)xB[3]); a5 = _mm512_dpbusd_epi32(a5, vx, w1); b5 = _mm512_dpbusd_epi32(b5, vx, w3);
            } else { // CntA == 4
                const uint32_t* xB = apB + (size_t)kq * 8;
                vx = _mm512_set1_epi32((int)xA[4]); a0 = _mm512_dpbusd_epi32(a0, vx, w1); b0 = _mm512_dpbusd_epi32(b0, vx, w3);
                vx = _mm512_set1_epi32((int)xA[5]); a1 = _mm512_dpbusd_epi32(a1, vx, w1); b1 = _mm512_dpbusd_epi32(b1, vx, w3);
                vx = _mm512_set1_epi32((int)xA[6]); a2 = _mm512_dpbusd_epi32(a2, vx, w1); b2 = _mm512_dpbusd_epi32(b2, vx, w3);
                vx = _mm512_set1_epi32((int)xA[7]); a3 = _mm512_dpbusd_epi32(a3, vx, w1); b3 = _mm512_dpbusd_epi32(b3, vx, w3);
                vx = _mm512_set1_epi32((int)xB[0]); a4 = _mm512_dpbusd_epi32(a4, vx, w1); b4 = _mm512_dpbusd_epi32(b4, vx, w3);
                vx = _mm512_set1_epi32((int)xB[1]); a5 = _mm512_dpbusd_epi32(a5, vx, w1); b5 = _mm512_dpbusd_epi32(b5, vx, w3);
            }
        }
        // Strip-by-strip epilogue with scheduling fence: peak <= 27 ZMMs -> ZERO ZMM spills!
        const float* xsg = xs_row0 + g;
        {
            const __m512i zp1 = _mm512_slli_epi32(_mm512_loadu_si512(wr1_b + (size_t)g * 16), 7);
            const __m512  ws1 = _mm512_loadu_ps(ws1_b + (size_t)g * 16);
            fa0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a0, zp1)), ws1), _mm512_set1_ps(xsg[0 * ng]), fa0);
            fa1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a1, zp1)), ws1), _mm512_set1_ps(xsg[1 * ng]), fa1);
            fa2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a2, zp1)), ws1), _mm512_set1_ps(xsg[2 * ng]), fa2);
            fa3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a3, zp1)), ws1), _mm512_set1_ps(xsg[3 * ng]), fa3);
            fa4 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a4, zp1)), ws1), _mm512_set1_ps(xsg[4 * ng]), fa4);
            fa5 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a5, zp1)), ws1), _mm512_set1_ps(xsg[5 * ng]), fa5);
        }
#if defined(__clang__) || defined(__GNUC__)
        // Prevent pre-RA scheduler from hoisting zp3/ws3 and 6x xsg broadcasts simultaneously above W1!
        __asm__ __volatile__("" : "+v"(fa0), "+v"(fa1), "+v"(fa2), "+v"(fa3), "+v"(fa4), "+v"(fa5),
                                  "+v"(b0),  "+v"(b1),  "+v"(b2),  "+v"(b3),  "+v"(b4),  "+v"(b5));
#endif
        {
            const __m512i zp3 = _mm512_slli_epi32(_mm512_loadu_si512(wr3_b + (size_t)g * 16), 7);
            const __m512  ws3 = _mm512_loadu_ps(ws3_b + (size_t)g * 16);
            fb0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b0, zp3)), ws3), _mm512_set1_ps(xsg[0 * ng]), fb0);
            fb1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b1, zp3)), ws3), _mm512_set1_ps(xsg[1 * ng]), fb1);
            fb2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b2, zp3)), ws3), _mm512_set1_ps(xsg[2 * ng]), fb2);
            fb3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b3, zp3)), ws3), _mm512_set1_ps(xsg[3 * ng]), fb3);
            fb4 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b4, zp3)), ws3), _mm512_set1_ps(xsg[4 * ng]), fb4);
            fb5 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b5, zp3)), ws3), _mm512_set1_ps(xsg[5 * ng]), fb5);
        }
    }
    if (mr == 6) {
        _mm512_storeu_ps(Swi + (size_t)(m0 + 0) * FF + n0, fast_silu_mul_avx512(fa0, fb0));
        _mm512_storeu_ps(Swi + (size_t)(m0 + 1) * FF + n0, fast_silu_mul_avx512(fa1, fb1));
        _mm512_storeu_ps(Swi + (size_t)(m0 + 2) * FF + n0, fast_silu_mul_avx512(fa2, fb2));
        _mm512_storeu_ps(Swi + (size_t)(m0 + 3) * FF + n0, fast_silu_mul_avx512(fa3, fb3));
        _mm512_storeu_ps(Swi + (size_t)(m0 + 4) * FF + n0, fast_silu_mul_avx512(fa4, fb4));
        _mm512_storeu_ps(Swi + (size_t)(m0 + 5) * FF + n0, fast_silu_mul_avx512(fa5, fb5));
    } else {
        if (mr > 0) _mm512_storeu_ps(Swi + (size_t)(m0 + 0) * FF + n0, fast_silu_mul_avx512(fa0, fb0));
        if (mr > 1) _mm512_storeu_ps(Swi + (size_t)(m0 + 1) * FF + n0, fast_silu_mul_avx512(fa1, fb1));
        if (mr > 2) _mm512_storeu_ps(Swi + (size_t)(m0 + 2) * FF + n0, fast_silu_mul_avx512(fa2, fb2));
        if (mr > 3) _mm512_storeu_ps(Swi + (size_t)(m0 + 3) * FF + n0, fast_silu_mul_avx512(fa3, fb3));
        if (mr > 4) _mm512_storeu_ps(Swi + (size_t)(m0 + 4) * FF + n0, fast_silu_mul_avx512(fa4, fb4));
    }
}

static void gemm_i8_g80_w13_swiglu_avx512(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale_g,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale_g, const int32_t* __restrict__ w_rowsum_g,
        float* __restrict__ Swi, int M, int FF, int n_groups, int s_beg, int s_end) {
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const int M_cap    = M_blocks * 8;
    const int K_quads  = n_groups * 20;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    const size_t sc_stride    = (size_t)n_groups * 16;

    for (int s = s_beg; s < s_end; ++s) {
        const int8_t*  wp1   = W + (size_t)s * strip_stride;
        const int8_t*  wp3   = W + (size_t)(s + n_ff_strips) * strip_stride;
        const float*   ws1_b = w_scale_g  + (size_t)s * sc_stride;
        const float*   ws3_b = w_scale_g  + (size_t)(s + n_ff_strips) * sc_stride;
        const int32_t* wr1_b = w_rowsum_g + (size_t)s * sc_stride;
        const int32_t* wr3_b = w_rowsum_g + (size_t)(s + n_ff_strips) * sc_stride;
        const int n0 = s * 16;

        // 6x(16+16) register-resident tiling (cuts W13 L2->L1D bandwidth by 33.3% vs 4x, 27 ZMM zero-spill!)
        for (int m0 = 0; m0 < M; m0 += 6) {
            const int mr   = std::min(6, M - m0);
            const int mbA  = m0 >> 3;
            const int offA = m0 & 7;
            if (m0 + 5 < M_cap) {
                const uint32_t* apA = Ap + (size_t)mbA * ap_stride;
                if (offA == 0 || offA == 2) {
                    gemm_i8_g80_w13_6row_tile_avx512<6>(apA + offA, apA, x_scale_g, wp1, wp3, ws1_b, ws3_b, wr1_b, wr3_b, Swi, m0, mr, FF, n0, n_groups);
                } else if (offA == 6) {
                    const uint32_t* apB = Ap + (size_t)(mbA + 1) * ap_stride;
                    gemm_i8_g80_w13_6row_tile_avx512<2>(apA, apB, x_scale_g, wp1, wp3, ws1_b, ws3_b, wr1_b, wr3_b, Swi, m0, mr, FF, n0, n_groups);
                } else { // offA == 4
                    const uint32_t* apB = Ap + (size_t)(mbA + 1) * ap_stride;
                    gemm_i8_g80_w13_6row_tile_avx512<4>(apA, apB, x_scale_g, wp1, wp3, ws1_b, ws3_b, wr1_b, wr3_b, Swi, m0, mr, FF, n0, n_groups);
                }
            } else {
                // Final <=4 rows inside the last 8-row block (offA is 4 or 6, mr <= 4)
                const uint32_t* ap = Ap + (size_t)mbA * ap_stride;
                const int o0 = offA;
                const int o1 = std::min(offA + 1, 7);
                const int o2 = std::min(offA + 2, 7);
                const int o3 = std::min(offA + 3, 7);
                const int r0 = m0;
                const int r1 = std::min(m0 + 1, M - 1);
                const int r2 = std::min(m0 + 2, M - 1);
                const int r3 = std::min(m0 + 3, M - 1);
                __m512 fa0=_mm512_setzero_ps(), fb0=_mm512_setzero_ps();
                __m512 fa1=_mm512_setzero_ps(), fb1=_mm512_setzero_ps();
                __m512 fa2=_mm512_setzero_ps(), fb2=_mm512_setzero_ps();
                __m512 fa3=_mm512_setzero_ps(), fb3=_mm512_setzero_ps();
                for (int g = 0; g < n_groups; ++g) {
                    __m512i a0=_mm512_setzero_si512(), b0=_mm512_setzero_si512();
                    __m512i a1=_mm512_setzero_si512(), b1=_mm512_setzero_si512();
                    __m512i a2=_mm512_setzero_si512(), b2=_mm512_setzero_si512();
                    __m512i a3=_mm512_setzero_si512(), b3=_mm512_setzero_si512();
                    const int kq0 = g * 20;
                    for (int qg = 0; qg < 20; ++qg) {
                        const int kq = kq0 + qg;
                        __m512i w1 = _mm512_load_si512(wp1 + (size_t)kq * 64);
                        __m512i w3 = _mm512_load_si512(wp3 + (size_t)kq * 64);
                        const uint32_t* x = ap + (size_t)kq * 8;
                        __m512i vx;
                        vx=_mm512_set1_epi32((int)x[o0]); a0=_mm512_dpbusd_epi32(a0,vx,w1); b0=_mm512_dpbusd_epi32(b0,vx,w3);
                        vx=_mm512_set1_epi32((int)x[o1]); a1=_mm512_dpbusd_epi32(a1,vx,w1); b1=_mm512_dpbusd_epi32(b1,vx,w3);
                        vx=_mm512_set1_epi32((int)x[o2]); a2=_mm512_dpbusd_epi32(a2,vx,w1); b2=_mm512_dpbusd_epi32(b2,vx,w3);
                        vx=_mm512_set1_epi32((int)x[o3]); a3=_mm512_dpbusd_epi32(a3,vx,w1); b3=_mm512_dpbusd_epi32(b3,vx,w3);
                    }
                    const __m512i zp1 = _mm512_slli_epi32(_mm512_loadu_si512(wr1_b + (size_t)g * 16), 7);
                    const __m512i zp3 = _mm512_slli_epi32(_mm512_loadu_si512(wr3_b + (size_t)g * 16), 7);
                    const __m512  ws1 = _mm512_loadu_ps(ws1_b + (size_t)g * 16);
                    const __m512  ws3 = _mm512_loadu_ps(ws3_b + (size_t)g * 16);
                    __m512 xs;
                    xs = _mm512_set1_ps(x_scale_g[(size_t)r0*n_groups + g]);
                    fa0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a0, zp1)), _mm512_mul_ps(xs, ws1), fa0);
                    fb0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b0, zp3)), _mm512_mul_ps(xs, ws3), fb0);
                    xs = _mm512_set1_ps(x_scale_g[(size_t)r1*n_groups + g]);
                    fa1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a1, zp1)), _mm512_mul_ps(xs, ws1), fa1);
                    fb1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b1, zp3)), _mm512_mul_ps(xs, ws3), fb1);
                    xs = _mm512_set1_ps(x_scale_g[(size_t)r2*n_groups + g]);
                    fa2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a2, zp1)), _mm512_mul_ps(xs, ws1), fa2);
                    fb2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b2, zp3)), _mm512_mul_ps(xs, ws3), fb2);
                    xs = _mm512_set1_ps(x_scale_g[(size_t)r3*n_groups + g]);
                    fa3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a3, zp1)), _mm512_mul_ps(xs, ws1), fa3);
                    fb3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b3, zp3)), _mm512_mul_ps(xs, ws3), fb3);
                }
                if (mr > 0) _mm512_storeu_ps(Swi + (size_t)(m0+0)*FF + n0, fast_silu_mul_avx512(fa0, fb0));
                if (mr > 1) _mm512_storeu_ps(Swi + (size_t)(m0+1)*FF + n0, fast_silu_mul_avx512(fa1, fb1));
                if (mr > 2) _mm512_storeu_ps(Swi + (size_t)(m0+2)*FF + n0, fast_silu_mul_avx512(fa2, fb2));
                if (mr > 3) _mm512_storeu_ps(Swi + (size_t)(m0+3)*FF + n0, fast_silu_mul_avx512(fa3, fb3));
            }
        }
    }
}

// ============================================================================
// 3. Direct AVX-512 FP32 8x32 GEMM + Small Unpacked FP32
// ============================================================================
static void gemm_f32_pack16_direct_avx512(
        const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
        float* __restrict__ Y, int M, int N, int K, int m_beg, int m_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K * 16;
    int s = s_beg;
    for (; s + 1 < s_end; s += 2) {
        const float* wp0 = W + (size_t)(s + 0) * strip_stride;
        const float* wp1 = W + (size_t)(s + 1) * strip_stride;
        const int n0 = s * 16, n1 = n0 + 16;
        int m = m_beg;
        for (; m + 7 < m_end; m += 8) {
            const float *a0=X+(size_t)(m+0)*K, *a1=X+(size_t)(m+1)*K, *a2=X+(size_t)(m+2)*K, *a3=X+(size_t)(m+3)*K;
            const float *a4=X+(size_t)(m+4)*K, *a5=X+(size_t)(m+5)*K, *a6=X+(size_t)(m+6)*K, *a7=X+(size_t)(m+7)*K;
            __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps();
            __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps();
            __m512 c40=_mm512_setzero_ps(), c41=_mm512_setzero_ps(), c50=_mm512_setzero_ps(), c51=_mm512_setzero_ps();
            __m512 c60=_mm512_setzero_ps(), c61=_mm512_setzero_ps(), c70=_mm512_setzero_ps(), c71=_mm512_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m512 b0 = _mm512_load_ps(wp0 + (size_t)k * 16);
                __m512 b1 = _mm512_load_ps(wp1 + (size_t)k * 16);
                __m512 va;
                va=_mm512_set1_ps(a0[k]); c00=_mm512_fmadd_ps(va,b0,c00); c01=_mm512_fmadd_ps(va,b1,c01);
                va=_mm512_set1_ps(a1[k]); c10=_mm512_fmadd_ps(va,b0,c10); c11=_mm512_fmadd_ps(va,b1,c11);
                va=_mm512_set1_ps(a2[k]); c20=_mm512_fmadd_ps(va,b0,c20); c21=_mm512_fmadd_ps(va,b1,c21);
                va=_mm512_set1_ps(a3[k]); c30=_mm512_fmadd_ps(va,b0,c30); c31=_mm512_fmadd_ps(va,b1,c31);
                va=_mm512_set1_ps(a4[k]); c40=_mm512_fmadd_ps(va,b0,c40); c41=_mm512_fmadd_ps(va,b1,c41);
                va=_mm512_set1_ps(a5[k]); c50=_mm512_fmadd_ps(va,b0,c50); c51=_mm512_fmadd_ps(va,b1,c51);
                va=_mm512_set1_ps(a6[k]); c60=_mm512_fmadd_ps(va,b0,c60); c61=_mm512_fmadd_ps(va,b1,c61);
                va=_mm512_set1_ps(a7[k]); c70=_mm512_fmadd_ps(va,b0,c70); c71=_mm512_fmadd_ps(va,b1,c71);
            }
            store_tile16(Y+(size_t)(m+0)*N+n0,c00,bias,n0,N,beta); store_tile16(Y+(size_t)(m+0)*N+n1,c01,bias,n1,N,beta);
            store_tile16(Y+(size_t)(m+1)*N+n0,c10,bias,n0,N,beta); store_tile16(Y+(size_t)(m+1)*N+n1,c11,bias,n1,N,beta);
            store_tile16(Y+(size_t)(m+2)*N+n0,c20,bias,n0,N,beta); store_tile16(Y+(size_t)(m+2)*N+n1,c21,bias,n1,N,beta);
            store_tile16(Y+(size_t)(m+3)*N+n0,c30,bias,n0,N,beta); store_tile16(Y+(size_t)(m+3)*N+n1,c31,bias,n1,N,beta);
            store_tile16(Y+(size_t)(m+4)*N+n0,c40,bias,n0,N,beta); store_tile16(Y+(size_t)(m+4)*N+n1,c41,bias,n1,N,beta);
            store_tile16(Y+(size_t)(m+5)*N+n0,c50,bias,n0,N,beta); store_tile16(Y+(size_t)(m+5)*N+n1,c51,bias,n1,N,beta);
            store_tile16(Y+(size_t)(m+6)*N+n0,c60,bias,n0,N,beta); store_tile16(Y+(size_t)(m+6)*N+n1,c61,bias,n1,N,beta);
            store_tile16(Y+(size_t)(m+7)*N+n0,c70,bias,n0,N,beta); store_tile16(Y+(size_t)(m+7)*N+n1,c71,bias,n1,N,beta);
        }
        for (; m < m_end; ++m) {
            const float* a0 = X + (size_t)m * K;
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m512 va = _mm512_set1_ps(a0[k]);
                c0 = _mm512_fmadd_ps(va, _mm512_load_ps(wp0 + (size_t)k * 16), c0);
                c1 = _mm512_fmadd_ps(va, _mm512_load_ps(wp1 + (size_t)k * 16), c1);
            }
            store_tile16(Y+(size_t)m*N+n0,c0,bias,n0,N,beta); store_tile16(Y+(size_t)m*N+n1,c1,bias,n1,N,beta);
        }
    }
    for (; s < s_end; ++s) {
        const float* wp0 = W + (size_t)s * strip_stride;
        const int n0 = s * 16;
        for (int m = m_beg; m < m_end; ++m) {
            const float* a0 = X + (size_t)m * K;
            __m512 c0 = _mm512_setzero_ps();
            for (int k = 0; k < K; ++k) c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), _mm512_load_ps(wp0 + (size_t)k * 16), c0);
            store_tile16(Y+(size_t)m*N+n0,c0,bias,n0,N,beta);
        }
    }
}

static void gemm_f32_raw_rows_avx512(
        const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
        float* __restrict__ Y, int M, int N, int K, int n_beg, int n_end, float beta) {
    for (int n = n_beg; n < n_end; ++n) {
        const float* wn = W + (size_t)n * K;
        const float bv = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            __m512 acc = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k), _mm512_loadu_ps(wn + k), acc);
            float s = _mm512_reduce_add_ps(acc);
            for (; k < K; ++k) s += xm[k] * wn[k];
            s += bv;
            float& dst = Y[(size_t)m * N + n];
            dst = (beta == 0.0f) ? s : (dst * beta + s);
        }
    }
}

// ============================================================================
// 4. Norms, Activations & Fused DiT / LFM Loops
// ============================================================================
static void rmsnorm_row_avx512(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int D, float eps) {
    __m512 ss = _mm512_setzero_ps();
    int d = 0;
    for (; d + 15 < D; d += 16) { __m512 v = _mm512_loadu_ps(x + d); ss = _mm512_fmadd_ps(v, v, ss); }
    float s = _mm512_reduce_add_ps(ss);
    for (; d < D; ++d) s += x[d] * x[d];
    float inv = 1.0f / std::sqrt(s / (float)D + eps);
    __m512 vinv = _mm512_set1_ps(inv);
    d = 0;
    if (w) {
        for (; d + 15 < D; d += 16) _mm512_storeu_ps(y + d, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + d), vinv), _mm512_loadu_ps(w + d)));
        for (; d < D; ++d) y[d] = x[d] * inv * w[d];
    } else {
        for (; d + 15 < D; d += 16) _mm512_storeu_ps(y + d, _mm512_mul_ps(_mm512_loadu_ps(x + d), vinv));
        for (; d < D; ++d) y[d] = x[d] * inv;
    }
}

static void layernorm_nobias_row_avx512(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ y, int D, float eps) {
    __m512 sum = _mm512_setzero_ps();
    int d = 0;
    for (; d + 15 < D; d += 16) sum = _mm512_add_ps(sum, _mm512_loadu_ps(x + d));
    float mean = _mm512_reduce_add_ps(sum);
    for (; d < D; ++d) mean += x[d];
    mean /= (float)D;
    __m512 vmean = _mm512_set1_ps(mean);
    __m512 vss = _mm512_setzero_ps();
    d = 0;
    for (; d + 15 < D; d += 16) { __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + d), vmean); vss = _mm512_fmadd_ps(diff, diff, vss); }
    float var = _mm512_reduce_add_ps(vss);
    for (; d < D; ++d) { float diff = x[d] - mean; var += diff * diff; }
    float inv = 1.0f / std::sqrt(var / (float)D + eps);
    __m512 vinv = _mm512_set1_ps(inv);
    d = 0;
    for (; d + 15 < D; d += 16) {
        __m512 nrm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + d), vmean), vinv);
        _mm512_storeu_ps(y + d, _mm512_mul_ps(nrm, _mm512_loadu_ps(w + d)));
    }
    for (; d < D; ++d) y[d] = (x[d] - mean) * inv * w[d];
}

static void swiglu_fused_rows_avx512(ThreadPool& pool, const float* __restrict__ w13,
                                     float* __restrict__ dst, int M, int FF) {
    auto run_range = [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* a = w13 + (size_t)m * (2 * FF);
            const float* b = a + FF;
            float* y = dst + (size_t)m * FF;
            int c = 0;
            for (; c + 15 < FF; c += 16)
                _mm512_storeu_ps(y + c, fast_silu_mul_avx512(_mm512_loadu_ps(a + c), _mm512_loadu_ps(b + c)));
            for (; c < FF; ++c) { float va = a[c]; y[c] = (va / (1.0f + std::exp(-va))) * b[c]; }
        }
    };
    if (M >= 16) pool.parallel_for(M, run_range);
    else run_range(0, 0, M);
}

static void geglu_erf_rows_avx512(ThreadPool& pool, const float* __restrict__ wi,
                                  float* __restrict__ dst, int M, int FF) {
    const __m512 v_inv_sqrt2 = _mm512_set1_ps(0.7071067811865475244f);
    const __m512 v_half      = _mm512_set1_ps(0.5f);
    const __m512 v_one       = _mm512_set1_ps(1.0f);
    const __m512 v_p         = _mm512_set1_ps(0.3275911f);
    const __m512 v_a1        = _mm512_set1_ps(0.254829592f);
    const __m512 v_a2        = _mm512_set1_ps(-0.284496736f);
    const __m512 v_a3        = _mm512_set1_ps(1.421413741f);
    const __m512 v_a4        = _mm512_set1_ps(-1.453152027f);
    const __m512 v_a5        = _mm512_set1_ps(1.061405429f);
    const __m512i v_sign_m   = _mm512_set1_epi32((int)0x80000000u);
    const __m512i v_abs_m    = _mm512_set1_epi32(0x7FFFFFFF);

    auto run_range = [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* row = wi + (size_t)m * (2 * FF);
            float* y = dst + (size_t)m * FF;
            int c = 0;
            for (; c + 15 < FF; c += 16) {
                __m512 x    = _mm512_loadu_ps(row + c);
                __m512 gate = _mm512_loadu_ps(row + FF + c);
                __m512 z    = _mm512_mul_ps(x, v_inv_sqrt2);
                __m512i zi  = _mm512_castps_si512(z);
                __m512 sign = _mm512_castsi512_ps(_mm512_and_si512(zi, v_sign_m));
                __m512 az   = _mm512_castsi512_ps(_mm512_and_si512(zi, v_abs_m));
                __m512 t    = _mm512_div_ps(v_one, _mm512_fmadd_ps(v_p, az, v_one));
                __m512 poly = _mm512_fmadd_ps(v_a5, t, v_a4);
                poly = _mm512_fmadd_ps(poly, t, v_a3);
                poly = _mm512_fmadd_ps(poly, t, v_a2);
                poly = _mm512_fmadd_ps(poly, t, v_a1);
                poly = _mm512_mul_ps(poly, t);
                __m512 ex   = fast_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_mul_ps(az, az)));
                __m512 erf_abs = _mm512_fnmadd_ps(poly, ex, v_one);
                __m512 erf_v   = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(erf_abs), _mm512_castps_si512(sign)));
                __m512 gelu    = _mm512_mul_ps(_mm512_mul_ps(v_half, x), _mm512_add_ps(v_one, erf_v));
                _mm512_storeu_ps(y + c, _mm512_mul_ps(gelu, gate));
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
// 5. Zero-Spill Branchless Zero-Alloc AVX-512 Tiled FlashAttention (6-Row!)
//    - QK 6x32 uses only 15 ZMMs (0 spills, 2x fewer Q broadcasts, 33% less Kt
//      bandwidth than 4-row, compact 8 KiB L1D footprint!)
//    - PV 6x64 uses 24 explicit scalar ZMM accs + 4 V + 1 w = 29 ZMMs (0 stack
//      spills, 100% register-resident, 33% less V bandwidth than 4-row!)
// ============================================================================
static inline void attn_qk_6x32_f32(
        const float* __restrict__ Qh, int q0, int qr, int HD,
        const float* __restrict__ Kt, int kb_beg, int kb_end,
        float* __restrict__ S_buf, int S_stride, int col_off) {
    const float* q0p = Qh + (size_t)(q0 + 0) * HD;
    const float* q1p = Qh + (size_t)(q0 + std::min(1, qr - 1)) * HD;
    const float* q2p = Qh + (size_t)(q0 + std::min(2, qr - 1)) * HD;
    const float* q3p = Qh + (size_t)(q0 + std::min(3, qr - 1)) * HD;
    const float* q4p = Qh + (size_t)(q0 + std::min(4, qr - 1)) * HD;
    const float* q5p = Qh + (size_t)(q0 + std::min(5, qr - 1)) * HD;
    int kb = kb_beg;
    for (; kb + 1 < kb_end; kb += 2) {
        const float* kt0 = Kt + (size_t)(kb + 0) * HD * 16;
        const float* kt1 = Kt + (size_t)(kb + 1) * HD * 16;
        __m512 s00=_mm512_setzero_ps(), s01=_mm512_setzero_ps();
        __m512 s10=_mm512_setzero_ps(), s11=_mm512_setzero_ps();
        __m512 s20=_mm512_setzero_ps(), s21=_mm512_setzero_ps();
        __m512 s30=_mm512_setzero_ps(), s31=_mm512_setzero_ps();
        __m512 s40=_mm512_setzero_ps(), s41=_mm512_setzero_ps();
        __m512 s50=_mm512_setzero_ps(), s51=_mm512_setzero_ps();
        for (int d = 0; d < HD; ++d) {
            __m512 k0 = _mm512_load_ps(kt0 + (size_t)d * 16);
            __m512 k1 = _mm512_load_ps(kt1 + (size_t)d * 16);
            __m512 vq;
            vq=_mm512_set1_ps(q0p[d]); s00=_mm512_fmadd_ps(vq,k0,s00); s01=_mm512_fmadd_ps(vq,k1,s01);
            vq=_mm512_set1_ps(q1p[d]); s10=_mm512_fmadd_ps(vq,k0,s10); s11=_mm512_fmadd_ps(vq,k1,s11);
            vq=_mm512_set1_ps(q2p[d]); s20=_mm512_fmadd_ps(vq,k0,s20); s21=_mm512_fmadd_ps(vq,k1,s21);
            vq=_mm512_set1_ps(q3p[d]); s30=_mm512_fmadd_ps(vq,k0,s30); s31=_mm512_fmadd_ps(vq,k1,s31);
            vq=_mm512_set1_ps(q4p[d]); s40=_mm512_fmadd_ps(vq,k0,s40); s41=_mm512_fmadd_ps(vq,k1,s41);
            vq=_mm512_set1_ps(q5p[d]); s50=_mm512_fmadd_ps(vq,k0,s50); s51=_mm512_fmadd_ps(vq,k1,s51);
        }
        int c = col_off + kb * 16;
        _mm512_storeu_ps(S_buf+0*S_stride+c,s00); _mm512_storeu_ps(S_buf+0*S_stride+c+16,s01);
        if (qr>1){_mm512_storeu_ps(S_buf+1*S_stride+c,s10); _mm512_storeu_ps(S_buf+1*S_stride+c+16,s11);}
        if (qr>2){_mm512_storeu_ps(S_buf+2*S_stride+c,s20); _mm512_storeu_ps(S_buf+2*S_stride+c+16,s21);}
        if (qr>3){_mm512_storeu_ps(S_buf+3*S_stride+c,s30); _mm512_storeu_ps(S_buf+3*S_stride+c+16,s31);}
        if (qr>4){_mm512_storeu_ps(S_buf+4*S_stride+c,s40); _mm512_storeu_ps(S_buf+4*S_stride+c+16,s41);}
        if (qr>5){_mm512_storeu_ps(S_buf+5*S_stride+c,s50); _mm512_storeu_ps(S_buf+5*S_stride+c+16,s51);}
    }
    for (; kb < kb_end; ++kb) {
        const float* ktb = Kt + (size_t)kb * HD * 16;
        __m512 s0=_mm512_setzero_ps(), s1=_mm512_setzero_ps(), s2=_mm512_setzero_ps();
        __m512 s3=_mm512_setzero_ps(), s4=_mm512_setzero_ps(), s5=_mm512_setzero_ps();
        for (int d = 0; d < HD; ++d) {
            __m512 vk = _mm512_load_ps(ktb + (size_t)d * 16);
            s0 = _mm512_fmadd_ps(_mm512_set1_ps(q0p[d]), vk, s0);
            s1 = _mm512_fmadd_ps(_mm512_set1_ps(q1p[d]), vk, s1);
            s2 = _mm512_fmadd_ps(_mm512_set1_ps(q2p[d]), vk, s2);
            s3 = _mm512_fmadd_ps(_mm512_set1_ps(q3p[d]), vk, s3);
            s4 = _mm512_fmadd_ps(_mm512_set1_ps(q4p[d]), vk, s4);
            s5 = _mm512_fmadd_ps(_mm512_set1_ps(q5p[d]), vk, s5);
        }
        int c = col_off + kb * 16;
        _mm512_storeu_ps(S_buf + 0 * S_stride + c, s0);
        if (qr > 1) _mm512_storeu_ps(S_buf + 1 * S_stride + c, s1);
        if (qr > 2) _mm512_storeu_ps(S_buf + 2 * S_stride + c, s2);
        if (qr > 3) _mm512_storeu_ps(S_buf + 3 * S_stride + c, s3);
        if (qr > 4) _mm512_storeu_ps(S_buf + 4 * S_stride + c, s4);
        if (qr > 5) _mm512_storeu_ps(S_buf + 5 * S_stride + c, s5);
    }
}

static inline float attn_exp_row_avx512(float* __restrict__ row, int j_beg, int j_end) {
    __m512 vmax = _mm512_set1_ps(-1e30f);
    int j = j_beg;
    for (; j + 15 < j_end; j += 16) vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(row + j));
    float mx = _mm512_reduce_max_ps(vmax);
    for (; j < j_end; ++j) if (row[j] > mx) mx = row[j];

    __m512 vmx  = _mm512_set1_ps(mx);
    __m512 vsum = _mm512_setzero_ps();
    j = j_beg;
    for (; j + 15 < j_end; j += 16) {
        __m512 p = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(row + j), vmx));
        _mm512_storeu_ps(row + j, p);
        vsum = _mm512_add_ps(vsum, p);
    }
    float sum = _mm512_reduce_add_ps(vsum);
    for (; j < j_end; ++j) { float p = std::exp(row[j] - mx); row[j] = p; sum += p; }
    return (sum > 0.0f) ? (1.0f / sum) : 0.0f;
}

template <int HD>
static inline void attn_pv_6row_branchless(
        const float* __restrict__ S_buf, int S_stride,
        const float* __restrict__ V0, int j0_beg, int j0_end, int col0,
        const float* __restrict__ V1, int j1_end, int col1,
        const float inv_sum[6],
        const float* __restrict__ gate_base, int gate_stride, int h_off,
        float* __restrict__ Out, int D_out, int q0, int qr) {
    static_assert(HD == 64 || HD == 32, "attn_pv_6row_branchless supports HD=64 or HD=32");
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_neg = _mm512_set1_ps(-1.0f);

    if constexpr (HD == 64) {
        // Explicit 24 ZMM scalar accumulators (24 + 4 V + 1 w = 29 ZMMs <= 32, ZERO stack spills!)
        __m512 o00 = _mm512_setzero_ps(), o01 = _mm512_setzero_ps(), o02 = _mm512_setzero_ps(), o03 = _mm512_setzero_ps();
        __m512 o10 = _mm512_setzero_ps(), o11 = _mm512_setzero_ps(), o12 = _mm512_setzero_ps(), o13 = _mm512_setzero_ps();
        __m512 o20 = _mm512_setzero_ps(), o21 = _mm512_setzero_ps(), o22 = _mm512_setzero_ps(), o23 = _mm512_setzero_ps();
        __m512 o30 = _mm512_setzero_ps(), o31 = _mm512_setzero_ps(), o32 = _mm512_setzero_ps(), o33 = _mm512_setzero_ps();
        __m512 o40 = _mm512_setzero_ps(), o41 = _mm512_setzero_ps(), o42 = _mm512_setzero_ps(), o43 = _mm512_setzero_ps();
        __m512 o50 = _mm512_setzero_ps(), o51 = _mm512_setzero_ps(), o52 = _mm512_setzero_ps(), o53 = _mm512_setzero_ps();

        auto accum_seg64 = [&](const float* Vh, int jb, int je, int col) {
            if (!Vh || jb >= je) return;
            const float* p0 = S_buf + 0 * S_stride + col;
            const float* p1 = S_buf + (qr > 1 ? 1 : 0) * S_stride + col;
            const float* p2 = S_buf + (qr > 2 ? 2 : 0) * S_stride + col;
            const float* p3 = S_buf + (qr > 3 ? 3 : 0) * S_stride + col;
            const float* p4 = S_buf + (qr > 4 ? 4 : 0) * S_stride + col;
            const float* p5 = S_buf + (qr > 5 ? 5 : 0) * S_stride + col;
            for (int j = jb; j < je; ++j) {
                const float* vj = Vh + (size_t)j * 64;
                __m512 v0 = _mm512_loadu_ps(vj +  0);
                __m512 v1 = _mm512_loadu_ps(vj + 16);
                __m512 v2 = _mm512_loadu_ps(vj + 32);
                __m512 v3 = _mm512_loadu_ps(vj + 48);
                __m512 w;
                w = _mm512_set1_ps(p0[j]); o00 = _mm512_fmadd_ps(w, v0, o00); o01 = _mm512_fmadd_ps(w, v1, o01); o02 = _mm512_fmadd_ps(w, v2, o02); o03 = _mm512_fmadd_ps(w, v3, o03);
                w = _mm512_set1_ps(p1[j]); o10 = _mm512_fmadd_ps(w, v0, o10); o11 = _mm512_fmadd_ps(w, v1, o11); o12 = _mm512_fmadd_ps(w, v2, o12); o13 = _mm512_fmadd_ps(w, v3, o13);
                w = _mm512_set1_ps(p2[j]); o20 = _mm512_fmadd_ps(w, v0, o20); o21 = _mm512_fmadd_ps(w, v1, o21); o22 = _mm512_fmadd_ps(w, v2, o22); o23 = _mm512_fmadd_ps(w, v3, o23);
                w = _mm512_set1_ps(p3[j]); o30 = _mm512_fmadd_ps(w, v0, o30); o31 = _mm512_fmadd_ps(w, v1, o31); o32 = _mm512_fmadd_ps(w, v2, o32); o33 = _mm512_fmadd_ps(w, v3, o33);
                w = _mm512_set1_ps(p4[j]); o40 = _mm512_fmadd_ps(w, v0, o40); o41 = _mm512_fmadd_ps(w, v1, o41); o42 = _mm512_fmadd_ps(w, v2, o42); o43 = _mm512_fmadd_ps(w, v3, o43);
                w = _mm512_set1_ps(p5[j]); o50 = _mm512_fmadd_ps(w, v0, o50); o51 = _mm512_fmadd_ps(w, v1, o51); o52 = _mm512_fmadd_ps(w, v2, o52); o53 = _mm512_fmadd_ps(w, v3, o53);
            }
        };
        accum_seg64(V0, j0_beg, j0_end, col0);
        if (V1 && j1_end > 0) accum_seg64(V1, 0, j1_end, col1);

        auto store_row64 = [&](int r, __m512 a0, __m512 a1, __m512 a2, __m512 a3) {
            __m512 vis = _mm512_set1_ps(inv_sum[r]);
            float* dst = Out + (size_t)(q0 + r) * D_out + h_off;
            if (gate_base) {
                const float* g = gate_base + (size_t)(q0 + r) * gate_stride + h_off;
                auto sg = [&](int off, __m512 a) {
                    __m512 gv  = _mm512_loadu_ps(g + off);
                    __m512 sig = _mm512_div_ps(v_one, _mm512_add_ps(v_one, fast_exp_avx512(_mm512_mul_ps(gv, v_neg))));
                    _mm512_storeu_ps(dst + off, _mm512_mul_ps(_mm512_mul_ps(a, vis), sig));
                };
                sg(0, a0); sg(16, a1); sg(32, a2); sg(48, a3);
            } else {
                _mm512_storeu_ps(dst +  0, _mm512_mul_ps(a0, vis));
                _mm512_storeu_ps(dst + 16, _mm512_mul_ps(a1, vis));
                _mm512_storeu_ps(dst + 32, _mm512_mul_ps(a2, vis));
                _mm512_storeu_ps(dst + 48, _mm512_mul_ps(a3, vis));
            }
        };
        store_row64(0, o00, o01, o02, o03);
        if (qr > 1) store_row64(1, o10, o11, o12, o13);
        if (qr > 2) store_row64(2, o20, o21, o22, o23);
        if (qr > 3) store_row64(3, o30, o31, o32, o33);
        if (qr > 4) store_row64(4, o40, o41, o42, o43);
        if (qr > 5) store_row64(5, o50, o51, o52, o53);
    } else {
        __m512 o00 = _mm512_setzero_ps(), o01 = _mm512_setzero_ps();
        __m512 o10 = _mm512_setzero_ps(), o11 = _mm512_setzero_ps();
        __m512 o20 = _mm512_setzero_ps(), o21 = _mm512_setzero_ps();
        __m512 o30 = _mm512_setzero_ps(), o31 = _mm512_setzero_ps();
        __m512 o40 = _mm512_setzero_ps(), o41 = _mm512_setzero_ps();
        __m512 o50 = _mm512_setzero_ps(), o51 = _mm512_setzero_ps();

        auto accum_seg32 = [&](const float* Vh, int jb, int je, int col) {
            if (!Vh || jb >= je) return;
            const float* p0 = S_buf + 0 * S_stride + col;
            const float* p1 = S_buf + (qr > 1 ? 1 : 0) * S_stride + col;
            const float* p2 = S_buf + (qr > 2 ? 2 : 0) * S_stride + col;
            const float* p3 = S_buf + (qr > 3 ? 3 : 0) * S_stride + col;
            const float* p4 = S_buf + (qr > 4 ? 4 : 0) * S_stride + col;
            const float* p5 = S_buf + (qr > 5 ? 5 : 0) * S_stride + col;
            for (int j = jb; j < je; ++j) {
                const float* vj = Vh + (size_t)j * 32;
                __m512 v0 = _mm512_loadu_ps(vj +  0);
                __m512 v1 = _mm512_loadu_ps(vj + 16);
                __m512 w;
                w = _mm512_set1_ps(p0[j]); o00 = _mm512_fmadd_ps(w, v0, o00); o01 = _mm512_fmadd_ps(w, v1, o01);
                w = _mm512_set1_ps(p1[j]); o10 = _mm512_fmadd_ps(w, v0, o10); o11 = _mm512_fmadd_ps(w, v1, o11);
                w = _mm512_set1_ps(p2[j]); o20 = _mm512_fmadd_ps(w, v0, o20); o21 = _mm512_fmadd_ps(w, v1, o21);
                w = _mm512_set1_ps(p3[j]); o30 = _mm512_fmadd_ps(w, v0, o30); o31 = _mm512_fmadd_ps(w, v1, o31);
                w = _mm512_set1_ps(p4[j]); o40 = _mm512_fmadd_ps(w, v0, o40); o41 = _mm512_fmadd_ps(w, v1, o41);
                w = _mm512_set1_ps(p5[j]); o50 = _mm512_fmadd_ps(w, v0, o50); o51 = _mm512_fmadd_ps(w, v1, o51);
            }
        };
        accum_seg32(V0, j0_beg, j0_end, col0);
        if (V1 && j1_end > 0) accum_seg32(V1, 0, j1_end, col1);

        auto store_row32 = [&](int r, __m512 a0, __m512 a1) {
            __m512 vis = _mm512_set1_ps(inv_sum[r]);
            float* dst = Out + (size_t)(q0 + r) * D_out + h_off;
            if (gate_base) {
                const float* g = gate_base + (size_t)(q0 + r) * gate_stride + h_off;
                auto sg = [&](int off, __m512 a) {
                    __m512 gv  = _mm512_loadu_ps(g + off);
                    __m512 sig = _mm512_div_ps(v_one, _mm512_add_ps(v_one, fast_exp_avx512(_mm512_mul_ps(gv, v_neg))));
                    _mm512_storeu_ps(dst + off, _mm512_mul_ps(_mm512_mul_ps(a, vis), sig));
                };
                sg(0, a0); sg(16, a1);
            } else {
                _mm512_storeu_ps(dst +  0, _mm512_mul_ps(a0, vis));
                _mm512_storeu_ps(dst + 16, _mm512_mul_ps(a1, vis));
            }
        };
        store_row32(0, o00, o01);
        if (qr > 1) store_row32(1, o10, o11);
        if (qr > 2) store_row32(2, o20, o21);
        if (qr > 3) store_row32(3, o30, o31);
        if (qr > 4) store_row32(4, o40, o41);
        if (qr > 5) store_row32(5, o50, o51);
    }
}

static void sdpa_f32_avx512(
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
        alignas(64) float S_stack[6 * 1024];
        LocalF32Buf S_heap;
        float* S_buf = (Sk_pad <= 1024) ? S_stack : S_heap.alloc((size_t)6 * Sk_pad);

        for (int task = t0; task < t1; ++task) {
            int h = task / n_qtask, qt = task % n_qtask;
            int qb_beg = qt * Q_TASK, qb_end = std::min(Sq, qb_beg + Q_TASK);
            int hk = h / gqa_rep;
            const float* Qh  = Q  + (size_t)h  * Sq * HD;
            const float* Kth = Kt + (size_t)hk * n_kb * HD * 16;
            const float* Vh  = V  + (size_t)hk * Sk * HD;

            for (int q0 = qb_beg; q0 < qb_end; q0 += 6) {
                int qr = std::min(6, qb_end - q0);
                int j_ub = (window_half > 0) ? std::max(0, q0 - window_half) : 0;
                int j_ue = (window_half > 0) ? std::min(Sk, q0 + qr - 1 + window_half + 1) : Sk;
                attn_qk_6x32_f32(Qh, q0, qr, HD, Kth, j_ub / 16, (j_ue + 15) / 16, S_buf, Sk_pad, 0);

                float inv_sum[6] = {};
                if (window_half > 0) {
                    for (int r = 0; r < qr; ++r) {
                        int i = q0 + r;
                        int jb = std::max(0, i - window_half), je = std::min(Sk, i + window_half + 1);
                        float* sr = S_buf + (size_t)r * Sk_pad;
                        for (int j = j_ub; j < jb; ++j) sr[j] = 0.0f;
                        inv_sum[r] = attn_exp_row_avx512(sr, jb, je);
                        for (int j = je; j < j_ue; ++j) sr[j] = 0.0f;
                    }
                } else {
                    for (int r = 0; r < qr; ++r) inv_sum[r] = attn_exp_row_avx512(S_buf + (size_t)r * Sk_pad, 0, Sk);
                }
                if (HD == 64) {
                    attn_pv_6row_branchless<64>(S_buf, Sk_pad, Vh, j_ub, j_ue, 0, nullptr, 0, 0, inv_sum, nullptr, 0, h * 64, Out, D_out, q0, qr);
                } else {
                    attn_pv_6row_branchless<32>(S_buf, Sk_pad, Vh, j_ub, j_ue, 0, nullptr, 0, 0, inv_sum, nullptr, 0, h * 32, Out, D_out, q0, qr);
                }
            }
        }
    });
}

// Fused ModernBERT QKV split + SIMD split-half RoPE + Kt_t16 pack (eliminates K buffer & 25 barriers!)
static void mb_qkv_rope_packk_avx512(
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
        alignas(64) float k_blk[16][64];
        const __m512 v_scale = _mm512_set1_ps(0.125f);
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

                    __m512 c0 = _mm512_loadu_ps(cs +  0), s0v = _mm512_loadu_ps(sn +  0);
                    __m512 c1 = _mm512_loadu_ps(cs + 16), s1v = _mm512_loadu_ps(sn + 16);

                    __m512 q0 = _mm512_loadu_ps(rq +  0), q2 = _mm512_loadu_ps(rq + 32);
                    __m512 q1 = _mm512_loadu_ps(rq + 16), q3 = _mm512_loadu_ps(rq + 48);
                    _mm512_storeu_ps(dq +  0, _mm512_fnmadd_ps(q2, s0v, _mm512_mul_ps(q0, c0)));
                    _mm512_storeu_ps(dq + 32, _mm512_fmadd_ps (q0, s0v, _mm512_mul_ps(q2, c0)));
                    _mm512_storeu_ps(dq + 16, _mm512_fnmadd_ps(q3, s1v, _mm512_mul_ps(q1, c1)));
                    _mm512_storeu_ps(dq + 48, _mm512_fmadd_ps (q1, s1v, _mm512_mul_ps(q3, c1)));

                    __m512 k0 = _mm512_loadu_ps(rk +  0), k2 = _mm512_loadu_ps(rk + 32);
                    __m512 k1 = _mm512_loadu_ps(rk + 16), k3 = _mm512_loadu_ps(rk + 48);
                    _mm512_store_ps(dk +  0, _mm512_mul_ps(_mm512_fnmadd_ps(k2, s0v, _mm512_mul_ps(k0, c0)), v_scale));
                    _mm512_store_ps(dk + 32, _mm512_mul_ps(_mm512_fmadd_ps (k0, s0v, _mm512_mul_ps(k2, c0)), v_scale));
                    _mm512_store_ps(dk + 16, _mm512_mul_ps(_mm512_fnmadd_ps(k3, s1v, _mm512_mul_ps(k1, c1)), v_scale));
                    _mm512_store_ps(dk + 48, _mm512_mul_ps(_mm512_fmadd_ps (k1, s1v, _mm512_mul_ps(k3, c1)), v_scale));

                    _mm512_storeu_ps(dv +  0, _mm512_loadu_ps(rv +  0));
                    _mm512_storeu_ps(dv + 16, _mm512_loadu_ps(rv + 16));
                    _mm512_storeu_ps(dv + 32, _mm512_loadu_ps(rv + 32));
                    _mm512_storeu_ps(dv + 48, _mm512_loadu_ps(rv + 48));
                }
                if (jn < 16) {
                    __m512 vz = _mm512_setzero_ps();
                    for (int j = jn; j < 16; ++j) {
                        _mm512_store_ps(k_blk[j] +  0, vz); _mm512_store_ps(k_blk[j] + 16, vz);
                        _mm512_store_ps(k_blk[j] + 32, vz); _mm512_store_ps(k_blk[j] + 48, vz);
                    }
                }
                for (int d = 0; d < HD; ++d) {
                    float* out = kdst + (size_t)d * 16;
                    for (int j = 0; j < 16; ++j) out[j] = k_blk[j][d];
                }
            }
        }
    });
}

static void dit_qkv_rope_packk_avx512(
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
        // L1-hot 4 KiB staging tile + in-register vectorized RoPE (ZERO Store-to-Load Forwarding stalls!)
        alignas(64) float k_blk[16][64];
        const __m512i idx_lo = _mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
        const __m512i idx_hi = _mm512_setr_epi32(8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15);
        for (int hh = h0; hh < h1; ++hh) {
            float* Qh  = Q           + (size_t)hh * S * HD;
            float* Kth = Kt_self_f32 + (size_t)hh * n_kb_s * HD * 16;
            float* Vh  = V_self      + (size_t)hh * S * HD;
            const float* qnw = q_norm + hh * HD;
            const float* knw = k_norm + hh * HD;
            const bool do_rope = (hh < (HEADS >> 1));
            __m512 qw0 = _mm512_loadu_ps(qnw +  0), qw1 = _mm512_loadu_ps(qnw + 16);
            __m512 qw2 = _mm512_loadu_ps(qnw + 32), qw3 = _mm512_loadu_ps(qnw + 48);
            __m512 kw0 = _mm512_loadu_ps(knw +  0), kw1 = _mm512_loadu_ps(knw + 16);
            __m512 kw2 = _mm512_loadu_ps(knw + 32), kw3 = _mm512_loadu_ps(knw + 48);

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

                    __m512 q0 = _mm512_loadu_ps(rq +  0), q1 = _mm512_loadu_ps(rq + 16);
                    __m512 q2 = _mm512_loadu_ps(rq + 32), q3 = _mm512_loadu_ps(rq + 48);
                    __m512 qss = _mm512_fmadd_ps(q0, q0, _mm512_fmadd_ps(q1, q1, _mm512_fmadd_ps(q2, q2, _mm512_mul_ps(q3, q3))));
                    __m512 qinv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(qss) * (1.0f / 64.0f) + 1e-5f));
                    q0 = _mm512_mul_ps(_mm512_mul_ps(q0, qinv), qw0);
                    q1 = _mm512_mul_ps(_mm512_mul_ps(q1, qinv), qw1);
                    q2 = _mm512_mul_ps(_mm512_mul_ps(q2, qinv), qw2);
                    q3 = _mm512_mul_ps(_mm512_mul_ps(q3, qinv), qw3);

                    __m512 k0 = _mm512_loadu_ps(rk +  0), k1 = _mm512_loadu_ps(rk + 16);
                    __m512 k2 = _mm512_loadu_ps(rk + 32), k3 = _mm512_loadu_ps(rk + 48);
                    __m512 kss = _mm512_fmadd_ps(k0, k0, _mm512_fmadd_ps(k1, k1, _mm512_fmadd_ps(k2, k2, _mm512_mul_ps(k3, k3))));
                    __m512 kinv = _mm512_set1_ps(0.125f / std::sqrt(_mm512_reduce_add_ps(kss) * (1.0f / 64.0f) + 1e-5f));
                    k0 = _mm512_mul_ps(_mm512_mul_ps(k0, kinv), kw0);
                    k1 = _mm512_mul_ps(_mm512_mul_ps(k1, kinv), kw1);
                    k2 = _mm512_mul_ps(_mm512_mul_ps(k2, kinv), kw2);
                    k3 = _mm512_mul_ps(_mm512_mul_ps(k3, kinv), kw3);

                    if (do_rope) {
                        const float* cp = rope_cos + (size_t)s * 32;
                        const float* sp = rope_sin + (size_t)s * 32;
                        __m512 c01 = _mm512_loadu_ps(cp +  0), s01 = _mm512_loadu_ps(sp +  0);
                        __m512 c23 = _mm512_loadu_ps(cp + 16), s23 = _mm512_loadu_ps(sp + 16);
                        auto rot16 = [](__m512 v, __m512 vc, __m512 vs) -> __m512 {
                            return _mm512_fmaddsub_ps(v, vc, _mm512_mul_ps(_mm512_permute_ps(v, 0xB1), vs));
                        };
                        __m512 vc, vs;
                        vc = _mm512_permutexvar_ps(idx_lo, c01); vs = _mm512_permutexvar_ps(idx_lo, s01); q0 = rot16(q0, vc, vs); k0 = rot16(k0, vc, vs);
                        vc = _mm512_permutexvar_ps(idx_hi, c01); vs = _mm512_permutexvar_ps(idx_hi, s01); q1 = rot16(q1, vc, vs); k1 = rot16(k1, vc, vs);
                        vc = _mm512_permutexvar_ps(idx_lo, c23); vs = _mm512_permutexvar_ps(idx_lo, s23); q2 = rot16(q2, vc, vs); k2 = rot16(k2, vc, vs);
                        vc = _mm512_permutexvar_ps(idx_hi, c23); vs = _mm512_permutexvar_ps(idx_hi, s23); q3 = rot16(q3, vc, vs); k3 = rot16(k3, vc, vs);
                    }

                    _mm512_storeu_ps(dq +  0, q0); _mm512_storeu_ps(dq + 16, q1);
                    _mm512_storeu_ps(dq + 32, q2); _mm512_storeu_ps(dq + 48, q3);
                    _mm512_store_ps (dk +  0, k0); _mm512_store_ps (dk + 16, k1);
                    _mm512_store_ps (dk + 32, k2); _mm512_store_ps (dk + 48, k3);

                    _mm512_storeu_ps(dv +  0, _mm512_loadu_ps(rv +  0));
                    _mm512_storeu_ps(dv + 16, _mm512_loadu_ps(rv + 16));
                    _mm512_storeu_ps(dv + 32, _mm512_loadu_ps(rv + 32));
                    _mm512_storeu_ps(dv + 48, _mm512_loadu_ps(rv + 48));
                }
                if (jn < 16) {
                    __m512 vz = _mm512_setzero_ps();
                    for (int j = jn; j < 16; ++j) {
                        _mm512_store_ps(k_blk[j] +  0, vz); _mm512_store_ps(k_blk[j] + 16, vz);
                        _mm512_store_ps(k_blk[j] + 32, vz); _mm512_store_ps(k_blk[j] + 48, vz);
                    }
                }
                // Contiguous 64-byte streaming stores (d outer, j=0..15 inner -> 0 partial-line RFOs!)
                for (int d = 0; d < HD; ++d) {
                    float* out = kdst + (size_t)d * 16;
                    for (int j = 0; j < 16; ++j) out[j] = k_blk[j][d];
                }
            }
        }
    });
}

static void sdpa_dit_zerocopy_gated_avx512(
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

    const int Q_TASK  = 30;
    const int n_qtask = (Sq + Q_TASK - 1) / Q_TASK;
    ops.pool.parallel_for(H * n_qtask, [&](int, int t0, int t1) {
        alignas(64) float S_stack[6 * 2048];
        LocalF32Buf S_heap;
        float* S_buf = (S_stride <= 2048) ? S_stack : S_heap.alloc((size_t)6 * S_stride);

        for (int task = t0; task < t1; ++task) {
            int h = task / n_qtask, qt = task % n_qtask;
            int qb_beg = qt * Q_TASK, qb_end = std::min(Sq, qb_beg + Q_TASK);

            const float* Qh  = Q           + (size_t)h * Sq * HD;
            const float* Kts = Kt_self_f32 + (size_t)h * n_kb_s * HD * 16;
            const float* Vs  = V_self      + (size_t)h * Sq * HD;
            const float* Ktc = Kt_ctx_f32 ? (Kt_ctx_f32 + (size_t)h * n_kb_c * HD * 16) : nullptr;
            const float* Vc  = V_ctx      ? (V_ctx      + (size_t)h * Sk_ctx * HD) : nullptr;

            for (int q0 = qb_beg; q0 < qb_end; q0 += 6) {
                int qr = std::min(6, qb_end - q0);
                attn_qk_6x32_f32(Qh, q0, qr, HD, Kts, 0, n_kb_s, S_buf, S_stride, 0);
                if (Sk_ctx > 0) attn_qk_6x32_f32(Qh, q0, qr, HD, Ktc, 0, n_kb_c, S_buf, S_stride, Sq_pad);

                float inv_sum[6] = {};
                for (int r = 0; r < qr; ++r) {
                    float* sr = S_buf + (size_t)r * S_stride;
                    __m512 vmax = _mm512_set1_ps(-1e30f);
                    int j = 0;
                    for (; j + 15 < Sq; j += 16) vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(sr + j));
                    float mx = _mm512_reduce_max_ps(vmax);
                    for (; j < Sq; ++j) if (sr[j] > mx) mx = sr[j];
                    if (Sk_ctx > 0) {
                        __m512 vmax2 = _mm512_set1_ps(mx);
                        int k = 0;
                        for (; k + 15 < Sk_ctx; k += 16) vmax2 = _mm512_max_ps(vmax2, _mm512_loadu_ps(sr + Sq_pad + k));
                        mx = _mm512_reduce_max_ps(vmax2);
                        for (; k < Sk_ctx; ++k) if (sr[Sq_pad + k] > mx) mx = sr[Sq_pad + k];
                    }
                    __m512 vmx = _mm512_set1_ps(mx);
                    __m512 vsum = _mm512_setzero_ps();
                    j = 0;
                    for (; j + 15 < Sq; j += 16) {
                        __m512 p = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + j), vmx));
                        _mm512_storeu_ps(sr + j, p);
                        vsum = _mm512_add_ps(vsum, p);
                    }
                    float sum = _mm512_reduce_add_ps(vsum);
                    for (; j < Sq; ++j) { float p = std::exp(sr[j] - mx); sr[j] = p; sum += p; }
                    if (Sk_ctx > 0) {
                        __m512 vsum2 = _mm512_setzero_ps();
                        int k = 0;
                        for (; k + 15 < Sk_ctx; k += 16) {
                            __m512 p = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + Sq_pad + k), vmx));
                            _mm512_storeu_ps(sr + Sq_pad + k, p);
                            vsum2 = _mm512_add_ps(vsum2, p);
                        }
                        sum += _mm512_reduce_add_ps(vsum2);
                        for (; k < Sk_ctx; ++k) { float p = std::exp(sr[Sq_pad + k] - mx); sr[Sq_pad + k] = p; sum += p; }
                    }
                    inv_sum[r] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                }

                attn_pv_6row_branchless<64>(
                    S_buf, S_stride, Vs, 0, Sq, 0, Vc, Sk_ctx, Sq_pad,
                    inv_sum, qkvg + 3 * D_out, 4 * D_out, h * 64, Out, D_out, q0, qr);
            }
        }
    });
}

// ============================================================================
// 6. DiT Fused AdaLN & LFM Fast-Decoder AVX-512 Loops
// ============================================================================
static void dit_apply_adaln_avx512(
        ThreadPool& pool, const float* src, const float* shift, const float* scale,
        float* dst, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        const __m512 v_one = _mm512_set1_ps(1.0f);
        for (int s = s0; s < s1; ++s) {
            const float* xr = src + (size_t)s * DIM;
            float* yr = dst + (size_t)s * DIM;
            __m512 ss = _mm512_setzero_ps();
            for (int d = 0; d < DIM; d += 16) { __m512 v = _mm512_loadu_ps(xr + d); ss = _mm512_fmadd_ps(v, v, ss); }
            float inv = 1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * (1.0f / (float)DIM) + 1e-5f);
            __m512 vinv = _mm512_set1_ps(inv);
            for (int d = 0; d < DIM; d += 16) {
                __m512 nrm = _mm512_mul_ps(_mm512_loadu_ps(xr + d), vinv);
                __m512 sc  = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + d));
                _mm512_storeu_ps(yr + d, _mm512_fmadd_ps(nrm, sc, _mm512_loadu_ps(shift + d)));
            }
        }
    });
}

static void dit_fused_res_next_adaln_avx512(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, float* h, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        const __m512 v_one = _mm512_set1_ps(1.0f);
        for (int s = s0; s < s1; ++s) {
            float* xr       = x   + (size_t)s * DIM;
            const float* sr = sub + (size_t)s * DIM;
            float* yr       = h   + (size_t)s * DIM;
            __m512 ss = _mm512_setzero_ps();
            for (int d = 0; d < DIM; d += 16) {
                __m512 v = _mm512_fmadd_ps(_mm512_loadu_ps(gate + d), _mm512_loadu_ps(sr + d), _mm512_loadu_ps(xr + d));
                _mm512_storeu_ps(xr + d, v);
                ss = _mm512_fmadd_ps(v, v, ss);
            }
            float inv = 1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * (1.0f / (float)DIM) + 1e-5f);
            __m512 vinv = _mm512_set1_ps(inv);
            for (int d = 0; d < DIM; d += 16) {
                __m512 nrm = _mm512_mul_ps(_mm512_loadu_ps(xr + d), vinv);
                __m512 sc  = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + d));
                _mm512_storeu_ps(yr + d, _mm512_fmadd_ps(nrm, sc, _mm512_loadu_ps(shift + d)));
            }
        }
    });
}

static void dit_fused_res_out_norm_avx512(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* nw, float* h, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            float* xr       = x   + (size_t)s * DIM;
            const float* sr = sub + (size_t)s * DIM;
            float* yr       = h   + (size_t)s * DIM;
            __m512 ss = _mm512_setzero_ps();
            for (int d = 0; d < DIM; d += 16) {
                __m512 v = _mm512_fmadd_ps(_mm512_loadu_ps(gate + d), _mm512_loadu_ps(sr + d), _mm512_loadu_ps(xr + d));
                _mm512_storeu_ps(xr + d, v);
                ss = _mm512_fmadd_ps(v, v, ss);
            }
            float inv = 1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * (1.0f / (float)DIM) + 1e-5f);
            __m512 vinv = _mm512_set1_ps(inv);
            for (int d = 0; d < DIM; d += 16) {
                _mm512_storeu_ps(yr + d, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xr + d), vinv), _mm512_loadu_ps(nw + d)));
            }
        }
    });
}

// Fused AdaLN (+ optional Gated Residual) + pack_a_bf16 / pack_a_u8_g80 per 8-row block!
// Eliminates intermediate h buffer writes/reads (~192 MiB/utterance) & 96 ThreadPool barriers!
template <bool HasRes>
static void dit_adaln_pack_bf16_impl_avx512(
        ThreadPool& pool, float* __restrict__ x, const float* __restrict__ sub, const float* __restrict__ gate,
        const float* __restrict__ shift, const float* __restrict__ scale,
        uint32_t* __restrict__ dst_ap, int S, int DIM) {
    const int M_blocks = (S + 7) / 8;
    const int K_pairs  = (DIM + 1) >> 1;
    pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
        const __m512 v_one = _mm512_set1_ps(1.0f);
        alignas(64) uint32_t row_tmp[8][16];
        for (int mb = b0; mb < b1; ++mb) {
            const int m0 = mb * 8, mr = std::min(8, S - m0);
            float inv[8] = {};
            for (int r = 0; r < mr; ++r) {
                float* xr = x + (size_t)(m0 + r) * DIM;
                __m512 ss = _mm512_setzero_ps();
                int d = 0;
                if constexpr (HasRes) {
                    const float* sr = sub + (size_t)(m0 + r) * DIM;
                    for (; d + 15 < DIM; d += 16) {
                        __m512 v = _mm512_fmadd_ps(_mm512_loadu_ps(gate + d), _mm512_loadu_ps(sr + d), _mm512_loadu_ps(xr + d));
                        _mm512_storeu_ps(xr + d, v);
                        ss = _mm512_fmadd_ps(v, v, ss);
                    }
                    float ssum = _mm512_reduce_add_ps(ss);
                    for (; d < DIM; ++d) { float v = xr[d] + gate[d] * sr[d]; xr[d] = v; ssum += v * v; }
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                } else {
                    for (; d + 15 < DIM; d += 16) {
                        __m512 v = _mm512_loadu_ps(xr + d);
                        ss = _mm512_fmadd_ps(v, v, ss);
                    }
                    float ssum = _mm512_reduce_add_ps(ss);
                    for (; d < DIM; ++d) ssum += xr[d] * xr[d];
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                }
            }
            uint32_t* dst_panel = dst_ap + (size_t)mb * K_pairs * 8;
            int kp = 0;
            for (; kp + 15 < K_pairs && (kp * 2 + 31) < DIM; kp += 16) {
                int k = kp * 2;
                __m512 sc0 = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + k));
                __m512 sh0 = _mm512_loadu_ps(shift + k);
                __m512 sc1 = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + k + 16));
                __m512 sh1 = _mm512_loadu_ps(shift + k + 16);
                for (int r = 0; r < mr; ++r) {
                    const float* xr = x + (size_t)(m0 + r) * DIM + k;
                    __m512 vinv = _mm512_set1_ps(inv[r]);
                    __m512 lo = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(xr +  0), vinv), sc0, sh0);
                    __m512 hi = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(xr + 16), vinv), sc1, sh1);
#if IRD_HAS_AVX512_BF16
                    _mm512_store_si512(row_tmp[r], (__m512i)_mm512_cvtne2ps_pbh(hi, lo));
#else
                    _mm512_store_si512(row_tmp[r], cvt2ps_bf16_emul(hi, lo));
#endif
                }
                for (int r = mr; r < 8; ++r) _mm512_store_si512(row_tmp[r], _mm512_setzero_si512());
                for (int j = 0; j < 16; ++j) {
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
static void dit_adaln_pack_g80_impl_avx512(
        ThreadPool& pool, float* __restrict__ x, const float* __restrict__ sub, const float* __restrict__ gate,
        const float* __restrict__ shift, const float* __restrict__ scale,
        uint32_t* __restrict__ dst_ap, float* __restrict__ dst_scale_g,
        int S, int DIM, int n_groups) {
    const int M_blocks = (S + 7) / 8;
    const int K_quads  = n_groups * 20;
    pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
        const __m512  v_one = _mm512_set1_ps(1.0f);
        const __m512i v_abs = _mm512_set1_epi32(0x7FFFFFFF);
        const __m512  v_min = _mm512_set1_ps(-127.0f);
        const __m512  v_max = _mm512_set1_ps(127.0f);
        const __m512i v_128 = _mm512_set1_epi32(128);
        alignas(64) uint32_t row_tmp[8][20];
        for (int mb = b0; mb < b1; ++mb) {
            const int m0 = mb * 8, mr = std::min(8, S - m0);
            float inv[8] = {};
            for (int r = 0; r < mr; ++r) {
                float* xr = x + (size_t)(m0 + r) * DIM;
                __m512 ss = _mm512_setzero_ps();
                int d = 0;
                if constexpr (HasRes) {
                    const float* sr = sub + (size_t)(m0 + r) * DIM;
                    for (; d + 15 < DIM; d += 16) {
                        __m512 v = _mm512_fmadd_ps(_mm512_loadu_ps(gate + d), _mm512_loadu_ps(sr + d), _mm512_loadu_ps(xr + d));
                        _mm512_storeu_ps(xr + d, v);
                        ss = _mm512_fmadd_ps(v, v, ss);
                    }
                    float ssum = _mm512_reduce_add_ps(ss);
                    for (; d < DIM; ++d) { float v = xr[d] + gate[d] * sr[d]; xr[d] = v; ssum += v * v; }
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                } else {
                    for (; d + 15 < DIM; d += 16) {
                        __m512 v = _mm512_loadu_ps(xr + d);
                        ss = _mm512_fmadd_ps(v, v, ss);
                    }
                    float ssum = _mm512_reduce_add_ps(ss);
                    for (; d < DIM; ++d) ssum += xr[d] * xr[d];
                    inv[r] = 1.0f / std::sqrt(ssum * (1.0f / (float)DIM) + 1e-5f);
                }
            }
            uint32_t* dst_panel = dst_ap + (size_t)mb * K_quads * 8;
            for (int g = 0; g < n_groups; ++g) {
                const int k_beg = g * 80;
                const int k_len = std::min(80, DIM - k_beg);
                if (k_len == 80) {
                    __m512 sc0 = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + k_beg +  0));
                    __m512 sc1 = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + k_beg + 16));
                    __m512 sc2 = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + k_beg + 32));
                    __m512 sc3 = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + k_beg + 48));
                    __m512 sc4 = _mm512_add_ps(v_one, _mm512_loadu_ps(scale + k_beg + 64));
                    __m512 sh0 = _mm512_loadu_ps(shift + k_beg +  0);
                    __m512 sh1 = _mm512_loadu_ps(shift + k_beg + 16);
                    __m512 sh2 = _mm512_loadu_ps(shift + k_beg + 32);
                    __m512 sh3 = _mm512_loadu_ps(shift + k_beg + 48);
                    __m512 sh4 = _mm512_loadu_ps(shift + k_beg + 64);
                    for (int r = 0; r < mr; ++r) {
                        const float* src = x + (size_t)(m0 + r) * DIM + k_beg;
                        __m512 vinv = _mm512_set1_ps(inv[r]);
                        __m512 v0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(src +  0), vinv), sc0, sh0);
                        __m512 v1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(src + 16), vinv), sc1, sh1);
                        __m512 v2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(src + 32), vinv), sc2, sh2);
                        __m512 v3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(src + 48), vinv), sc3, sh3);
                        __m512 v4 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(src + 64), vinv), sc4, sh4);
                        __m512 vm = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), v_abs));
                        vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), v_abs)));
                        vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v2), v_abs)));
                        vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v3), v_abs)));
                        vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v4), v_abs)));
                        float amax = _mm512_reduce_max_ps(vm);
                        float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
                        dst_scale_g[(size_t)(m0 + r) * n_groups + g] = sc;
                        __m512 vis = _mm512_set1_ps(1.0f / sc);
                        uint32_t* rt = row_tmp[r];
                        _mm_store_si128(reinterpret_cast<__m128i*>(rt +  0), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v0, vis)))), v_128)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(rt +  4), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v1, vis)))), v_128)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(rt +  8), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v2, vis)))), v_128)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(rt + 12), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v3, vis)))), v_128)));
                        _mm_store_si128(reinterpret_cast<__m128i*>(rt + 16), _mm512_cvtusepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(v_max, _mm512_max_ps(v_min, _mm512_mul_ps(v4, vis)))), v_128)));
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
                    float htmp[80];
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

static void dit_adaln_pack_bf16_avx512(
        ThreadPool& pool, const float* x, const float* shift, const float* scale,
        uint32_t* dst_ap, int S, int DIM) {
    dit_adaln_pack_bf16_impl_avx512<false>(pool, const_cast<float*>(x), nullptr, nullptr, shift, scale, dst_ap, S, DIM);
}

static void dit_adaln_pack_g80_avx512(
        ThreadPool& pool, const float* x, const float* shift, const float* scale,
        uint32_t* dst_ap, float* dst_scale_g, int S, int DIM, int n_groups) {
    dit_adaln_pack_g80_impl_avx512<false>(pool, const_cast<float*>(x), nullptr, nullptr, shift, scale, dst_ap, dst_scale_g, S, DIM, n_groups);
}

static void dit_res_adaln_pack_bf16_avx512(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, uint32_t* dst_ap, int S, int DIM) {
    dit_adaln_pack_bf16_impl_avx512<true>(pool, x, sub, gate, shift, scale, dst_ap, S, DIM);
}

static void dit_res_adaln_pack_g80_avx512(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, uint32_t* dst_ap, float* dst_scale_g,
        int S, int DIM, int n_groups) {
    dit_adaln_pack_g80_impl_avx512<true>(pool, x, sub, gate, shift, scale, dst_ap, dst_scale_g, S, DIM, n_groups);
}

static void lfm_add_post_norm_avx512(
        ThreadPool& pool, const float* __restrict__ src, const float* __restrict__ nw,
        float* __restrict__ dst, int T, int DIM) {
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* sr = src + (size_t)t * DIM;
            float*       xr = dst + (size_t)t * DIM;
            __m512 ss = _mm512_setzero_ps();
            int d = 0;
            for (; d + 15 < DIM; d += 16) {
                __m512 v = _mm512_loadu_ps(sr + d);
                ss = _mm512_fmadd_ps(v, v, ss);
            }
            float s = _mm512_reduce_add_ps(ss);
            for (; d < DIM; ++d) s += sr[d] * sr[d];
            float inv = 1.0f / std::sqrt(s / (float)DIM + 1e-5f);
            __m512 vinv = _mm512_set1_ps(inv);
            d = 0;
            for (; d + 15 < DIM; d += 16) {
                __m512 nrm = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(sr + d), vinv), _mm512_loadu_ps(nw + d));
                _mm512_storeu_ps(xr + d, _mm512_add_ps(_mm512_loadu_ps(xr + d), nrm));
            }
            for (; d < DIM; ++d) xr[d] += sr[d] * inv * nw[d];
        }
    });
}

static void lfm_shortconv_dw7_avx512(
        ThreadPool& pool, const float* bch, const float* dw, float* bh, float* cv, int T, int DIM) {
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* rb = bch + (size_t)t * (3 * DIM);
            const float* rh = rb + 2 * DIM;
            float* dst = bh + (size_t)t * DIM;
            for (int d = 0; d < DIM; d += 16)
                _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(rb + d), _mm512_loadu_ps(rh + d)));
        }
    });
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* rc = bch + (size_t)t * (3 * DIM) + DIM;
            float* dst = cv + (size_t)t * DIM;
            for (int d = 0; d < DIM; d += 16) {
                __m512 acc = _mm512_setzero_ps();
                for (int k = 0; k < 7; ++k) {
                    int ts = t + k - 3;
                    if (ts >= 0 && ts < T) {
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(bh + (size_t)ts * DIM + d),
                                              _mm512_loadu_ps(dw + (size_t)k * DIM + d), acc);
                    }
                }
                _mm512_storeu_ps(dst + d, _mm512_mul_ps(acc, _mm512_loadu_ps(rc + d)));
            }
        }
    });
}

static void lfm_ola_accum_avx512(
        const float* frames, const float* hann_sq, float* ola, float* env, int T, int HOP, int N_FFT) {
    for (int t = 0; t < T; ++t) {
        const float* fr = frames + (size_t)t * N_FFT;
        float* oa = ola + (size_t)t * HOP;
        float* ev = env + (size_t)t * HOP;
        for (int n = 0; n < N_FFT; n += 16) {
            _mm512_storeu_ps(oa + n, _mm512_add_ps(_mm512_loadu_ps(oa + n), _mm512_loadu_ps(fr + n)));
            _mm512_storeu_ps(ev + n, _mm512_add_ps(_mm512_loadu_ps(ev + n), _mm512_loadu_ps(hann_sq + n)));
        }
    }
}

// 100% FP32 Exact (<1 ULP) AVX-512 Snake1d using Cody-Waite 72-bit pi/2 reduction + sin^2(r)/cos^2(r) identity!
static void snake1d_avx512(
        ThreadPool& pool, const float* __restrict__ in, const float* __restrict__ alpha,
        const float* __restrict__ inv_alpha, float* __restrict__ out, int T, int C) {
    const __m512 v_inv_pio2 = _mm512_set1_ps(0.63661977236758134308f);
    const __m512 v_pio2_1   = _mm512_set1_ps(1.5707962512969970703125f);
    const __m512 v_pio2_2   = _mm512_set1_ps(7.54978941586159635335e-8f);
    const __m512 v_pio2_3   = _mm512_set1_ps(5.39030252995776476554e-15f);
    const __m512 v_one      = _mm512_set1_ps(1.0f);
    const __m512 v_s3       = _mm512_set1_ps(-1.6666666666666666e-1f);
    const __m512 v_s5       = _mm512_set1_ps( 8.3333333333333332e-3f);
    const __m512 v_s7       = _mm512_set1_ps(-1.9841269841269841e-4f);
    const __m512 v_s9       = _mm512_set1_ps( 2.7557319223985893e-6f);
    const __m512i v_i1      = _mm512_set1_epi32(1);

    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* xr = in  + (size_t)t * C;
            float*       yr = out + (size_t)t * C;
            int c = 0;
            for (; c + 15 < C; c += 16) {
                __m512 x  = _mm512_loadu_ps(xr + c);
                __m512 a  = _mm512_loadu_ps(alpha + c);
                __m512 ia = _mm512_loadu_ps(inv_alpha + c);
                __m512 u  = _mm512_mul_ps(x, a);
                __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(u, v_inv_pio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m512i ki = _mm512_cvtps_epi32(kf);
                __m512 r  = _mm512_fnmadd_ps(kf, v_pio2_1, u);
                r         = _mm512_fnmadd_ps(kf, v_pio2_2, r);
                r         = _mm512_fnmadd_ps(kf, v_pio2_3, r);
                __m512 r2 = _mm512_mul_ps(r, r);
                __m512 p  = _mm512_fmadd_ps(v_s9, r2, v_s7);
                p = _mm512_fmadd_ps(p, r2, v_s5);
                p = _mm512_fmadd_ps(p, r2, v_s3);
                __m512 sr = _mm512_fmadd_ps(_mm512_mul_ps(r, r2), p, r);
                __m512 s2 = _mm512_mul_ps(sr, sr);
                __mmask16 odd = _mm512_test_epi32_mask(ki, v_i1);
                s2 = _mm512_mask_sub_ps(s2, odd, v_one, s2);
                _mm512_storeu_ps(yr + c, _mm512_fmadd_ps(s2, ia, x));
            }
            for (; c < C; ++c) {
                float s = std::sin(xr[c] * alpha[c]);
                yr[c] = xr[c] + s * s * inv_alpha[c];
            }
        }
    });
}

} // anonymous namespace

const KernelTable* IRD_AVX512_GETTER_NAME() {
    static const KernelTable tbl = {
#if IRD_HAS_AVX512_BF16
        "AVX512_FULL",
#else
        "AVX512_VNNI",
#endif
        pack_a_bf16_block8_avx512,
        pack_a_u8_block8_avx512,
        pack_a_u8_g80_block8_avx512,
        gemm_bf16_pack16_avx512,
        gemm_i8_pack16_avx512,
        gemm_i8_g80_pack16_avx512,
        gemm_bf16_w13_swiglu_avx512,
        gemm_i8_w13_swiglu_avx512,
        gemm_i8_g80_w13_swiglu_avx512,
        gemm_f32_pack16_direct_avx512,
        gemm_f32_raw_rows_avx512,
        rmsnorm_row_avx512,
        layernorm_nobias_row_avx512,
        swiglu_fused_rows_avx512,
        geglu_erf_rows_avx512,
        sdpa_f32_avx512,
        mb_qkv_rope_packk_avx512,
        dit_qkv_rope_packk_avx512,
        sdpa_dit_zerocopy_gated_avx512,
        dit_apply_adaln_avx512,
        dit_fused_res_next_adaln_avx512,
        dit_fused_res_out_norm_avx512,
        dit_adaln_pack_bf16_avx512,
        dit_adaln_pack_g80_avx512,
        dit_res_adaln_pack_bf16_avx512,
        dit_res_adaln_pack_g80_avx512,
        lfm_add_post_norm_avx512,
        lfm_shortconv_dw7_avx512,
        lfm_ola_accum_avx512,
        snake1d_avx512,
    };
    return &tbl;
}

} // namespace ird_cpu
