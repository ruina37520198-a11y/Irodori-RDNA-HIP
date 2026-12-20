// ============================================================================
// Portable Scalar x86-64 Baseline Kernels (ZERO AVX/AVX2/AVX-512 instructions!)
//   Compiled with -march=x86-64: runs on 100% of 64-bit x86 CPUs & VMs!
// ============================================================================

#include "ird_cpu_ops.hpp"

namespace ird_cpu {
namespace {

static void pack_a_bf16_block8_scalar(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel,
        int m0, int M, int K, int K_pairs) {
    const int mr = std::min(8, M - m0);
    for (int kp = 0; kp < K_pairs; ++kp) {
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

static void pack_a_u8_block8_scalar(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel, float* __restrict__ x_scale,
        int m0, int M, int K, int K_quads) {
    const int mr = std::min(8, M - m0);
    float inv_sc[8] = {};
    for (int r = 0; r < mr; ++r) {
        const float* src = X + (size_t)(m0 + r) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::abs(src[k]));
        float sc = std::max(amax, 1e-8f) * (1.0f / 127.0f);
        x_scale[m0 + r] = sc;
        inv_sc[r] = 1.0f / sc;
    }
    for (int r = mr; r < 8; ++r) x_scale[m0 + r] = 0.0f;
    for (int kq = 0; kq < K_quads; ++kq) {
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

static void pack_a_u8_g80_block8_scalar(
        const float* __restrict__ X, uint32_t* __restrict__ dst_panel, float* __restrict__ x_scale_g,
        int m0, int M, int K, int n_groups) {
    const int mr = std::min(8, M - m0);
    for (int g = 0; g < n_groups; ++g) {
        const int k_beg = g * 80;
        const int k_end = std::min(K, k_beg + 80);
        float inv_sc[8] = {};
        for (int r = 0; r < mr; ++r) {
            const float* src = X + (size_t)(m0 + r) * K;
            float amax = 0.0f;
            for (int k = k_beg; k < k_end; ++k) amax = std::max(amax, std::abs(src[k]));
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

static void gemm_bf16_pack16_scalar(
        const uint32_t* __restrict__ Ap, const uint16_t* __restrict__ W,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int K_pairs, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K_pairs * 32;
    const size_t ap_stride    = (size_t)K_pairs * 8;
    for (int s = s_beg; s < s_end; ++s) {
        const uint16_t* wp = W + (size_t)s * strip_stride;
        const int n0 = s * 16;
        const int nr = std::min(16, N - n0);
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            float acc[8][16] = {};
            for (int kp = 0; kp < K_pairs; ++kp) {
                const uint16_t* wk = wp + (size_t)kp * 32;
                const uint32_t* a  = ap + (size_t)kp * 8;
                float b0[16], b1[16];
                for (int j = 0; j < nr; ++j) {
                    b0[j] = bf16_to_f32(wk[j * 2 + 0]);
                    b1[j] = bf16_to_f32(wk[j * 2 + 1]);
                }
                for (int r = 0; r < mr; ++r) {
                    float a0 = bf16_to_f32((uint16_t)(a[r] & 0xFFFFu));
                    float a1 = bf16_to_f32((uint16_t)(a[r] >> 16));
                    for (int j = 0; j < nr; ++j) acc[r][j] += a0 * b0[j] + a1 * b1[j];
                }
            }
            for (int r = 0; r < mr; ++r) {
                float* ym = Y + (size_t)(m0 + r) * N + n0;
                for (int j = 0; j < nr; ++j) {
                    float val = acc[r][j] + (bias ? bias[n0 + j] : 0.0f);
                    ym[j] = (beta == 0.0f) ? val : (ym[j] * beta + val);
                }
            }
        }
    }
}

static void gemm_i8_pack16_scalar(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale, const int32_t* __restrict__ w_rowsum,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int K_quads, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    (void)w_rowsum;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    for (int s = s_beg; s < s_end; ++s) {
        const int8_t* wp = W + (size_t)s * strip_stride;
        const int n0 = s * 16;
        const int nr = std::min(16, N - n0);
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            int32_t acc[8][16] = {};
            for (int kq = 0; kq < K_quads; ++kq) {
                const int8_t* wk  = wp + (size_t)kq * 64;
                const uint32_t* a = ap + (size_t)kq * 8;
                for (int r = 0; r < mr; ++r) {
                    int32_t a0 = (int32_t)((a[r] >>  0) & 0xFFu) - 128;
                    int32_t a1 = (int32_t)((a[r] >>  8) & 0xFFu) - 128;
                    int32_t a2 = (int32_t)((a[r] >> 16) & 0xFFu) - 128;
                    int32_t a3 = (int32_t)((a[r] >> 24) & 0xFFu) - 128;
                    for (int j = 0; j < nr; ++j) {
                        const int8_t* wj = wk + j * 4;
                        acc[r][j] += a0 * wj[0] + a1 * wj[1] + a2 * wj[2] + a3 * wj[3];
                    }
                }
            }
            for (int r = 0; r < mr; ++r) {
                float xs = x_scale[m0 + r];
                float* ym = Y + (size_t)(m0 + r) * N + n0;
                for (int j = 0; j < nr; ++j) {
                    float val = (float)acc[r][j] * (xs * w_scale[n0 + j]) + (bias ? bias[n0 + j] : 0.0f);
                    ym[j] = (beta == 0.0f) ? val : (ym[j] * beta + val);
                }
            }
        }
    }
}

static void gemm_i8_g80_pack16_scalar(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale_g,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale_g, const int32_t* __restrict__ w_rowsum_g,
        const float* __restrict__ bias, float* __restrict__ Y,
        int M, int N, int n_groups, int mb_beg, int mb_end, int s_beg, int s_end, float beta) {
    (void)w_rowsum_g;
    const int K_quads = n_groups * 20;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    const size_t sc_stride    = (size_t)n_groups * 16;
    for (int s = s_beg; s < s_end; ++s) {
        const int8_t* wp   = W + (size_t)s * strip_stride;
        const float*  ws_b = w_scale_g + (size_t)s * sc_stride;
        const int n0 = s * 16;
        const int nr = std::min(16, N - n0);
        for (int mb = mb_beg; mb < mb_end; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            float facc[8][16] = {};
            for (int g = 0; g < n_groups; ++g) {
                int32_t acc[8][16] = {};
                const int kq0 = g * 20;
                for (int qg = 0; qg < 20; ++qg) {
                    const int kq = kq0 + qg;
                    const int8_t* wk  = wp + (size_t)kq * 64;
                    const uint32_t* a = ap + (size_t)kq * 8;
                    for (int r = 0; r < mr; ++r) {
                        int32_t a0 = (int32_t)((a[r] >>  0) & 0xFFu) - 128;
                        int32_t a1 = (int32_t)((a[r] >>  8) & 0xFFu) - 128;
                        int32_t a2 = (int32_t)((a[r] >> 16) & 0xFFu) - 128;
                        int32_t a3 = (int32_t)((a[r] >> 24) & 0xFFu) - 128;
                        for (int j = 0; j < nr; ++j) {
                            const int8_t* wj = wk + j * 4;
                            acc[r][j] += a0 * wj[0] + a1 * wj[1] + a2 * wj[2] + a3 * wj[3];
                        }
                    }
                }
                const float* ws = ws_b + (size_t)g * 16;
                for (int r = 0; r < mr; ++r) {
                    float xs = x_scale_g[(size_t)(m0 + r) * n_groups + g];
                    for (int j = 0; j < nr; ++j) facc[r][j] += (float)acc[r][j] * (xs * ws[j]);
                }
            }
            for (int r = 0; r < mr; ++r) {
                float* ym = Y + (size_t)(m0 + r) * N + n0;
                for (int j = 0; j < nr; ++j) {
                    float val = facc[r][j] + (bias ? bias[n0 + j] : 0.0f);
                    ym[j] = (beta == 0.0f) ? val : (ym[j] * beta + val);
                }
            }
        }
    }
}

static void gemm_bf16_w13_swiglu_scalar(
        const uint32_t* __restrict__ Ap, const uint16_t* __restrict__ W,
        float* __restrict__ Swi, int M, int FF, int K_pairs, int s_beg, int s_end) {
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const size_t strip_stride = (size_t)K_pairs * 32;
    const size_t ap_stride    = (size_t)K_pairs * 8;
    for (int s = s_beg; s < s_end; ++s) {
        const uint16_t* wp1 = W + (size_t)s * strip_stride;
        const uint16_t* wp3 = W + (size_t)(s + n_ff_strips) * strip_stride;
        const int n0 = s * 16;
        for (int mb = 0; mb < M_blocks; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            float a_acc[8][16] = {}, b_acc[8][16] = {};
            for (int kp = 0; kp < K_pairs; ++kp) {
                const uint16_t* w1 = wp1 + (size_t)kp * 32;
                const uint16_t* w3 = wp3 + (size_t)kp * 32;
                const uint32_t* x  = ap  + (size_t)kp * 8;
                for (int r = 0; r < mr; ++r) {
                    float x0 = bf16_to_f32((uint16_t)(x[r] & 0xFFFFu));
                    float x1 = bf16_to_f32((uint16_t)(x[r] >> 16));
                    for (int j = 0; j < 16; ++j) {
                        a_acc[r][j] += x0 * bf16_to_f32(w1[j*2]) + x1 * bf16_to_f32(w1[j*2+1]);
                        b_acc[r][j] += x0 * bf16_to_f32(w3[j*2]) + x1 * bf16_to_f32(w3[j*2+1]);
                    }
                }
            }
            for (int r = 0; r < mr; ++r) {
                float* ym = Swi + (size_t)(m0 + r) * FF + n0;
                for (int j = 0; j < 16; ++j) {
                    float va = a_acc[r][j];
                    ym[j] = (va / (1.0f + std::exp(-va))) * b_acc[r][j];
                }
            }
        }
    }
}

static void gemm_i8_w13_swiglu_scalar(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale, const int32_t* __restrict__ w_rowsum,
        float* __restrict__ Swi, int M, int FF, int K_quads, int s_beg, int s_end) {
    (void)w_rowsum;
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    for (int s = s_beg; s < s_end; ++s) {
        const int8_t* wp1 = W + (size_t)s * strip_stride;
        const int8_t* wp3 = W + (size_t)(s + n_ff_strips) * strip_stride;
        const int n0 = s * 16, n3 = n0 + FF;
        for (int mb = 0; mb < M_blocks; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            int32_t a_acc[8][16] = {}, b_acc[8][16] = {};
            for (int kq = 0; kq < K_quads; ++kq) {
                const int8_t* w1 = wp1 + (size_t)kq * 64;
                const int8_t* w3 = wp3 + (size_t)kq * 64;
                const uint32_t* x = ap + (size_t)kq * 8;
                for (int r = 0; r < mr; ++r) {
                    int32_t x0 = (int32_t)((x[r] >>  0) & 0xFFu) - 128;
                    int32_t x1 = (int32_t)((x[r] >>  8) & 0xFFu) - 128;
                    int32_t x2 = (int32_t)((x[r] >> 16) & 0xFFu) - 128;
                    int32_t x3 = (int32_t)((x[r] >> 24) & 0xFFu) - 128;
                    for (int j = 0; j < 16; ++j) {
                        const int8_t* p1 = w1 + j * 4;
                        const int8_t* p3 = w3 + j * 4;
                        a_acc[r][j] += x0 * p1[0] + x1 * p1[1] + x2 * p1[2] + x3 * p1[3];
                        b_acc[r][j] += x0 * p3[0] + x1 * p3[1] + x2 * p3[2] + x3 * p3[3];
                    }
                }
            }
            for (int r = 0; r < mr; ++r) {
                float xs = x_scale[m0 + r];
                float* ym = Swi + (size_t)(m0 + r) * FF + n0;
                for (int j = 0; j < 16; ++j) {
                    float f1 = (float)a_acc[r][j] * (xs * w_scale[n0 + j]);
                    float f3 = (float)b_acc[r][j] * (xs * w_scale[n3 + j]);
                    ym[j] = (f1 / (1.0f + std::exp(-f1))) * f3;
                }
            }
        }
    }
}

static void gemm_i8_g80_w13_swiglu_scalar(
        const uint32_t* __restrict__ Ap, const float* __restrict__ x_scale_g,
        const int8_t* __restrict__ W, const float* __restrict__ w_scale_g, const int32_t* __restrict__ w_rowsum_g,
        float* __restrict__ Swi, int M, int FF, int n_groups, int s_beg, int s_end) {
    (void)w_rowsum_g;
    const int n_ff_strips = FF / 16;
    const int M_blocks = (M + 7) / 8;
    const int K_quads = n_groups * 20;
    const size_t strip_stride = (size_t)K_quads * 64;
    const size_t ap_stride    = (size_t)K_quads * 8;
    const size_t sc_stride    = (size_t)n_groups * 16;
    for (int s = s_beg; s < s_end; ++s) {
        const int8_t* wp1   = W + (size_t)s * strip_stride;
        const int8_t* wp3   = W + (size_t)(s + n_ff_strips) * strip_stride;
        const float*  ws1_b = w_scale_g + (size_t)s * sc_stride;
        const float*  ws3_b = w_scale_g + (size_t)(s + n_ff_strips) * sc_stride;
        const int n0 = s * 16;
        for (int mb = 0; mb < M_blocks; ++mb) {
            const uint32_t* ap = Ap + (size_t)mb * ap_stride;
            const int m0 = mb * 8, mr = std::min(8, M - m0);
            float fa[8][16] = {}, fb[8][16] = {};
            for (int g = 0; g < n_groups; ++g) {
                int32_t a_acc[8][16] = {}, b_acc[8][16] = {};
                const int kq0 = g * 20;
                for (int qg = 0; qg < 20; ++qg) {
                    const int kq = kq0 + qg;
                    const int8_t* w1 = wp1 + (size_t)kq * 64;
                    const int8_t* w3 = wp3 + (size_t)kq * 64;
                    const uint32_t* x = ap + (size_t)kq * 8;
                    for (int r = 0; r < mr; ++r) {
                        int32_t x0 = (int32_t)((x[r] >>  0) & 0xFFu) - 128;
                        int32_t x1 = (int32_t)((x[r] >>  8) & 0xFFu) - 128;
                        int32_t x2 = (int32_t)((x[r] >> 16) & 0xFFu) - 128;
                        int32_t x3 = (int32_t)((x[r] >> 24) & 0xFFu) - 128;
                        for (int j = 0; j < 16; ++j) {
                            const int8_t* p1 = w1 + j * 4;
                            const int8_t* p3 = w3 + j * 4;
                            a_acc[r][j] += x0 * p1[0] + x1 * p1[1] + x2 * p1[2] + x3 * p1[3];
                            b_acc[r][j] += x0 * p3[0] + x1 * p3[1] + x2 * p3[2] + x3 * p3[3];
                        }
                    }
                }
                const float* ws1 = ws1_b + (size_t)g * 16;
                const float* ws3 = ws3_b + (size_t)g * 16;
                for (int r = 0; r < mr; ++r) {
                    float xs = x_scale_g[(size_t)(m0 + r) * n_groups + g];
                    for (int j = 0; j < 16; ++j) {
                        fa[r][j] += (float)a_acc[r][j] * (xs * ws1[j]);
                        fb[r][j] += (float)b_acc[r][j] * (xs * ws3[j]);
                    }
                }
            }
            for (int r = 0; r < mr; ++r) {
                float* ym = Swi + (size_t)(m0 + r) * FF + n0;
                for (int j = 0; j < 16; ++j) {
                    float f1 = fa[r][j];
                    ym[j] = (f1 / (1.0f + std::exp(-f1))) * fb[r][j];
                }
            }
        }
    }
}

static void gemm_f32_pack16_direct_scalar(
        const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
        float* __restrict__ Y, int M, int N, int K, int m_beg, int m_end, int s_beg, int s_end, float beta) {
    const size_t strip_stride = (size_t)K * 16;
    for (int s = s_beg; s < s_end; ++s) {
        const float* wp = W + (size_t)s * strip_stride;
        const int n0 = s * 16, nr = std::min(16, N - n0);
        for (int m = m_beg; m < m_end; ++m) {
            const float* xm = X + (size_t)m * K;
            float acc[16] = {};
            for (int k = 0; k < K; ++k) {
                float a = xm[k];
                const float* wk = wp + (size_t)k * 16;
                for (int j = 0; j < nr; ++j) acc[j] += a * wk[j];
            }
            float* ym = Y + (size_t)m * N + n0;
            for (int j = 0; j < nr; ++j) {
                float val = acc[j] + (bias ? bias[n0 + j] : 0.0f);
                ym[j] = (beta == 0.0f) ? val : (ym[j] * beta + val);
            }
        }
    }
}

static void gemm_f32_raw_rows_scalar(
        const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
        float* __restrict__ Y, int M, int N, int K, int n_beg, int n_end, float beta) {
    for (int n = n_beg; n < n_end; ++n) {
        const float* wn = W + (size_t)n * K;
        const float bv = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            float s = bv;
            for (int k = 0; k < K; ++k) s += xm[k] * wn[k];
            float& dst = Y[(size_t)m * N + n];
            dst = (beta == 0.0f) ? s : (dst * beta + s);
        }
    }
}

static void rmsnorm_row_scalar(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int D, float eps) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += x[d] * x[d];
    float inv = 1.0f / std::sqrt(s / (float)D + eps);
    if (w) { for (int d = 0; d < D; ++d) y[d] = x[d] * inv * w[d]; }
    else   { for (int d = 0; d < D; ++d) y[d] = x[d] * inv; }
}

static void layernorm_nobias_row_scalar(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ y, int D, float eps) {
    float mean = 0.0f;
    for (int d = 0; d < D; ++d) mean += x[d];
    mean /= (float)D;
    float var = 0.0f;
    for (int d = 0; d < D; ++d) { float diff = x[d] - mean; var += diff * diff; }
    float inv = 1.0f / std::sqrt(var / (float)D + eps);
    for (int d = 0; d < D; ++d) y[d] = (x[d] - mean) * inv * w[d];
}

static void swiglu_fused_rows_scalar(ThreadPool& pool, const float* __restrict__ w13,
                                     float* __restrict__ dst, int M, int FF) {
    auto run_range = [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* a = w13 + (size_t)m * (2 * FF);
            const float* b = a + FF;
            float* y = dst + (size_t)m * FF;
            for (int c = 0; c < FF; ++c) { float va = a[c]; y[c] = (va / (1.0f + std::exp(-va))) * b[c]; }
        }
    };
    if (M >= 16) pool.parallel_for(M, run_range);
    else run_range(0, 0, M);
}

static void geglu_erf_rows_scalar(ThreadPool& pool, const float* __restrict__ wi,
                                  float* __restrict__ dst, int M, int FF) {
    auto run_range = [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* row = wi + (size_t)m * (2 * FF);
            float* y = dst + (size_t)m * FF;
            for (int c = 0; c < FF; ++c) {
                float xv = row[c];
                y[c] = 0.5f * xv * (1.0f + std::erff(xv * 0.7071067811865475f)) * row[FF + c];
            }
        }
    };
    if (M >= 16) pool.parallel_for(M, run_range);
    else run_range(0, 0, M);
}

static void sdpa_f32_scalar(
        ThreadPool& pool,
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ Out, int Sq, int Sk, int H_q, int H_kv, int HD, int window_half) {
    const float scale = 1.0f / std::sqrt((float)HD);
    const int gqa_rep = H_q / H_kv;
    const int D_out   = H_q * HD;
    pool.parallel_for(H_q, [&](int, int h0, int h1) {
        std::vector<float> scores((size_t)Sk);
        for (int h = h0; h < h1; ++h) {
            int hk = h / gqa_rep;
            const float* Qh = Q + (size_t)h * Sq * HD;
            const float* Kh = K + (size_t)hk * Sk * HD;
            const float* Vh = V + (size_t)hk * Sk * HD;
            for (int i = 0; i < Sq; ++i) {
                int jb = (window_half > 0) ? std::max(0, i - window_half) : 0;
                int je = (window_half > 0) ? std::min(Sk, i + window_half + 1) : Sk;
                const float* qi = Qh + (size_t)i * HD;
                float mx = -1e30f;
                for (int j = jb; j < je; ++j) {
                    const float* kj = Kh + (size_t)j * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                    float s = dot * scale;
                    scores[(size_t)j] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = jb; j < je; ++j) { float p = std::exp(scores[(size_t)j] - mx); scores[(size_t)j] = p; sum += p; }
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                float* dst = Out + (size_t)i * D_out + h * HD;
                std::memset(dst, 0, (size_t)HD * sizeof(float));
                for (int j = jb; j < je; ++j) {
                    float w = scores[(size_t)j] * inv;
                    const float* vj = Vh + (size_t)j * HD;
                    for (int d = 0; d < HD; ++d) dst[d] += w * vj[d];
                }
            }
        }
    });
}

static void dit_qkv_rope_packk_scalar(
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
        float k_tmp[64];
        for (int hh = h0; hh < h1; ++hh) {
            float* Qh  = Q           + (size_t)hh * S * HD;
            float* Kth = Kt_self_f32 + (size_t)hh * n_kb_s * HD * 16;
            float* Vh  = V_self      + (size_t)hh * S * HD;
            const float* qnw = q_norm + hh * HD;
            const float* knw = k_norm + hh * HD;
            const bool do_rope = (hh < (HEADS >> 1));
            for (int kb = 0; kb < n_kb_s; ++kb) {
                const int s0 = kb * 16, jn = std::min(16, S - s0);
                float* kdst = Kth + (size_t)kb * HD * 16;
                for (int j = 0; j < jn; ++j) {
                    const int s = s0 + j;
                    const float* row = qkvg + (size_t)s * (4 * DIM);
                    float* dq = Qh + (size_t)s * HD;
                    float* dv = Vh + (size_t)s * HD;
                    rmsnorm_row_scalar(row + 0 * DIM + hh * HD, qnw, dq, HD, 1e-5f);
                    rmsnorm_row_scalar(row + 1 * DIM + hh * HD, knw, k_tmp, HD, 1e-5f);
                    std::memcpy(dv, row + 2 * DIM + hh * HD, HD * sizeof(float));
                    for (int d = 0; d < HD; ++d) k_tmp[d] *= 0.125f;
                    if (do_rope) {
                        const float* cp = rope_cos + (size_t)s * 32;
                        const float* sp = rope_sin + (size_t)s * 32;
                        for (int k = 0; k < 32; ++k) {
                            float c = cp[k], sn = sp[k];
                            float qa = dq[2*k], qb = dq[2*k+1];
                            dq[2*k] = qa * c - qb * sn; dq[2*k+1] = qa * sn + qb * c;
                            float ka = k_tmp[2*k], kbv = k_tmp[2*k+1];
                            k_tmp[2*k] = ka * c - kbv * sn; k_tmp[2*k+1] = ka * sn + kbv * c;
                        }
                    }
                    for (int d = 0; d < HD; ++d) kdst[d * 16 + j] = k_tmp[d];
                }
                if (jn < 16) {
                    for (int d = 0; d < HD; ++d)
                        for (int j = jn; j < 16; ++j) kdst[d * 16 + j] = 0.0f;
                }
            }
        }
    });
}

static void sdpa_dit_zerocopy_gated_scalar(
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
    const int D_out  = H * HD;
    const int n_kb_s = (Sq + 15) / 16;
    const int n_kb_c = (Sk_ctx + 15) / 16;

    ops.pool.parallel_for(H, [&](int, int h0, int h1) {
        std::vector<float> s_self((size_t)Sq);
        std::vector<float> s_ctx((size_t)Sk_ctx);
        for (int h = h0; h < h1; ++h) {
            const float* Qh  = Q           + (size_t)h * Sq * HD;
            const float* Kts = Kt_self_f32 + (size_t)h * n_kb_s * HD * 16;
            const float* Vs  = V_self      + (size_t)h * Sq * HD;
            const float* Ktc = Kt_ctx_f32 ? (Kt_ctx_f32 + (size_t)h * n_kb_c * HD * 16) : nullptr;
            const float* Vc  = V_ctx      ? (V_ctx      + (size_t)h * Sk_ctx * HD) : nullptr;

            for (int i = 0; i < Sq; ++i) {
                const float* qi = Qh + (size_t)i * HD;
                float mx = -1e30f;
                for (int j = 0; j < Sq; ++j) {
                    int kb = j / 16, jj = j % 16;
                    const float* blk = Kts + (size_t)kb * HD * 16;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qi[d] * blk[d * 16 + jj];
                    s_self[(size_t)j] = dot;
                    if (dot > mx) mx = dot;
                }
                if (Sk_ctx > 0 && Ktc) {
                    for (int j = 0; j < Sk_ctx; ++j) {
                        int kb = j / 16, jj = j % 16;
                        const float* blk = Ktc + (size_t)kb * HD * 16;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qi[d] * blk[d * 16 + jj];
                        s_ctx[(size_t)j] = dot;
                        if (dot > mx) mx = dot;
                    }
                }
                float sum = 0.0f;
                for (int j = 0; j < Sq; ++j)     { float p = std::exp(s_self[(size_t)j] - mx); s_self[(size_t)j] = p; sum += p; }
                for (int j = 0; j < Sk_ctx; ++j) { float p = std::exp(s_ctx[(size_t)j]  - mx); s_ctx[(size_t)j]  = p; sum += p; }
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

                float acc[64] = {};
                for (int j = 0; j < Sq; ++j) {
                    float w = s_self[(size_t)j] * inv;
                    const float* vj = Vs + (size_t)j * HD;
                    for (int d = 0; d < HD; ++d) acc[d] += w * vj[d];
                }
                if (Sk_ctx > 0 && Vc) {
                    for (int j = 0; j < Sk_ctx; ++j) {
                        float w = s_ctx[(size_t)j] * inv;
                        const float* vj = Vc + (size_t)j * HD;
                        for (int d = 0; d < HD; ++d) acc[d] += w * vj[d];
                    }
                }
                const float* g = qkvg + (size_t)i * (4 * D_out) + 3 * D_out + h * HD;
                float* dst = Out + (size_t)i * D_out + h * HD;
                for (int d = 0; d < HD; ++d) dst[d] = acc[d] / (1.0f + std::exp(-g[d]));
            }
        }
    });
}

static void dit_apply_adaln_scalar(
        ThreadPool& pool, const float* src, const float* shift, const float* scale,
        float* dst, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            const float* xr = src + (size_t)s * DIM;
            float* yr = dst + (size_t)s * DIM;
            float ss = 0.0f;
            for (int d = 0; d < DIM; ++d) ss += xr[d] * xr[d];
            float inv = 1.0f / std::sqrt(ss / (float)DIM + 1e-5f);
            for (int d = 0; d < DIM; ++d) yr[d] = (xr[d] * inv) * (1.0f + scale[d]) + shift[d];
        }
    });
}

static void dit_fused_res_next_adaln_scalar(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, float* h, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            float* xr = x + (size_t)s * DIM;
            const float* sr = sub + (size_t)s * DIM;
            float* yr = h + (size_t)s * DIM;
            float ss = 0.0f;
            for (int d = 0; d < DIM; ++d) { float v = xr[d] + gate[d] * sr[d]; xr[d] = v; ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / (float)DIM + 1e-5f);
            for (int d = 0; d < DIM; ++d) yr[d] = (xr[d] * inv) * (1.0f + scale[d]) + shift[d];
        }
    });
}

static void dit_fused_res_out_norm_scalar(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* nw, float* h, int S, int DIM) {
    pool.parallel_for(S, [&](int, int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            float* xr = x + (size_t)s * DIM;
            const float* sr = sub + (size_t)s * DIM;
            float* yr = h + (size_t)s * DIM;
            float ss = 0.0f;
            for (int d = 0; d < DIM; ++d) { float v = xr[d] + gate[d] * sr[d]; xr[d] = v; ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / (float)DIM + 1e-5f);
            for (int d = 0; d < DIM; ++d) yr[d] = (xr[d] * inv) * nw[d];
        }
    });
}

static void lfm_add_post_norm_scalar(
        ThreadPool& pool, const float* src, const float* nw, float* dst, int T, int DIM) {
    pool.parallel_for(T, [&](int, int t0, int t1) {
        std::vector<float> tmp((size_t)DIM);
        for (int t = t0; t < t1; ++t) {
            rmsnorm_row_scalar(src + (size_t)t * DIM, nw, tmp.data(), DIM, 1e-5f);
            float* xr = dst + (size_t)t * DIM;
            for (int d = 0; d < DIM; ++d) xr[d] += tmp[(size_t)d];
        }
    });
}

static void lfm_shortconv_dw7_scalar(
        ThreadPool& pool, const float* bch, const float* dw, float* bh, float* cv, int T, int DIM) {
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* rb = bch + (size_t)t * (3 * DIM);
            const float* rh = rb + 2 * DIM;
            float* dst = bh + (size_t)t * DIM;
            for (int d = 0; d < DIM; ++d) dst[d] = rb[d] * rh[d];
        }
    });
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* rc = bch + (size_t)t * (3 * DIM) + DIM;
            float* dst = cv + (size_t)t * DIM;
            for (int d = 0; d < DIM; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < 7; ++k) {
                    int ts = t + k - 3;
                    if (ts >= 0 && ts < T) acc += bh[(size_t)ts * DIM + d] * dw[(size_t)k * DIM + d];
                }
                dst[d] = acc * rc[d];
            }
        }
    });
}

static void lfm_ola_accum_scalar(
        const float* frames, const float* hann_sq, float* ola, float* env, int T, int HOP, int N_FFT) {
    for (int t = 0; t < T; ++t) {
        const float* fr = frames + (size_t)t * N_FFT;
        float* oa = ola + (size_t)t * HOP;
        float* ev = env + (size_t)t * HOP;
        for (int n = 0; n < N_FFT; ++n) { oa[n] += fr[n]; ev[n] += hann_sq[n]; }
    }
}

static void snake1d_scalar(
        ThreadPool& pool, const float* __restrict__ in, const float* __restrict__ alpha,
        const float* __restrict__ inv_alpha, float* __restrict__ out, int T, int C) {
    pool.parallel_for(T, [&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* xr = in  + (size_t)t * C;
            float*       yr = out + (size_t)t * C;
            for (int c = 0; c < C; ++c) {
                float s = std::sin(xr[c] * alpha[c]);
                yr[c] = xr[c] + s * s * inv_alpha[c];
            }
        }
    });
}

} // anonymous namespace

const KernelTable* get_kernels_scalar() {
    static const KernelTable tbl = {
        "SCALAR",
        pack_a_bf16_block8_scalar,
        pack_a_u8_block8_scalar,
        pack_a_u8_g80_block8_scalar,
        gemm_bf16_pack16_scalar,
        gemm_i8_pack16_scalar,
        gemm_i8_g80_pack16_scalar,
        gemm_bf16_w13_swiglu_scalar,
        gemm_i8_w13_swiglu_scalar,
        gemm_i8_g80_w13_swiglu_scalar,
        gemm_f32_pack16_direct_scalar,
        gemm_f32_raw_rows_scalar,
        rmsnorm_row_scalar,
        layernorm_nobias_row_scalar,
        swiglu_fused_rows_scalar,
        geglu_erf_rows_scalar,
        sdpa_f32_scalar,
        dit_qkv_rope_packk_scalar,
        sdpa_dit_zerocopy_gated_scalar,
        dit_apply_adaln_scalar,
        dit_fused_res_next_adaln_scalar,
        dit_fused_res_out_norm_scalar,
        lfm_add_post_norm_scalar,
        lfm_shortconv_dw7_scalar,
        lfm_ola_accum_scalar,
        snake1d_scalar,
    };
    return &tbl;
}

} // namespace ird_cpu
