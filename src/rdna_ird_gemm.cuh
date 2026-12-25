#pragma once

#include "rdna_ird_isa.cuh"
#include "rdna_ird_format.hpp"
#include <hipblaslt/hipblaslt.h>
#include <unordered_map>

// ============================================================================
// Core Zero-Spill HIP Primitives, rocBLAS F16/FP32 Linear & WMMA FlashAttn-2
// ============================================================================

__global__ __launch_bounds__(256, 4)
void ird_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ __launch_bounds__(256, 4)
void ird_f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ __launch_bounds__(256, 4)
void ird_add_bias_kernel(float* __restrict__ y, const float* __restrict__ bias, int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)rows * cols;
    if (idx < tot) y[idx] += bias[idx % cols];
}

__global__ __launch_bounds__(256, 4)
void ird_add_residual_kernel(float* __restrict__ y, const float* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ __launch_bounds__(256, 4)
void ird_scale_inplace_kernel(float* __restrict__ x, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ __launch_bounds__(256, 4)
void ird_scale_f16_inplace_kernel(__half* __restrict__ x, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = __float2half_rn(__half2float(x[i]) * s);
}

__global__ __launch_bounds__(256, 4)
void ird_silu_kernel(const float* src, float* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = silu_f(src[i]);
}

__global__ __launch_bounds__(256, 4)
void ird_swiglu_kernel(const float* w1, const float* __restrict__ w3, float* out, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = silu_f(w1[i]) * w3[i];
}

// Fused SwiGLU from contiguous w13 [N, 2*H] F16 -> out [N, H] F16 (zero F32 materialization!)
// Vectorized ird_v8h (8 halves / thread, 2D grid -> zero 64-bit integer div/mod, 8x fewer mem ops!)
__global__ __launch_bounds__(256, 4)
void ird_swiglu_w13_f16_vec8_kernel(const __half* __restrict__ w13, __half* __restrict__ out, int rows, int H) {
    int r = (int)blockIdx.y;
    int c8 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int H8 = H >> 3;
    if (r >= rows || c8 >= H8) return;
    const ird_v8h* row1 = reinterpret_cast<const ird_v8h*>(w13 + (size_t)r * (2 * H));
    const ird_v8h* row3 = reinterpret_cast<const ird_v8h*>(w13 + (size_t)r * (2 * H) + H);
    ird_v8h* dst = reinterpret_cast<ird_v8h*>(out + (size_t)r * H);
    ird_v8h v1 = row1[c8];
    ird_v8h v3 = row3[c8];
    ird_v8h res;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float a = __half2float(v1[k]);
        float b = __half2float(v3[k]);
        res[k] = __float2half_rn(silu_f(a) * b);
    }
    dst[c8] = res;
}

__global__ __launch_bounds__(256, 4)
void ird_swiglu_w13_f16_kernel(const __half* __restrict__ w13, __half* __restrict__ out, int rows, int H) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)rows * H;
    if (idx >= tot) return;
    int r = (int)(idx / H);
    int c = (int)(idx % H);
    const __half* row = w13 + (size_t)r * (2 * H);
    float v1 = __half2float(row[c]);
    float v3 = __half2float(row[H + c]);
    out[idx] = __float2half_rn(silu_f(v1) * v3);
}

// ModernBERT GeGLU: Wi_out [N, 2*H] -> [N, H]: gelu_erf(in) * gate
__global__ __launch_bounds__(256, 4)
void ird_geglu_erf_kernel(const float* __restrict__ wi, float* __restrict__ out, int rows, int H) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)rows * H;
    if (idx >= tot) return;
    int r = (int)(idx / H);
    int c = (int)(idx % H);
    const float* row = wi + (size_t)r * (2 * H);
    out[idx] = gelu_erf_f(row[c]) * row[H + c];
}

__global__ __launch_bounds__(256, 4)
void ird_sigmoid_mul_kernel(float* __restrict__ y, const float* __restrict__ gate, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] *= sigmoid_f(gate[i]);
}

__global__ __launch_bounds__(256, 4)
void ird_mask_rows_kernel(float* __restrict__ x, const uint8_t* __restrict__ mask, int rows, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)rows * D;
    if (idx >= tot) return;
    int r = (int)(idx / D);
    if (!mask[r]) x[idx] = 0.0f;
}

__global__ __launch_bounds__(256, 4)
void ird_rmsnorm_kernel(
        const float* __restrict__ x,
        const float* __restrict__ weight,
        float* __restrict__ out,
        int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t)r * D;
    float* yr = out + (size_t)r * D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = xr[d];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        sm[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    if (weight) {
        for (int d = tid; d < D; d += 256) yr[d] = xr[d] * inv * weight[d];
    } else {
        for (int d = tid; d < D; d += 256) yr[d] = xr[d] * inv;
    }
}

__global__ __launch_bounds__(256, 4)
void ird_layernorm_nobias_kernel(
        const float* __restrict__ x,
        const float* __restrict__ weight,
        float* __restrict__ out,
        int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t)r * D;
    float* yr = out + (size_t)r * D;

    float s1 = 0.0f;
    for (int d = tid; d < D; d += 256) s1 += xr[d];
    s1 = warp_reduce_sum32(s1);
    __shared__ float sm[8];
    __shared__ float s_mean, s_inv;
    if (lane == 0) sm[wid] = s1;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        s_mean = tot / (float)D;
    }
    __syncthreads();
    float mean = s_mean;

    float s2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float diff = xr[d] - mean;
        s2 = __fmaf_rn(diff, diff, s2);
    }
    s2 = warp_reduce_sum32(s2);
    if (lane == 0) sm[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        s_inv = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (int d = tid; d < D; d += 256) {
        yr[d] = (xr[d] - mean) * inv * weight[d];
    }
}

// Per-head RMSNorm + Interleaved RoPE on [B*S, H, 64] FP32 (used by Encoders & ContextKV)
template <int ROPE_MODE>
__global__ __launch_bounds__(128, 4)
void ird_head_rmsnorm_rope64_kernel(
        float* __restrict__ x,
        const float* __restrict__ w,
        const int32_t* __restrict__ pos,
        int B, int S, int H, float eps, float rope_theta) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int work_id = blockIdx.x * 4 + wid;
    int total_work = B * S * H;
    if (work_id >= total_work) return;

    int h = work_id % H;
    int bs = work_id / H;
    int s = bs % S;
    float* ptr = x + (size_t)work_id * 64;
    const float* wp = w + (size_t)h * 64;

    int d0 = lane * 2;
    int d1 = d0 + 1;
    float v0 = ptr[d0];
    float v1 = ptr[d1];
    float ss = warp_reduce_sum32(v0 * v0 + v1 * v1);
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    v0 = v0 * inv * wp[d0];
    v1 = v1 * inv * wp[d1];

    if constexpr (ROPE_MODE != 0) {
        bool do_rot = (ROPE_MODE == 1) || (h < (H >> 1));
        if (do_rot) {
            float p = pos ? (float)pos[bs] : (float)s;
            float inv_freq = 1.0f / powf(rope_theta, (float)(lane * 2) * (1.0f / 64.0f));
            float ang = p * inv_freq;
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float r0 = v0 * cs - v1 * sn;
            float r1 = v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        }
    }
    ptr[d0] = v0;
    ptr[d1] = v1;
}

// Transpose + cast [Len, H, 64] FP32 -> head-major [H, Len, 64] FP16 (for ContextKV cache!)
__global__ __launch_bounds__(256, 4)
void ird_transpose_shd_to_hsd_f16_kernel(
        const float* __restrict__ src, // [Len, H, 64]
        __half* __restrict__ dst,      // [H, Len, 64]
        int Len, int H) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)Len * H * 64;
    if (idx >= tot) return;
    int d = (int)(idx & 63);
    size_t sh = idx >> 6;
    int h = (int)(sh % H);
    int s = (int)(sh / H);
    dst[((size_t)h * Len + s) * 64 + d] = __float2half_rn(src[idx]);
}

// Scalar Wave32 FlashAttention-2 (used by short ModernBERT & LatentEncoder where S <= 200)
__global__ __launch_bounds__(128, 4)
void ird_flash_attn_hd64_kernel(
        const float* __restrict__ Q,
        const float* __restrict__ K,
        const float* __restrict__ V,
        const uint8_t* __restrict__ key_mask,
        float* __restrict__ O,
        int B, int Sq, int Sk, int H, int window_half) {
    constexpr int BK = 16;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int q_base = blockIdx.x * 4;
    const int h      = blockIdx.y;
    const int b      = blockIdx.z;
    const int q_idx  = q_base + wid;
    const bool q_valid = (q_idx < Sq);

    float q0 = 0.0f, q1 = 0.0f;
    if (q_valid) {
        const float* qp = Q + (((size_t)b * Sq + q_idx) * H + h) * 64;
        q0 = qp[lane] * 0.125f;
        q1 = qp[32 + lane] * 0.125f;
    }

    float o0 = 0.0f, o1 = 0.0f, m_i = -1e30f, l_i = 0.0f;
    __shared__ float sK[BK][64];
    __shared__ float sV[BK][64];
    __shared__ uint8_t sM[BK];

    int k_start = (window_half > 0) ? max(0, q_base - window_half) : 0;
    int k_end   = (window_half > 0) ? min(Sk, q_base + 3 + window_half + 1) : Sk;
    const size_t kv_batch_base = (size_t)b * Sk * H * 64;
    const uint8_t* km_row = key_mask ? (key_mask + (size_t)b * Sk) : nullptr;

    for (int k0 = k_start; k0 < k_end; k0 += BK) {
        int tile_len = min(BK, k_end - k0);
        for (int idx = tid; idx < tile_len * 64; idx += 128) {
            int tk = idx >> 6, d = idx & 63;
            size_t off = kv_batch_base + ((size_t)(k0 + tk) * H + h) * 64 + d;
            sK[tk][d] = K[off];
            sV[tk][d] = V[off];
        }
        if (tid < tile_len) sM[tid] = km_row ? km_row[k0 + tid] : 1;
        __syncthreads();

        if (q_valid) {
            for (int tk = 0; tk < tile_len; ++tk) {
                if (!sM[tk]) continue;
                if (window_half > 0 && abs(q_idx - (k0 + tk)) > window_half) continue;
                float dot = warp_reduce_sum32(q0 * sK[tk][lane] + q1 * sK[tk][32 + lane]);
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p     = expf(dot - m_new);
                o0 = __fmaf_rn(o0, alpha, p * sV[tk][lane]);
                o1 = __fmaf_rn(o1, alpha, p * sV[tk][32 + lane]);
                l_i = __fmaf_rn(l_i, alpha, p);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* op = O + (((size_t)b * Sq + q_idx) * H + h) * 64;
        op[lane]      = o0 * inv_l;
        op[32 + lane] = o1 * inv_l;
    }
}

// ============================================================================
// 8-Warp RDNA 4 + RDNA 3 FP16 WMMA FlashAttention-2 (head_dim=64, 128 Q/CTA!)
//   - Q: [B_eff, H, Sq, 64] FP16
//   - K: [B_eff, H, Sk, 64] FP16
//   - V: [B_eff, H, Sk, 64] FP16
//   - key_mask: [B_eff, Sk] uint8 (1=valid, 0=masked)
//   - gate_qkvg: [B_eff * Sq, 4 * D] FP16 (reads Gate slice at +3*D for fused * sigmoid(gate)!)
//   - out_f16: [B_eff * Sq, D] FP16 (ready directly for wo GEMM!)
//   Ported directly from zero-spill rdna_cv3_dit.cuh v1.2!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void ird_flash_attn_wmma_gated_f16_kernel(
        const __half*  __restrict__ q_f16,
        const __half*  __restrict__ k_f16,
        const __half*  __restrict__ v_f16,
        const uint8_t* __restrict__ key_mask,
        const __half*  __restrict__ qkvg_f16, // Gate sits at offset 3*D per row!
        __half*        __restrict__ out_f16,
        int Sq, int Sk, int H) {
#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_IRD_GFX12 || RDNA_IRD_GFX11)
    const int q_blk = blockIdx.x;
    const int h     = blockIdx.y;
    const int b     = blockIdx.z;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int ln_r  = lane & 15;
    const int ln_h  = lane >> 4;

    const int q_wave0 = q_blk * 128 + wid * 16;
    const int t_q = q_wave0 + ln_r;
    const int D = H * 64;
    const __half* q_head = q_f16 + (size_t)(b * H + h) * Sq * 64;
    const __half* k_head = k_f16 + (size_t)(b * H + h) * Sk * 64;
    const __half* v_head = v_f16 + (size_t)(b * H + h) * Sk * 64;
    const uint8_t* km_row = key_mask + (size_t)b * Sk;

#if RDNA_IRD_GFX12
    ird_v8h Q_reg[4];
    if (t_q < Sq) {
        const __half* qp = q_head + (size_t)t_q * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            Q_reg[dt] = *reinterpret_cast<const ird_v8h*>(qp + dt * 16 + ln_h * 8);
        }
    } else {
        ird_v8h z = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) Q_reg[dt] = z;
    }
#elif RDNA_IRD_GFX11
    ird_v16h Q_reg[4];
    if (t_q < Sq) {
        const __half* qp = q_head + (size_t)t_q * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            Q_reg[dt] = *reinterpret_cast<const ird_v16h*>(qp + dt * 16);
        }
    } else {
        ird_v16h z = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) Q_reg[dt] = z;
    }
#endif

    ird_v8f O_acc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O_acc[dt] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f;
    float l_run = 0.0f;

    alignas(32) __shared__ __half sK[32][80];
    alignas(32) __shared__ __half sV_T[64][48];
    __shared__ uint8_t sMask[32];

    constexpr float LOG2E_OVER_8 = 1.4426950408889634f * 0.125f;
    const __half2 h2_zero = __floats2half2_rn(0.0f, 0.0f);

    for (int kv0 = 0; kv0 < Sk; kv0 += 32) {
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int t32 = wid * 4 + iter;
            int tk  = kv0 + t32;
            int d0  = lane * 2;
            __half2 kh = h2_zero, vh = h2_zero;
            if (tk < Sk) {
                kh = *reinterpret_cast<const __half2*>(k_head + (size_t)tk * 64 + d0);
                vh = *reinterpret_cast<const __half2*>(v_head + (size_t)tk * 64 + d0);
            }
            *reinterpret_cast<__half2*>(&sK[t32][d0]) = kh;
            sV_T[d0 + 0][t32] = __low2half(vh);
            sV_T[d0 + 1][t32] = __high2half(vh);
        }
        if (tid < 32) {
            int tk = kv0 + tid;
            sMask[tid] = (tk < Sk) ? km_row[tk] : 0;
        }
        __syncthreads();

        if (q_wave0 < Sq) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int kv_off = sub * 16;
                if (kv0 + kv_off >= Sk) break;

                ird_v8f S_acc = {0,0,0,0,0,0,0,0};
#if RDNA_IRD_GFX12
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    ird_v8h vk = *reinterpret_cast<const ird_v8h*>(__builtin_assume_aligned(&sK[kv_off + ln_r][dt * 16 + ln_h * 8], 16));
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vk, Q_reg[dt], S_acc);
                }
#elif RDNA_IRD_GFX11
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    ird_v16h vk = *reinterpret_cast<const ird_v16h*>(__builtin_assume_aligned(&sK[kv_off + ln_r][dt * 16], 32));
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vk, Q_reg[dt], S_acc);
                }
#endif

                float m_tile = -1e30f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int k_rel = kv_off + wmma_out_row(i, ln_h);
                    float s = sMask[k_rel] ? (S_acc[i] * LOG2E_OVER_8) : -1e30f;
                    S_acc[i] = s;
                    m_tile = fmaxf(m_tile, s);
                }
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

                float m_new = fmaxf(m_run, m_tile);
                float alpha = (m_new > m_run) ? exp2f(m_run - m_new) : 1.0f;
                float p_f[8];
                float l_tile = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float p = (S_acc[i] > -1e20f) ? exp2f(S_acc[i] - m_new) : 0.0f;
                    p_f[i] = p;
                    l_tile += p;
                }
                l_tile += __shfl_xor(l_tile, 16, 32);
                l_run = l_run * alpha + l_tile;
                bool any_rescale = (__ballot(m_new > m_run) != 0);
                m_run = m_new;

                if (any_rescale) {
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) O_acc[dt][i] *= alpha;
                }

#if RDNA_IRD_GFX12
                ird_v8h P_vec = { (_Float16)p_f[0], (_Float16)p_f[1], (_Float16)p_f[2], (_Float16)p_f[3],
                                  (_Float16)p_f[4], (_Float16)p_f[5], (_Float16)p_f[6], (_Float16)p_f[7] };
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    ird_v8h vv = *reinterpret_cast<const ird_v8h*>(__builtin_assume_aligned(&sV_T[dt * 16 + ln_r][kv_off + ln_h * 8], 16));
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv, P_vec, O_acc[dt]);
                }
#elif RDNA_IRD_GFX11
                ird_v16h P16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float partner = __shfl_xor(p_f[i], 16, 32);
                    P16[2 * i + 0] = (_Float16)((ln_h == 0) ? p_f[i] : partner);
                    P16[2 * i + 1] = (_Float16)((ln_h == 0) ? partner : p_f[i]);
                }
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    ird_v16h vv = *reinterpret_cast<const ird_v16h*>(__builtin_assume_aligned(&sV_T[dt * 16 + ln_r][kv_off], 32));
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vv, P16, O_acc[dt]);
                }
#endif
            }
        }
        __syncthreads();
    }

    if (t_q < Sq) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const size_t row = (size_t)b * Sq + t_q;
        __half* dst_row = out_f16 + row * D + h * 64;
        const __half* gate_row = qkvg_f16 + row * (4 * D) + 3 * D + h * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int col = dt * 16 + wmma_out_row(i, ln_h);
                float g = sigmoid_f(__half2float(gate_row[col]));
                dst_row[col] = __float2half_rn(O_acc[dt][i] * inv_l * g);
            }
        }
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    #error "ird_flash_attn_wmma_gated_f16_kernel requires RDNA 3 or RDNA 4"
#endif
}

// ============================================================================
// Linear Layer Dispatcher (hipBLASLt RDNA 4+3 Fast-Path + rocBLAS Fallback)
// ============================================================================
struct IrdBlasCtx {
    struct LtPlan {
        hipblasLtMatmulDesc_t   mdesc = nullptr;
        hipblasLtMatrixLayout_t adesc = nullptr;
        hipblasLtMatrixLayout_t bdesc = nullptr;
        hipblasLtMatrixLayout_t cdesc = nullptr;
        hipblasLtMatmulAlgo_t   algo{};
        uint64_t                last_used = 0;
        bool                    valid = false;

        void release() {
            if (cdesc) { (void)hipblasLtMatrixLayoutDestroy(cdesc); cdesc = nullptr; }
            if (bdesc) { (void)hipblasLtMatrixLayoutDestroy(bdesc); bdesc = nullptr; }
            if (adesc) { (void)hipblasLtMatrixLayoutDestroy(adesc); adesc = nullptr; }
            if (mdesc) { (void)hipblasLtMatmulDescDestroy(mdesc);   mdesc = nullptr; }
            valid = false;
        }
    };

    struct LtKey {
        int M, N, K;
        bool out_f16;
        bool operator==(const LtKey& o) const {
            return M == o.M && N == o.N && K == o.K && out_f16 == o.out_f16;
        }
    };
    struct LtKeyHash {
        size_t operator()(const LtKey& k) const noexcept {
            size_t h = (size_t)(uint32_t)k.M;
            h = h * 1315423911u ^ (size_t)(uint32_t)k.N;
            h = h * 2654435761u ^ (size_t)(uint32_t)k.K;
            h = (h << 1) ^ (size_t)(k.out_f16 ? 1u : 0u);
            return h;
        }
    };

    static constexpr size_t MAX_LT_PLANS = 512;
    rocblas_handle                handle = nullptr;
    hipblasLtHandle_t             lt_handle = nullptr;
    hipblasLtMatmulPreference_t   lt_pref = nullptr;
    void*                         d_lt_ws = nullptr;
    size_t                        lt_ws_bytes = 8u * 1024u * 1024u;
    mutable std::unordered_map<LtKey, LtPlan, LtKeyHash> lt_plans;
    mutable uint64_t              lt_plan_clock = 0;
    bool                          dit_tuned = false;

    // 4-regime steady-clock boot-tuned preferred algorithms for W13, QKVGate, W2, and Wo:
    // Regimes: [1..128] (rep 64), [129..256] (rep 192), [257..512] (rep 384), [513..16384] (rep 768)
    // Matched by exact algo bytes inside hipblasLtMatmulAlgoGetHeuristic(..., 32) -> 0 ms runtime tuning!
    struct TunedOverride {
        int M = 0, K = 0;
        int n_lo = 0, n_hi = 0;
        hipblasLtMatmulAlgo_t algo{};
        bool active = false;
    };
    std::vector<TunedOverride> lt_overrides;

    hipStream_t    stream = nullptr;
    __half*        d_f16_scratch = nullptr;
    size_t         f16_scratch_elems = 0;

    void init(hipStream_t s) {
        stream = s;
        dit_tuned = false;
        lt_plan_clock = 0;
        ROCBLAS_CHECK(rocblas_create_handle(&handle));
        ROCBLAS_CHECK(rocblas_set_stream(handle, stream));
        if (hipblasLtCreate(&lt_handle) == HIPBLAS_STATUS_SUCCESS) {
            // Allocate workspace FIRST, then bind preference to actual allocated bytes!
            if (hipMalloc(&d_lt_ws, lt_ws_bytes) != hipSuccess) {
                d_lt_ws = nullptr;
                lt_ws_bytes = 0;
            }
            if (hipblasLtMatmulPreferenceCreate(&lt_pref) == HIPBLAS_STATUS_SUCCESS) {
                (void)hipblasLtMatmulPreferenceSetAttribute(
                    lt_pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &lt_ws_bytes, sizeof(lt_ws_bytes));
            }
        } else {
            lt_handle = nullptr;
        }
    }

    void destroy() {
        for (auto& [k, pl] : lt_plans) pl.release();
        lt_plans.clear();
        lt_overrides.clear();
        dit_tuned = false;
        lt_plan_clock = 0;
        if (d_lt_ws) { (void)hipFree(d_lt_ws); d_lt_ws = nullptr; }
        if (lt_pref) { (void)hipblasLtMatmulPreferenceDestroy(lt_pref); lt_pref = nullptr; }
        if (lt_handle) { (void)hipblasLtDestroy(lt_handle); lt_handle = nullptr; }
        if (d_f16_scratch) { (void)hipFree(d_f16_scratch); d_f16_scratch = nullptr; f16_scratch_elems = 0; }
        if (handle) { rocblas_destroy_handle(handle); handle = nullptr; }
    }

    // Reclaim oversized d_f16_scratch after extreme requests; returns true if pointer changed/freed
    bool shrink_f16_scratch_to_base() {
        static constexpr size_t BASE_F16_SCRATCH_LIMIT = 4ULL * 1024 * 1024; // 8 MiB
        if (f16_scratch_elems > BASE_F16_SCRATCH_LIMIT && d_f16_scratch) {
            (void)hipFree(d_f16_scratch);
            d_f16_scratch = nullptr;
            f16_scratch_elems = 0;
            return true;
        }
        return false;
    }

    // Boot-time steady-clock autotuner for DiT GEMM shapes (W13, QKVGate, W2, Wo) across 4 N regimes
    // (reuses caller's d_ws -> 0 extra VRAM!)
    void tune_dit_gemms(float* d_ws, size_t ws_bytes) {
        if (!lt_handle || !lt_pref || !d_ws || dit_tuned) return;
        // Max A: 7360*1280 (or 1280*3680), Max B: 3680*768, Max C: 7360*768 (all FP16) = ~34.2 MiB inside d_ws
        const size_t a_bytes = (size_t)7360 * 1280 * sizeof(__half);
        const size_t b_bytes = (size_t)3680 * 768  * sizeof(__half);
        const size_t c_bytes = (size_t)7360 * 768  * sizeof(__half);
        const size_t off_a = 0;
        const size_t off_b = (a_bytes + 255u) & ~size_t(255u);
        const size_t off_c = (off_b + b_bytes + 255u) & ~size_t(255u);
        if (off_c + c_bytes > ws_bytes) return;

        __half* dA = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_ws) + off_a);
        __half* dB = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_ws) + off_b);
        __half* dC = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_ws) + off_c);
        (void)hipMemsetAsync(dA, 0, off_c + c_bytes, stream);

        hipEvent_t e0 = nullptr, e1 = nullptr;
        if (hipEventCreate(&e0) != hipSuccess || hipEventCreate(&e1) != hipSuccess) {
            if (e0) (void)hipEventDestroy(e0);
            if (e1) (void)hipEventDestroy(e1);
            return;
        }
        struct EvGuard { hipEvent_t a, b; ~EvGuard() { (void)hipEventDestroy(a); (void)hipEventDestroy(b); } } eg{e0, e1};

        auto steady_us = [&](hipblasLtMatmulDesc_t md, hipblasLtMatrixLayout_t ad,
                             hipblasLtMatrixLayout_t bd, hipblasLtMatrixLayout_t cd,
                             const hipblasLtMatmulAlgo_t* algo, int warm, int iters) -> float {
            float alpha = 1.0f, beta = 0.0f;
            for (int w = 0; w < warm; ++w) {
                if (hipblasLtMatmul(lt_handle, md, &alpha, dA, ad, dB, bd, &beta,
                                    dC, cd, dC, cd, algo, d_lt_ws, lt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                    return 1e9f;
            }
            if (hipEventRecord(e0, stream) != hipSuccess) return 1e9f;
            for (int r = 0; r < iters; ++r) {
                if (hipblasLtMatmul(lt_handle, md, &alpha, dA, ad, dB, bd, &beta,
                                    dC, cd, dC, cd, algo, d_lt_ws, lt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                    return 1e9f;
            }
            if (hipEventRecord(e1, stream) != hipSuccess || hipEventSynchronize(e1) != hipSuccess) return 1e9f;
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            return ms * 1000.0f / (float)iters;
        };

        struct Target { int M, K, rep_N, n_lo, n_hi; };
        const Target targets[16] = {
            // Tight N regimes so small-N Split-K plans are NEVER misapplied to larger B_eff*S!
            // Regime 0: N in [1..96] (rep 64)
            {7360, 1280,  64,   1,    96},
            {5120, 1280,  64,   1,    96},
            {1280, 3680,  64,   1,    96},
            {1280, 1280,  64,   1,    96},
            // Regime 1: N in [97..224] (rep 160)
            {7360, 1280, 160,  97,   224},
            {5120, 1280, 160,  97,   224},
            {1280, 3680, 160,  97,   224},
            {1280, 1280, 160,  97,   224},
            // Regime 2: N in [225..448] (rep 320)
            {7360, 1280, 320, 225,   448},
            {5120, 1280, 320, 225,   448},
            {1280, 3680, 320, 225,   448},
            {1280, 1280, 320, 225,   448},
            // Regime 3: N in [449..16384] (rep 768)
            {7360, 1280, 768, 449, 16384},
            {5120, 1280, 768, 449, 16384},
            {1280, 3680, 768, 449, 16384},
            {1280, 1280, 768, 449, 16384},
        };
        lt_overrides.clear();
        lt_overrides.reserve(16);
        bool clock_warmed = false;
        for (int ti = 0; ti < 16; ++ti) {
            const auto& tg = targets[ti];
            hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
            struct DescGuard {
                hipblasLtMatmulDesc_t md = nullptr;
                hipblasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
                ~DescGuard() {
                    if (cd) (void)hipblasLtMatrixLayoutDestroy(cd);
                    if (bd) (void)hipblasLtMatrixLayoutDestroy(bd);
                    if (ad) (void)hipblasLtMatrixLayoutDestroy(ad);
                    if (md) (void)hipblasLtMatmulDescDestroy(md);
                }
            } dg;
            bool ok =
                hipblasLtMatmulDescCreate(&dg.md, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulDescSetAttribute(dg.md, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulDescSetAttribute(dg.md, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&dg.ad, HIP_R_16F, (uint64_t)tg.K, (uint64_t)tg.M, (int64_t)tg.K) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&dg.bd, HIP_R_16F, (uint64_t)tg.K, (uint64_t)tg.rep_N, (int64_t)tg.K) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&dg.cd, HIP_R_16F, (uint64_t)tg.M, (uint64_t)tg.rep_N, (int64_t)tg.M) == HIPBLAS_STATUS_SUCCESS;
            if (ok) {
                hipblasLtMatmulHeuristicResult_t hres[8];
                int ret = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(lt_handle, dg.md, dg.ad, dg.bd, dg.cd, dg.cd, lt_pref, 8, hres, &ret) == HIPBLAS_STATUS_SUCCESS && ret > 1) {
                    if (!clock_warmed && hres[0].state == HIPBLAS_STATUS_SUCCESS && hres[0].workspaceSize <= lt_ws_bytes) {
                        (void)steady_us(dg.md, dg.ad, dg.bd, dg.cd, &hres[0].algo, 2, 6); // Lock GPU boost clock once
                        clock_warmed = true;
                    }
                    float h0_us = 1e9f, best_us = 1e9f;
                    int best_i = 0;
                    for (int i = 0; i < ret && i < 8; ++i) {
                        if (hres[i].state != HIPBLAS_STATUS_SUCCESS || hres[i].workspaceSize > lt_ws_bytes) continue;
                        float u = steady_us(dg.md, dg.ad, dg.bd, dg.cd, &hres[i].algo, 1, 3);
                        if (i == 0) h0_us = u;
                        if (u < best_us) { best_us = u; best_i = i; }
                    }
                    if (best_i > 0 && best_us < h0_us * 0.92f) {
                        TunedOverride ov;
                        ov.M = tg.M; ov.K = tg.K; ov.n_lo = tg.n_lo; ov.n_hi = tg.n_hi;
                        ov.algo = hres[best_i].algo;
                        ov.active = true;
                        lt_overrides.push_back(ov);
                    }
                }
            }
        }
        dit_tuned = true;
        // Invalidate any pre-existing cached plans for overridden regimes so they adopt the tuned winners
        if (!lt_overrides.empty()) {
            for (auto& [k, pl] : lt_plans) pl.release();
            lt_plans.clear();
        }
    }

    __half* ensure_f16(size_t elems) {
        if (elems > f16_scratch_elems || d_f16_scratch == nullptr) {
            size_t cap = std::max(elems, (size_t)(1 * 1024 * 1024));
            __half* next_ptr = nullptr;
            if (d_f16_scratch) {
                (void)hipFree(d_f16_scratch);
                d_f16_scratch = nullptr;
                f16_scratch_elems = 0;
            }
            HIP_CHECK(hipMalloc(&next_ptr, cap * sizeof(__half)));
            d_f16_scratch = next_ptr;
            f16_scratch_elems = cap;
        }
        return d_f16_scratch;
    }

    const LtPlan* get_lt_plan(int M, int N, int K, bool out_f16) const {
        if (!lt_handle || !lt_pref) return nullptr;
        LtKey key{M, N, K, out_f16};
        auto it = lt_plans.find(key);
        if (it != lt_plans.end()) {
            it->second.last_used = ++lt_plan_clock;
            return it->second.valid ? &it->second : nullptr;
        }

        // Single-entry LRU eviction: NEVER clears recently prewarmed plans mid-prewarm_lt_plans!
        if (lt_plans.size() >= MAX_LT_PLANS) {
            auto victim = lt_plans.begin();
            for (auto vit = lt_plans.begin(); vit != lt_plans.end(); ++vit) {
                if (vit->second.last_used < victim->second.last_used) victim = vit;
            }
            victim->second.release();
            lt_plans.erase(victim);
        }
        LtPlan pl{};
        hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        hipDataType out_dt = out_f16 ? HIP_R_16F : HIP_R_32F;
        // Check if we have a boot-tuned override for this (M, K, N regime)
        const TunedOverride* matched_ov = nullptr;
        if (out_f16) {
            for (const auto& ov : lt_overrides) {
                if (ov.active && ov.M == M && ov.K == K && N >= ov.n_lo && N <= ov.n_hi) {
                    matched_ov = &ov;
                    break;
                }
            }
        }
        const int req_cnt = matched_ov ? 32 : 4;
        hipblasLtMatmulHeuristicResult_t hres[32];
        int returned = 0;
        bool desc_ok =
            hipblasLtMatmulDescCreate(&pl.mdesc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(pl.mdesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(pl.mdesc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&pl.adesc, HIP_R_16F, (uint64_t)K, (uint64_t)M, (int64_t)K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&pl.bdesc, HIP_R_16F, (uint64_t)K, (uint64_t)N, (int64_t)K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&pl.cdesc, out_dt,    (uint64_t)M, (uint64_t)N, (int64_t)M) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulAlgoGetHeuristic(lt_handle, pl.mdesc, pl.adesc, pl.bdesc, pl.cdesc, pl.cdesc,
                                            lt_pref, req_cnt, hres, &returned) == HIPBLAS_STATUS_SUCCESS &&
            returned > 0;
        int chosen = -1;
        if (desc_ok) {
            if (matched_ov) {
                for (int i = 0; i < returned; ++i) {
                    if (hres[i].state == HIPBLAS_STATUS_SUCCESS && hres[i].workspaceSize <= lt_ws_bytes &&
                        std::memcmp(&hres[i].algo, &matched_ov->algo, sizeof(hipblasLtMatmulAlgo_t)) == 0) {
                        chosen = i;
                        break;
                    }
                }
            }
            if (chosen < 0) {
                for (int i = 0; i < returned; ++i) {
                    if (hres[i].state == HIPBLAS_STATUS_SUCCESS && hres[i].workspaceSize <= lt_ws_bytes) {
                        chosen = i;
                        break;
                    }
                }
            }
        }
        if (chosen >= 0) {
            pl.algo = hres[chosen].algo;
            pl.valid = true;
        } else {
            pl.release();
        }
        pl.last_used = ++lt_plan_clock;
        auto [ins_it, _] = lt_plans.emplace(key, pl);
        return ins_it->second.valid ? &ins_it->second : nullptr;
    }

    // Fast pre-converted F16 input x F16 weight -> F16 or F32 output (FP32 compute accumulate!)
    void gemm_f16_f16(const __half* X16, const __half* W16, __half* Y16, int N, int M, int K, float beta = 0.0f) const {
        const float alpha = 1.0f;
        if (const LtPlan* pl = get_lt_plan(M, N, K, true)) {
            if (hipblasLtMatmul(lt_handle, pl->mdesc, &alpha, W16, pl->adesc, X16, pl->bdesc,
                                &beta, Y16, pl->cdesc, Y16, pl->cdesc, &pl->algo,
                                d_lt_ws, lt_ws_bytes, stream) == HIPBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        ROCBLAS_CHECK(rocblas_gemm_ex(
            handle, rocblas_operation_transpose, rocblas_operation_none,
            M, N, K, &alpha,
            W16, rocblas_datatype_f16_r, K,
            X16, rocblas_datatype_f16_r, K,
            &beta,
            Y16, rocblas_datatype_f16_r, M,
            Y16, rocblas_datatype_f16_r, M,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    }

    void gemm_f16_f32(const __half* X16, const __half* W16, float* Y32, int N, int M, int K, float beta = 0.0f) const {
        const float alpha = 1.0f;
        if (const LtPlan* pl = get_lt_plan(M, N, K, false)) {
            if (hipblasLtMatmul(lt_handle, pl->mdesc, &alpha, W16, pl->adesc, X16, pl->bdesc,
                                &beta, Y32, pl->cdesc, Y32, pl->cdesc, &pl->algo,
                                d_lt_ws, lt_ws_bytes, stream) == HIPBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        ROCBLAS_CHECK(rocblas_gemm_ex(
            handle, rocblas_operation_transpose, rocblas_operation_none,
            M, N, K, &alpha,
            W16, rocblas_datatype_f16_r, K,
            X16, rocblas_datatype_f16_r, K,
            &beta,
            Y32, rocblas_datatype_f32_r, M,
            Y32, rocblas_datatype_f32_r, M,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    }

    void linear(
            const float* X,
            const GpuTensor& W,
            const GpuTensor* bias,
            float* Y,
            int N, int M, int K,
            float beta = 0.0f) {
        if (N <= 0 || M <= 0 || K <= 0) return;
        const float alpha = 1.0f;
        if (W.is_f16()) {
            size_t x_elems = (size_t)N * K;
            __half* x16 = ensure_f16(x_elems);
            ird_f32_to_f16_kernel<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(X, x16, x_elems);
            gemm_f16_f32(x16, W.f16(), Y, N, M, K, beta);
        } else {
            ROCBLAS_CHECK(rocblas_sgemm(
                handle, rocblas_operation_transpose, rocblas_operation_none,
                M, N, K, &alpha, W.f32(), K, X, K, &beta, Y, M));
        }
        if (bias && bias->ptr) {
            size_t tot = (size_t)N * M;
            ird_add_bias_kernel<<<(int)((tot + 255) / 256), 256, 0, stream>>>(Y, bias->f32(), N, M);
        }
    }

    void sgemm_tn(const float* A_mk, const float* B_nk, float* C_nm, int M, int N, int K, float beta = 0.0f) {
        const float alpha = 1.0f;
        ROCBLAS_CHECK(rocblas_sgemm(
            handle, rocblas_operation_transpose, rocblas_operation_none,
            M, N, K, &alpha, A_mk, K, B_nk, K, &beta, C_nm, M));
    }
};
