#pragma once

#include "rdna_ird_encoders.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Irodori-TTS v5-Small 12-Layer RF-DiT / MeanFlow Engine (Turbo RDNA-HIP)
//   - Precomputed 40-step AdaLN table (batched GEMM before loop -> 0 N=1 SGEMMs!)
//   - Zero-extra-VRAM contiguous fused QKVGate [5120,1280] & W13 [7360,1280] F16 GEMMs
//   - 8-warp RDNA 4+3 FP16 WMMA FlashAttention-2 + fused Sigmoid Gate -> F16 out
//   - GPU-indexed 1-Step HIP Graph Capture per CFG regime (eliminates WDDM overhead!)
//   - Built-in MeanFlow (delta_cond_module) + PEFT LoRA runtime GPU patcher
// ============================================================================

__global__ __launch_bounds__(1, 1)
void ird_set_step_idx_kernel(int32_t* __restrict__ d_step, int32_t val) {
    *d_step = val;
}

__global__ __launch_bounds__(1, 1)
void ird_inc_step_idx_kernel(int32_t* __restrict__ d_step) {
    (*d_step) += 1;
}

// Batched sinusoidal timestep embedding: ts[n_steps] -> out[n_steps, 512]
__global__ __launch_bounds__(256, 2)
void ird_timestep_embed_batch_kernel(const float* __restrict__ ts, float* __restrict__ out, int n_steps, int dim) {
    int s = blockIdx.x;
    int half = dim >> 1;
    int i = threadIdx.x;
    if (s >= n_steps || i >= half) return;
    float log_10000 = 9.210340371976184f;
    float freq = 1000.0f * expf(-log_10000 * (float)i / (float)half);
    float arg = ts[s] * freq;
    float sn, cs;
    sincosf(arg, &sn, &cs);
    float* row = out + (size_t)s * dim;
    row[i]        = cs;
    row[half + i] = sn;
}

// Step-indexed Fused RMSNorm + AdaLN -> DIRECT F16 output (register-cached x for DIM=1280 -> 1 VRAM read!)
//   adaln_table layout: [num_steps, 24, 3, 1280] where c=0 shift, c=1 scale, c=2 precomputed tanh(gate)
__global__ __launch_bounds__(256, 4)
void ird_adaln_apply_f16_step_kernel(
        const float*   __restrict__ x,           // [N, 1280]
        const float*   __restrict__ adaln_table, // [num_steps, 24, 3, 1280]
        const int32_t* __restrict__ d_step,
        int block_slot,
        __half*        __restrict__ h_f16,       // [N, 1280]
        int rows, int D, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t)r * D;
    __half* yr = h_f16 + (size_t)r * D;

    float xv[5];
    float ss = 0.0f;
    if (D == 1280) {
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            float v = xr[tid + k * 256];
            xv[k] = v;
            ss = __fmaf_rn(v, v, ss);
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float v = xr[d];
            ss = __fmaf_rn(v, v, ss);
        }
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

    int step = *d_step;
    const float* base = adaln_table + ((size_t)step * 24 + block_slot) * (3 * D);
    const float* shift = base;
    const float* scale = base + D;
    if (D == 1280) {
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            int d = tid + k * 256;
            yr[d] = __float2half_rn(xv[k] * inv * (1.0f + scale[d]) + shift[d]);
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            yr[d] = __float2half_rn(xr[d] * inv * (1.0f + scale[d]) + shift[d]);
        }
    }
}

// FUSED Gated Residual (FP16 sub -> FP32 x) + Next RMSNorm + AdaLN -> FP16 h_f16!
// Eliminates 23 residual launches/step (690 Graph nodes) AND 46 global [N, 1280] FP32 VRAM passes/step!
// Uses precomputed tanh(gate) in adaln_table[step, res_slot, 2, d] (100% FP32 bit-exact, 0 spills!).
__global__ __launch_bounds__(256, 4)
void ird_adaln_gated_res_next_f16_step_kernel(
        float*         __restrict__ x,           // [N, 1280] in/out FP32 residual stream
        const __half*  __restrict__ sub16,       // [N, 1280] FP16 sublayer output
        const float*   __restrict__ adaln_table, // [num_steps, 24, 3, 1280] (c=2 is tanh(gate))
        const int32_t* __restrict__ d_step,
        int res_slot,
        int next_slot,
        __half*        __restrict__ h_f16,       // [N, 1280] FP16 modulated input for next sublayer
        int rows, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    int step = *d_step;
    const float* gate  = adaln_table + ((size_t)step * 24 + res_slot)  * (3 * 1280) + 2 * 1280;
    const float* nbase = adaln_table + ((size_t)step * 24 + next_slot) * (3 * 1280);
    const float* shift = nbase;
    const float* scale = nbase + 1280;

    float* xr = x + (size_t)r * 1280;
    const __half* sr = sub16 + (size_t)r * 1280;
    __half* yr = h_f16 + (size_t)r * 1280;

    float xv[5];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int d = tid + k * 256;
        float v = __fmaf_rn(gate[d], __half2float(sr[d]), xr[d]);
        xr[d] = v;
        xv[k] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        sm[0] = rsqrtf(tot * (1.0f / 1280.0f) + eps);
    }
    __syncthreads();
    float inv = sm[0];

    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int d = tid + k * 256;
        yr[d] = __float2half_rn(xv[k] * inv * (1.0f + scale[d]) + shift[d]);
    }
}

// FUSED Final Layer Gated Residual (FP16 sub -> FP32 x) + Final RMSNorm -> FP32 d_out_normed!
__global__ __launch_bounds__(256, 4)
void ird_adaln_gated_res_out_rmsnorm_f16_step_kernel(
        float*         __restrict__ x,           // [N, 1280] in/out FP32
        const __half*  __restrict__ sub16,       // [N, 1280] FP16 final MLP output
        const float*   __restrict__ adaln_table, // [num_steps, 24, 3, 1280] (c=2 is tanh(gate))
        const int32_t* __restrict__ d_step,
        int res_slot,
        const float*   __restrict__ out_norm_w,  // [1280] FP32
        float*         __restrict__ out_f32,     // [N, 1280] FP32 (cannot alias sub16!)
        int rows, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    int step = *d_step;
    const float* gate = adaln_table + ((size_t)step * 24 + res_slot) * (3 * 1280) + 2 * 1280;
    float* xr = x + (size_t)r * 1280;
    const __half* sr = sub16 + (size_t)r * 1280;
    float* yr = out_f32 + (size_t)r * 1280;

    float xv[5];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int d = tid + k * 256;
        float v = __fmaf_rn(gate[d], __half2float(sr[d]), xr[d]);
        xr[d] = v;
        xv[k] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        sm[0] = rsqrtf(tot * (1.0f / 1280.0f) + eps);
    }
    __syncthreads();
    float inv = sm[0];

    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int d = tid + k * 256;
        yr[d] = xv[k] * inv * out_norm_w[d];
    }
}

// Step-indexed Residual Gate (FP16 sub -> FP32 x): x[r, d] += gate_tanh * float(sub[r, d])
__global__ __launch_bounds__(256, 4)
void ird_adaln_gated_res_f16_step_kernel(
        float*         __restrict__ x,
        const __half*  __restrict__ sub,
        const float*   __restrict__ adaln_table,
        const int32_t* __restrict__ d_step,
        int block_slot,
        int rows, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)rows * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    int step = *d_step;
    const float* gate = adaln_table + ((size_t)step * 24 + block_slot) * (3 * D) + 2 * D;
    x[idx] += gate[d] * __half2float(sub[idx]);
}

// Step-indexed Residual Gate: x[r, d] += gate_tanh * sub[r, d]
__global__ __launch_bounds__(256, 4)
void ird_adaln_gated_res_step_kernel(
        float*         __restrict__ x,
        const float*   __restrict__ sub,
        const float*   __restrict__ adaln_table,
        const int32_t* __restrict__ d_step,
        int block_slot,
        int rows, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)rows * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    int step = *d_step;
    const float* gate = adaln_table + ((size_t)step * 24 + block_slot) * (3 * D) + 2 * D;
    x[idx] += gate[d] * sub[idx];
}

struct IrdLayerCtxPtrs16 {
    __half *kt, *vt, *ku, *vu, *ks, *vs, *kv_vc, *vv_vc, *kst, *vst, *kp, *vp;
};

// Fused Split QKVGate [B_eff*S, 4*D] F16 -> Head-Major Q[B,H,S,64] + compact K_self/V_self[B,H,S,64] F16
//   Includes exact FP32 per-head RMSNorm (q_norm, k_norm), fast exp2f half_rotary RoPE, and __half2 vectorized I/O!
//   1 warp (32 lanes) handles 1 (b, s, h) -> 2 elements per lane = (2*lane, 2*lane+1) -> ZERO LDS, ZERO spills!
__global__ __launch_bounds__(128, 4)
void ird_split_qkvg_rope_f16_kernel(
        const __half* __restrict__ qkvg,   // [B_eff * S, 4 * 1280] F16
        const float*  __restrict__ q_norm, // [20, 64] FP32
        const float*  __restrict__ k_norm, // [20, 64] FP32
        __half*       __restrict__ Q_out,  // [B_eff, 20, S, 64] F16
        __half*       __restrict__ K_self, // [B_eff, 20, S, 64] F16 (compact: no context copy!)
        __half*       __restrict__ V_self, // [B_eff, 20, S, 64] F16
        int B_eff, int S, int H, float eps) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int work = blockIdx.x * 4 + wid;
    int tot  = B_eff * S * H;
    if (work >= tot) return;

    int h  = work % H;
    int bs = work / H;
    int b  = bs / S;
    int s  = bs - b * S;
    int D  = H * 64;

    const __half* row = qkvg + (size_t)bs * (4 * D);
    const __half* qp  = row + 0 * D + h * 64;
    const __half* kp  = row + 1 * D + h * 64;
    const __half* vp  = row + 2 * D + h * 64;

    int d0 = lane * 2;
    int d1 = d0 + 1;
    __half2 qh = *reinterpret_cast<const __half2*>(qp + d0);
    __half2 kh = *reinterpret_cast<const __half2*>(kp + d0);
    __half2 vh = *reinterpret_cast<const __half2*>(vp + d0);
    float q0 = __low2float(qh), q1 = __high2float(qh);
    float k0 = __low2float(kh), k1 = __high2float(kh);

    float qss = warp_reduce_sum32(q0 * q0 + q1 * q1);
    float kss = warp_reduce_sum32(k0 * k0 + k1 * k1);
    float qinv = rsqrtf(qss * (1.0f / 64.0f) + eps);
    float kinv = rsqrtf(kss * (1.0f / 64.0f) + eps);

    const float* qw = q_norm + (size_t)h * 64;
    const float* kw = k_norm + (size_t)h * 64;
    q0 = q0 * qinv * qw[d0]; q1 = q1 * qinv * qw[d1];
    k0 = k0 * kinv * kw[d0]; k1 = k1 * kinv * kw[d1];

    // half_rotary: rotate first H/2 heads only (heads 0..9); exact precomputed 10000^(-2*lane/64) table!
    if (h < (H >> 1)) {
        static constexpr float ROPE_INV_FREQ[32] = {
            1.00000000e+00f, 7.49894209e-01f, 5.62341325e-01f, 4.21696503e-01f,
            3.16227766e-01f, 2.37137371e-01f, 1.77827941e-01f, 1.33352143e-01f,
            1.00000000e-01f, 7.49894209e-02f, 5.62341325e-02f, 4.21696503e-02f,
            3.16227766e-02f, 2.37137371e-02f, 1.77827941e-02f, 1.33352143e-02f,
            1.00000000e-02f, 7.49894209e-03f, 5.62341325e-03f, 4.21696503e-03f,
            3.16227766e-03f, 2.37137371e-03f, 1.77827941e-03f, 1.33352143e-03f,
            1.00000000e-03f, 7.49894209e-04f, 5.62341325e-04f, 4.21696503e-04f,
            3.16227766e-04f, 2.37137371e-04f, 1.77827941e-04f, 1.33352143e-04f
        };
        float ang = (float)s * ROPE_INV_FREQ[lane];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float rq0 = q0 * cs - q1 * sn, rq1 = q0 * sn + q1 * cs;
        float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
        q0 = rq0; q1 = rq1;
        k0 = rk0; k1 = rk1;
    }

    size_t bh = (size_t)b * H + h;
    size_t off_s = (bh * S + s) * 64 + d0;
    *reinterpret_cast<__half2*>(Q_out  + off_s) = __floats2half2_rn(q0, q1);
    *reinterpret_cast<__half2*>(K_self + off_s) = __floats2half2_rn(k0, k1);
    *reinterpret_cast<__half2*>(V_self + off_s) = vh;
}

// 4-Warp (64 Q / CTA) Zero-Copy ContextKV + Mask-Skip + Zero-Bank-Conflict WMMA FlashAttention-2
//   - Doubles CTA count vs 8-warp -> saturates all 56 RX 9070 CUs on B_eff=1 & short/med sequences!
//   - Zero-copy ContextKV: reads shared 1-copy ContextKV directly from L2/Infinity Cache (eliminates 360 fill launches!)
//   - Uniform __ballot tile & sub-tile mask skipping: 0 global loads / 0 WMMA on dropped CFG branches!
//   - 16-byte global loads + XOR-swizzled sK[32][64] + zero-conflict sV_T[64][40] (9.2 KB LDS -> high occupancy, 0 spills!)
template <bool HAS_SPK_SCALE>
#if defined(__HIP_DEVICE_COMPILE__) && RDNA_IRD_GFX11
__global__ __launch_bounds__(128, 1)
#else
__global__ __launch_bounds__(128, 2)
#endif
void ird_flash_attn_wmma_gated_f16_step_kernel(
        const __half*  __restrict__ q_f16,       // [B_eff, H, Sq, 64]
        const __half*  __restrict__ k_self,      // [B_eff, H, Sq, 64]
        const __half*  __restrict__ v_self,      // [B_eff, H, Sq, 64]
        IrdLayerCtxPtrs16           ctx,         // shared 1-copy [H, Len, 64] ContextKV ptrs
        const uint8_t* __restrict__ use_untag_all, // [num_steps, max_B]
        const uint8_t* __restrict__ key_mask_all,  // [num_steps, max_B, Sk]
        const int32_t* __restrict__ d_step,
        const float*   __restrict__ d_spk_sc_all,  // [num_steps] optional per-step speaker KV scale (only read when HAS_SPK_SCALE)
        int max_B,
        const __half*  __restrict__ qkvg_f16,
        __half*        __restrict__ out_f16,
        int Sq, int St, int Ss, int Sv, int Sst, int Sp, int H) {
#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_IRD_GFX12 || RDNA_IRD_GFX11)
    const int q_blk = blockIdx.x;
    const int h     = blockIdx.y;
    const int b     = blockIdx.z;
    const int tid   = threadIdx.x; // 0..127 (4 warps)
    const int wid   = tid >> 5;    // 0..3
    const int lane  = tid & 31;
    const int ln_r  = lane & 15;
    const int ln_h  = lane >> 4;

    const int q_wave0 = q_blk * 64 + wid * 16;
    const int t_q = q_wave0 + ln_r;
    const int D = H * 64;
    const int Sk = Sq + St + Ss + Sv + Sst + Sp;
    const int step = *d_step;
    const uint8_t uu = use_untag_all[(size_t)step * max_B + b];
    [[maybe_unused]] const float spk_sc = (HAS_SPK_SCALE && d_spk_sc_all) ? d_spk_sc_all[step] : 1.0f;

    const __half* q_head      = q_f16  + (size_t)(b * H + h) * Sq * 64;
    const __half* k_self_head = k_self + (size_t)(b * H + h) * Sq * 64;
    const __half* v_self_head = v_self + (size_t)(b * H + h) * Sq * 64;
    const uint8_t* km_row = key_mask_all + ((size_t)step * max_B + b) * Sk;

#if RDNA_IRD_GFX12
    ird_v8h Q_reg[4];
    if (t_q < Sq) {
        const __half* qp = q_head + (size_t)t_q * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) Q_reg[dt] = *reinterpret_cast<const ird_v8h*>(qp + dt * 16 + ln_h * 8);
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
        for (int dt = 0; dt < 4; ++dt) Q_reg[dt] = *reinterpret_cast<const ird_v16h*>(qp + dt * 16);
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

    // 9.2 KB zero-bank-conflict LDS: 16-half XOR-swizzled sK[32][64] + stride-40 sV_T[64][40]
    alignas(32) __shared__ __half sK[32][64];
    alignas(32) __shared__ __half sV_T[64][40];

    constexpr float LOG2E_OVER_8 = 1.4426950408889634f * 0.125f;
    const ird_v8h v8_zero = {0,0,0,0,0,0,0,0};
    const int row_local = tid >> 3;     // 0..15
    const int c8        = tid & 7;      // 0..7
    const int col8      = c8 << 3;      // 0, 8, ..., 56
    const int g_in      = c8 >> 1;      // 0..3
    const int sub8_in   = c8 & 1;       // 0..1

    for (int kv0 = 0; kv0 < Sk; kv0 += 32) {
        // Uniform 32-key mask check across all warps -> skips fully masked CFG tiles with ZERO global loads or WMMA!
        uint32_t tile_mask = (uint32_t)__ballot((kv0 + lane < Sk) && (km_row[kv0 + lane] != 0));
        if (tile_mask == 0u) continue;

        const bool pure_self = (kv0 + 32 <= Sq);
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int t32 = row_local + iter * 16;
            const __half* kptr = nullptr;
            const __half* vptr = nullptr;
            bool is_spk_key = false;
            if ((tile_mask >> t32) & 1u) {
                int tk = kv0 + t32;
                if (pure_self || tk < Sq) {
                    kptr = k_self_head + (size_t)tk * 64;
                    vptr = v_self_head + (size_t)tk * 64;
                } else {
                    int r = tk - Sq;
                    if (r < St) {
                        const __half* sk = (ctx.ku && uu) ? ctx.ku : ctx.kt;
                        const __half* sv = (ctx.vu && uu) ? ctx.vu : ctx.vt;
                        size_t o = ((size_t)h * St + r) * 64;
                        kptr = sk + o; vptr = sv + o;
                    } else {
                        r -= St;
                        if (r < Ss) {
                            size_t o = ((size_t)h * Ss + r) * 64;
                            kptr = ctx.ks + o; vptr = ctx.vs + o;
                            is_spk_key = true;
                        } else {
                            r -= Ss;
                            if (r < Sv) {
                                size_t o = ((size_t)h * Sv + r) * 64;
                                kptr = ctx.kv_vc + o; vptr = ctx.vv_vc + o;
                            } else {
                                r -= Sv;
                                if (r < Sst) {
                                    size_t o = ((size_t)h * Sst + r) * 64;
                                    kptr = ctx.kst + o; vptr = ctx.vst + o;
                                } else {
                                    r -= Sst;
                                    size_t o = ((size_t)h * Sp + r) * 64;
                                    kptr = ctx.kp + o; vptr = ctx.vp + o;
                                }
                            }
                        }
                    }
                }
            }
            // Sequential K then V store keeps live VGPR footprint minimal (<=112 VGPRs on RDNA 4!)
            ird_v8h kv = kptr ? *reinterpret_cast<const ird_v8h*>(kptr + col8) : v8_zero;
            if constexpr (HAS_SPK_SCALE) {
                if (spk_sc != 1.0f && is_spk_key) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float f = (float)kv[j] * spk_sc;
                        kv[j] = (_Float16)fmaxf(-65504.0f, fminf(65504.0f, f));
                    }
                }
            }
            int swiz_k = ((g_in ^ (t32 & 3)) << 4) + (sub8_in << 3);
            *reinterpret_cast<ird_v8h*>(&sK[t32][swiz_k]) = kv;

            ird_v8h vv = vptr ? *reinterpret_cast<const ird_v8h*>(vptr + col8) : v8_zero;
            if constexpr (HAS_SPK_SCALE) {
                if (spk_sc != 1.0f && is_spk_key) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float f = (float)vv[j] * spk_sc;
                        vv[j] = (_Float16)fmaxf(-65504.0f, fminf(65504.0f, f));
                    }
                }
            }
            const __half* vp8 = reinterpret_cast<const __half*>(&vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int k_idx = (j + c8) & 7;
                sV_T[col8 + k_idx][t32] = vp8[k_idx];
            }
        }
        __syncthreads();

        if (q_wave0 < Sq) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t sub_mask = (sub == 0) ? (tile_mask & 0xFFFFu) : (tile_mask >> 16);
                if (sub_mask == 0u) continue;
                int kv_off = sub * 16;

                ird_v8f S_acc = {0,0,0,0,0,0,0,0};
                int row_k = kv_off + ln_r;
                int r_sw = row_k & 3;
#if RDNA_IRD_GFX12
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    int sw_col = ((dt ^ r_sw) << 4) + (ln_h << 3);
                    ird_v8h vk = *reinterpret_cast<const ird_v8h*>(__builtin_assume_aligned(&sK[row_k][sw_col], 16));
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vk, Q_reg[dt], S_acc);
                }
#elif RDNA_IRD_GFX11
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    int sw_col = (dt ^ r_sw) << 4;
                    ird_v16h vk = *reinterpret_cast<const ird_v16h*>(__builtin_assume_aligned(&sK[row_k][sw_col], 32));
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vk, Q_reg[dt], S_acc);
                }
#endif

                float m_tile = -1e30f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int k_rel = wmma_out_row(i, ln_h);
                    float s = ((sub_mask >> k_rel) & 1u) ? (S_acc[i] * LOG2E_OVER_8) : -1e30f;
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
                    const __half* vp_row = &sV_T[dt * 16 + ln_r][kv_off];
                    ird_v8h vlo = *reinterpret_cast<const ird_v8h*>(__builtin_assume_aligned(vp_row + 0, 16));
                    ird_v8h vhi = *reinterpret_cast<const ird_v8h*>(__builtin_assume_aligned(vp_row + 8, 16));
                    ird_v16h vv;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { vv[j] = vlo[j]; vv[8 + j] = vhi[j]; }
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
    #error "Requires RDNA 3 or RDNA 4"
#endif
}

__global__ __launch_bounds__(256, 4)
void ird_repeat_batch_kernel(const float* __restrict__ src, float* __restrict__ dst, int B_eff, int S, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t row_elems = (size_t)S * D;
    size_t tot = (size_t)B_eff * row_elems;
    if (idx >= tot) return;
    dst[idx] = src[idx % row_elems];
}

// Step-indexed CFG Euler update (reads t, dt, scales[step, 0..B_eff-1] directly on GPU for HIP Graph!)
__global__ __launch_bounds__(256, 4)
void ird_cfg_euler_step_indexed_kernel(
        const float*   __restrict__ v_all,      // [B_eff, N]
        const float*   __restrict__ scales_all, // [num_steps, max_B]
        const float*   __restrict__ t_all,      // [num_steps]
        const float*   __restrict__ dt_all,     // [num_steps]
        const int32_t* __restrict__ d_step,
        int max_B,
        float*         __restrict__ x_t,        // [N]
        int B_eff, int N,
        float rescale_k, float rescale_sigma) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    int step = *d_step;
    const float* scales = scales_all + (size_t)step * max_B;
    float t  = t_all[step];
    float dt = dt_all[step];

    float v0 = v_all[i];
    float v = v0;
    for (int b = 1; b < B_eff; ++b) {
        v += scales[b] * (v0 - v_all[(size_t)b * N + i]);
    }
    if (rescale_k > 0.0f && t > 1e-6f && t < 1.0f) {
        float omt = 1.0f - t;
        float inv_t2 = 1.0f / (t * t);
        float snr = (omt * omt) * inv_t2;
        float s2 = rescale_sigma * rescale_sigma;
        float denom = snr * s2 / rescale_k + 1.0f;
        float ratio = (snr * s2 + 1.0f) / denom;
        // Exact algebraic cancellation of /omt near t->1: (ratio - 1)/omt = (omt/t^2 * s2 * (1 - 1/k)) / denom
        float ratio_m1_over_omt = (omt * inv_t2 * s2 * (1.0f - 1.0f / rescale_k)) / denom;
        v = __fmaf_rn(ratio, v, ratio_m1_over_omt * x_t[i]);
    }
    x_t[i] += v * dt;
}

template <bool DST_F16>
__global__ __launch_bounds__(256, 4)
void ird_apply_lora_delta_kernel(void* __restrict__ W_dst, const float* __restrict__ delta, float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    if constexpr (DST_F16) {
        __half* w = reinterpret_cast<__half*>(W_dst);
        w[i] = __float2half_rn(__half2float(w[i]) + scale * delta[i]);
    } else {
        float* w = reinterpret_cast<float*>(W_dst);
        w[i] += scale * delta[i];
    }
}

template <bool DST_F16>
__global__ __launch_bounds__(256, 4)
void ird_set_lora_scale_kernel(
        void* __restrict__ W_dst,
        const void* __restrict__ W_base,
        const float* __restrict__ delta,
        float scale,
        size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    if constexpr (DST_F16) {
        const __half* b = reinterpret_cast<const __half*>(W_base);
        __half* w = reinterpret_cast<__half*>(W_dst);
        w[i] = __float2half_rn(__half2float(b[i]) + scale * delta[i]);
    } else {
        const float* b = reinterpret_cast<const float*>(W_base);
        float* w = reinterpret_cast<float*>(W_dst);
        w[i] = b[i] + scale * delta[i];
    }
}

// De-interleave silu(cond3) [n_steps, 3*D] into 3 contiguous [n_steps, D] buffers ONCE before 24-slot loop!
__global__ __launch_bounds__(256, 4)
void ird_deinterleave_cond3_kernel(
        const float* __restrict__ src3, // [n_steps, 3*D]
        float* __restrict__ dst0,       // [n_steps, D]
        float* __restrict__ dst1,       // [n_steps, D]
        float* __restrict__ dst2,       // [n_steps, D]
        int n_steps, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)n_steps * D;
    if (idx >= tot) return;
    int s = (int)(idx / D);
    int d = (int)(idx % D);
    const float* row = src3 + (size_t)s * (3 * D);
    dst0[idx] = row[0 * D + d];
    dst1[idx] = row[1 * D + d];
    dst2[idx] = row[2 * D + d];
}

// Directly scatter cond3[s, c, d] + up[s, d] -> adaln_table[s, slot, c, d] (precomputes tanh(gate) for c==2!)
__global__ __launch_bounds__(256, 4)
void ird_adaln_write_slice_kernel(
        float* __restrict__ adaln_table, // [n_steps, 24, 3, D]
        const float* __restrict__ cond3, // [n_steps, 3, D]
        const float* __restrict__ up,    // [n_steps, D]
        int n_steps, int slot, int c, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)n_steps * D;
    if (idx >= tot) return;
    int s = (int)(idx / D);
    int d = (int)(idx % D);
    float val = cond3[((size_t)s * 3 + c) * D + d] + up[idx];
    if (c == 2) val = tanhf(val);
    adaln_table[(((size_t)s * 24 + slot) * 3 + c) * D + d] = val;
}

// ============================================================================
// Synthesis Parameters (mirrors SamplingRequest)
// ============================================================================
struct IrdSynthParams {
    std::string text;
    std::string voice_caption;
    std::string style_caption;
    int   num_steps = 40;
    uint32_t seed = 42;
    float seconds = 0.0f;
    float max_seconds = 60.0f;
    float duration_scale = 1.0f;
    float cfg_scale_text = 3.0f;
    float cfg_scale_speaker = 5.0f;
    float cfg_scale_voice = 3.0f;
    float cfg_scale_style = 5.0f;
    float cfg_scale_tag = 5.0f;
    float cfg_min_t = 0.5f;
    float cfg_max_t = 1.0f;
    float cfg_min_t_voice = 0.7f;
    float cfg_min_t_style = 0.7f;
    float cfg_min_t_tag = 0.7f;
    bool  sway_schedule = false;
    float sway_coeff = -1.0f;
    float truncation_factor = 0.0f;
    float rescale_k = 0.0f;
    float rescale_sigma = 0.0f;
    float speaker_kv_scale = 0.0f;
    float speaker_kv_min_t = 0.9f;
    bool  trim_tail = true;
    int   tail_window_size = 20;
    float tail_std_threshold = 0.05f;
    float tail_mean_threshold = 0.1f;
    float lora_scale = -1.0f; // < 0 => use engine default --lora-scale
};

struct RfDitRunner {
    static constexpr int LAT_DIM  = 32;
    static constexpr int DIM      = 1280;
    static constexpr int HEADS    = 20;
    static constexpr int MLP_DIM  = 3680;
    static constexpr int ADALN_R  = 192;
    static constexpr int N_LAYERS = 12;

    struct AdaLnW {
        const GpuTensor *shift_dn, *shift_up_w, *shift_up_b;
        const GpuTensor *scale_dn, *scale_up_w, *scale_up_b;
        const GpuTensor *gate_dn,  *gate_up_w,  *gate_up_b;
    };
    struct BlockW {
        const GpuTensor *wq, *wk, *wv, *wo, *gate;
        const GpuTensor *q_norm, *k_norm;
        const GpuTensor *wk_text, *wv_text;
        const GpuTensor *wk_spk,  *wv_spk;
        const GpuTensor *wk_voice,*wv_voice;
        const GpuTensor *wk_style,*wv_style;
        const GpuTensor *wk_lat,  *wv_lat;
        const GpuTensor *w1, *w2, *w3;
        AdaLnW attn_adaln;
        AdaLnW mlp_adaln;
        bool fused_qkvg_f16 = false;
        bool fused_w13_f16  = false;
    };

    const GpuTensor *cond0 = nullptr, *cond2 = nullptr, *cond4 = nullptr;
    const GpuTensor *dcond0 = nullptr, *dcond2 = nullptr, *dcond4 = nullptr;
    const GpuTensor *in_w = nullptr, *in_b = nullptr;
    const GpuTensor *out_norm = nullptr, *out_w = nullptr, *out_b = nullptr;
    BlockW blocks[N_LAYERS];
    bool is_meanflow = false;

    // Precomputed per-layer ContextKV cache (stored directly as FP16 head-major [H, Len, 64]!)
    __half* d_ctx_kv16 = nullptr;
    size_t  ctx_kv16_cap = 0;

    // Precomputed per-step AdaLN table [max_steps, 24, 3, 1280] FP32
    float*  d_adaln_table = nullptr;
    size_t  adaln_cap_steps = 0;

    ~RfDitRunner() {
        if (d_ctx_kv16)    { (void)hipFree(d_ctx_kv16);    d_ctx_kv16 = nullptr; }
        if (d_adaln_table) { (void)hipFree(d_adaln_table); d_adaln_table = nullptr; }
    }

    void bind(const RirdModelStore& store) {
        cond0 = &store.req("cond_module.0.weight");
        cond2 = &store.req("cond_module.2.weight");
        cond4 = &store.req("cond_module.4.weight");
        dcond0 = store.opt("delta_cond_module.0.weight");
        dcond2 = store.opt("delta_cond_module.2.weight");
        dcond4 = store.opt("delta_cond_module.4.weight");
        is_meanflow = (dcond0 != nullptr && dcond2 != nullptr && dcond4 != nullptr);

        in_w     = &store.req("in_proj.weight");
        in_b     = &store.req("in_proj.bias");
        out_norm = &store.req("out_norm.weight");
        out_w    = &store.req("out_proj.weight");
        out_b    = &store.req("out_proj.bias");

        auto bind_adaln = [&](const std::string& p, AdaLnW& a) {
            a.shift_dn   = &store.req(p + "shift_down.weight");
            a.shift_up_w = &store.req(p + "shift_up.weight");
            a.shift_up_b = &store.req(p + "shift_up.bias");
            a.scale_dn   = &store.req(p + "scale_down.weight");
            a.scale_up_w = &store.req(p + "scale_up.weight");
            a.scale_up_b = &store.req(p + "scale_up.bias");
            a.gate_dn    = &store.req(p + "gate_down.weight");
            a.gate_up_w  = &store.req(p + "gate_up.weight");
            a.gate_up_b  = &store.req(p + "gate_up.bias");
        };

        for (int i = 0; i < N_LAYERS; ++i) {
            std::string p = "blocks." + std::to_string(i) + ".";
            auto& B = blocks[i];
            B.wq       = &store.req(p + "attention.wq.weight");
            B.wk       = &store.req(p + "attention.wk.weight");
            B.wv       = &store.req(p + "attention.wv.weight");
            B.wo       = &store.req(p + "attention.wo.weight");
            B.gate     = &store.req(p + "attention.gate.weight");
            B.q_norm   = &store.req(p + "attention.q_norm.weight");
            B.k_norm   = &store.req(p + "attention.k_norm.weight");
            B.wk_text  = &store.req(p + "attention.wk_text.weight");
            B.wv_text  = &store.req(p + "attention.wv_text.weight");
            B.wk_spk   = &store.req(p + "attention.wk_speaker.weight");
            B.wv_spk   = &store.req(p + "attention.wv_speaker.weight");
            B.wk_voice = &store.req(p + "attention.wk_voice.weight");
            B.wv_voice = &store.req(p + "attention.wv_voice.weight");
            B.wk_style = &store.req(p + "attention.wk_style.weight");
            B.wv_style = &store.req(p + "attention.wv_style.weight");
            B.wk_lat   = &store.req(p + "attention.wk_latent.weight");
            B.wv_lat   = &store.req(p + "attention.wv_latent.weight");
            B.w1       = &store.req(p + "mlp.w1.weight");
            B.w2       = &store.req(p + "mlp.w2.weight");
            B.w3       = &store.req(p + "mlp.w3.weight");
            bind_adaln(p + "attention_adaln.", B.attn_adaln);
            bind_adaln(p + "mlp_adaln.",       B.mlp_adaln);

            // Validate all DiT block GEMM weights are device-resident FP16 (prevent silent dtype misinterpretation)
            auto req_f16 = [](const GpuTensor* g, const char* lbl) {
                if (!g || g->is_host || !g->is_f16())
                    throw std::runtime_error(std::string("DiT block weight must be GPU FP16: ") + lbl);
            };
            req_f16(B.wq, "wq"); req_f16(B.wk, "wk"); req_f16(B.wv, "wv");
            req_f16(B.wo, "wo"); req_f16(B.gate, "gate");
            req_f16(B.w1, "w1"); req_f16(B.w2, "w2"); req_f16(B.w3, "w3");

            // Check exact zero-gap contiguity in GPU arena!
            const size_t q_bytes  = (size_t)DIM * DIM * sizeof(__half);
            const size_t m1_bytes = (size_t)MLP_DIM * DIM * sizeof(__half);
            auto pbyte = [](const GpuTensor* g) { return reinterpret_cast<uintptr_t>(g->ptr); };
            B.fused_qkvg_f16 =
                (pbyte(B.wk) == pbyte(B.wq) + q_bytes) &&
                (pbyte(B.wv) == pbyte(B.wk) + q_bytes) &&
                (pbyte(B.gate) == pbyte(B.wv) + q_bytes);
            B.fused_w13_f16 =
                (pbyte(B.w3) == pbyte(B.w1) + m1_bytes);
        }
    }

    using LayerCtxPtrs16 = IrdLayerCtxPtrs16;

    void ensure_ctx_kv16(size_t halfs) {
        if (halfs > ctx_kv16_cap || d_ctx_kv16 == nullptr) {
            size_t cap = std::max(halfs, (size_t)(4 * 1024 * 1024)); // 8 MiB min (down from 32 MiB!)
            if (d_ctx_kv16) {
                (void)hipFree(d_ctx_kv16);
                d_ctx_kv16 = nullptr;
                ctx_kv16_cap = 0;
            }
            __half* ptr = nullptr;
            HIP_CHECK(hipMalloc(&ptr, cap * sizeof(__half)));
            d_ctx_kv16 = ptr;
            ctx_kv16_cap = cap;
        }
    }

    void ensure_adaln_table(int n_steps) {
        if ((size_t)n_steps > adaln_cap_steps || d_adaln_table == nullptr) {
            size_t cap = std::max<size_t>((size_t)n_steps, 40); // 14.06 MiB min -> holds 30 & 40-step ODEs without reallocating!
            if (d_adaln_table) {
                (void)hipFree(d_adaln_table);
                d_adaln_table = nullptr;
                adaln_cap_steps = 0;
            }
            float* ptr = nullptr;
            HIP_CHECK(hipMalloc(&ptr, cap * 24 * 3 * DIM * sizeof(float)));
            d_adaln_table = ptr;
            adaln_cap_steps = cap;
        }
    }

    // Reclaim extreme grow-only allocations (e.g. num_steps=200 or St=1024); returns true if any buffer was freed!
    bool shrink_to_base() {
        static constexpr size_t BASE_CTX_KV16_LIMIT = 16ULL * 1024 * 1024; // 32 MiB
        static constexpr size_t BASE_ADALN_STEPS_LIMIT = 48;               // 16.9 MiB
        bool shrunk = false;
        if (ctx_kv16_cap > BASE_CTX_KV16_LIMIT && d_ctx_kv16) {
            (void)hipFree(d_ctx_kv16);
            d_ctx_kv16 = nullptr;
            ctx_kv16_cap = 0;
            shrunk = true;
        }
        if (adaln_cap_steps > BASE_ADALN_STEPS_LIMIT && d_adaln_table) {
            (void)hipFree(d_adaln_table);
            d_adaln_table = nullptr;
            adaln_cap_steps = 0;
            shrunk = true;
        }
        return shrunk;
    }

    static size_t align256_f(size_t off) { return (off + 63u) & ~size_t(63u); }

    // Exact peak shared workspace floats needed across AdaLN, ContextKV projection, and Attention/MLP overlay!
    // Zero-Copy ContextKV shrinks K_self/V_self from K_tot to S (saving even more workspace on long utterances!).
    static size_t workspace_floats(int peak_B, int S, int /*K_tot*/, int num_steps, int max_ctx) {
        size_t N = (size_t)std::max(1, peak_B) * (size_t)std::max(1, S);
        size_t n_xd = N * DIM;
        // Common live region: d_x (f32) + d_sub (f32) + d_h16 (f16)
        size_t off_common = 0;
        off_common = align256_f(off_common + n_xd);
        off_common = align256_f(off_common + n_xd);
        off_common = align256_f(off_common + (n_xd + 1) / 2);

        // Phase A (Attention): d_qkvg + d_Q16 + compact d_Kself + d_Vself (all FP16, 0 context copy!)
        size_t off_attn = off_common;
        off_attn = align256_f(off_attn + (n_xd * 4 + 1) / 2);
        off_attn = align256_f(off_attn + (n_xd + 1) / 2);
        off_attn = align256_f(off_attn + (n_xd + 1) / 2);
        off_attn = align256_f(off_attn + (n_xd + 1) / 2);

        // Phase B (MLP, overlaid on Attention scratch!): d_w13 + d_swi (all FP16)
        size_t off_mlp = off_common;
        off_mlp = align256_f(off_mlp + (N * 2 * MLP_DIM + 1) / 2);
        off_mlp = align256_f(off_mlp + (N * MLP_DIM + 1) / 2);

        size_t step_ws = std::max(off_attn, off_mlp);
        size_t adaln_ws = (size_t)std::max(1, num_steps) * (512 + DIM * 12 + ADALN_R) + 1024;
        size_t ctx_ws   = (size_t)std::max(1, max_ctx) * DIM * 2 + 1024;
        return std::max({step_ws, adaln_ws, ctx_ws}) + 1024;
    }

    // Pre-populate hipBLASLt heuristic plans on CPU before ODE loop so Step 0 can capture HIP Graph directly!
    void prewarm_lt_plans(const IrdBlasCtx& blas, int B_eff, int S) const {
        int N = B_eff * S;
        if (N <= 0) return;
        if (in_w && in_w->is_f16())  (void)blas.get_lt_plan(DIM, N, LAT_DIM, false);
        if (out_w && out_w->is_f16()) (void)blas.get_lt_plan(LAT_DIM, N, DIM, false);
        bool any_fused_qkvg = false, any_fused_w13 = false;
        for (int i = 0; i < N_LAYERS; ++i) {
            if (blocks[i].fused_qkvg_f16) any_fused_qkvg = true;
            if (blocks[i].fused_w13_f16)  any_fused_w13  = true;
        }
        if (any_fused_qkvg) (void)blas.get_lt_plan(4 * DIM, N, DIM, true);
        (void)blas.get_lt_plan(DIM, N, DIM, true);
        if (any_fused_w13)  (void)blas.get_lt_plan(2 * MLP_DIM, N, DIM, true);
        (void)blas.get_lt_plan(DIM, N, MLP_DIM, true);
    }

    // Precompute ALL n_steps of (shift, scale, gate) for ALL 24 AdaLN slots in ONE batched pass! (<1.5ms!)
    void precompute_adaln_table(
            IrdBlasCtx& blas,
            const float* d_t_all,  // [n_steps]
            const float* d_dt_all, // [n_steps] (used as t - t_next for MeanFlow)
            int n_steps,
            float* d_ws) {
        hipStream_t st = blas.stream;
        ensure_adaln_table(n_steps);

        float* d_te     = d_ws;                                // [n_steps, 512]
        float* d_h1     = d_te     + (size_t)n_steps * 512;    // [n_steps, 1280]
        float* d_h2     = d_h1     + (size_t)n_steps * DIM;    // [n_steps, 1280]
        float* d_cond3  = d_h2     + (size_t)n_steps * DIM;    // [n_steps, 3*1280]
        float* d_silu   = d_cond3  + (size_t)n_steps * 3 * DIM;// [n_steps, 3*1280]
        float* d_silu0  = d_silu   + (size_t)n_steps * 3 * DIM;// [n_steps, 1280]
        float* d_silu1  = d_silu0  + (size_t)n_steps * DIM;    // [n_steps, 1280]
        float* d_silu2  = d_silu1  + (size_t)n_steps * DIM;    // [n_steps, 1280]
        float* d_rk     = d_silu2  + (size_t)n_steps * DIM;    // [n_steps, 192]
        float* d_up     = d_rk     + (size_t)n_steps * ADALN_R;// [n_steps, 1280]

        ird_timestep_embed_batch_kernel<<<n_steps, 256, 0, st>>>(d_t_all, d_te, n_steps, 512);
        blas.linear(d_te, *cond0, nullptr, d_h1, n_steps, DIM, 512);
        ird_silu_kernel<<<((size_t)n_steps * DIM + 255) / 256, 256, 0, st>>>(d_h1, d_h1, (size_t)n_steps * DIM);
        blas.linear(d_h1, *cond2, nullptr, d_h2, n_steps, DIM, DIM);
        ird_silu_kernel<<<((size_t)n_steps * DIM + 255) / 256, 256, 0, st>>>(d_h2, d_h2, (size_t)n_steps * DIM);
        blas.linear(d_h2, *cond4, nullptr, d_cond3, n_steps, 3 * DIM, DIM);

        if (is_meanflow) {
            ird_timestep_embed_batch_kernel<<<n_steps, 256, 0, st>>>(d_dt_all, d_te, n_steps, 512);
            blas.linear(d_te, *dcond0, nullptr, d_h1, n_steps, DIM, 512);
            ird_silu_kernel<<<((size_t)n_steps * DIM + 255) / 256, 256, 0, st>>>(d_h1, d_h1, (size_t)n_steps * DIM);
            blas.linear(d_h1, *dcond2, nullptr, d_h2, n_steps, DIM, DIM);
            ird_silu_kernel<<<((size_t)n_steps * DIM + 255) / 256, 256, 0, st>>>(d_h2, d_h2, (size_t)n_steps * DIM);
            blas.linear(d_h2, *dcond4, nullptr, d_cond3, n_steps, 3 * DIM, DIM, 1.0f);
        }

        // silu(cond3) [n_steps, 3*DIM] -> de-interleave ONCE into 3 contiguous [n_steps, DIM] slices!
        ird_silu_kernel<<<((size_t)n_steps * 3 * DIM + 255) / 256, 256, 0, st>>>(d_cond3, d_silu, (size_t)n_steps * 3 * DIM);
        const int blocks_sd = (int)(((size_t)n_steps * DIM + 255) / 256);
        ird_deinterleave_cond3_kernel<<<blocks_sd, 256, 0, st>>>(d_silu, d_silu0, d_silu1, d_silu2, n_steps, DIM);
        const float* silu_c[3] = { d_silu0, d_silu1, d_silu2 };

        auto fill_slot = [&](int slot, const AdaLnW& A) {
            const GpuTensor* dns[3] = { A.shift_dn,   A.scale_dn,   A.gate_dn   };
            const GpuTensor* ups[3] = { A.shift_up_w, A.scale_up_w, A.gate_up_w };
            const GpuTensor* ubs[3] = { A.shift_up_b, A.scale_up_b, A.gate_up_b };
            for (int c = 0; c < 3; ++c) {
                blas.linear(silu_c[c], *dns[c], nullptr, d_rk, n_steps, ADALN_R, DIM);
                blas.linear(d_rk,      *ups[c], ubs[c],  d_up, n_steps, DIM, ADALN_R);
                ird_adaln_write_slice_kernel<<<blocks_sd, 256, 0, st>>>(
                    d_adaln_table, d_cond3, d_up, n_steps, slot, c, DIM);
            }
        };

        for (int i = 0; i < N_LAYERS; ++i) {
            fill_slot(i * 2 + 0, blocks[i].attn_adaln);
            fill_slot(i * 2 + 1, blocks[i].mlp_adaln);
        }
    }

    // Precompute all 12 layers' ContextKV directly into head-major FP16 [H, Len, 64]
    void project_context(
            IrdBlasCtx& blas,
            const float* d_text,  int St,
            const float* d_untag,
            const float* d_spk,   int Ss,
            const float* d_voice, int Sv,
            const float* d_style, int Sst,
            const float* d_pref,  int Sp,
            const int32_t* d_pref_pos,
            float* d_tmp_f32,     // at least 2 * max(St,Ss,Sv,Sst,Sp) * DIM floats
            LayerCtxPtrs16 out_ptrs[N_LAYERS]) {
        hipStream_t st = blas.stream;
        bool has_u = (d_untag != nullptr);
        size_t per_layer = (size_t)((St * (has_u ? 2 : 1) + Ss + Sv + Sst + Sp) * 2) * DIM;
        ensure_ctx_kv16(per_layer * N_LAYERS);

        __half* cur = d_ctx_kv16;
        auto alloc_kv = [&](int len, __half*& k, __half*& v) {
            k = cur; cur += (size_t)len * DIM;
            v = cur; cur += (size_t)len * DIM;
        };

        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& B = blocks[i];
            auto& P = out_ptrs[i];
            alloc_kv(St, P.kt, P.vt);
            if (has_u) alloc_kv(St, P.ku, P.vu); else { P.ku = P.vu = nullptr; }
            alloc_kv(Ss,  P.ks,    P.vs);
            alloc_kv(Sv,  P.kv_vc, P.vv_vc);
            alloc_kv(Sst, P.kst,   P.vst);
            alloc_kv(Sp,  P.kp,    P.vp);

            auto proj = [&](const float* src, int len, int in_d, const GpuTensor& wk, const GpuTensor& wv, __half* dk16, __half* dv16, bool rope_pref) {
                if (len <= 0) return;
                float* tk = d_tmp_f32;
                float* tv = d_tmp_f32 + (size_t)len * DIM;
                blas.linear(src, wk, nullptr, tk, len, DIM, in_d);
                blas.linear(src, wv, nullptr, tv, len, DIM, in_d);
                int nb = (len * HEADS + 3) / 4;
                if (rope_pref) {
                    ird_head_rmsnorm_rope64_kernel<2><<<nb, 128, 0, st>>>(tk, B.k_norm->f32(), d_pref_pos, 1, len, HEADS, 1e-5f, 10000.0f);
                } else {
                    ird_head_rmsnorm_rope64_kernel<0><<<nb, 128, 0, st>>>(tk, B.k_norm->f32(), nullptr, 1, len, HEADS, 1e-5f, 10000.0f);
                }
                size_t tot = (size_t)len * DIM;
                ird_transpose_shd_to_hsd_f16_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(tk, dk16, len, HEADS);
                ird_transpose_shd_to_hsd_f16_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(tv, dv16, len, HEADS);
            };

            proj(d_text,  St,  512, *B.wk_text,  *B.wv_text,  P.kt,    P.vt,    false);
            if (has_u) proj(d_untag, St, 512, *B.wk_text, *B.wv_text, P.ku, P.vu, false);
            proj(d_spk,   Ss,  768, *B.wk_spk,   *B.wv_spk,   P.ks,    P.vs,    false);
            proj(d_voice, Sv,  512, *B.wk_voice, *B.wv_voice, P.kv_vc, P.vv_vc, false);
            proj(d_style, Sst, 512, *B.wk_style, *B.wv_style, P.kst,   P.vst,   false);
            proj(d_pref,  Sp,  768, *B.wk_lat,   *B.wv_lat,   P.kp,    P.vp,    true);
        }
    }

    // Graph-capturable packed 1-step forward (reads *d_step on GPU -> ZERO host syncs!)
    void velocity_packed_step(
            IrdBlasCtx& blas,
            const float*   d_x_in,        // [B_eff, S, 32]
            const int32_t* d_step,
            int max_B, int B_eff, int S,
            int St, int Ss, int Sv, int Sst, int Sp,
            const LayerCtxPtrs16 ctx[N_LAYERS],
            const uint8_t* d_use_untag_all, // [num_steps, max_B]
            const uint8_t* d_key_mask_all,  // [num_steps, max_B, K_tot]
            float*         d_v_out,         // [B_eff, S, 32]
            float*         d_ws,
            const float*   d_spk_sc_all = nullptr) const {
        hipStream_t st = blas.stream;
        const int N = B_eff * S;
        const size_t n_xd = (size_t)N * DIM;

        // Partition FP32 + FP16 workspace (256-byte aligned!) with Attention / MLP overlay:
        // d_qkvg/d_Q16/d_Kself/d_Vself are dead once FlashAttention completes, so d_w13/d_swi reuse the exact same slice!
        size_t off = 0;
        float*  d_x     = d_ws + off; off = align256_f(off + n_xd);
        float*  d_sub   = d_ws + off; off = align256_f(off + n_xd);
        __half* d_h16   = reinterpret_cast<__half*>(d_ws + off); off = align256_f(off + (n_xd + 1) / 2);

        const size_t off_phase = off;
        // Phase A (Attention — compact self-KV only, Zero-Copy ContextKV!)
        size_t off_a = off_phase;
        __half* d_qkvg  = reinterpret_cast<__half*>(d_ws + off_a); off_a = align256_f(off_a + (n_xd * 4 + 1) / 2);
        __half* d_Q16   = reinterpret_cast<__half*>(d_ws + off_a); off_a = align256_f(off_a + (n_xd + 1) / 2);
        __half* d_Kself = reinterpret_cast<__half*>(d_ws + off_a); off_a = align256_f(off_a + (n_xd + 1) / 2);
        __half* d_Vself = reinterpret_cast<__half*>(d_ws + off_a);

        // Phase B (MLP — overlaid at off_phase, saves up to 226 MiB peak workspace!)
        size_t off_m = off_phase;
        __half* d_w13   = reinterpret_cast<__half*>(d_ws + off_m); off_m = align256_f(off_m + ((size_t)N * 2 * MLP_DIM + 1) / 2);
        __half* d_swi   = reinterpret_cast<__half*>(d_ws + off_m);

        // in_proj: [N, 32] -> [N, 1280] (FP32!), then layer 0 initial AdaLN -> d_h16!
        blas.linear(d_x_in, *in_w, in_b, d_x, N, DIM, LAT_DIM);
        ird_adaln_apply_f16_step_kernel<<<N, 256, 0, st>>>(d_x, d_adaln_table, d_step, 0, d_h16, N, DIM, 1e-5f);

        __half* d_sub16 = reinterpret_cast<__half*>(d_sub);
        const dim3 swi_grid(((MLP_DIM >> 3) + 255) / 256, N);

        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& B = blocks[i];
            const auto& C = ctx[i];

            // --- Attention (d_h16 already holds RMSNorm+AdaLN(d_x) from layer 0 init or previous fused residual!) ---
            if (B.fused_qkvg_f16) {
                blas.gemm_f16_f16(d_h16, B.wq->f16(), d_qkvg, N, 4 * DIM, DIM);
            } else {
                for (int q = 0; q < 4; ++q) {
                    const GpuTensor* Wq = (q==0) ? B.wq : ((q==1) ? B.wk : ((q==2) ? B.wv : B.gate));
                    const float one = 1.0f, zero = 0.0f;
                    ROCBLAS_CHECK(rocblas_gemm_ex(
                        blas.handle, rocblas_operation_transpose, rocblas_operation_none,
                        DIM, N, DIM, &one,
                        Wq->ptr, rocblas_datatype_f16_r, DIM,
                        d_h16,   rocblas_datatype_f16_r, DIM,
                        &zero,
                        d_qkvg + q * DIM, rocblas_datatype_f16_r, 4 * DIM,
                        d_qkvg + q * DIM, rocblas_datatype_f16_r, 4 * DIM,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                }
            }

            // Fused split + q_norm/k_norm + fast half_rotary -> compact [B_eff, H, S, 64] self-KV!
            int nb = (N * HEADS + 3) / 4;
            ird_split_qkvg_rope_f16_kernel<<<nb, 128, 0, st>>>(
                d_qkvg, B.q_norm->f32(), B.k_norm->f32(), d_Q16, d_Kself, d_Vself, B_eff, S, HEADS, 1e-5f);

            // 4-warp (64 Q / CTA) Zero-Copy ContextKV + Mask-Skip FP16 WMMA FlashAttention-2 + fused * sigmoid(Gate)!
            dim3 fa_grid((S + 63) / 64, HEADS, B_eff);
            if (d_spk_sc_all != nullptr) {
                ird_flash_attn_wmma_gated_f16_step_kernel<true><<<fa_grid, 128, 0, st>>>(
                    d_Q16, d_Kself, d_Vself, C, d_use_untag_all, d_key_mask_all, d_step, d_spk_sc_all, max_B, d_qkvg, d_h16,
                    S, St, Ss, Sv, Sst, Sp, HEADS);
            } else {
                ird_flash_attn_wmma_gated_f16_step_kernel<false><<<fa_grid, 128, 0, st>>>(
                    d_Q16, d_Kself, d_Vself, C, d_use_untag_all, d_key_mask_all, d_step, nullptr, max_B, d_qkvg, d_h16,
                    S, St, Ss, Sv, Sst, Sp, HEADS);
            }

            // wo GEMM -> d_sub16 [N, 1280] F16 -> FUSED Attn Residual + MLP RMSNorm/AdaLN -> d_h16!
            blas.gemm_f16_f16(d_h16, B.wo->f16(), d_sub16, N, DIM, DIM);
            ird_adaln_gated_res_next_f16_step_kernel<<<N, 256, 0, st>>>(
                d_x, d_sub16, d_adaln_table, d_step, i * 2 + 0, i * 2 + 1, d_h16, N, 1e-5f);

            // --- MLP (SwiGLU, vectorized ird_v8h 2D grid!) ---
            if (B.fused_w13_f16) {
                blas.gemm_f16_f16(d_h16, B.w1->f16(), d_w13, N, 2 * MLP_DIM, DIM);
            } else {
                const float one = 1.0f, zero = 0.0f;
                ROCBLAS_CHECK(rocblas_gemm_ex(blas.handle, rocblas_operation_transpose, rocblas_operation_none,
                    MLP_DIM, N, DIM, &one, B.w1->ptr, rocblas_datatype_f16_r, DIM, d_h16, rocblas_datatype_f16_r, DIM, &zero,
                    d_w13, rocblas_datatype_f16_r, 2 * MLP_DIM, d_w13, rocblas_datatype_f16_r, 2 * MLP_DIM, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                ROCBLAS_CHECK(rocblas_gemm_ex(blas.handle, rocblas_operation_transpose, rocblas_operation_none,
                    MLP_DIM, N, DIM, &one, B.w3->ptr, rocblas_datatype_f16_r, DIM, d_h16, rocblas_datatype_f16_r, DIM, &zero,
                    d_w13 + MLP_DIM, rocblas_datatype_f16_r, 2 * MLP_DIM, d_w13 + MLP_DIM, rocblas_datatype_f16_r, 2 * MLP_DIM, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            }
            ird_swiglu_w13_f16_vec8_kernel<<<swi_grid, 256, 0, st>>>(d_w13, d_swi, N, MLP_DIM);
            blas.gemm_f16_f16(d_swi, B.w2->f16(), d_sub16, N, DIM, MLP_DIM);
            if (i + 1 < N_LAYERS) {
                // FUSED MLP Residual + Next Layer Attn RMSNorm/AdaLN -> d_h16!
                ird_adaln_gated_res_next_f16_step_kernel<<<N, 256, 0, st>>>(
                    d_x, d_sub16, d_adaln_table, d_step, i * 2 + 1, (i + 1) * 2 + 0, d_h16, N, 1e-5f);
            } else {
                // FUSED Final MLP Residual + out_norm -> d_out_normed (aliased in dead Phase-A/B d_w13 buffer, disjoint from d_sub16!)
                float* d_out_normed = reinterpret_cast<float*>(d_w13);
                ird_adaln_gated_res_out_rmsnorm_f16_step_kernel<<<N, 256, 0, st>>>(
                    d_x, d_sub16, d_adaln_table, d_step, i * 2 + 1, out_norm->f32(), d_out_normed, N, 1e-5f);
                blas.linear(d_out_normed, *out_w, out_b, d_v_out, N, LAT_DIM, DIM);
            }
        }
    }

    // Backward-scanning tail silence detector:
    //   1. Scans BACKWARD from frame T-1 to find the last active frame (mid-sentence pauses / ellipses / <whisper> / ASMR never truncate!)
    //   2. Uses ACTUAL valid element count (min(T, i + win) - i) * D instead of fixed win * D (no tail RMS dilution!)
    //   3. Also checks individual frame i so trailing zeros cannot dilute a soft active ending!
    //   4. Keeps `margin` (default 3) frames when trimming trailing silence so consonants/decay are never hard-chopped.
    static int find_flattening_point(const float* lat, int T, int D, int win = 20, float std_th = 0.05f, float mean_th = 0.1f, int margin = 3) {
        if (T <= 0 || D <= 0 || win <= 0) return T;
        std::vector<double> f_sum((size_t)T, 0.0);
        std::vector<double> f_sum2((size_t)T, 0.0);
        for (int r = 0; r < T; ++r) {
            const float* row = lat + (size_t)r * D;
            double s = 0.0, s2 = 0.0;
            for (int d = 0; d < D; ++d) {
                double v = (double)row[d];
                s += v;
                s2 += v * v;
            }
            f_sum[(size_t)r] = s;
            f_sum2[(size_t)r] = s2;
        }
        int flat_start = T;
        for (int i = T - 1; i >= 0; --i) {
            // Frame-level activity check prevents trailing zeros from diluting a soft active ending
            double fm = f_sum[(size_t)i] / (double)D;
            double fv = std::max(0.0, f_sum2[(size_t)i] / (double)D - fm * fm);
            if (std::sqrt(fv) >= (double)std_th || std::fabs(fm) >= (double)mean_th) break;

            // Window-level check over [i, min(T, i + win)) with ACTUAL valid element count
            int r_end = std::min(T, i + win);
            int n_valid = (r_end - i) * D;
            double ws = 0.0, ws2 = 0.0;
            for (int r = i; r < r_end; ++r) {
                ws  += f_sum[(size_t)r];
                ws2 += f_sum2[(size_t)r];
            }
            double wm = ws / (double)n_valid;
            double wv = std::max(0.0, ws2 / (double)n_valid - wm * wm);
            if (std::sqrt(wv) >= (double)std_th || std::fabs(wm) >= (double)mean_th) break;

            flat_start = i;
        }
        if (flat_start >= T) return T;
        if (flat_start == 0) return 0;
        return std::min(T, flat_start + std::max(0, margin));
    }

    // Gentle 5 ms (240 samples @ 48 kHz) raised-cosine fade-out on trimmed audio tail to eliminate hard-cut clicks
    static void apply_tail_cosine_fade(
            float* pcm, size_t n_samp, size_t chunk_start, size_t total_samples, size_t fade_samples = 240) {
        if (!pcm || n_samp == 0 || total_samples == 0 || fade_samples == 0) return;
        const size_t eff_fade = std::min(fade_samples, total_samples);
        const size_t fade_start = total_samples - eff_fade;
        const size_t chunk_end = chunk_start + n_samp;
        if (chunk_end <= fade_start || chunk_start >= total_samples) return;
        const size_t g_beg = std::max(chunk_start, fade_start);
        const size_t g_end = std::min(chunk_end, total_samples);
        constexpr double PI = 3.14159265358979323846;
        for (size_t g = g_beg; g < g_end; ++g) {
            double u = (double)(g - fade_start + 1) / (double)eff_fade;
            float gain = (float)(0.5 * (1.0 + std::cos(PI * u)));
            pcm[g - chunk_start] *= gain;
        }
    }

    static void parse_peft_config(const std::string& cfg_str, double& out_r, double& out_alpha, bool& out_rslora) {
        auto find_num = [&](const std::string& key, double defv) -> double {
            std::string pat = "\"" + key + "\"";
            size_t search = 0;
            while (true) {
                size_t p = cfg_str.find(pat, search);
                if (p == std::string::npos) return defv;
                size_t after = p + pat.size();
                while (after < cfg_str.size() && (cfg_str[after] == ' ' || cfg_str[after] == '\t' || cfg_str[after] == '\r' || cfg_str[after] == '\n')) ++after;
                if (after < cfg_str.size() && cfg_str[after] == ':') {
                    ++after;
                    while (after < cfg_str.size() && (cfg_str[after] == ' ' || cfg_str[after] == '\t' || cfg_str[after] == '\r' || cfg_str[after] == '\n')) ++after;
                    size_t idx = 0;
                    double val = std::stod(cfg_str.substr(after), &idx);
                    if (idx == 0 || !std::isfinite(val))
                        throw std::runtime_error("Invalid numeric value for LoRA config key: " + key);
                    return val;
                }
                search = p + 1;
            }
        };
        out_r = find_num("r", 16.0);
        out_alpha = find_num("lora_alpha", 32.0);
        if (!std::isfinite(out_r) || out_r <= 0.0 || !std::isfinite(out_alpha)) {
            throw std::runtime_error("Invalid LoRA adapter_config.json: r must be > 0 and lora_alpha must be finite");
        }
        out_rslora = false;
        size_t rp = cfg_str.find("\"use_rslora\"");
        if (rp != std::string::npos) {
            size_t col = cfg_str.find(':', rp + 12);
            if (col != std::string::npos) {
                ++col;
                while (col < cfg_str.size() && (cfg_str[col] == ' ' || cfg_str[col] == '\t')) ++col;
                if (cfg_str.compare(col, 4, "true") == 0) out_rslora = true;
            }
        }
    }

    static int apply_peft_lora(IrdBlasCtx& blas, RirdModelStore& store, const std::string& adapter_dir, float user_scale = 1.0f) {
        if (!std::isfinite(user_scale) || user_scale < 0.0f || user_scale > 4.0f) {
            throw std::invalid_argument("Invalid LoRA scale (expected 0.0..4.0)");
        }
        std::string cfg_path = adapter_dir + "/adapter_config.json";
        std::string wt_path  = adapter_dir + "/adapter_model.safetensors";
        auto cf = ird_open_in(cfg_path);
        if (!cf) throw std::runtime_error("Cannot open LoRA adapter_config.json");
        std::string cfg_str((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());

        double r = 16.0, alpha = 32.0;
        bool use_rslora = false;
        parse_peft_config(cfg_str, r, alpha, use_rslora);
        float base_scale = (float)(use_rslora ? (alpha / std::sqrt(r)) : (alpha / r)) * user_scale;

        SafetensorsFile sf;
        sf.open(wt_path);
        std::unordered_map<std::string, std::pair<std::string, std::string>> pairs;
        int patched = 0;

        auto strip_peft_prefix = [](const std::string& k) -> std::string {
            const std::string p1 = "base_model.model.";
            if (k.rfind(p1, 0) == 0) return k.substr(p1.size());
            return k;
        };

        for (const auto& [k, ent] : sf.entries) {
            std::string sk = strip_peft_prefix(k);
            size_t pa = sk.find(".lora_A.");
            size_t pb = sk.find(".lora_B.");
            if (pa != std::string::npos) pairs[sk.substr(0, pa) + ".weight"].first = k;
            else if (pb != std::string::npos) pairs[sk.substr(0, pb) + ".weight"].second = k;
            else if (sk.find(".modules_to_save.") != std::string::npos) {
                size_t mp = sk.find(".modules_to_save.");
                size_t dot_after = sk.find('.', mp + 17);
                if (dot_after != std::string::npos) {
                    std::string target = sk.substr(0, mp) + sk.substr(dot_after);
                    const GpuTensor* dst = store.opt(target);
                    if (dst && !dst->is_host) {
                        const auto& me = sf.entries.at(k);
                        if (me.shape.size() != (size_t)dst->ndim)
                            throw std::runtime_error("LoRA modules_to_save ndim mismatch on " + target);
                        for (uint32_t d = 0; d < dst->ndim; ++d) {
                            if (me.shape[d] != (int64_t)dst->dims[d])
                                throw std::runtime_error("LoRA modules_to_save shape mismatch on " + target);
                        }
                        auto vec = sf.read_f32(k);
                        if (vec.size() != dst->numel())
                            throw std::runtime_error("LoRA modules_to_save size mismatch on " + target);
                        if (dst->is_f16()) {
                            std::vector<__half> h16(vec.size());
                            for (size_t j = 0; j < vec.size(); ++j) h16[j] = __float2half_rn(vec[j]);
                            HIP_CHECK(hipMemcpy(dst->ptr, h16.data(), h16.size() * sizeof(__half), hipMemcpyHostToDevice));
                        } else if (dst->dtype == RIRD_DTYPE_F32) {
                            HIP_CHECK(hipMemcpy(dst->ptr, vec.data(), vec.size() * sizeof(float), hipMemcpyHostToDevice));
                        } else {
                            throw std::runtime_error("Unsupported LoRA modules_to_save dtype on " + target);
                        }
                        ++patched;
                    }
                }
            }
        }

        float *dA = nullptr, *dB = nullptr, *dD = nullptr;
        size_t capA = 0, capB = 0, capD = 0;
        for (const auto& [target, ab] : pairs) {
            if (ab.first.empty() || ab.second.empty()) continue;
            const GpuTensor* dst = store.opt(target);
            if (!dst || dst->ndim != 2) continue;
            if (dst->is_host)
                throw std::runtime_error("Static apply_peft_lora does not support host-resident target: " + target);
            if (!dst->is_f16() && dst->dtype != RIRD_DTYPE_F32)
                throw std::runtime_error("Unsupported LoRA target dtype on " + target);
            int M = (int)dst->dims[0], K = (int)dst->dims[1];
            const auto& eA = sf.entries.at(ab.first);
            const auto& eB = sf.entries.at(ab.second);
            if (eA.shape.size() != 2 || eB.shape.size() != 2 || eA.shape[0] <= 0)
                throw std::runtime_error("LoRA factor rank/ndim mismatch on " + target);
            int rank = (int)eA.shape[0];
            if ((int)eA.shape[1] != K || (int)eB.shape[0] != M || (int)eB.shape[1] != rank)
                throw std::runtime_error("LoRA shape mismatch on " + target);

            auto hA = sf.read_f32(ab.first), hB = sf.read_f32(ab.second);
            if (hA.size() > capA) { if (dA) (void)hipFree(dA); capA = hA.size(); HIP_CHECK(hipMalloc(&dA, capA * 4)); }
            if (hB.size() > capB) { if (dB) (void)hipFree(dB); capB = hB.size(); HIP_CHECK(hipMalloc(&dB, capB * 4)); }
            size_t mk = (size_t)M * K;
            if (mk > capD) { if (dD) (void)hipFree(dD); capD = mk; HIP_CHECK(hipMalloc(&dD, capD * 4)); }

            HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 4, hipMemcpyHostToDevice));
            const float one = 1.0f, zero = 0.0f;
            ROCBLAS_CHECK(rocblas_sgemm(blas.handle, rocblas_operation_none, rocblas_operation_none,
                                        K, M, rank, &one, dA, K, dB, rank, &zero, dD, K));
            int blocks = (int)((mk + 255) / 256);
            if (dst->is_f16()) ird_apply_lora_delta_kernel<true><<<blocks, 256, 0, blas.stream>>>(dst->ptr, dD, base_scale, mk);
            else               ird_apply_lora_delta_kernel<false><<<blocks, 256, 0, blas.stream>>>(dst->ptr, dD, base_scale, mk);
            HIP_CHECK_KERNEL();
            ++patched;
        }
        HIP_CHECK(hipStreamSynchronize(blas.stream));
        if (dA) (void)hipFree(dA);
        if (dB) (void)hipFree(dB);
        if (dD) (void)hipFree(dD);
        return patched;
    }
};

// ============================================================================
// DynamicPeftLora: Zero-VRAM, Zero-Drift Per-Request LoRA Scale Switcher
//   Keeps an immutable Host-RAM backup of original unpatched base weights + packed
//   low-rank (A, B) factors (0 bytes permanent GPU VRAM -> saves ~868 MiB!),
//   updating W_dst via a single batched async pipeline on shared d_ws so repeated
//   switches (e.g. normal 1.0 <-> ASMR 0.6) never accumulate FP16 drift and
//   preserve zero-gap contiguous fusion pointers & HIP Graphs verbatim.
// ============================================================================
struct DynamicPeftLora {
    struct Pair {
        std::string          name;
        void*                dst_ptr = nullptr;
        bool                 is_f16 = true;
        int                  M = 0;
        int                  K = 0;
        int                  rank = 0;
        // Stored in Host RAM (0 bytes permanent GPU VRAM! Saves ~868 MiB dedicated VRAM!)
        std::vector<uint8_t> h_base;
        size_t               ab_off_a = 0;
        size_t               ab_len_a = 0;
        size_t               ab_off_b = 0;
        size_t               ab_len_b = 0;
    };

    struct ExtraSave {
        std::string          name;
        void*                dst_ptr = nullptr;
        bool                 is_f16 = true;
        std::vector<float>   h_base_f32;
        std::vector<float>   h_patched_f32;
        std::vector<uint8_t> h_base_raw;
    };

    // Transient deferred speaker_encoder LoRA entries (applied during Phase B voice registration, then freed!)
    struct PendingSpeakerPair {
        std::string        name;
        int                M = 0;
        int                K = 0;
        int                rank = 0;
        std::vector<float> hA;
        std::vector<float> hB;
    };
    struct PendingSpeakerExtra {
        std::string          name;
        std::vector<int64_t> shape;
        std::vector<float>   h_patched_f32;
    };

    static constexpr int    STAGE_SLOTS = 4;                          // 4-slab packed ring (up to 4 x 16 MiB = 64 MiB pinned Shared RAM)
    static constexpr size_t MAX_STAGE_SLAB_BYTES = 16u * 1024u * 1024u;

    std::vector<Pair>                pairs;
    std::vector<ExtraSave>           extra_saves;
    std::vector<PendingSpeakerPair>  pending_spk_pairs;
    std::vector<PendingSpeakerExtra> pending_spk_extras;
    std::vector<float>               h_ab_packed; // Contiguous packed host buffer for all (A, B) factors (~23 MiB)
    size_t                           max_mk = 0;
    size_t                           max_base_bytes = 0;
    size_t                           total_base_bytes = 0;
    // 4-slab packed pinned staging ring (cuts ~178 WDDM syncs down to ~12-45 while always recomputing from immutable h_base!)
    uint8_t*                         h_stage[STAGE_SLOTS] = {nullptr, nullptr, nullptr, nullptr};
    hipEvent_t                       ev_stage[STAGE_SLOTS] = {nullptr, nullptr, nullptr, nullptr};
    size_t                           stage_bytes = 0;
    uint64_t                         patch_generation = 0;
    float  unit_scale = 1.0f;
    float  default_scale = 1.0f;
    float  active_scale = 0.0f;
    bool   has_active_scale = false;

    ~DynamicPeftLora() { destroy(); }

    bool loaded() const { return !pairs.empty() || !extra_saves.empty(); }
    bool has_pending_speaker_lora() const { return !pending_spk_pairs.empty() || !pending_spk_extras.empty(); }

    void release_staging() {
        for (int i = 0; i < STAGE_SLOTS; ++i) {
            if (ev_stage[i]) { (void)hipEventDestroy(ev_stage[i]); ev_stage[i] = nullptr; }
            if (h_stage[i])  { (void)hipHostFree(h_stage[i]);      h_stage[i]  = nullptr; }
        }
        stage_bytes = 0;
    }

    bool ensure_staging(size_t need_bytes) {
        if (need_bytes == 0) return false;
        size_t capped = std::min(need_bytes, MAX_STAGE_SLAB_BYTES);
        bool all_ok = (stage_bytes >= capped);
        for (int i = 0; all_ok && i < STAGE_SLOTS; ++i) {
            if (!h_stage[i] || !ev_stage[i]) all_ok = false;
        }
        if (all_ok) return true;
        release_staging();
        size_t cap = (capped + 4095u) & ~size_t(4095u);
        for (int i = 0; i < STAGE_SLOTS; ++i) {
            if (hipHostMalloc(&h_stage[i], cap) != hipSuccess ||
                hipEventCreateWithFlags(&ev_stage[i], hipEventDisableTiming) != hipSuccess) {
                release_staging();
                return false;
            }
        }
        stage_bytes = cap;
        return true;
    }

    bool targets_arena(const void* arena_base, size_t arena_bytes) const {
        if (!arena_base || arena_bytes == 0) return false;
        uintptr_t lo = reinterpret_cast<uintptr_t>(arena_base);
        uintptr_t hi = lo + arena_bytes;
        auto in_range = [&](const void* p) {
            uintptr_t a = reinterpret_cast<uintptr_t>(p);
            return a >= lo && a < hi;
        };
        for (const auto& p : pairs) if (in_range(p.dst_ptr)) return true;
        for (const auto& ex : extra_saves) if (in_range(ex.dst_ptr)) return true;
        return false;
    }

    // Apply deferred speaker_encoder LoRA onto d_ws-resident startup weights during Phase B voice registration, then free!
    int apply_pending_speaker_lora(IrdBlasCtx& blas, RirdModelStore& store, float* d_sub_ws, size_t sub_ws_floats) {
        if (!has_pending_speaker_lora()) return 0;
        int applied = 0;
        const float user_scale = default_scale;
        const float eff_scale = unit_scale * user_scale;
        const float one = 1.0f, zero = 0.0f;
        auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63u); };

        struct DrainGuard {
            hipStream_t st;
            bool active = true;
            ~DrainGuard() { if (active) (void)hipStreamSynchronize(st); }
        } drain{blas.stream, true};

        if (user_scale != 0.0f) {
            for (const auto& ex : pending_spk_extras) {
                const GpuTensor* dst = store.opt(ex.name);
                if (!dst || dst->is_host) continue;
                if (ex.shape.size() != (size_t)dst->ndim)
                    throw std::runtime_error("Deferred speaker LoRA modules_to_save ndim mismatch on " + ex.name);
                for (uint32_t d = 0; d < dst->ndim; ++d) {
                    if (ex.shape[d] != (int64_t)dst->dims[d])
                        throw std::runtime_error("Deferred speaker LoRA modules_to_save shape mismatch on " + ex.name);
                }
                const size_t n = ex.h_patched_f32.size();
                if (n != dst->numel())
                    throw std::runtime_error("Deferred speaker LoRA modules_to_save size mismatch on " + ex.name);
                if (dst->is_f16()) {
                    std::vector<__half> cur(n);
                    HIP_CHECK(hipMemcpy(cur.data(), dst->ptr, n * sizeof(__half), hipMemcpyDeviceToHost));
                    for (size_t j = 0; j < n; ++j) {
                        float b = __half2float(cur[j]);
                        float v = (user_scale == 1.0f) ? ex.h_patched_f32[j] : (b + user_scale * (ex.h_patched_f32[j] - b));
                        cur[j] = __float2half_rn(v);
                    }
                    HIP_CHECK(hipMemcpy(dst->ptr, cur.data(), n * sizeof(__half), hipMemcpyHostToDevice));
                } else if (dst->dtype == RIRD_DTYPE_F32) {
                    std::vector<float> cur(n);
                    HIP_CHECK(hipMemcpy(cur.data(), dst->ptr, n * sizeof(float), hipMemcpyDeviceToHost));
                    for (size_t j = 0; j < n; ++j) {
                        cur[j] = (user_scale == 1.0f) ? ex.h_patched_f32[j] : (cur[j] + user_scale * (ex.h_patched_f32[j] - cur[j]));
                    }
                    HIP_CHECK(hipMemcpy(dst->ptr, cur.data(), n * sizeof(float), hipMemcpyHostToDevice));
                } else {
                    throw std::runtime_error("Unsupported deferred speaker LoRA dtype on " + ex.name);
                }
                ++applied;
            }

            for (const auto& p : pending_spk_pairs) {
                const GpuTensor* dst = store.opt(p.name);
                if (!dst || dst->is_host || dst->ndim != 2) continue;
                if ((int)dst->dims[0] != p.M || (int)dst->dims[1] != p.K)
                    throw std::runtime_error("Deferred speaker LoRA shape mismatch on " + p.name);
                if (!dst->is_f16() && dst->dtype != RIRD_DTYPE_F32)
                    throw std::runtime_error("Unsupported deferred speaker LoRA dtype on " + p.name);
                size_t mk = (size_t)p.M * p.K;
                size_t need_f = align64(mk) + align64(p.hA.size()) + align64(p.hB.size());
                if (!d_sub_ws || need_f > sub_ws_floats)
                    throw std::runtime_error("Shared GPU workspace too small for deferred speaker LoRA on " + p.name);
                float* d_delta = d_sub_ws;
                float* dA = d_delta + align64(mk);
                float* dB = dA + align64(p.hA.size());
                HIP_CHECK(hipMemcpyAsync(dA, p.hA.data(), p.hA.size() * sizeof(float), hipMemcpyHostToDevice, blas.stream));
                HIP_CHECK(hipMemcpyAsync(dB, p.hB.data(), p.hB.size() * sizeof(float), hipMemcpyHostToDevice, blas.stream));
                ROCBLAS_CHECK(rocblas_sgemm(
                    blas.handle, rocblas_operation_none, rocblas_operation_none,
                    p.K, p.M, p.rank, &one, dA, p.K, dB, p.rank, &zero, d_delta, p.K));
                int blocks = (int)((mk + 255) / 256);
                if (dst->is_f16())
                    ird_apply_lora_delta_kernel<true><<<blocks, 256, 0, blas.stream>>>(dst->ptr, d_delta, eff_scale, mk);
                else
                    ird_apply_lora_delta_kernel<false><<<blocks, 256, 0, blas.stream>>>(dst->ptr, d_delta, eff_scale, mk);
                HIP_CHECK_KERNEL();
                HIP_CHECK(hipStreamSynchronize(blas.stream));
                ++applied;
            }
        }
        drain.active = false;
        pending_spk_pairs.clear();
        pending_spk_extras.clear();
        return applied;
    }

    // Remove startup-only speaker_encoder targets once startup voices are cached so:
    //   1) release_startup_encoders() actually frees the 115.6 MiB d_startup_arena, and
    //   2) runtime set_scale() does not waste PCIe/SGEMM bandwidth on unused speaker_encoder weights!
    // Check first before moving any pair so non-speaker h_base backups are NEVER disturbed when 0 speaker pairs exist!
    size_t prune_speaker_targets() {
        size_t pruned = pending_spk_pairs.size() + pending_spk_extras.size();
        pending_spk_pairs.clear();
        pending_spk_extras.clear();

        bool has_spk_pair = false;
        for (const auto& p : pairs) {
            if (RirdModelStore::is_speaker_tensor(p.name)) { has_spk_pair = true; break; }
        }
        if (has_spk_pair) {
            std::vector<Pair> kept_pairs;
            kept_pairs.reserve(pairs.size());
            std::vector<float> new_ab;
            size_t new_max_mk = 0, new_max_base = 0, new_total_base = 0;
            auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63u); };
            for (auto& p : pairs) {
                if (RirdModelStore::is_speaker_tensor(p.name)) {
                    ++pruned;
                    continue;
                }
                size_t mk = (size_t)p.M * p.K;
                if (mk > new_max_mk) new_max_mk = mk;
                if (p.h_base.size() > new_max_base) new_max_base = p.h_base.size();
                new_total_base += p.h_base.size();
                size_t off_a = align64(new_ab.size());
                new_ab.resize(off_a + p.ab_len_a);
                if (p.ab_len_a > 0) std::memcpy(new_ab.data() + off_a, h_ab_packed.data() + p.ab_off_a, p.ab_len_a * sizeof(float));
                p.ab_off_a = off_a;
                size_t off_b = align64(new_ab.size());
                new_ab.resize(off_b + p.ab_len_b);
                if (p.ab_len_b > 0) std::memcpy(new_ab.data() + off_b, h_ab_packed.data() + p.ab_off_b, p.ab_len_b * sizeof(float));
                p.ab_off_b = off_b;
                kept_pairs.push_back(std::move(p));
            }
            pairs = std::move(kept_pairs);
            h_ab_packed = std::move(new_ab);
            max_mk = new_max_mk;
            max_base_bytes = new_max_base;
            total_base_bytes = new_total_base;
        }

        auto ex_it = std::remove_if(extra_saves.begin(), extra_saves.end(), [&](const ExtraSave& ex) {
            if (RirdModelStore::is_speaker_tensor(ex.name)) { ++pruned; return true; }
            return false;
        });
        extra_saves.erase(ex_it, extra_saves.end());
        return pruned;
    }

    void restore_base_sync(hipStream_t st = nullptr) {
        if (!loaded()) return;
        struct DrainOnFail {
            hipStream_t st;
            bool ok = false;
            ~DrainOnFail() { if (!ok) (void)hipStreamSynchronize(st); }
        } guard{st, false};
        for (const auto& p : pairs) {
            if (p.dst_ptr && !p.h_base.empty()) {
                HIP_CHECK(hipMemcpyAsync(p.dst_ptr, p.h_base.data(), p.h_base.size(), hipMemcpyHostToDevice, st));
            }
        }
        for (const auto& ex : extra_saves) {
            if (ex.dst_ptr && !ex.h_base_raw.empty()) {
                HIP_CHECK(hipMemcpyAsync(ex.dst_ptr, ex.h_base_raw.data(), ex.h_base_raw.size(), hipMemcpyHostToDevice, st));
            }
        }
        HIP_CHECK(hipStreamSynchronize(st));
        guard.ok = true;
        active_scale = 0.0f;
        has_active_scale = false;
        ++patch_generation;
    }

    void destroy() {
        release_staging();
        pairs.clear();
        extra_saves.clear();
        pending_spk_pairs.clear();
        pending_spk_extras.clear();
        h_ab_packed.clear();
        max_mk = 0;
        max_base_bytes = 0;
        total_base_bytes = 0;
        has_active_scale = false;
        active_scale = 0.0f;
        default_scale = 1.0f;
        unit_scale = 1.0f;
        ++patch_generation;
    }

    int load(IrdBlasCtx& blas, RirdModelStore& store, const std::string& adapter_dir,
             float initial_scale, float* d_ws, size_t ws_floats) {
        if (!std::isfinite(initial_scale) || initial_scale < 0.0f || initial_scale > 4.0f) {
            throw std::invalid_argument("Invalid LoRA scale (expected 0.0..4.0)");
        }
        // Restore base weights FIRST; if restore fails, backups remain intact and we abort before touching state!
        if (loaded()) {
            restore_base_sync(blas.stream);
        }
        destroy();

        std::string cfg_path = adapter_dir + "/adapter_config.json";
        std::string wt_path  = adapter_dir + "/adapter_model.safetensors";
        auto cf = ird_open_in(cfg_path);
        if (!cf) throw std::runtime_error("Cannot open LoRA adapter_config.json");
        std::string cfg_str((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());

        double r = 16.0, alpha = 32.0;
        bool use_rslora = false;
        RfDitRunner::parse_peft_config(cfg_str, r, alpha, use_rslora);
        float new_unit_scale = (float)(use_rslora ? (alpha / std::sqrt(r)) : (alpha / r));

        SafetensorsFile sf;
        sf.open(wt_path);
        std::unordered_map<std::string, std::pair<std::string, std::string>> ab_map;
        size_t skipped_host = 0;
        size_t skipped_prefix = 0;
        std::string first_skipped_example;

        auto strip_peft_prefix = [](const std::string& k) -> std::string {
            const std::string p1 = "base_model.model.";
            if (k.rfind(p1, 0) == 0) return k.substr(p1.size());
            return k;
        };

        auto note_skipped = [&](const std::string& target, bool is_host_skip, bool is_pref_skip) {
            if (is_host_skip) ++skipped_host;
            if (is_pref_skip) ++skipped_prefix;
            if (first_skipped_example.empty()) first_skipped_example = target;
        };

        std::vector<ExtraSave> new_extra_saves;
        std::vector<Pair> new_pairs;
        std::vector<PendingSpeakerPair> new_pending_spk_pairs;
        std::vector<PendingSpeakerExtra> new_pending_spk_extras;
        std::vector<float> new_ab_packed;
        size_t new_max_mk = 0;
        size_t new_max_base_bytes = 0;
        size_t new_total_base_bytes = 0;

        for (const auto& [k, ent] : sf.entries) {
            std::string sk = strip_peft_prefix(k);
            size_t pa = sk.find(".lora_A.");
            size_t pb = sk.find(".lora_B.");
            if (pa != std::string::npos) ab_map[sk.substr(0, pa) + ".weight"].first = k;
            else if (pb != std::string::npos) ab_map[sk.substr(0, pb) + ".weight"].second = k;
            else if (sk.find(".modules_to_save.") != std::string::npos) {
                size_t mp = sk.find(".modules_to_save.");
                size_t dot_after = sk.find('.', mp + 17);
                if (dot_after != std::string::npos) {
                    std::string target = sk.substr(0, mp) + sk.substr(dot_after);
                    const GpuTensor* dst = store.opt(target);
                    if (!dst) {
                        if (RirdModelStore::is_speaker_tensor(target) && !store.deferred_startup.empty()) {
                            const auto& me = sf.entries.at(k);
                            PendingSpeakerExtra pex;
                            pex.name = target;
                            pex.shape = me.shape;
                            pex.h_patched_f32 = sf.read_f32(k);
                            new_pending_spk_extras.push_back(std::move(pex));
                        } else if (RirdModelStore::is_prefix_tensor(target)) {
                            note_skipped(target, false, true);
                        }
                        continue;
                    }
                    if (dst->is_host) {
                        note_skipped(target, true, false);
                        continue;
                    }
                    if (!dst->is_f16() && dst->dtype != RIRD_DTYPE_F32)
                        throw std::runtime_error("Unsupported LoRA modules_to_save dtype on " + target);
                    const auto& me = sf.entries.at(k);
                    if (me.shape.size() != (size_t)dst->ndim)
                        throw std::runtime_error("LoRA modules_to_save ndim mismatch on " + target);
                    for (uint32_t d = 0; d < dst->ndim; ++d) {
                        if (me.shape[d] != (int64_t)dst->dims[d])
                            throw std::runtime_error("LoRA modules_to_save shape mismatch on " + target);
                    }
                    auto vec = sf.read_f32(k);
                    if (vec.size() != dst->numel())
                        throw std::runtime_error("LoRA modules_to_save size mismatch on " + target);

                    // Back up original base weights cleanly with properly aligned typed storage
                    ExtraSave ex;
                    ex.name    = target;
                    ex.dst_ptr = dst->ptr;
                    ex.is_f16  = dst->is_f16();
                    size_t raw_bytes = vec.size() * (ex.is_f16 ? sizeof(__half) : sizeof(float));
                    ex.h_base_raw.resize(raw_bytes);
                    HIP_CHECK(hipMemcpy(ex.h_base_raw.data(), dst->ptr, raw_bytes, hipMemcpyDeviceToHost));
                    ex.h_base_f32.resize(vec.size());
                    if (ex.is_f16) {
                        std::vector<__half> h16_typed(vec.size());
                        std::memcpy(h16_typed.data(), ex.h_base_raw.data(), raw_bytes);
                        for (size_t j = 0; j < vec.size(); ++j) ex.h_base_f32[j] = __half2float(h16_typed[j]);
                    } else {
                        std::memcpy(ex.h_base_f32.data(), ex.h_base_raw.data(), raw_bytes);
                    }
                    ex.h_patched_f32 = std::move(vec);
                    new_extra_saves.push_back(std::move(ex));
                }
            }
        }

        auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63u); };
        new_pairs.reserve(ab_map.size());
        for (const auto& [target, ab] : ab_map) {
            if (ab.first.empty() || ab.second.empty()) continue;
            const GpuTensor* dst = store.opt(target);
            if (!dst) {
                if (RirdModelStore::is_speaker_tensor(target) && !store.deferred_startup.empty()) {
                    const auto& eA = sf.entries.at(ab.first);
                    const auto& eB = sf.entries.at(ab.second);
                    if (eA.shape.size() != 2 || eB.shape.size() != 2 || eA.shape[0] <= 0 || eA.shape[0] != eB.shape[1])
                        throw std::runtime_error("Deferred speaker LoRA factor shape mismatch on " + target);
                    PendingSpeakerPair pp;
                    pp.name = target;
                    pp.rank = (int)eA.shape[0];
                    pp.K    = (int)eA.shape[1];
                    pp.M    = (int)eB.shape[0];
                    pp.hA   = sf.read_f32(ab.first);
                    pp.hB   = sf.read_f32(ab.second);
                    new_pending_spk_pairs.push_back(std::move(pp));
                } else if (RirdModelStore::is_prefix_tensor(target)) {
                    note_skipped(target, false, true);
                }
                continue;
            }
            if (dst->is_host) {
                note_skipped(target, true, false);
                continue;
            }
            if (dst->ndim != 2) continue;
            if (!dst->is_f16() && dst->dtype != RIRD_DTYPE_F32)
                throw std::runtime_error("Unsupported LoRA target dtype on " + target);
            int M = (int)dst->dims[0], K = (int)dst->dims[1];
            const auto& eA = sf.entries.at(ab.first);
            const auto& eB = sf.entries.at(ab.second);
            if (eA.shape.size() != 2 || eB.shape.size() != 2 || eA.shape[0] <= 0)
                throw std::runtime_error("LoRA factor rank/ndim mismatch on " + target);
            int rank = (int)eA.shape[0];
            if ((int)eA.shape[1] != K || (int)eB.shape[0] != M || (int)eB.shape[1] != rank)
                throw std::runtime_error("LoRA shape mismatch on " + target);

            size_t mk = (size_t)M * K;
            if (mk > new_max_mk) new_max_mk = mk;
            size_t base_bytes = mk * (dst->is_f16() ? sizeof(__half) : sizeof(float));
            if (base_bytes > new_max_base_bytes) new_max_base_bytes = base_bytes;
            new_total_base_bytes += base_bytes;

            auto hA = sf.read_f32(ab.first);
            auto hB = sf.read_f32(ab.second);

            Pair item{};
            item.name     = target;
            item.dst_ptr  = dst->ptr;
            item.is_f16   = dst->is_f16();
            item.M        = M;
            item.K        = K;
            item.rank     = rank;
            item.h_base.resize(base_bytes);
            HIP_CHECK(hipMemcpy(item.h_base.data(), dst->ptr, base_bytes, hipMemcpyDeviceToHost));

            size_t off_a = align64(new_ab_packed.size());
            new_ab_packed.resize(off_a + hA.size());
            std::memcpy(new_ab_packed.data() + off_a, hA.data(), hA.size() * sizeof(float));
            item.ab_off_a = off_a;
            item.ab_len_a = hA.size();

            size_t off_b = align64(new_ab_packed.size());
            new_ab_packed.resize(off_b + hB.size());
            std::memcpy(new_ab_packed.data() + off_b, hB.data(), hB.size() * sizeof(float));
            item.ab_off_b = off_b;
            item.ab_len_b = hB.size();

            new_pairs.push_back(std::move(item));
        }

        if (skipped_host > 0 || skipped_prefix > 0) {
            std::fprintf(stderr,
                "[DynamicPeftLora][WARN] Adapter targets unsupported host/skipped encoder weights under --cpu-encoders "
                "(skipped_host_modernbert=%zu, skipped_prefix=%zu, e.g. '%s')\n",
                skipped_host, skipped_prefix, first_skipped_example.c_str());
            if (new_pairs.empty() && new_extra_saves.empty() &&
                new_pending_spk_pairs.empty() && new_pending_spk_extras.empty()) {
                throw std::runtime_error(
                    "LoRA adapter only targets host/skipped encoder weights unsupported in --cpu-encoders mode: " + first_skipped_example);
            }
        }

        // Commit validated adapter state transactionally; if initial set_scale throws, roll back cleanly!
        pairs              = std::move(new_pairs);
        extra_saves        = std::move(new_extra_saves);
        pending_spk_pairs  = std::move(new_pending_spk_pairs);
        pending_spk_extras = std::move(new_pending_spk_extras);
        h_ab_packed        = std::move(new_ab_packed);
        max_mk             = new_max_mk;
        max_base_bytes     = new_max_base_bytes;
        total_base_bytes   = new_total_base_bytes;
        unit_scale         = new_unit_scale;
        default_scale      = initial_scale;
        has_active_scale   = false;
        active_scale       = 0.0f;
        ++patch_generation;

        if (loaded()) {
            try {
                set_scale(blas, initial_scale, d_ws, ws_floats);
            } catch (...) {
                try { restore_base_sync(blas.stream); } catch (...) {}
                destroy();
                throw;
            }
        }
        return (int)(pairs.size() + extra_saves.size() + pending_spk_pairs.size() + pending_spk_extras.size());
    }

    // Zero-VRAM-overhead, 100% history-independent dynamic scale switcher:
    //   - ALWAYS recomputes W_dst from immutable Host-RAM h_base (eliminates FP16 cancellation drift!)
    //   - Packs multiple tensors into a 4 x 16 MiB pinned staging ring (cuts ~178 WDDM syncs down to ~12-45!)
    bool set_scale(IrdBlasCtx& blas, float user_scale, float* d_ws, size_t ws_floats) {
        if (!loaded()) return false;
        if (!std::isfinite(user_scale) || user_scale < 0.0f || user_scale > 4.0f) {
            throw std::invalid_argument("Invalid LoRA scale (expected 0.0..4.0)");
        }
        if (has_active_scale && user_scale == active_scale) {
            return false;
        }
        // Invalidate active scale BEFORE mutating weights so any mid-way error never leaves stale active state!
        has_active_scale = false;
        ++patch_generation;

        const float eff_scale = unit_scale * user_scale;
        const float one = 1.0f, zero = 0.0f;
        auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63u); };
        const size_t desired_slab = std::max(max_base_bytes, std::min(total_base_bytes, MAX_STAGE_SLAB_BYTES));
        const bool use_pinned = ensure_staging(desired_slab);

        // Always drain stream (including default stream nullptr!) on exception so staging slabs are never raced!
        struct StreamDrainGuard {
            hipStream_t st;
            bool need_drain = true;
            ~StreamDrainGuard() { if (need_drain) (void)hipStreamSynchronize(st); }
        } drain_guard{blas.stream, true};

        // Apply/restore any .modules_to_save. tensors cleanly (exact base at 0.0, exact patched at 1.0, linear lerp between)
        for (const auto& ex : extra_saves) {
            if (user_scale == 0.0f) {
                HIP_CHECK(hipMemcpyAsync(ex.dst_ptr, ex.h_base_raw.data(), ex.h_base_raw.size(),
                                         hipMemcpyHostToDevice, blas.stream));
            } else {
                const size_t n = ex.h_base_f32.size();
                if (ex.is_f16) {
                    std::vector<__half> tmp(n);
                    for (size_t j = 0; j < n; ++j) {
                        float v = (user_scale == 1.0f)
                            ? ex.h_patched_f32[j]
                            : (ex.h_base_f32[j] + user_scale * (ex.h_patched_f32[j] - ex.h_base_f32[j]));
                        tmp[j] = __float2half_rn(v);
                    }
                    HIP_CHECK(hipMemcpy(ex.dst_ptr, tmp.data(), tmp.size() * sizeof(__half), hipMemcpyHostToDevice));
                } else {
                    std::vector<float> tmp(n);
                    for (size_t j = 0; j < n; ++j) {
                        tmp[j] = (user_scale == 1.0f)
                            ? ex.h_patched_f32[j]
                            : (ex.h_base_f32[j] + user_scale * (ex.h_patched_f32[j] - ex.h_base_f32[j]));
                    }
                    HIP_CHECK(hipMemcpy(ex.dst_ptr, tmp.data(), tmp.size() * sizeof(float), hipMemcpyHostToDevice));
                }
            }
        }

        // Packed 4 x 16 MiB ring-buffer base uploader: packs multiple weights per 16 MiB slab -> 4x fewer WDDM syncs!
        int cur_slot = 0;
        size_t cur_off = 0;
        bool slot_armed[STAGE_SLOTS] = {false, false, false, false};
        auto copy_base_async = [&](const Pair& p) {
            if (use_pinned && stage_bytes > 0) {
                const size_t total = p.h_base.size();
                size_t pos = 0;
                while (pos < total) {
                    size_t aligned_off = (cur_off + 63u) & ~size_t(63u);
                    if (aligned_off >= stage_bytes) {
                        HIP_CHECK(hipEventRecord(ev_stage[cur_slot], blas.stream));
                        slot_armed[cur_slot] = true;
                        cur_slot = (cur_slot + 1) & (STAGE_SLOTS - 1);
                        if (slot_armed[cur_slot]) {
                            HIP_CHECK(hipEventSynchronize(ev_stage[cur_slot]));
                            slot_armed[cur_slot] = false;
                        }
                        aligned_off = 0;
                    }
                    size_t avail = stage_bytes - aligned_off;
                    size_t chunk = std::min(avail, total - pos);
                    std::memcpy(h_stage[cur_slot] + aligned_off, p.h_base.data() + pos, chunk);
                    HIP_CHECK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(p.dst_ptr) + pos,
                                             h_stage[cur_slot] + aligned_off, chunk,
                                             hipMemcpyHostToDevice, blas.stream));
                    cur_off = aligned_off + chunk;
                    pos += chunk;
                }
            } else {
                HIP_CHECK(hipMemcpyAsync(p.dst_ptr, p.h_base.data(), p.h_base.size(),
                                         hipMemcpyHostToDevice, blas.stream));
            }
        };

        if (user_scale == 0.0f || pairs.empty()) {
            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                copy_base_async(pairs[idx]);
            }
            HIP_CHECK(hipStreamSynchronize(blas.stream));
            drain_guard.need_drain = false;
            active_scale = user_scale;
            has_active_scale = true;
            return true;
        }

        size_t ab_aligned = align64(h_ab_packed.size());
        size_t delta_aligned = align64(max_mk);
        if (d_ws && (ab_aligned + delta_aligned) <= ws_floats) {
            // Fast path: upload packed (A, B) factors once (~23 MiB), pipeline immutable h_base through 4x16 MiB ring
            // overlapped with SGEMM + delta add across all tensors, ONE final sync!
            float* d_ab    = d_ws;
            float* d_delta = d_ws + ab_aligned;
            HIP_CHECK(hipMemcpyAsync(d_ab, h_ab_packed.data(), h_ab_packed.size() * sizeof(float),
                                     hipMemcpyHostToDevice, blas.stream));
            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                const auto& p = pairs[idx];
                size_t mk = (size_t)p.M * p.K;
                copy_base_async(p);
                const float* dA = d_ab + p.ab_off_a;
                const float* dB = d_ab + p.ab_off_b;
                ROCBLAS_CHECK(rocblas_sgemm(
                    blas.handle, rocblas_operation_none, rocblas_operation_none,
                    p.K, p.M, p.rank, &one, dA, p.K, dB, p.rank, &zero, d_delta, p.K));
                int blocks = (int)((mk + 255) / 256);
                if (p.is_f16)
                    ird_apply_lora_delta_kernel<true><<<blocks, 256, 0, blas.stream>>>(
                        p.dst_ptr, d_delta, eff_scale, mk);
                else
                    ird_apply_lora_delta_kernel<false><<<blocks, 256, 0, blas.stream>>>(
                        p.dst_ptr, d_delta, eff_scale, mk);
                HIP_CHECK_KERNEL();
            }
            HIP_CHECK(hipStreamSynchronize(blas.stream));
        } else {
            // Fallback for unusually huge ranks where packed (A, B) + d_delta exceeds d_ws
            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                const auto& p = pairs[idx];
                size_t mk = (size_t)p.M * p.K;
                size_t need_f = align64(mk) + align64(p.ab_len_a) + align64(p.ab_len_b);
                if (!d_ws || need_f > ws_floats) {
                    throw std::runtime_error("Shared GPU workspace too small for DynamicPeftLora::set_scale");
                }
                float* d_delta = d_ws;
                float* dA = d_delta + align64(mk);
                float* dB = dA + align64(p.ab_len_a);
                copy_base_async(p);
                HIP_CHECK(hipMemcpyAsync(dA, h_ab_packed.data() + p.ab_off_a, p.ab_len_a * sizeof(float),
                                         hipMemcpyHostToDevice, blas.stream));
                HIP_CHECK(hipMemcpyAsync(dB, h_ab_packed.data() + p.ab_off_b, p.ab_len_b * sizeof(float),
                                         hipMemcpyHostToDevice, blas.stream));
                ROCBLAS_CHECK(rocblas_sgemm(
                    blas.handle, rocblas_operation_none, rocblas_operation_none,
                    p.K, p.M, p.rank, &one, dA, p.K, dB, p.rank, &zero, d_delta, p.K));
                int blocks = (int)((mk + 255) / 256);
                if (p.is_f16)
                    ird_apply_lora_delta_kernel<true><<<blocks, 256, 0, blas.stream>>>(
                        p.dst_ptr, d_delta, eff_scale, mk);
                else
                    ird_apply_lora_delta_kernel<false><<<blocks, 256, 0, blas.stream>>>(
                        p.dst_ptr, d_delta, eff_scale, mk);
                HIP_CHECK_KERNEL();
                HIP_CHECK(hipStreamSynchronize(blas.stream));
            }
        }
        drain_guard.need_drain = false;
        active_scale = user_scale;
        has_active_scale = true;
        return true;
    }
};
