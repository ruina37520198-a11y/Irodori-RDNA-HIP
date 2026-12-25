#pragma once

#include "rdna_ird_gemm.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// ============================================================================
// Irodori-TTS v5-Small Encoders & Duration Predictor (Native RDNA-HIP)
//   1. ModernBertGPU      (25L, hidden=768, 12 heads, hd=64, ff=3072, GeGLU-erf)
//   2. ConditionProjector (768 -> 512 + residual RMSNorm->SiLU->down) + RMSNorm
//   3. LatentEncoderGPU   (8L, dim=768, 12 heads, hd=64, mlp=1996, /6.0, RoPE)
//   4. DurationPredictorGPU (3L SwiGLU AdaRN-Zero + exact tag/bracket layout)
// ============================================================================

// Embedding lookup (supports F16 or F32 embedding table, bounds-checked!)
template <bool IS_F16>
__global__ __launch_bounds__(256, 4)
void ird_embed_lookup_kernel(
        const void* __restrict__ table,
        const int32_t* __restrict__ ids,
        float* __restrict__ out,
        int N, int D, int vocab_sz) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int r = (int)(idx / D);
    int d = (int)(idx % D);
    int32_t tid = ids[r];
    if (tid < 0 || tid >= vocab_sz) { out[idx] = 0.0f; return; }
    if constexpr (IS_F16) {
        const __half* tbl = reinterpret_cast<const __half*>(table);
        out[idx] = __half2float(tbl[(size_t)tid * D + d]);
    } else {
        const float* tbl = reinterpret_cast<const float*>(table);
        out[idx] = tbl[(size_t)tid * D + d];
    }
}

// ModernBERT Wqkv [B, S, 3, H=12, 64] -> Q, K, V [B, S, H, 64] with rotate_half RoPE on Q & K!
//   ModernBERT pairs (d, d+32) for d in [0..31] (Llama-style rotate_half!)
__global__ __launch_bounds__(128, 4)
void ird_mb_split_qkv_rope64_kernel(
        const float* __restrict__ qkv, // [B * S, 3 * 768]
        float* __restrict__ Q,         // [B * S, 12, 64]
        float* __restrict__ K,
        float* __restrict__ V,
        int B, int S, float rope_theta) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31; // d0 = lane, d1 = lane + 32!
    int work = blockIdx.x * 4 + wid;
    int tot  = B * S * 12;
    if (work >= tot) return;

    int h  = work % 12;
    int bs = work / 12;
    int s  = bs % S;

    const float* base = qkv + (size_t)bs * 2304;
    const float* qp = base + 0    + h * 64;
    const float* kp = base + 768  + h * 64;
    const float* vp = base + 1536 + h * 64;

    float inv_freq = 1.0f / powf(rope_theta, (float)(lane * 2) * (1.0f / 64.0f));
    float ang = (float)s * inv_freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);

    float q0 = qp[lane], q1 = qp[lane + 32];
    float k0 = kp[lane], k1 = kp[lane + 32];

    size_t out_off = (size_t)work * 64;
    Q[out_off + lane]      = q0 * cs - q1 * sn;
    Q[out_off + lane + 32] = q1 * cs + q0 * sn;
    K[out_off + lane]      = k0 * cs - k1 * sn;
    K[out_off + lane + 32] = k1 * cs + k0 * sn;
    V[out_off + lane]      = vp[lane];
    V[out_off + lane + 32] = vp[lane + 32];
}

// Prepend masked mean token: src [S, D] + mask[S] -> dst [S+1, D] (dst[0] = mean, dst[1..] = src)
__global__ __launch_bounds__(256, 4)
void ird_prepend_masked_mean_kernel(
        const float* __restrict__ src,
        const uint8_t* __restrict__ mask,
        float* __restrict__ dst,
        int S, int D) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f;
    float cnt = 0.0f;
    for (int s = 0; s < S; ++s) {
        float v = src[(size_t)s * D + d];
        if (mask[s]) { sum += v; cnt += 1.0f; }
        dst[(size_t)(s + 1) * D + d] = v;
    }
    dst[d] = sum / fmaxf(cnt, 1.0f);
}

// Masked mean pool: src [S, D] -> dst [D]
__global__ __launch_bounds__(256, 4)
void ird_masked_mean_vec_kernel(
        const float* __restrict__ src,
        const uint8_t* __restrict__ mask,
        float* __restrict__ dst,
        int S, int D) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f, cnt = 0.0f;
    for (int s = 0; s < S; ++s) {
        if (mask[s]) { sum += src[(size_t)s * D + d]; cnt += 1.0f; }
    }
    dst[d] = sum / fmaxf(cnt, 1.0f);
}

// Patch latent [T, 32] with patch_size=4 -> [P, 128] (pad right with zeros)
__global__ __launch_bounds__(256, 4)
void ird_patch_latent_p4_kernel(
        const float* __restrict__ lat, // [T, 32]
        float* __restrict__ patched,   // [P, 128]
        int T, int P) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)P * 128;
    if (idx >= tot) return;
    int p  = (int)(idx >> 7);
    int d  = (int)(idx & 127);
    int sub = d >> 5;   // 0..3
    int c   = d & 31;   // 0..31
    int t   = p * 4 + sub;
    patched[idx] = (t < T) ? lat[(size_t)t * 32 + c] : 0.0f;
}

// DurationSwiGLUBlock modulation: h = norm(x) * (1 + scale) + shift (supports in-place)
__global__ __launch_bounds__(256, 4)
void ird_dur_modulate_kernel(
        const float* x_norm,              // [S, 1024]
        const float* __restrict__ mod3,   // [3072] = [shift, scale, gate]
        float* h_out,                     // [S, 1024]
        int S, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)S * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    float shift = mod3[d];
    float scale = mod3[D + d];
    h_out[idx] = x_norm[idx] * (1.0f + scale) + shift;
}

__global__ __launch_bounds__(256, 4)
void ird_dur_gated_residual_kernel(
        float* __restrict__ x,          // [S, 1024] in/out
        const float* __restrict__ mlp,  // [S, 1024]
        const float* __restrict__ mod3, // [3072]
        int S, int D) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)S * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    float gate = tanhf(mod3[2 * D + d]);
    x[idx] += gate * mlp[idx];
}

// ============================================================================
// ModernBERT-JA-310M + ConditionProjector Runner
// ============================================================================
struct ModernBertRunner {
    static constexpr int H_DIM   = 768;
    static constexpr int FF_DIM  = 3072;
    static constexpr int N_LAYERS = 25;
    static constexpr int LOCAL_HALF = 64; // sliding_window = 65 -> |i-j| <= 64
    static constexpr float NORM_EPS = 1e-5f;

    struct LayerW {
        const GpuTensor* attn_norm = nullptr; // nullptr for layer 0!
        const GpuTensor* Wqkv = nullptr;
        const GpuTensor* Wo = nullptr;
        const GpuTensor* mlp_norm = nullptr;
        const GpuTensor* Wi = nullptr;
        const GpuTensor* mlp_Wo = nullptr;
        bool is_full = false;
    };

    const GpuTensor* tok_emb = nullptr;
    const GpuTensor* emb_norm = nullptr;
    const GpuTensor* final_norm = nullptr;
    LayerW layers[N_LAYERS];

    void bind(const RirdModelStore& store, const std::string& prefix) {
        std::string b = prefix + ".backbone.";
        tok_emb    = &store.req(b + "embeddings.tok_embeddings.weight");
        emb_norm   = &store.req(b + "embeddings.norm.weight");
        final_norm = &store.req(b + "final_norm.weight");
        for (int i = 0; i < N_LAYERS; ++i) {
            std::string lp = b + "layers." + std::to_string(i) + ".";
            layers[i].attn_norm = (i == 0) ? nullptr : &store.req(lp + "attn_norm.weight");
            layers[i].Wqkv      = &store.req(lp + "attn.Wqkv.weight");
            layers[i].Wo        = &store.req(lp + "attn.Wo.weight");
            layers[i].mlp_norm  = &store.req(lp + "mlp_norm.weight");
            layers[i].Wi        = &store.req(lp + "mlp.Wi.weight");
            layers[i].mlp_Wo    = &store.req(lp + "mlp.Wo.weight");
            layers[i].is_full   = (i % 3 == 0);
        }
    }

    // Run ModernBERT on single sequence ids[S] -> d_out [S, 768] (FP32)
    // Workspace needs: 2*S*768 (x, norm) + S*2304 (qkv) + 3*S*768 (Q,K,V) + S*6144 (wi) + S*3072 (act)
    void forward(
            IrdBlasCtx& blas,
            const int32_t* d_ids,
            const uint8_t* d_mask, // [S], at least 1 valid (safe_mask)
            int S,
            float* d_out,          // [S, 768]
            float* d_ws) const {
        hipStream_t st = blas.stream;
        float* d_x    = d_out;
        float* d_norm = d_ws;
        float* d_qkv  = d_norm + (size_t)S * H_DIM;
        float* d_Q    = d_qkv  + (size_t)S * (3 * H_DIM);
        float* d_K    = d_Q    + (size_t)S * H_DIM;
        float* d_V    = d_K    + (size_t)S * H_DIM;
        float* d_wi   = d_V    + (size_t)S * H_DIM; // overlaps ok, plenty of room
        float* d_act  = d_wi   + (size_t)S * (2 * FF_DIM);

        size_t n_hd = (size_t)S * H_DIM;
        int vocab_sz = (tok_emb && tok_emb->ndim >= 1) ? (int)tok_emb->dims[0] : 0;
        if (tok_emb->is_f16()) {
            ird_embed_lookup_kernel<true><<<(int)((n_hd + 255) / 256), 256, 0, st>>>(tok_emb->ptr, d_ids, d_norm, S, H_DIM, vocab_sz);
        } else {
            ird_embed_lookup_kernel<false><<<(int)((n_hd + 255) / 256), 256, 0, st>>>(tok_emb->ptr, d_ids, d_norm, S, H_DIM, vocab_sz);
        }
        ird_layernorm_nobias_kernel<<<S, 256, 0, st>>>(d_norm, emb_norm->f32(), d_x, S, H_DIM, NORM_EPS);

        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& L = layers[i];
            const float* attn_in = d_x;
            if (L.attn_norm) {
                ird_layernorm_nobias_kernel<<<S, 256, 0, st>>>(d_x, L.attn_norm->f32(), d_norm, S, H_DIM, NORM_EPS);
                attn_in = d_norm;
            }
            blas.linear(attn_in, *L.Wqkv, nullptr, d_qkv, S, 3 * H_DIM, H_DIM);
            float theta = L.is_full ? 160000.0f : 10000.0f;
            int rope_blocks = (S * 12 + 3) / 4;
            ird_mb_split_qkv_rope64_kernel<<<rope_blocks, 128, 0, st>>>(d_qkv, d_Q, d_K, d_V, 1, S, theta);

            dim3 fa_grid((S + 3) / 4, 12, 1);
            int win = L.is_full ? 0 : LOCAL_HALF;
            ird_flash_attn_hd64_kernel<<<fa_grid, 128, 0, st>>>(d_Q, d_K, d_V, d_mask, d_norm, 1, S, S, 12, win);
            // Residual add: d_x += Wo(attn_out)
            blas.linear(d_norm, *L.Wo, nullptr, d_x, S, H_DIM, H_DIM, 1.0f);

            // MLP
            ird_layernorm_nobias_kernel<<<S, 256, 0, st>>>(d_x, L.mlp_norm->f32(), d_norm, S, H_DIM, NORM_EPS);
            blas.linear(d_norm, *L.Wi, nullptr, d_wi, S, 2 * FF_DIM, H_DIM);
            size_t n_ff = (size_t)S * FF_DIM;
            ird_geglu_erf_kernel<<<(int)((n_ff + 255) / 256), 256, 0, st>>>(d_wi, d_act, S, FF_DIM);
            blas.linear(d_act, *L.mlp_Wo, nullptr, d_x, S, H_DIM, FF_DIM, 1.0f);
        }

        // Final norm -> d_norm -> copy back to d_out (with mask zeroing)
        ird_layernorm_nobias_kernel<<<S, 256, 0, st>>>(d_x, final_norm->f32(), d_norm, S, H_DIM, NORM_EPS);
        HIP_CHECK(hipMemcpyAsync(d_out, d_norm, n_hd * sizeof(float), hipMemcpyDeviceToDevice, st));
        if (d_mask) {
            ird_mask_rows_kernel<<<(int)((n_hd + 255) / 256), 256, 0, st>>>(d_out, d_mask, S, H_DIM);
        }
    }
};

struct ConditionProjectorRunner {
    const GpuTensor* proj_w = nullptr;
    const GpuTensor* proj_b = nullptr;
    const GpuTensor* res_norm = nullptr;
    const GpuTensor* res_up_w = nullptr;
    const GpuTensor* res_up_b = nullptr;
    const GpuTensor* res_dn_w = nullptr;
    const GpuTensor* res_dn_b = nullptr;
    const GpuTensor* out_norm = nullptr;

    void bind(const RirdModelStore& store, const std::string& enc_name, const std::string& norm_name) {
        proj_w   = &store.req(enc_name + ".projector.weight");
        proj_b   = &store.req(enc_name + ".projector.bias");
        res_norm = &store.req(enc_name + ".residual_norm.weight");
        res_up_w = &store.req(enc_name + ".residual_up.weight");
        res_up_b = &store.req(enc_name + ".residual_up.bias");
        res_dn_w = &store.req(enc_name + ".residual_down.weight");
        res_dn_b = &store.req(enc_name + ".residual_down.bias");
        out_norm = &store.req(norm_name + ".weight");
    }

    // backbone_out [S, 768] -> out [S, 512] (projected + residual + mask + final RMSNorm!)
    void forward(
            IrdBlasCtx& blas,
            const float* d_in,     // [S, 768]
            const uint8_t* d_mask, // [S] (actual mask; may be all-zero for empty caption)
            int S,
            float* d_out,          // [S, 512]
            float* d_ws) const {
        hipStream_t st = blas.stream;
        float* d_proj = d_ws;
        float* d_rn   = d_proj + (size_t)S * 512;
        float* d_up   = d_rn   + (size_t)S * 768;

        blas.linear(d_in, *proj_w, proj_b, d_proj, S, 512, 768);
        ird_rmsnorm_kernel<<<S, 256, 0, st>>>(d_in, res_norm->f32(), d_rn, S, 768, 1e-5f);
        blas.linear(d_rn, *res_up_w, res_up_b, d_up, S, 1024, 768);
        size_t n_up = (size_t)S * 1024;
        ird_silu_kernel<<<(int)((n_up + 255) / 256), 256, 0, st>>>(d_up, d_up, n_up);
        blas.linear(d_up, *res_dn_w, res_dn_b, d_proj, S, 512, 1024, 1.0f);
        if (d_mask) {
            size_t n_out = (size_t)S * 512;
            ird_mask_rows_kernel<<<(int)((n_out + 255) / 256), 256, 0, st>>>(d_proj, d_mask, S, 512);
        }
        ird_rmsnorm_kernel<<<S, 256, 0, st>>>(d_proj, out_norm->f32(), d_out, S, 512, 1e-5f);
    }
};

// ============================================================================
// LatentEncoderGPU (8L Speaker Encoder & Prefix Encoder)
//   in_proj(128 -> 768) / 6.0f -> 8 blocks (dim=768, 12h, hd=64, mlp=1996) -> norm
// ============================================================================
struct LatentEncoderRunner {
    static constexpr int DIM = 768;
    static constexpr int HEADS = 12;
    static constexpr int MLP_DIM = 1996;
    static constexpr int N_LAYERS = 8;

    struct BlockW {
        const GpuTensor* attn_norm;
        const GpuTensor* wq, *wk, *wv, *wo, *gate;
        const GpuTensor* q_norm, *k_norm;
        const GpuTensor* mlp_norm;
        const GpuTensor* w1, *w2, *w3;
    };

    const GpuTensor* in_w = nullptr;
    const GpuTensor* in_b = nullptr;
    const GpuTensor* out_norm = nullptr;
    BlockW blocks[N_LAYERS];

    void bind(const RirdModelStore& store, const std::string& enc_name, const std::string& norm_name) {
        in_w     = &store.req(enc_name + ".in_proj.weight");
        in_b     = &store.req(enc_name + ".in_proj.bias");
        out_norm = &store.req(norm_name + ".weight");
        for (int i = 0; i < N_LAYERS; ++i) {
            std::string p = enc_name + ".blocks." + std::to_string(i) + ".";
            blocks[i].attn_norm = &store.req(p + "attention_norm.weight");
            blocks[i].wq        = &store.req(p + "attention.wq.weight");
            blocks[i].wk        = &store.req(p + "attention.wk.weight");
            blocks[i].wv        = &store.req(p + "attention.wv.weight");
            blocks[i].wo        = &store.req(p + "attention.wo.weight");
            blocks[i].gate      = &store.req(p + "attention.gate.weight");
            blocks[i].q_norm    = &store.req(p + "attention.q_norm.weight");
            blocks[i].k_norm    = &store.req(p + "attention.k_norm.weight");
            blocks[i].mlp_norm  = &store.req(p + "mlp_norm.weight");
            blocks[i].w1        = &store.req(p + "mlp.w1.weight");
            blocks[i].w2        = &store.req(p + "mlp.w2.weight");
            blocks[i].w3        = &store.req(p + "mlp.w3.weight");
        }
    }

    // Encode raw latent [T_lat, 32] -> speaker_state [P + (prepend_mean?1:0), 768]
    // P = ceil(T_lat / 4) (or 1 zero patch if T_lat == 0)
    int forward(
            IrdBlasCtx& blas,
            const float* d_lat, // [T_lat, 32]
            int T_lat,
            bool prepend_mean,
            float* d_out,       // [P + prepend_mean, 768]
            float* d_ws) const {
        hipStream_t st = blas.stream;
        int P = (T_lat > 0) ? ((T_lat + 3) / 4) : 1;
        size_t n_xd = (size_t)P * DIM;
        float* d_patch = d_ws;
        float* d_x     = d_patch + (size_t)P * 128;
        float* d_h     = d_x     + n_xd;
        float* d_Q     = d_h     + n_xd;
        float* d_K     = d_Q     + n_xd;
        float* d_V     = d_K     + n_xd;
        float* d_G     = d_V     + n_xd;
        float* d_A     = d_G     + n_xd;
        float* d_m1    = d_A     + n_xd;
        float* d_m3    = d_m1    + (size_t)P * MLP_DIM;

        if (T_lat > 0) {
            size_t tot_p = (size_t)P * 128;
            ird_patch_latent_p4_kernel<<<(int)((tot_p + 255) / 256), 256, 0, st>>>(d_lat, d_patch, T_lat, P);
            blas.linear(d_patch, *in_w, in_b, d_x, P, DIM, 128);
            ird_scale_inplace_kernel<<<(int)((n_xd + 255) / 256), 256, 0, st>>>(d_x, 1.0f / 6.0f, n_xd);
        } else {
            HIP_CHECK(hipMemsetAsync(d_x, 0, n_xd * sizeof(float), st));
            // Empty mask: masked output stays zero!
            int out_len = P + (prepend_mean ? 1 : 0);
            HIP_CHECK(hipMemsetAsync(d_out, 0, (size_t)out_len * DIM * sizeof(float), st));
            return out_len;
        }

        // All P patches are valid when T_lat > 0
        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& B = blocks[i];
            ird_rmsnorm_kernel<<<P, 256, 0, st>>>(d_x, B.attn_norm->f32(), d_h, P, DIM, 1e-5f);
            blas.linear(d_h, *B.wq,   nullptr, d_Q, P, DIM, DIM);
            blas.linear(d_h, *B.wk,   nullptr, d_K, P, DIM, DIM);
            blas.linear(d_h, *B.wv,   nullptr, d_V, P, DIM, DIM);
            blas.linear(d_h, *B.gate, nullptr, d_G, P, DIM, DIM);

            int nb = (P * HEADS + 3) / 4;
            ird_head_rmsnorm_rope64_kernel<1><<<nb, 128, 0, st>>>(d_Q, B.q_norm->f32(), nullptr, 1, P, HEADS, 1e-5f, 10000.0f);
            ird_head_rmsnorm_rope64_kernel<1><<<nb, 128, 0, st>>>(d_K, B.k_norm->f32(), nullptr, 1, P, HEADS, 1e-5f, 10000.0f);

            dim3 fa_grid((P + 3) / 4, HEADS, 1);
            ird_flash_attn_hd64_kernel<<<fa_grid, 128, 0, st>>>(d_Q, d_K, d_V, nullptr, d_A, 1, P, P, HEADS, 0);
            ird_sigmoid_mul_kernel<<<(int)((n_xd + 255) / 256), 256, 0, st>>>(d_A, d_G, n_xd);
            blas.linear(d_A, *B.wo, nullptr, d_x, P, DIM, DIM, 1.0f);

            ird_rmsnorm_kernel<<<P, 256, 0, st>>>(d_x, B.mlp_norm->f32(), d_h, P, DIM, 1e-5f);
            blas.linear(d_h, *B.w1, nullptr, d_m1, P, MLP_DIM, DIM);
            blas.linear(d_h, *B.w3, nullptr, d_m3, P, MLP_DIM, DIM);
            size_t n_mlp = (size_t)P * MLP_DIM;
            ird_swiglu_kernel<<<(int)((n_mlp + 255) / 256), 256, 0, st>>>(d_m1, d_m3, d_m1, n_mlp);
            blas.linear(d_m1, *B.w2, nullptr, d_x, P, DIM, MLP_DIM, 1.0f);
        }

        if (prepend_mean) {
            ird_rmsnorm_kernel<<<P, 256, 0, st>>>(d_x, out_norm->f32(), d_h, P, DIM, 1e-5f);
            // All P patches valid -> mask = all ones
            uint8_t* d_ones = reinterpret_cast<uint8_t*>(d_Q);
            HIP_CHECK(hipMemsetAsync(d_ones, 1, P, st));
            ird_prepend_masked_mean_kernel<<<(DIM + 255) / 256, 256, 0, st>>>(d_h, d_ones, d_out, P, DIM);
            return P + 1;
        } else {
            ird_rmsnorm_kernel<<<P, 256, 0, st>>>(d_x, out_norm->f32(), d_out, P, DIM, 1e-5f);
            return P;
        }
    }
};

// ============================================================================
// DurationPredictorGPU (Exact port of duration_predictor.py + duration_units.py)
// ============================================================================
struct DurationPredictorRunner {
    static constexpr int H_DIM = 1024;
    static constexpr int N_LAYERS = 3;
    static constexpr int NUM_SCOPE_PAIRS = 7; // whisper, emphasis, soft, fast, slow, stress, forceful

    struct BlockW {
        const GpuTensor* norm;
        const GpuTensor* mod_w, *mod_b;
        const GpuTensor* voice_mod_w;
        const GpuTensor* style_mod_w;
        const GpuTensor* w1, *w2, *w3;
    };

    const GpuTensor* null_speaker = nullptr;
    const GpuTensor* in_w = nullptr, *in_b = nullptr;
    BlockW blocks[N_LAYERS];
    const GpuTensor* tok_out_norm = nullptr, *tok_out_w = nullptr, *tok_out_b = nullptr;
    const GpuTensor* scope_norm   = nullptr, *scope_w   = nullptr, *scope_b   = nullptr;
    const GpuTensor* unit_norm    = nullptr, *unit_w    = nullptr, *unit_b    = nullptr;
    const std::vector<int8_t>* bracket_codes = nullptr;
    int32_t scope_open_ids[NUM_SCOPE_PAIRS]  = {102400, 102402, 102404, 102406, 102408, 102410, 102412};
    int32_t scope_close_ids[NUM_SCOPE_PAIRS] = {102401, 102403, 102405, 102407, 102409, 102411, 102413};

    void bind(const RirdModelStore& store) {
        std::string p = "duration_predictor.";
        null_speaker = &store.req(p + "null_speaker");
        in_w         = &store.req(p + "token_input_proj.weight");
        in_b         = &store.req(p + "token_input_proj.bias");
        for (int i = 0; i < N_LAYERS; ++i) {
            std::string bp = p + "token_blocks." + std::to_string(i) + ".";
            blocks[i].norm        = &store.req(bp + "norm.weight");
            blocks[i].mod_w       = &store.req(bp + "modulation.weight");
            blocks[i].mod_b       = &store.req(bp + "modulation.bias");
            blocks[i].voice_mod_w = &store.req(bp + "voice_modulation.weight");
            blocks[i].style_mod_w = &store.req(bp + "style_modulation.weight");
            blocks[i].w1          = &store.req(bp + "mlp.w1.weight");
            blocks[i].w2          = &store.req(bp + "mlp.w2.weight");
            blocks[i].w3          = &store.req(bp + "mlp.w3.weight");
        }
        tok_out_norm = &store.req(p + "token_out_norm.weight");
        tok_out_w    = &store.req(p + "token_out_proj.weight");
        tok_out_b    = &store.req(p + "token_out_proj.bias");
        scope_norm   = &store.req(p + "scope_rate_norm.weight");
        scope_w      = &store.req(p + "scope_rate_out_proj.weight");
        scope_b      = &store.req(p + "scope_rate_out_proj.bias");
        unit_norm    = &store.req(p + "unit_out_norm.weight");
        unit_w       = &store.req(p + "unit_out_proj.weight");
        unit_b       = &store.req(p + "unit_out_proj.bias");
        bracket_codes = &store.h_bracket_codes;

        // Cache tiny immutable unit-head weights on Host ONCE at bind() (eliminates 3 D2H copies per request!)
        h_unorm_cached.resize(H_DIM);
        h_uw_cached.resize(H_DIM);
        h_ub_cached = 0.0f;
        HIP_CHECK(hipMemcpy(h_unorm_cached.data(), unit_norm->f32(), H_DIM * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_uw_cached.data(),    unit_w->f32(),    H_DIM * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&h_ub_cached,          unit_b->f32(),    sizeof(float),         hipMemcpyDeviceToHost));
    }

    std::vector<float> h_unorm_cached;
    std::vector<float> h_uw_cached;
    float h_ub_cached = 0.0f;

    // Predict exact total frames (expm1(log1p(total))) for single utterance text_ids[S]
    float predict_frames(
            IrdBlasCtx& blas,
            const std::vector<int32_t>& text_ids,
            const float* d_text_state,  // [S, 512]
            const float* d_spk_state0,  // [768] (token 0 of speaker_state, or nullptr -> null_speaker)
            const float* d_voice_vec,   // [512] (zeros if no voice caption)
            const float* d_style_vec,   // [512] (zeros if no style caption)
            float* d_ws) const {
        hipStream_t st = blas.stream;
        int S = (int)text_ids.size();
        if (S <= 0) return 25.0f;

        float* d_h      = d_ws;
        float* d_hn     = d_h      + (size_t)S * H_DIM;
        float* d_m1     = d_hn     + (size_t)S * H_DIM;
        float* d_m3     = d_m1     + (size_t)S * H_DIM;
        float* d_mlp    = d_m3     + (size_t)S * H_DIM;
        float* d_spk_s  = d_mlp    + (size_t)S * H_DIM; // [768]
        float* d_vc_s   = d_spk_s  + 768;               // [512]
        float* d_st_s   = d_vc_s   + 512;               // [512]
        float* d_mod3   = d_st_s   + 512;               // [3072]

        // 1. silu(speaker_vec), silu(voice_vec), silu(style_vec)
        const float* spk_src = d_spk_state0 ? d_spk_state0 : null_speaker->f32();
        ird_silu_kernel<<<(768 + 255) / 256, 256, 0, st>>>(spk_src, d_spk_s, 768);
        ird_silu_kernel<<<(512 + 255) / 256, 256, 0, st>>>(d_voice_vec, d_vc_s, 512);
        ird_silu_kernel<<<(512 + 255) / 256, 256, 0, st>>>(d_style_vec, d_st_s, 512);

        // 2. token_input_proj + 3 DurationSwiGLUBlocks
        blas.linear(d_text_state, *in_w, in_b, d_h, S, H_DIM, 512);
        size_t n_sh = (size_t)S * H_DIM;
        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& B = blocks[i];
            ird_rmsnorm_kernel<<<S, 256, 0, st>>>(d_h, B.norm->f32(), d_hn, S, H_DIM, 1e-5f);
            blas.linear(d_spk_s, *B.mod_w,       B.mod_b, d_mod3, 1, 3 * H_DIM, 768, 0.0f);
            blas.linear(d_vc_s,  *B.voice_mod_w, nullptr, d_mod3, 1, 3 * H_DIM, 512, 1.0f);
            blas.linear(d_st_s,  *B.style_mod_w, nullptr, d_mod3, 1, 3 * H_DIM, 512, 1.0f);

            ird_dur_modulate_kernel<<<(int)((n_sh + 255) / 256), 256, 0, st>>>(d_hn, d_mod3, d_hn, S, H_DIM);
            blas.linear(d_hn, *B.w1, nullptr, d_m1, S, H_DIM, H_DIM);
            blas.linear(d_hn, *B.w3, nullptr, d_m3, S, H_DIM, H_DIM);
            ird_swiglu_kernel<<<(int)((n_sh + 255) / 256), 256, 0, st>>>(d_m1, d_m3, d_m1, n_sh);
            blas.linear(d_m1, *B.w2, nullptr, d_mlp, S, H_DIM, H_DIM);
            ird_dur_gated_residual_kernel<<<(int)((n_sh + 255) / 256), 256, 0, st>>>(d_h, d_mlp, d_mod3, S, H_DIM);
        }

        // 3. Build exact DurationTokenLayout on CPU FIRST (takes <2 us) so we skip the S*4KiB h_hidden D2H
        //    whenever there are 0 closed bracket units!
        std::vector<uint8_t> silent(S, 0), member(S, 0), is_start(S, 0);
        bool has_any_unit = false;
        if (bracket_codes && !bracket_codes->empty()) {
            const int vmax = (int)bracket_codes->size() - 1;
            std::vector<int> codes(S, 0);
            for (int i = 0; i < S; ++i) {
                int id = std::max(0, std::min(vmax, text_ids[i]));
                codes[i] = (int)(*bracket_codes)[id];
            }
            // Match exact tensor logic in duration_units.py lines 126-150
            std::vector<int> last_bracket(S, -1), first_at_or_after(S, S), last_open(S, -1);
            int cur_lb = -1, cur_lo = -1;
            for (int i = 0; i < S; ++i) {
                if (codes[i] != 0) cur_lb = i;
                last_bracket[i] = cur_lb;
                if (codes[i] & 1) cur_lo = i;
                last_open[i] = cur_lo;
            }
            int cur_nxt = S;
            for (int i = S - 1; i >= 0; --i) {
                if (codes[i] != 0) cur_nxt = i;
                first_at_or_after[i] = cur_nxt;
            }
            std::vector<uint8_t> closed_at_open(S, 0);
            for (int i = 0; i < S; ++i) {
                bool opens = (codes[i] & 1) != 0;
                bool inside_after = (codes[i] & 4) != 0;
                bool self_closed  = (codes[i] & 8) != 0;
                int nb = (i + 1 < S) ? first_at_or_after[i + 1] : S;
                bool next_closes = (nb < S) && ((codes[nb] & 2) != 0);
                closed_at_open[i] = (opens && (inside_after ? next_closes : self_closed)) ? 1 : 0;
            }
            for (int i = 0; i < S; ++i) {
                bool inside_before = false;
                if (i > 0) {
                    int lb = last_bracket[i - 1];
                    inside_before = (lb >= 0) && ((codes[lb] & 4) != 0);
                }
                bool opens = (codes[i] & 1) != 0;
                int lo = last_open[i];
                bool unit_closed = (lo >= 0) && (closed_at_open[lo] != 0);
                if ((inside_before || opens) && unit_closed) {
                    member[i] = 1;
                    silent[i] = 1;
                    if (opens) { is_start[i] = 1; has_any_unit = true; }
                }
            }
        }

        // 4. Compute tok_logits & alpha on GPU, copy ONLY what is needed (skip h_hidden when has_any_unit == false!)
        float* d_tok_logits = d_mod3 + 3072;        // [S]
        float* d_alpha      = d_tok_logits + S;     // [S]
        ird_rmsnorm_kernel<<<S, 256, 0, st>>>(d_h, tok_out_norm->f32(), d_hn, S, H_DIM, 1e-5f);
        blas.linear(d_hn, *tok_out_w, tok_out_b, d_tok_logits, S, 1, H_DIM);

        ird_rmsnorm_kernel<<<S, 256, 0, st>>>(d_h, scope_norm->f32(), d_hn, S, H_DIM, 1e-5f);
        blas.linear(d_hn, *scope_w, scope_b, d_alpha, S, 1, H_DIM);

        std::vector<float> h_tok_logits(S), h_alpha(S), h_hidden;
        struct DurDrainGuard {
            hipStream_t st;
            bool active = true;
            ~DurDrainGuard() { if (active) (void)hipStreamSynchronize(st); }
        } dur_drain{st, true};
        HIP_CHECK(hipMemcpyAsync(h_tok_logits.data(), d_tok_logits, S * sizeof(float), hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipMemcpyAsync(h_alpha.data(),      d_alpha,      S * sizeof(float), hipMemcpyDeviceToHost, st));
        if (has_any_unit) {
            h_hidden.resize((size_t)S * H_DIM);
            HIP_CHECK(hipMemcpyAsync(h_hidden.data(), d_h, (size_t)S * H_DIM * sizeof(float), hipMemcpyDeviceToHost, st));
        }
        HIP_CHECK(hipStreamSynchronize(st));
        dur_drain.active = false;

        // Scope tags (7 pairs)
        std::vector<std::vector<int>> scope_src(S, std::vector<int>(NUM_SCOPE_PAIRS, -1));
        for (int k = 0; k < NUM_SCOPE_PAIRS; ++k) {
            std::vector<int> raw(S, 0), depth(S, 0);
            int cur = 0, min_r = 0;
            for (int i = 0; i < S; ++i) {
                bool io = (text_ids[i] == scope_open_ids[k]);
                bool ic = (text_ids[i] == scope_close_ids[k]);
                if (io || ic) silent[i] = 1;
                cur += (io ? 1 : 0) - (ic ? 1 : 0);
                raw[i] = cur;
                if (cur < min_r) min_r = cur;
                depth[i] = cur - min_r;
            }
            int max_d = 0;
            for (int d : depth) max_d = std::max(max_d, d);
            for (int lv = 1; lv <= max_d; ++lv) {
                int last = -1;
                for (int i = 0; i < S; ++i) {
                    bool io = (text_ids[i] == scope_open_ids[k]);
                    bool ic = (text_ids[i] == scope_close_ids[k]);
                    if (io && depth[i] == lv) last = i;
                    if (!io && !ic && depth[i] == lv && last >= 0) {
                        scope_src[i][k] = last;
                    }
                }
            }
        }

        auto softplus_host = [](float x) -> float { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };

        // Sum plain token frames (scaled by scope rate, zeroed if silent)
        double total = 0.0;
        std::vector<int> unit_id(S, -1);
        int cur_u = -1;
        for (int i = 0; i < S; ++i) {
            if (is_start[i]) ++cur_u;
            if (member[i]) unit_id[i] = cur_u;
            if (silent[i]) continue;
            float f = softplus_host(h_tok_logits[i]);
            float lr = 0.0f;
            for (int k = 0; k < NUM_SCOPE_PAIRS; ++k) {
                if (scope_src[i][k] >= 0) lr += h_alpha[scope_src[i][k]];
            }
            if (!std::isfinite(lr)) throw std::runtime_error("Non-finite duration scope rate");
            lr = std::max(-3.0f, std::min(3.0f, lr));
            total += (double)(f * std::exp(lr));
        }

        // Sum pooled bracket unit frames (each unit contributes softplus(unit_out(rmsnorm(mean_h))))
        int num_units = cur_u + 1;
        for (int u = 0; u < num_units; ++u) {
            std::vector<double> acc(H_DIM, 0.0);
            int cnt = 0;
            for (int i = 0; i < S; ++i) {
                if (unit_id[i] == u) {
                    const float* row = h_hidden.data() + (size_t)i * H_DIM;
                    for (int d = 0; d < H_DIM; ++d) acc[d] += (double)row[d];
                    ++cnt;
                }
            }
            if (cnt <= 0) continue;
            double ss = 0.0;
            for (int d = 0; d < H_DIM; ++d) {
                acc[d] /= (double)cnt;
                ss += acc[d] * acc[d];
            }
            double inv = 1.0 / std::sqrt(ss / (double)H_DIM + 1e-5);
            double logit = (double)h_ub_cached;
            for (int d = 0; d < H_DIM; ++d) {
                logit += (acc[d] * inv * (double)h_unorm_cached[d]) * (double)h_uw_cached[d];
            }
            total += (double)softplus_host((float)logit);
        }
        if (!std::isfinite(total) || total > (double)FLT_MAX) throw std::runtime_error("Non-finite duration prediction");
        return (float)std::max(0.0, total);
    }
};
