#pragma once

// ============================================================================
// Pure-CPU AVX-512 Encoders for Irodori-TTS v5-Small-MF:
//   1. ModernBertCpu (25L, H=768, FF=3072, 12h, hd=64, split-half RoPE, GeGLU-erf)
//   2. ConditionProjectorCpu (768->512 + residual 768->1024->512 + RMSNorm)
//   3. LatentEncoderCpu (8L Speaker/Prefix, patch4, 768, 12h, interleaved full RoPE)
//   4. DurationPredictorCpu (3L modulated SwiGLU + bracket unit layout + 7 scope pairs)
// ============================================================================

#include "ird_cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ird_cpu {

// ============================================================================
// 1. ModernBERT-JA-310M Pure-CPU Runner
// ============================================================================
struct ModernBertCpu {
    static constexpr int H_DIM      = 768;
    static constexpr int FF_DIM     = 3072;
    static constexpr int HEADS      = 12;
    static constexpr int HD         = 64;
    static constexpr int N_LAYERS   = 25;
    static constexpr int LOCAL_HALF = 64;
    static constexpr float NORM_EPS = 1e-5f;

    struct LayerW {
        const CpuTensor* attn_norm = nullptr; // nullptr for layer 0
        const CpuTensor* Wqkv = nullptr;
        const CpuTensor* Wo = nullptr;
        const CpuTensor* mlp_norm = nullptr;
        const CpuTensor* Wi = nullptr;
        const CpuTensor* mlp_Wo = nullptr;
        bool is_full = false;
    };

    const CpuTensor* tok_emb = nullptr;
    const CpuTensor* emb_norm = nullptr;
    const CpuTensor* final_norm = nullptr;
    LayerW layers[N_LAYERS];

    void bind(const IcpuModelStore& store, const std::string& prefix) {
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

    // ids[S] -> out[S, 768] FP32
    void forward(CpuOpsCtx& ops, const std::vector<int32_t>& ids, std::vector<float>& out) const {
        const int S = (int)ids.size();
        out.assign((size_t)S * H_DIM, 0.0f);
        if (S <= 0) return;

        const int vocab_sz = tok_emb->rows();
        std::vector<float> x((size_t)S * H_DIM);
        std::vector<float> norm((size_t)S * H_DIM);
        std::vector<float> qkv((size_t)S * (3 * H_DIM));
        std::vector<float> Q((size_t)HEADS * S * HD);
        std::vector<float> K((size_t)HEADS * S * HD);
        std::vector<float> V((size_t)HEADS * S * HD);
        std::vector<float> wi((size_t)S * (2 * FF_DIM));
        std::vector<float> act((size_t)S * FF_DIM);

        // Embedding lookup (BF16_RAW or F32) + emb_norm
        for (int s = 0; s < S; ++s) {
            int id = std::max(0, std::min(vocab_sz - 1, ids[(size_t)s]));
            float* dst = norm.data() + (size_t)s * H_DIM;
            if (tok_emb->dtype == DTYPE_BF16_RAW) {
                const uint16_t* row = tok_emb->bf16() + (size_t)id * H_DIM;
                for (int d = 0; d < H_DIM; ++d) dst[d] = bf16_to_f32(row[d]);
            } else {
                std::memcpy(dst, tok_emb->f32() + (size_t)id * H_DIM, H_DIM * sizeof(float));
            }
            ops.layernorm_nobias_row(dst, emb_norm->f32(), x.data() + (size_t)s * H_DIM, H_DIM, NORM_EPS);
        }

        // Precompute split-half RoPE tables for full (theta=160000) & sliding (theta=10000)
        std::vector<float> cos_full((size_t)S * 32), sin_full((size_t)S * 32);
        std::vector<float> cos_loc((size_t)S * 32),  sin_loc((size_t)S * 32);
        for (int s = 0; s < S; ++s) {
            for (int d = 0; d < 32; ++d) {
                double f_full = 1.0 / std::pow(160000.0, (double)(2 * d) / 64.0);
                double f_loc  = 1.0 / std::pow(10000.0,  (double)(2 * d) / 64.0);
                cos_full[(size_t)s * 32 + d] = (float)std::cos((double)s * f_full);
                sin_full[(size_t)s * 32 + d] = (float)std::sin((double)s * f_full);
                cos_loc[(size_t)s * 32 + d]  = (float)std::cos((double)s * f_loc);
                sin_loc[(size_t)s * 32 + d]  = (float)std::sin((double)s * f_loc);
            }
        }

        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& L = layers[i];
            const float* attn_in = x.data();
            if (L.attn_norm) {
                for (int s = 0; s < S; ++s) {
                    ops.layernorm_nobias_row(x.data() + (size_t)s * H_DIM, L.attn_norm->f32(),
                                             norm.data() + (size_t)s * H_DIM, H_DIM, NORM_EPS);
                }
                attn_in = norm.data();
            }

            ops.linear(attn_in, *L.Wqkv, nullptr, qkv.data(), S, 0.0f);

            // Split QKV [S, 3*768] -> head-major Q, K, V [12, S, 64] + split-half RoPE!
            const float* ctab = L.is_full ? cos_full.data() : cos_loc.data();
            const float* stab = L.is_full ? sin_full.data() : sin_loc.data();
            for (int s = 0; s < S; ++s) {
                const float* row = qkv.data() + (size_t)s * (3 * H_DIM);
                const float* cs = ctab + (size_t)s * 32;
                const float* sn = stab + (size_t)s * 32;
                for (int h = 0; h < HEADS; ++h) {
                    const float* rq = row + 0 * H_DIM + h * HD;
                    const float* rk = row + 1 * H_DIM + h * HD;
                    const float* rv = row + 2 * H_DIM + h * HD;
                    float* dq = Q.data() + ((size_t)h * S + s) * HD;
                    float* dk = K.data() + ((size_t)h * S + s) * HD;
                    float* dv = V.data() + ((size_t)h * S + s) * HD;
                    for (int d = 0; d < 32; ++d) {
                        float q0 = rq[d], q1 = rq[d + 32];
                        dq[d]      = q0 * cs[d] - q1 * sn[d];
                        dq[d + 32] = q1 * cs[d] + q0 * sn[d];
                        float k0 = rk[d], k1 = rk[d + 32];
                        dk[d]      = k0 * cs[d] - k1 * sn[d];
                        dk[d + 32] = k1 * cs[d] + k0 * sn[d];
                    }
                    std::memcpy(dv, rv, HD * sizeof(float));
                }
            }

            ops.sdpa_f32(Q.data(), K.data(), V.data(), norm.data(),
                         S, S, HEADS, HEADS, HD, L.is_full ? 0 : LOCAL_HALF);
            ops.linear(norm.data(), *L.Wo, nullptr, x.data(), S, 1.0f);

            // MLP (LayerNorm -> Wi -> GeGLU-erf -> Wo + residual)
            for (int s = 0; s < S; ++s) {
                ops.layernorm_nobias_row(x.data() + (size_t)s * H_DIM, L.mlp_norm->f32(),
                                         norm.data() + (size_t)s * H_DIM, H_DIM, NORM_EPS);
            }
            ops.linear(norm.data(), *L.Wi, nullptr, wi.data(), S, 0.0f);
            ops.geglu_erf_rows(wi.data(), act.data(), S, FF_DIM);
            ops.linear(act.data(), *L.mlp_Wo, nullptr, x.data(), S, 1.0f);
        }

        for (int s = 0; s < S; ++s) {
            ops.layernorm_nobias_row(x.data() + (size_t)s * H_DIM, final_norm->f32(),
                                     out.data() + (size_t)s * H_DIM, H_DIM, NORM_EPS);
        }
    }
};

// ============================================================================
// 2. ConditionProjectorCpu (768 -> 512 + residual 768->1024->512 + RMSNorm)
// ============================================================================
struct ConditionProjectorCpu {
    const CpuTensor *proj_w = nullptr, *proj_b = nullptr;
    const CpuTensor *res_norm = nullptr;
    const CpuTensor *res_up_w = nullptr, *res_up_b = nullptr;
    const CpuTensor *res_dn_w = nullptr, *res_dn_b = nullptr;
    const CpuTensor *out_norm = nullptr;

    void bind(const IcpuModelStore& store, const std::string& enc_name, const std::string& norm_name) {
        proj_w   = &store.req(enc_name + ".projector.weight");
        proj_b   = &store.req(enc_name + ".projector.bias");
        res_norm = &store.req(enc_name + ".residual_norm.weight");
        res_up_w = &store.req(enc_name + ".residual_up.weight");
        res_up_b = &store.req(enc_name + ".residual_up.bias");
        res_dn_w = &store.req(enc_name + ".residual_down.weight");
        res_dn_b = &store.req(enc_name + ".residual_down.bias");
        out_norm = &store.req(norm_name + ".weight");
    }

    void forward(CpuOpsCtx& ops, const float* in, int S, std::vector<float>& out) const {
        out.assign((size_t)S * 512, 0.0f);
        if (S <= 0) return;
        std::vector<float> proj((size_t)S * 512);
        std::vector<float> rn((size_t)S * 768);
        std::vector<float> up((size_t)S * 1024);

        ops.linear(in, *proj_w, proj_b, proj.data(), S, 0.0f);
        ops.rmsnorm_rows(in, res_norm->f32(), rn.data(), S, 768, 1e-5f);
        ops.linear(rn.data(), *res_up_w, res_up_b, up.data(), S, 0.0f);
        silu_inplace(up.data(), up.size());
        ops.linear(up.data(), *res_dn_w, res_dn_b, proj.data(), S, 1.0f);
        ops.rmsnorm_rows(proj.data(), out_norm->f32(), out.data(), S, 512, 1e-5f);
    }
};

// ============================================================================
// 3. LatentEncoderCpu (8L Speaker / Prefix Encoder, patch_size=4)
//    Interleaved pairs RoPE (2k, 2k+1) on ALL 12 heads (theta=10000)
// ============================================================================
struct LatentEncoderCpu {
    static constexpr int DIM      = 768;
    static constexpr int HEADS    = 12;
    static constexpr int HD       = 64;
    static constexpr int MLP_DIM  = 1996;
    static constexpr int N_LAYERS = 8;

    struct BlockW {
        const CpuTensor* attn_norm = nullptr;
        const CpuTensor* wqkvg = nullptr;
        const CpuTensor* wo = nullptr;
        const CpuTensor* q_norm = nullptr;
        const CpuTensor* k_norm = nullptr;
        const CpuTensor* mlp_norm = nullptr;
        const CpuTensor* w13 = nullptr;
        const CpuTensor* w2 = nullptr;
    };

    const CpuTensor *in_w = nullptr, *in_b = nullptr, *out_norm = nullptr;
    BlockW blocks[N_LAYERS];

    void bind(const IcpuModelStore& store, const std::string& enc_name, const std::string& norm_name) {
        in_w     = &store.req(enc_name + ".in_proj.weight");
        in_b     = &store.req(enc_name + ".in_proj.bias");
        out_norm = &store.req(norm_name + ".weight");
        for (int i = 0; i < N_LAYERS; ++i) {
            std::string p = enc_name + ".blocks." + std::to_string(i) + ".";
            blocks[i].attn_norm = &store.req(p + "attention_norm.weight");
            blocks[i].wqkvg     = &store.req(p + "attention.wqkvg.weight");
            blocks[i].wo        = &store.req(p + "attention.wo.weight");
            blocks[i].q_norm    = &store.req(p + "attention.q_norm.weight");
            blocks[i].k_norm    = &store.req(p + "attention.k_norm.weight");
            blocks[i].mlp_norm  = &store.req(p + "mlp_norm.weight");
            blocks[i].w13       = &store.req(p + "mlp.w13.weight");
            blocks[i].w2        = &store.req(p + "mlp.w2.weight");
        }
    }

    // lat [T_lat, 32] -> out [P + (prepend_mean ? 1 : 0), 768]
    int forward(CpuOpsCtx& ops, const float* lat, int T_lat, bool prepend_mean, std::vector<float>& out) const {
        if (T_lat <= 0) {
            int out_len = 1 + (prepend_mean ? 1 : 0);
            out.assign((size_t)out_len * DIM, 0.0f);
            return out_len;
        }
        const int P = (T_lat + 3) / 4;
        std::vector<float> patch((size_t)P * 128, 0.0f);
        for (int t = 0; t < T_lat; ++t) {
            int p = t / 4, sub = t % 4;
            std::memcpy(patch.data() + ((size_t)p * 4 + sub) * 32, lat + (size_t)t * 32, 32 * sizeof(float));
        }

        std::vector<float> x((size_t)P * DIM);
        ops.linear(patch.data(), *in_w, in_b, x.data(), P, 0.0f);
        for (float& v : x) v *= (1.0f / 6.0f);

        std::vector<float> h((size_t)P * DIM);
        std::vector<float> qkvg((size_t)P * (4 * DIM));
        std::vector<float> Q((size_t)HEADS * P * HD);
        std::vector<float> K((size_t)HEADS * P * HD);
        std::vector<float> V((size_t)HEADS * P * HD);
        std::vector<float> attn((size_t)P * DIM);
        std::vector<float> m13((size_t)P * (2 * MLP_DIM));
        std::vector<float> swi((size_t)P * MLP_DIM);

        // Precompute interleaved RoPE cos/sin for positions [0..P)
        std::vector<float> cs((size_t)P * 32), sn((size_t)P * 32);
        for (int p = 0; p < P; ++p) {
            for (int d = 0; d < 32; ++d) {
                double f = 1.0 / std::pow(10000.0, (double)(2 * d) / 64.0);
                cs[(size_t)p * 32 + d] = (float)std::cos((double)p * f);
                sn[(size_t)p * 32 + d] = (float)std::sin((double)p * f);
            }
        }

        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& B = blocks[i];
            ops.rmsnorm_rows(x.data(), B.attn_norm->f32(), h.data(), P, DIM, 1e-5f);
            ops.linear(h.data(), *B.wqkvg, nullptr, qkvg.data(), P, 0.0f);

            const float* qnw = B.q_norm->f32();
            const float* knw = B.k_norm->f32();
            for (int p = 0; p < P; ++p) {
                const float* row = qkvg.data() + (size_t)p * (4 * DIM);
                const float* cp = cs.data() + (size_t)p * 32;
                const float* sp = sn.data() + (size_t)p * 32;
                for (int hd_i = 0; hd_i < HEADS; ++hd_i) {
                    float* dq = Q.data() + ((size_t)hd_i * P + p) * HD;
                    float* dk = K.data() + ((size_t)hd_i * P + p) * HD;
                    float* dv = V.data() + ((size_t)hd_i * P + p) * HD;
                    ops.rmsnorm_row(row + 0 * DIM + hd_i * HD, qnw + hd_i * HD, dq, HD, 1e-5f);
                    ops.rmsnorm_row(row + 1 * DIM + hd_i * HD, knw + hd_i * HD, dk, HD, 1e-5f);
                    std::memcpy(dv, row + 2 * DIM + hd_i * HD, HD * sizeof(float));
                    for (int k = 0; k < 32; ++k) {
                        float q0 = dq[2*k], q1 = dq[2*k+1];
                        dq[2*k] = q0 * cp[k] - q1 * sp[k]; dq[2*k+1] = q0 * sp[k] + q1 * cp[k];
                        float k0 = dk[2*k], k1 = dk[2*k+1];
                        dk[2*k] = k0 * cp[k] - k1 * sp[k]; dk[2*k+1] = k0 * sp[k] + k1 * cp[k];
                    }
                }
            }

            ops.sdpa_f32(Q.data(), K.data(), V.data(), attn.data(), P, P, HEADS, HEADS, HD, 0);
            for (int p = 0; p < P; ++p) {
                const float* g = qkvg.data() + (size_t)p * (4 * DIM) + 3 * DIM;
                float* a = attn.data() + (size_t)p * DIM;
                for (int d = 0; d < DIM; ++d) a[d] *= 1.0f / (1.0f + std::exp(-g[d]));
            }
            ops.linear(attn.data(), *B.wo, nullptr, x.data(), P, 1.0f);

            ops.rmsnorm_rows(x.data(), B.mlp_norm->f32(), h.data(), P, DIM, 1e-5f);
            ops.linear(h.data(), *B.w13, nullptr, m13.data(), P, 0.0f);
            ops.swiglu_fused_rows(m13.data(), swi.data(), P, MLP_DIM);
            ops.linear(swi.data(), *B.w2, nullptr, x.data(), P, 1.0f);
        }

        ops.rmsnorm_rows(x.data(), out_norm->f32(), h.data(), P, DIM, 1e-5f);
        if (prepend_mean) {
            out.assign((size_t)(P + 1) * DIM, 0.0f);
            std::vector<double> mean(DIM, 0.0);
            for (int p = 0; p < P; ++p) {
                const float* r = h.data() + (size_t)p * DIM;
                for (int d = 0; d < DIM; ++d) mean[d] += (double)r[d];
            }
            for (int d = 0; d < DIM; ++d) out[d] = (float)(mean[d] / (double)P);
            std::memcpy(out.data() + DIM, h.data(), (size_t)P * DIM * sizeof(float));
            return P + 1;
        } else {
            out.swap(h);
            return P;
        }
    }
};

// ============================================================================
// 4. DurationPredictorCpu (Exact port of duration_predictor.py + duration_units.py)
// ============================================================================
struct DurationPredictorCpu {
    static constexpr int H_DIM = 1024;
    static constexpr int N_LAYERS = 3;
    static constexpr int NUM_SCOPE_PAIRS = 7;

    struct BlockW {
        const CpuTensor* norm = nullptr;
        const CpuTensor *mod_w = nullptr, *mod_b = nullptr;
        const CpuTensor *voice_mod_w = nullptr, *style_mod_w = nullptr;
        const CpuTensor *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    };

    const CpuTensor* null_speaker = nullptr;
    const CpuTensor *in_w = nullptr, *in_b = nullptr;
    BlockW blocks[N_LAYERS];
    const CpuTensor *tok_out_norm = nullptr, *tok_out_w = nullptr, *tok_out_b = nullptr;
    const CpuTensor *scope_norm   = nullptr, *scope_w   = nullptr, *scope_b   = nullptr;
    const CpuTensor *unit_norm    = nullptr, *unit_w    = nullptr, *unit_b    = nullptr;
    const std::vector<int8_t>* bracket_codes = nullptr;
    int32_t scope_open_ids[NUM_SCOPE_PAIRS]  = {102400, 102402, 102404, 102406, 102408, 102410, 102412};
    int32_t scope_close_ids[NUM_SCOPE_PAIRS] = {102401, 102403, 102405, 102407, 102409, 102411, 102413};

    void bind(const IcpuModelStore& store) {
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
        bracket_codes = &store.bracket_codes;
    }

    float predict_frames(
            CpuOpsCtx& ops,
            const std::vector<int32_t>& text_ids,
            const float* text_state,   // [S, 512]
            const float* spk_state0,   // [768] or nullptr -> null_speaker
            const float* voice_vec,    // [512] or nullptr -> zeros
            const float* style_vec) const {
        const int S = (int)text_ids.size();
        if (S <= 0) return 25.0f;

        std::vector<float> spk_s(768), vc_s(512, 0.0f), st_s(512, 0.0f);
        const float* spk_src = spk_state0 ? spk_state0 : null_speaker->f32();
        for (int i = 0; i < 768; ++i) spk_s[i] = spk_src[i] / (1.0f + std::exp(-spk_src[i]));
        if (voice_vec) for (int i = 0; i < 512; ++i) vc_s[i] = voice_vec[i] / (1.0f + std::exp(-voice_vec[i]));
        if (style_vec) for (int i = 0; i < 512; ++i) st_s[i] = style_vec[i] / (1.0f + std::exp(-style_vec[i]));

        std::vector<float> h((size_t)S * H_DIM);
        std::vector<float> hn((size_t)S * H_DIM);
        std::vector<float> m1((size_t)S * H_DIM);
        std::vector<float> m3((size_t)S * H_DIM);
        std::vector<float> mlp((size_t)S * H_DIM);
        std::vector<float> mod3(3 * H_DIM);

        ops.linear(text_state, *in_w, in_b, h.data(), S, 0.0f);
        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& B = blocks[i];
            ops.rmsnorm_rows(h.data(), B.norm->f32(), hn.data(), S, H_DIM, 1e-5f);
            ops.linear(spk_s.data(), *B.mod_w, B.mod_b, mod3.data(), 1, 0.0f);
            ops.linear(vc_s.data(),  *B.voice_mod_w, nullptr, mod3.data(), 1, 1.0f);
            ops.linear(st_s.data(),  *B.style_mod_w, nullptr, mod3.data(), 1, 1.0f);

            const float* shift = mod3.data();
            const float* scale = mod3.data() + H_DIM;
            const float* gate  = mod3.data() + 2 * H_DIM;
            for (int s = 0; s < S; ++s) {
                float* r = hn.data() + (size_t)s * H_DIM;
                for (int d = 0; d < H_DIM; ++d) r[d] = r[d] * (1.0f + scale[d]) + shift[d];
            }
            ops.linear(hn.data(), *B.w1, nullptr, m1.data(), S, 0.0f);
            ops.linear(hn.data(), *B.w3, nullptr, m3.data(), S, 0.0f);
            for (size_t j = 0; j < m1.size(); ++j) {
                float v = m1[j];
                m1[j] = (v / (1.0f + std::exp(-v))) * m3[j];
            }
            ops.linear(m1.data(), *B.w2, nullptr, mlp.data(), S, 0.0f);
            for (int s = 0; s < S; ++s) {
                float* hr = h.data() + (size_t)s * H_DIM;
                const float* mr = mlp.data() + (size_t)s * H_DIM;
                for (int d = 0; d < H_DIM; ++d) hr[d] += std::tanh(gate[d]) * mr[d];
            }
        }

        // Token & Scope heads
        std::vector<float> tok_logits(S), alpha(S);
        ops.rmsnorm_rows(h.data(), tok_out_norm->f32(), hn.data(), S, H_DIM, 1e-5f);
        ops.linear(hn.data(), *tok_out_w, tok_out_b, tok_logits.data(), S, 0.0f);

        ops.rmsnorm_rows(h.data(), scope_norm->f32(), hn.data(), S, H_DIM, 1e-5f);
        ops.linear(hn.data(), *scope_w, scope_b, alpha.data(), S, 0.0f);

        // Exact bracket unit layout
        std::vector<uint8_t> silent(S, 0), member(S, 0), is_start(S, 0);
        if (bracket_codes && !bracket_codes->empty()) {
            const int vmax = (int)bracket_codes->size() - 1;
            std::vector<int> codes(S, 0);
            for (int i = 0; i < S; ++i) {
                int id = std::max(0, std::min(vmax, text_ids[i]));
                codes[i] = (int)(*bracket_codes)[id];
            }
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
                bool inside_before = (i > 0) && (last_bracket[i - 1] >= 0) && ((codes[last_bracket[i - 1]] & 4) != 0);
                bool opens = (codes[i] & 1) != 0;
                int lo = last_open[i];
                bool unit_closed = (lo >= 0) && (closed_at_open[lo] != 0);
                if ((inside_before || opens) && unit_closed) {
                    member[i] = 1;
                    silent[i] = 1;
                    if (opens) is_start[i] = 1;
                }
            }
        }

        // Scope tags (7 pairs)
        std::vector<std::vector<int>> scope_src(S, std::vector<int>(NUM_SCOPE_PAIRS, -1));
        for (int k = 0; k < NUM_SCOPE_PAIRS; ++k) {
            std::vector<int> depth(S, 0);
            int cur = 0, min_r = 0;
            for (int i = 0; i < S; ++i) {
                bool io = (text_ids[i] == scope_open_ids[k]);
                bool ic = (text_ids[i] == scope_close_ids[k]);
                if (io || ic) silent[i] = 1;
                cur += (io ? 1 : 0) - (ic ? 1 : 0);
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
                    if (!io && !ic && depth[i] == lv && last >= 0) scope_src[i][k] = last;
                }
            }
        }

        auto softplus = [](float x) -> float { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };
        double total = 0.0;
        std::vector<int> unit_id(S, -1);
        int cur_u = -1;
        for (int i = 0; i < S; ++i) {
            if (is_start[i]) ++cur_u;
            if (member[i]) unit_id[i] = cur_u;
            if (silent[i]) continue;
            float f = softplus(tok_logits[i]);
            float lr = 0.0f;
            for (int k = 0; k < NUM_SCOPE_PAIRS; ++k) {
                if (scope_src[i][k] >= 0) lr += alpha[scope_src[i][k]];
            }
            lr = std::max(-3.0f, std::min(3.0f, lr));
            total += (double)(f * std::exp(lr));
        }

        const float* unorm = unit_norm->f32();
        const float* uw    = unit_w->f32();
        const float  ub    = unit_b->f32()[0];
        for (int u = 0; u <= cur_u; ++u) {
            std::vector<double> acc(H_DIM, 0.0);
            int cnt = 0;
            for (int i = 0; i < S; ++i) {
                if (unit_id[i] == u) {
                    const float* r = h.data() + (size_t)i * H_DIM;
                    for (int d = 0; d < H_DIM; ++d) acc[d] += (double)r[d];
                    ++cnt;
                }
            }
            if (cnt <= 0) continue;
            double ss = 0.0;
            for (int d = 0; d < H_DIM; ++d) { acc[d] /= (double)cnt; ss += acc[d] * acc[d]; }
            double inv = 1.0 / std::sqrt(ss / (double)H_DIM + 1e-5);
            double logit = (double)ub;
            for (int d = 0; d < H_DIM; ++d) logit += (acc[d] * inv * (double)unorm[d]) * (double)uw[d];
            total += (double)softplus((float)logit);
        }
        return (float)std::max(0.0, total);
    }
};

} // namespace ird_cpu
