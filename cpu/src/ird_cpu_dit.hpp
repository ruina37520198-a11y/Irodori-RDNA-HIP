#pragma once

// ============================================================================
// v2 Pure-CPU Zen 5 AVX-512 12-Layer MeanFlow DiT Engine (B_eff=1, 0 CFG)
//   - Persistent 64B-aligned Workspace (ZERO per-call heap allocations!)
//   - Pre-transposed ContextKV (Kt_ctx [H, n_kb_ctx, 64, 16] pre-scaled by 1/8)
//     -> ZERO ContextKV memcpy across all 4 steps x 12 layers!
//   - Fused Gated-Residual + Next-RMSNorm + Next-AdaLN (cuts 46 RAM passes & 46 barriers!)
//   - Zero-copy AVX-512 Tiled FlashAttention + Fused Sigmoid Gate
//   - 8x48 Packed-A AVX-512 BF16 / W8A8 VNNI GEMMs
// ============================================================================

#include "ird_cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ird_cpu {

struct MeanFlowDitCpu {
    static constexpr int LAT_DIM  = 32;
    static constexpr int DIM      = 1280;
    static constexpr int HEADS    = 20;
    static constexpr int HD       = 64;
    static constexpr int MLP_DIM  = 3680;
    static constexpr int ADALN_R  = 192;
    static constexpr int N_LAYERS = 12;

    struct AdaLnW {
        const CpuTensor *shift_dn, *shift_up_w, *shift_up_b;
        const CpuTensor *scale_dn, *scale_up_w, *scale_up_b;
        const CpuTensor *gate_dn,  *gate_up_w,  *gate_up_b;
    };

    struct BlockW {
        AdaLnW attn_adaln, mlp_adaln;
        const CpuTensor *wqkvg, *wo;
        const CpuTensor *q_norm, *k_norm;
        const CpuTensor *wk_text, *wv_text;
        const CpuTensor *wk_speaker, *wv_speaker;
        const CpuTensor *wk_voice, *wv_voice;
        const CpuTensor *wk_style, *wv_style;
        const CpuTensor *w13, *w2;
    };

    const CpuTensor *in_w = nullptr, *in_b = nullptr;
    const CpuTensor *out_norm = nullptr, *out_w = nullptr, *out_b = nullptr;
    const CpuTensor *cond0 = nullptr, *cond2 = nullptr, *cond4 = nullptr;
    const CpuTensor *dcond0 = nullptr, *dcond2 = nullptr, *dcond4 = nullptr;
    BlockW blocks[N_LAYERS];

    // Persistent 64B-aligned workspaces (zero malloc/page-fault overhead across utterances!)
    // Notice ws_m13 is COMPLETELY GONE thanks to fused W13+SwiGLU!
    mutable AlignedVec<float> ws_x, ws_h, ws_sub, ws_qkvg, ws_Q, ws_Vs, ws_attn, ws_swi, ws_vel;
    mutable AlignedVec<float> ws_rope_cos, ws_rope_sin;
    mutable int cached_rope_S = 0;
    mutable std::vector<float> ws_adaln_table;
    mutable std::vector<float> ws_dt_steps;
    mutable int cached_adaln_steps = 0;
    mutable const KernelTable* cached_adaln_k = nullptr;

    void bind(const IcpuModelStore& store) {
        cached_adaln_steps = 0;
        cached_adaln_k = nullptr;
        in_w     = &store.req_2d("in_proj.weight", DIM, LAT_DIM, DMASK_LINEAR_ANY);
        in_b     = &store.req_1d("in_proj.bias", DIM);
        out_norm = &store.req_1d("out_norm.weight", DIM);
        out_w    = &store.req_2d("out_proj.weight", LAT_DIM, DIM, DMASK_LINEAR_ANY);
        out_b    = &store.req_1d("out_proj.bias", LAT_DIM);
        cond0    = &store.req_2d("cond_module.0.weight", DIM, 512, DMASK_LINEAR_ANY);
        cond2    = &store.req_2d("cond_module.2.weight", DIM, DIM, DMASK_LINEAR_ANY);
        cond4    = &store.req_2d("cond_module.4.weight", 3 * DIM, DIM, DMASK_LINEAR_ANY);
        dcond0   = &store.req_2d("delta_cond_module.0.weight", DIM, 512, DMASK_LINEAR_ANY);
        dcond2   = &store.req_2d("delta_cond_module.2.weight", DIM, DIM, DMASK_LINEAR_ANY);
        dcond4   = &store.req_2d("delta_cond_module.4.weight", 3 * DIM, DIM, DMASK_LINEAR_ANY);

        auto bind_adaln = [&](const std::string& p, AdaLnW& a) {
            a.shift_dn   = &store.req_2d(p + "shift_down.weight", ADALN_R, DIM, DMASK_LINEAR_ANY);
            a.shift_up_w = &store.req_2d(p + "shift_up.weight", DIM, ADALN_R, DMASK_LINEAR_ANY);
            a.shift_up_b = &store.req_1d(p + "shift_up.bias", DIM);
            a.scale_dn   = &store.req_2d(p + "scale_down.weight", ADALN_R, DIM, DMASK_LINEAR_ANY);
            a.scale_up_w = &store.req_2d(p + "scale_up.weight", DIM, ADALN_R, DMASK_LINEAR_ANY);
            a.scale_up_b = &store.req_1d(p + "scale_up.bias", DIM);
            a.gate_dn    = &store.req_2d(p + "gate_down.weight", ADALN_R, DIM, DMASK_LINEAR_ANY);
            a.gate_up_w  = &store.req_2d(p + "gate_up.weight", DIM, ADALN_R, DMASK_LINEAR_ANY);
            a.gate_up_b  = &store.req_1d(p + "gate_up.bias", DIM);
        };

        for (int i = 0; i < N_LAYERS; ++i) {
            std::string p = "blocks." + std::to_string(i) + ".";
            bind_adaln(p + "attention_adaln.", blocks[i].attn_adaln);
            bind_adaln(p + "mlp_adaln.",       blocks[i].mlp_adaln);
            blocks[i].wqkvg      = &store.req_2d(p + "attention.wqkvg.weight", 4 * DIM, DIM, DMASK_LINEAR_ANY);
            blocks[i].wo         = &store.req_2d(p + "attention.wo.weight", DIM, DIM, DMASK_LINEAR_ANY);
            blocks[i].q_norm     = &store.req_head_norm(p + "attention.q_norm.weight", HEADS, HD);
            blocks[i].k_norm     = &store.req_head_norm(p + "attention.k_norm.weight", HEADS, HD);
            blocks[i].wk_text    = &store.req_2d(p + "attention.wk_text.weight", DIM, 512, DMASK_LINEAR_ANY);
            blocks[i].wv_text    = &store.req_2d(p + "attention.wv_text.weight", DIM, 512, DMASK_LINEAR_ANY);
            blocks[i].wk_speaker = &store.req_2d(p + "attention.wk_speaker.weight", DIM, 768, DMASK_LINEAR_ANY);
            blocks[i].wv_speaker = &store.req_2d(p + "attention.wv_speaker.weight", DIM, 768, DMASK_LINEAR_ANY);
            blocks[i].wk_voice   = &store.req_2d(p + "attention.wk_voice.weight", DIM, 512, DMASK_LINEAR_ANY);
            blocks[i].wv_voice   = &store.req_2d(p + "attention.wv_voice.weight", DIM, 512, DMASK_LINEAR_ANY);
            blocks[i].wk_style   = &store.req_2d(p + "attention.wk_style.weight", DIM, 512, DMASK_LINEAR_ANY);
            blocks[i].wv_style   = &store.req_2d(p + "attention.wv_style.weight", DIM, 512, DMASK_LINEAR_ANY);
            blocks[i].w13        = &store.req_2d(p + "mlp.w13.weight", 2 * MLP_DIM, DIM, DMASK_LINEAR_ANY);
            blocks[i].w2         = &store.req_2d(p + "mlp.w2.weight", DIM, MLP_DIM, DMASK_LINEAR_ANY);
        }
    }

    static void timestep_embed(float t, float* out512) {
        constexpr int HALF = 256;
        constexpr double LOG10000 = 9.210340371976184;
        for (int i = 0; i < HALF; ++i) {
            double freq = 1000.0 * std::exp(-LOG10000 * (double)i / (double)HALF);
            double arg = (double)t * freq;
            out512[i]        = (float)std::cos(arg);
            out512[HALF + i] = (float)std::sin(arg);
        }
    }

    void precompute_adaln(
            CpuOpsCtx& ops,
            const std::vector<float>& t_steps,
            const std::vector<float>& dt_steps,
            std::vector<float>& adaln_table) const {
        const int NS = (int)t_steps.size();
        adaln_table.assign((size_t)NS * 24 * 3 * DIM, 0.0f);

        std::vector<float> te((size_t)NS * 512), h1((size_t)NS * DIM), h2((size_t)NS * DIM);
        std::vector<float> cond3((size_t)NS * 3 * DIM);
        std::vector<float> silu_c[3];
        for (int c = 0; c < 3; ++c) silu_c[c].resize((size_t)NS * DIM);

        for (int s = 0; s < NS; ++s) timestep_embed(t_steps[s], te.data() + (size_t)s * 512);
        ops.linear(te.data(), *cond0, nullptr, h1.data(), NS, 0.0f);
        silu_inplace(h1.data(), h1.size());
        ops.linear(h1.data(), *cond2, nullptr, h2.data(), NS, 0.0f);
        silu_inplace(h2.data(), h2.size());
        ops.linear(h2.data(), *cond4, nullptr, cond3.data(), NS, 0.0f);

        for (int s = 0; s < NS; ++s) timestep_embed(dt_steps[s], te.data() + (size_t)s * 512);
        ops.linear(te.data(), *dcond0, nullptr, h1.data(), NS, 0.0f);
        silu_inplace(h1.data(), h1.size());
        ops.linear(h1.data(), *dcond2, nullptr, h2.data(), NS, 0.0f);
        silu_inplace(h2.data(), h2.size());
        ops.linear(h2.data(), *dcond4, nullptr, cond3.data(), NS, 1.0f);

        for (int s = 0; s < NS; ++s) {
            const float* row = cond3.data() + (size_t)s * (3 * DIM);
            for (int c = 0; c < 3; ++c) {
                float* dst = silu_c[c].data() + (size_t)s * DIM;
                for (int d = 0; d < DIM; ++d) {
                    float v = row[c * DIM + d];
                    dst[d] = v / (1.0f + std::exp(-v));
                }
            }
        }

        std::vector<float> rk((size_t)NS * ADALN_R), up((size_t)NS * DIM);
        auto fill_slot = [&](int slot, const AdaLnW& A) {
            const CpuTensor* dns[3] = { A.shift_dn,   A.scale_dn,   A.gate_dn   };
            const CpuTensor* ups[3] = { A.shift_up_w, A.scale_up_w, A.gate_up_w };
            const CpuTensor* ubs[3] = { A.shift_up_b, A.scale_up_b, A.gate_up_b };
            for (int c = 0; c < 3; ++c) {
                ops.linear(silu_c[c].data(), *dns[c], nullptr, rk.data(), NS, 0.0f);
                ops.linear(rk.data(),        *ups[c], ubs[c],  up.data(), NS, 0.0f);
                for (int s = 0; s < NS; ++s) {
                    float* dst = adaln_table.data() + ((size_t)s * 24 + slot) * (3 * DIM) + c * DIM;
                    const float* cr = cond3.data() + (size_t)s * (3 * DIM) + c * DIM;
                    const float* ur = up.data()    + (size_t)s * DIM;
                    if (c == 2) {
                        for (int d = 0; d < DIM; ++d) dst[d] = std::tanh(cr[d] + ur[d]);
                    } else {
                        for (int d = 0; d < DIM; ++d) dst[d] = cr[d] + ur[d];
                    }
                }
            }
        };

        for (int i = 0; i < N_LAYERS; ++i) {
            fill_slot(i * 2 + 0, blocks[i].attn_adaln);
            fill_slot(i * 2 + 1, blocks[i].mlp_adaln);
        }
    }

    // Zero-Copy ContextKV: Kt_f32 is pre-transposed & pre-scaled FP32 [HEADS, n_kb_ctx, 64, 16]!
    struct ContextKV {
        int K_ctx = 0;
        AlignedVec<float> Kt_f32[N_LAYERS]; // [HEADS, ceil(K_ctx/16), 64, 16] FP32 (64B aligned!)
        AlignedVec<float> V[N_LAYERS];      // [HEADS, K_ctx, 64]
    };

    void project_context(
            CpuOpsCtx& ops,
            const float* text_st,  int St,
            const float* spk_st,   int Ss,
            const float* style_st, int Sst,
            ContextKV& ctx,
            const float* voice_st = nullptr, int Svc = 0) const {
        ctx.K_ctx = St + Ss + Svc + Sst;
        const int n_kb_c = (ctx.K_ctx + 15) / 16;
        int max_len = std::max({St, Ss, Svc, Sst, 1});
        static thread_local AlignedVec<float> tl_tmpK, tl_tmpV, tl_Klin;
        float* tmpK  = tl_tmpK.ensure((size_t)max_len * DIM);
        float* tmpV  = tl_tmpV.ensure((size_t)max_len * DIM);
        float* K_lin = tl_Klin.ensure((size_t)HEADS * std::max(1, ctx.K_ctx) * HD);

        for (int i = 0; i < N_LAYERS; ++i) {
            const auto& B = blocks[i];
            float* Kt_i = ctx.Kt_f32[i].ensure((size_t)HEADS * std::max(1, n_kb_c) * HD * 16);
            float* V_i  = ctx.V[i].ensure((size_t)HEADS * std::max(1, ctx.K_ctx) * HD);
            const float* knw = B.k_norm->f32();

            int col_off = 0;
            auto proj_seg = [&](const float* src, int len, const CpuTensor& wk, const CpuTensor& wv) {
                if (!src || len <= 0) return;
                ops.linear(src, wk, nullptr, tmpK, len, 0.0f);
                ops.linear(src, wv, nullptr, tmpV, len, 0.0f);
                ops.pool.parallel_for(HEADS, [&](int, int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        for (int s = 0; s < len; ++s) {
                            const float* rk = tmpK + (size_t)s * DIM;
                            const float* rv = tmpV + (size_t)s * DIM;
                            float* dk = K_lin + ((size_t)h * ctx.K_ctx + col_off + s) * HD;
                            float* dv = V_i   + ((size_t)h * ctx.K_ctx + col_off + s) * HD;
                            ops.rmsnorm_row(rk + h * HD, knw + h * HD, dk, HD, 1e-5f);
                            std::memcpy(dv, rv + h * HD, HD * sizeof(float));
                        }
                    }
                });
                col_off += len;
            };

            proj_seg(text_st,  St,  *B.wk_text,    *B.wv_text);
            proj_seg(spk_st,   Ss,  *B.wk_speaker, *B.wv_speaker);
            proj_seg(voice_st, Svc, *B.wk_voice,   *B.wv_voice);
            proj_seg(style_st, Sst, *B.wk_style,   *B.wv_style);

            if (ctx.K_ctx > 0) {
                ops.pool.parallel_for(HEADS, [&](int, int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        pack_k_head_t16_f32(K_lin + (size_t)h * ctx.K_ctx * HD,
                                            Kt_i  + (size_t)h * n_kb_c * HD * 16, ctx.K_ctx, HD, 0.125f);
                    }
                });
            }
        }
    }

    void ensure_rope(int S) const {
        if (S <= cached_rope_S) return;
        // Transactional multi-buffer rebuild: never leave cached_rope_S out of sync on bad_alloc!
        AlignedVec<float> new_cos, new_sin;
        float* rc = new_cos.ensure((size_t)S * 32);
        float* rs = new_sin.ensure((size_t)S * 32);
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < 32; ++k) {
                double f = 1.0 / std::pow(10000.0, (double)(2 * k) / 64.0);
                rc[(size_t)s * 32 + k] = (float)std::cos((double)s * f);
                rs[(size_t)s * 32 + k] = (float)std::sin((double)s * f);
            }
        }
        ws_rope_cos.swap(new_cos);
        ws_rope_sin.swap(new_sin);
        cached_rope_S = S;
    }

    void ensure_adaln(CpuOpsCtx& ops, int num_steps) const {
        if (num_steps <= 0) throw std::invalid_argument("num_steps must be positive");
        if (num_steps == cached_adaln_steps && ops.K == cached_adaln_k &&
            !ws_adaln_table.empty() && (int)ws_dt_steps.size() == num_steps) return;
        // Transactional rebuild: populate temps completely before committing cache state!
        std::vector<float> new_t((size_t)num_steps);
        std::vector<float> new_dt((size_t)num_steps);
        for (int i = 0; i < num_steps; ++i) {
            float t_cur = 1.0f - (float)i / (float)num_steps;
            float t_nxt = 1.0f - (float)(i + 1) / (float)num_steps;
            new_t[(size_t)i]  = t_cur;
            new_dt[(size_t)i] = t_cur - t_nxt;
        }
        std::vector<float> new_table;
        precompute_adaln(ops, new_t, new_dt, new_table);
        ws_dt_steps.swap(new_dt);
        ws_adaln_table.swap(new_table);
        cached_adaln_steps = num_steps;
        cached_adaln_k     = ops.K;
    }

    void sample_euler(
            CpuOpsCtx& ops,
            const float* x_init,
            int S,
            int num_steps,
            const ContextKV& ctx,
            std::vector<float>& lat_out,
            std::vector<float>* out_v0 = nullptr) const {
        ensure_adaln(ops, num_steps);
        const std::vector<float>& adaln_table = ws_adaln_table;
        const std::vector<float>& dt_steps    = ws_dt_steps;
        ensure_rope(S);

        // Reuse persistent 64B-aligned workspaces (zero per-call malloc!)
        float* x    = ws_x.ensure((size_t)S * DIM);
        float* h    = ws_h.ensure((size_t)S * DIM);
        float* sub  = ws_sub.ensure((size_t)S * DIM);
        float* qkvg = ws_qkvg.ensure((size_t)S * (4 * DIM));
        float* Q    = ws_Q.ensure((size_t)HEADS * S * HD);
        const int n_kb_s = (S + 15) / 16;
        float* Kts  = ops.kt_scratch.ensure((size_t)HEADS * n_kb_s * HD * 16);
        float* Vs   = ws_Vs.ensure((size_t)HEADS * S * HD);
        float* attn = ws_attn.ensure((size_t)S * DIM);
        float* swi  = ws_swi.ensure((size_t)S * MLP_DIM);
        float* vel  = ws_vel.ensure((size_t)S * LAT_DIM);
        const float* rope_cos = ws_rope_cos.data();
        const float* rope_sin = ws_rope_sin.data();

        lat_out.assign(x_init, x_init + (size_t)S * LAT_DIM);

        // Standalone initial AdaLN (slot 0) — fallback when next weight isn't BF16_PACK/I8_G80_PACK
        auto apply_adaln = [&](const float* src, int step, int slot, float* dst) {
            const float* base = adaln_table.data() + ((size_t)step * 24 + slot) * (3 * DIM);
            ops.K->dit_apply_adaln(ops.pool, src, base, base + DIM, dst, S, DIM);
        };

        // FUSED Gated Residual + Next RMSNorm + Next AdaLN -> h (fallback path)
        auto fused_res_next_adaln = [&](int step, int res_slot, int next_slot) {
            const float* gate  = adaln_table.data() + ((size_t)step * 24 + res_slot)  * (3 * DIM) + 2 * DIM;
            const float* nbase = adaln_table.data() + ((size_t)step * 24 + next_slot) * (3 * DIM);
            ops.K->dit_fused_res_next_adaln(ops.pool, x, sub, gate, nbase, nbase + DIM, h, S, DIM);
        };

        // FUSED Final Gated Residual + out_norm -> h (dispatched to active ISA!)
        auto fused_res_out_norm = [&](int step, int res_slot) {
            const float* gate = adaln_table.data() + ((size_t)step * 24 + res_slot) * (3 * DIM) + 2 * DIM;
            ops.K->dit_fused_res_out_norm(ops.pool, x, sub, gate, out_norm->f32(), h, S, DIM);
        };

        for (int step = 0; step < num_steps; ++step) {
            ops.linear(lat_out.data(), *in_w, in_b, x, S, 0.0f);
            const float* base0 = adaln_table.data() + ((size_t)step * 24 + 0) * (3 * DIM);
            bool wqkvg_packed = ops.dit_adaln_and_pack(x, base0, base0 + DIM, *blocks[0].wqkvg, S, DIM);
            if (!wqkvg_packed) apply_adaln(x, step, 0, h);

            for (int lay = 0; lay < N_LAYERS; ++lay) {
                const auto& B = blocks[lay];

                // 1. Fused QKVGate GEMM (consumes pre-packed panel directly!)
                if (wqkvg_packed) ops.linear_prepacked(*B.wqkvg, nullptr, qkvg, S, 0.0f);
                else              ops.linear(h, *B.wqkvg, nullptr, qkvg, S, 0.0f);

                // Fused SIMD QKV split + per-head RMSNorm + vectorized RoPE + Kt_self packing (single barrier!)
                ops.dit_qkv_rope_packk(qkvg, B.q_norm->f32(), B.k_norm->f32(), rope_cos, rope_sin, Q, Kts, Vs, S, HEADS);

                // 2. Zero-Copy Multi-ISA Full-FP32 Q/K Tiled FlashAttention + Fused Sigmoid Gate!
                ops.sdpa_dit_zerocopy_gated(
                    Q, Kts, Vs,
                    ctx.K_ctx > 0 ? ctx.Kt_f32[lay].data() : nullptr,
                    ctx.K_ctx > 0 ? ctx.V[lay].data()      : nullptr,
                    qkvg, attn, S, ctx.K_ctx, HEADS);

                ops.linear(attn, *B.wo, nullptr, sub, S, 0.0f);

                // 3. FUSED Attn Residual + MLP AdaLN + pack_a for W13 (eliminates h DRAM round-trip + barrier!)
                const float* gate_a = adaln_table.data() + ((size_t)step * 24 + (lay * 2 + 0)) * (3 * DIM) + 2 * DIM;
                const float* base_m = adaln_table.data() + ((size_t)step * 24 + (lay * 2 + 1)) * (3 * DIM);
                bool w13_packed = (((B.w13->rows() / 2) % 16) == 0) &&
                                  ops.dit_res_adaln_and_pack(x, sub, gate_a, base_m, base_m + DIM, *B.w13, S, DIM);
                if (!w13_packed) fused_res_next_adaln(step, lay * 2 + 0, lay * 2 + 1);

                // 4. ZERO-m13 Fused W13+SwiGLU -> W2!
                if (w13_packed) ops.linear_w13_swiglu_prepacked(*B.w13, swi, S);
                else            ops.linear_w13_swiglu(h, *B.w13, swi, S);
                ops.linear(swi, *B.w2, nullptr, sub, S, 0.0f);

                // 5. FUSED MLP Residual + Next Layer Attn AdaLN + pack_a (or Final Out Norm!)
                if (lay + 1 < N_LAYERS) {
                    const float* gate_m = adaln_table.data() + ((size_t)step * 24 + (lay * 2 + 1)) * (3 * DIM) + 2 * DIM;
                    const float* base_n = adaln_table.data() + ((size_t)step * 24 + ((lay + 1) * 2 + 0)) * (3 * DIM);
                    wqkvg_packed = ops.dit_res_adaln_and_pack(x, sub, gate_m, base_n, base_n + DIM, *blocks[lay + 1].wqkvg, S, DIM);
                    if (!wqkvg_packed) fused_res_next_adaln(step, lay * 2 + 1, (lay + 1) * 2 + 0);
                } else {
                    fused_res_out_norm(step, lay * 2 + 1);
                }
            }

            ops.linear(h, *out_w, out_b, vel, S, 0.0f);

            if (step == 0 && out_v0) {
                out_v0->assign(vel, vel + (size_t)S * LAT_DIM);
            }
            float step_mul = -dt_steps[(size_t)step];
            for (size_t i = 0; i < lat_out.size(); ++i) {
                lat_out[i] += step_mul * vel[i];
            }
        }
    }

    static int find_flattening_point(
            const float* latent, int T_frames,
            int window_size = 20, float std_thr = 0.05f, float mean_thr = 0.1f) {
        if (T_frames <= 0 || window_size <= 0) return T_frames;
        const int tot_rows = T_frames + window_size;
        std::vector<float> padded((size_t)tot_rows * LAT_DIM, 0.0f);
        std::memcpy(padded.data(), latent, (size_t)T_frames * LAT_DIM * sizeof(float));
        const int win_n = window_size * LAT_DIM;
        for (int i = 0; i < T_frames; ++i) {
            const float* wp = padded.data() + (size_t)i * LAT_DIM;
            double sum = 0.0, sq = 0.0;
            for (int k = 0; k < win_n; ++k) { double v = wp[k]; sum += v; sq += v * v; }
            double mean = sum / (double)win_n;
            double var  = std::max(0.0, sq / (double)win_n - mean * mean);
            if (std::sqrt(var) < std_thr && std::abs(mean) < mean_thr) return i;
        }
        return T_frames;
    }

    static std::vector<float> draw_initial_noise(uint64_t seed, int T_frames) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> out((size_t)T_frames * LAT_DIM);
        for (float& v : out) v = dist(rng);
        return out;
    }
};

} // namespace ird_cpu
