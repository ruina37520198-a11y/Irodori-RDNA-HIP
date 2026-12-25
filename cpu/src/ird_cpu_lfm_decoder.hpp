#pragma once

// ============================================================================
// Pure-CPU 100% FP32 AVX-512 Fast-Decoder (9.2M LFM 24 kHz) + DACVAE Encoder (48 kHz)
//   - Sacred Vocoder Invariant: 100% FP32 everywhere!
//   - LFMDecoder: 8 layers (5 ShortConv K=7 + 3 WindowAttention GQA 8/2 window=30),
//     exact 1280-pt Mixed-Radix (5 x 256) irfft, Hann overlap-add, gain=0.92!
//   - DacvaeEncoderCpu: Exact folded-WeightNorm 48 kHz encoder for direct --ref-wav!
// ============================================================================

#include "ird_cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace ird_cpu {

// ============================================================================
// Exact 1280-point Mixed-Radix IFFT (1280 = 5 x 256, zero external dependencies!)
// Computes exact equivalent of torch.fft.irfft(spec[0..640], n=1280)
// ============================================================================
struct Irfft1280Plan {
    static constexpr int N    = 1280;
    static constexpr int N1   = 256;
    static constexpr int N2   = 5;
    static constexpr int BINS = 641;

    // Precomputed bit-reversal for 256-pt radix-2 FFT
    uint8_t bitrev[N1];
    // Radix-2 stage twiddles for 256-pt IFFT: exp(+2*pi*i * j / len)
    float r2_cos[N1];
    float r2_sin[N1];
    // Cross-twiddles exp(+2*pi*i * k2 * n1 / 1280)
    float tw_cos[N2][N1];
    float tw_sin[N2][N1];
    // 5-pt IDFT matrix exp(+2*pi*i * k2 * n2 / 5)
    float dft5_cos[N2][N2];
    float dft5_sin[N2][N2];
    // Periodic Hann window (length 1280)
    float hann[N];
    float hann_sq[N];

    Irfft1280Plan() {
        constexpr double TWO_PI = 6.283185307179586476925286766559;
        for (int i = 0; i < N1; ++i) {
            int r = 0, x = i;
            for (int b = 0; b < 8; ++b) { r = (r << 1) | (x & 1); x >>= 1; }
            bitrev[i] = (uint8_t)r;
            double ang = TWO_PI * (double)i / (double)N1;
            r2_cos[i] = (float)std::cos(ang);
            r2_sin[i] = (float)std::sin(ang);
        }
        for (int k2 = 0; k2 < N2; ++k2) {
            for (int n1 = 0; n1 < N1; ++n1) {
                double ang = TWO_PI * (double)(k2 * n1) / (double)N;
                tw_cos[k2][n1] = (float)std::cos(ang);
                tw_sin[k2][n1] = (float)std::sin(ang);
            }
            for (int n2 = 0; n2 < N2; ++n2) {
                double ang = TWO_PI * (double)(k2 * n2) / (double)N2;
                dft5_cos[k2][n2] = (float)std::cos(ang);
                dft5_sin[k2][n2] = (float)std::sin(ang);
            }
        }
        for (int n = 0; n < N; ++n) {
            double w = 0.5 * (1.0 - std::cos(TWO_PI * (double)n / (double)N));
            hann[n]    = (float)w;
            hann_sq[n] = (float)(w * w);
        }
    }

    inline void ifft256(float* __restrict__ re, float* __restrict__ im) const {
        // Bit-reversal permutation
        for (int i = 0; i < N1; ++i) {
            int j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        // Cooley-Tukey butterfly stages (len = 2, 4, 8, ..., 256)
        for (int len = 2; len <= N1; len <<= 1) {
            int half = len >> 1;
            int step = N1 / len;
            for (int i = 0; i < N1; i += len) {
                int tw_idx = 0;
                for (int j = 0; j < half; ++j) {
                    float wr = r2_cos[tw_idx];
                    float wi = r2_sin[tw_idx];
                    tw_idx += step;
                    int u = i + j;
                    int v = u + half;
                    float vr = re[v] * wr - im[v] * wi;
                    float vi = re[v] * wi + im[v] * wr;
                    re[v] = re[u] - vr;
                    im[v] = im[u] - vi;
                    re[u] = re[u] + vr;
                    im[u] = im[u] + vi;
                }
            }
        }
    }

    // Input: re_in[641], im_in[641] -> Output: out[1280] = irfft(spec, 1280) * hann
    inline void irfft_windowed(
            const float* __restrict__ re_in,
            const float* __restrict__ im_in,
            float*       __restrict__ out) const {
        float gr[N2][N1];
        float gi[N2][N1];

        // Fill 5 sub-sequences X[5*k1 + k2] using Hermitian symmetry X[1280 - k] = conj(X[k])
        for (int k2 = 0; k2 < N2; ++k2) {
            float* pr = gr[k2];
            float* pi = gi[k2];
            for (int k1 = 0; k1 < N1; ++k1) {
                int k = 5 * k1 + k2;
                if (k <= 640) {
                    pr[k1] = re_in[k];
                    pi[k1] = im_in[k];
                } else {
                    int m = N - k;
                    pr[k1] =  re_in[m];
                    pi[k1] = -im_in[m];
                }
            }
            ifft256(pr, pi);
            // Multiply by cross-twiddle W_{1280}^{+k2 * n1}
            if (k2 > 0) {
                const float* tc = tw_cos[k2];
                const float* ts = tw_sin[k2];
                for (int n1 = 0; n1 < N1; ++n1) {
                    float r = pr[n1], im = pi[n1];
                    pr[n1] = r * tc[n1] - im * ts[n1];
                    pi[n1] = r * ts[n1] + im * tc[n1];
                }
            }
        }

        // 5-point IDFT -> real output scaled by (1/1280) * hann[n]
        constexpr float INV_N = 1.0f / (float)N;
        for (int n2 = 0; n2 < N2; ++n2) {
            float c1 = dft5_cos[1][n2], s1 = dft5_sin[1][n2];
            float c2 = dft5_cos[2][n2], s2 = dft5_sin[2][n2];
            float c3 = dft5_cos[3][n2], s3 = dft5_sin[3][n2];
            float c4 = dft5_cos[4][n2], s4 = dft5_sin[4][n2];
            float* dst = out + n2 * N1;
            const float* hw = hann + n2 * N1;
            for (int n1 = 0; n1 < N1; ++n1) {
                float val = gr[0][n1]
                          + (gr[1][n1] * c1 - gi[1][n1] * s1)
                          + (gr[2][n1] * c2 - gi[2][n1] * s2)
                          + (gr[3][n1] * c3 - gi[3][n1] * s3)
                          + (gr[4][n1] * c4 - gi[4][n1] * s4);
                dst[n1] = val * INV_N * hw[n1];
            }
        }
    }
};

// ============================================================================
// 1. LFM Fast-Decoder (9.2M FP32, 24 kHz, 960 samples / latent frame)
// ============================================================================
struct LfmFastDecoderCpu {
    static constexpr int LAT_DIM     = 32;
    static constexpr int DIM         = 256;
    static constexpr int FFN_DIM     = 1152;
    static constexpr int NUM_LAYERS  = 8;
    static constexpr int NUM_HEADS   = 8;
    static constexpr int NUM_KV      = 2;
    static constexpr int HD          = 32;
    static constexpr int WINDOW      = 30;
    static constexpr int UPSAMPLE    = 3;
    static constexpr int N_FFT       = 1280;
    static constexpr int HOP         = 320;
    static constexpr int SAMPLE_RATE = 24000;
    static constexpr int SPF         = UPSAMPLE * HOP; // 960 samples/latent frame
    // Right receptive-field pad in latent frames:
    //   3 WindowAttention(window=30 -> +90) + 5 ShortConv(K=7 -> +15) = +105 upsampled frames
    //   + overlap-add lookahead (+1 frame at 3*kept+1) -> max upsampled index 3*kept+106 -> latent kept+35
    //   => dec_frames must include index kept+35, i.e. kept + 36!
    static constexpr int RF_PAD      = 36;
    static constexpr float MAX_LOG_MAG = 8.0f;
    static constexpr float OUTPUT_GAIN = 0.92f;

    struct LayerW {
        bool is_attn = false;
        const CpuTensor *op_in_norm = nullptr, *op_out_norm = nullptr;
        const CpuTensor *ffn_in_norm = nullptr, *ffn_out_norm = nullptr;
        // Attention
        const CpuTensor *qkv = nullptr, *g = nullptr, *q_norm = nullptr, *k_norm = nullptr, *o = nullptr;
        // ShortConv
        const CpuTensor *conv_in = nullptr, *conv_dw = nullptr, *conv_out = nullptr;
        // FFN
        const CpuTensor *w13 = nullptr, *w2 = nullptr;
    };

    const CpuTensor *in_w = nullptr, *in_b = nullptr;
    const CpuTensor *norm_w = nullptr;
    const CpuTensor *head_w = nullptr, *head_b = nullptr;
    LayerW layers[NUM_LAYERS];
    Irfft1280Plan fft_plan;
    bool bound = false;

    // Persistent 64B-aligned workspaces (zero per-call malloc/page-faults!)
    mutable AlignedVec<float> ws_x_lat, ws_x, ws_rope_cos, ws_rope_sin;
    mutable AlignedVec<float> ws_h, ws_op_out, ws_bch, ws_bh, ws_cv;
    mutable AlignedVec<float> ws_qkv, ws_g_buf, ws_Q, ws_K, ws_V, ws_attn;
    mutable AlignedVec<float> ws_m13, ws_swi, ws_head_out, ws_frames, ws_ola, ws_env;
    mutable int cached_rope_T = 0;

    void ensure_rope(int T) const {
        if (T <= cached_rope_T) return;
        // Transactional multi-buffer rebuild: never leave cached_rope_T out of sync on bad_alloc!
        AlignedVec<float> new_cos, new_sin;
        float* rc = new_cos.ensure((size_t)T * 16);
        float* rs = new_sin.ensure((size_t)T * 16);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < 16; ++d) {
                double f = 1.0 / std::pow(1000000.0, (double)(2 * d) / 32.0);
                rc[(size_t)t * 16 + d] = (float)std::cos((double)t * f);
                rs[(size_t)t * 16 + d] = (float)std::sin((double)t * f);
            }
        }
        ws_rope_cos.swap(new_cos);
        ws_rope_sin.swap(new_sin);
        cached_rope_T = T;
    }

    void bind(const IlfmCodecStore& store) {
        bound = false;
        in_w   = &store.req_2d("dec.in_proj.weight", DIM, LAT_DIM, DMASK_LINEAR_F32);
        in_b   = &store.req_1d("dec.in_proj.bias", DIM);
        norm_w = &store.req_1d("dec.norm.weight", DIM);
        head_w = &store.req_2d("dec.head.weight", N_FFT + 2, DIM, DMASK_LINEAR_F32);
        head_b = &store.req_1d("dec.head.bias", N_FFT + 2);
        for (int i = 0; i < NUM_LAYERS; ++i) {
            std::string dp = "dec.b" + std::to_string(i) + ".";
            auto& L = layers[i];
            L.is_attn      = (i == 2 || i == 4 || i == 6);
            L.op_in_norm   = &store.req_1d(dp + "op_in_norm", DIM);
            L.op_out_norm  = &store.req_1d(dp + "op_out_norm", DIM);
            L.ffn_in_norm  = &store.req_1d(dp + "ffn_in_norm", DIM);
            L.ffn_out_norm = &store.req_1d(dp + "ffn_out_norm", DIM);
            if (L.is_attn) {
                L.qkv    = &store.req_2d(dp + "attn.qkv.w", NUM_HEADS * HD + 2 * NUM_KV * HD, DIM, DMASK_LINEAR_F32);
                L.g      = &store.req_2d(dp + "attn.g.w", NUM_HEADS, DIM, DMASK_LINEAR_F32);
                L.q_norm = &store.req_1d(dp + "attn.q_norm", HD);
                L.k_norm = &store.req_1d(dp + "attn.k_norm", HD);
                L.o      = &store.req_2d(dp + "attn.o.w", DIM, DIM, DMASK_LINEAR_F32);
            } else {
                L.conv_in  = &store.req_2d(dp + "conv.in.w", 3 * DIM, DIM, DMASK_LINEAR_F32);
                L.conv_dw  = &store.req_2d(dp + "conv.dw.w", 7, DIM, DMASK_F32);
                L.conv_out = &store.req_2d(dp + "conv.out.w", DIM, DIM, DMASK_LINEAR_F32);
            }
            L.w13 = &store.req_2d(dp + "ffn.w13.w", 2 * FFN_DIM, DIM, DMASK_LINEAR_F32);
            L.w2  = &store.req_2d(dp + "ffn.w2.w", DIM, FFN_DIM, DMASK_LINEAR_F32);
        }
        bound = true;
    }

    // Decode latent [T_lat, 32] -> mono 24 kHz audio [T_lat * 960] FP32 (raw, pre-limiter!)
    void decode(CpuOpsCtx& ops, const float* lat, int T_lat, std::vector<float>& audio_out) const {
        if (!bound) throw std::runtime_error("24 kHz LFM Fast-Decoder not present in loaded .ilfm codec");
        if (T_lat <= 0) { audio_out.clear(); return; }
        const int T = T_lat * UPSAMPLE;

        float* x_lat = ws_x_lat.ensure((size_t)T_lat * DIM);
        ops.linear(lat, *in_w, in_b, x_lat, T_lat, 0.0f);

        // Repeat x3 along time
        float* x = ws_x.ensure((size_t)T * DIM);
        for (int t = 0; t < T_lat; ++t) {
            const float* src = x_lat + (size_t)t * DIM;
            std::memcpy(x + (size_t)(t * 3 + 0) * DIM, src, DIM * sizeof(float));
            std::memcpy(x + (size_t)(t * 3 + 1) * DIM, src, DIM * sizeof(float));
            std::memcpy(x + (size_t)(t * 3 + 2) * DIM, src, DIM * sizeof(float));
        }

        ensure_rope(T);
        const float* rope_cos = ws_rope_cos.data();
        const float* rope_sin = ws_rope_sin.data();

        float* h      = ws_h.ensure((size_t)T * DIM);
        float* op_out = ws_op_out.ensure((size_t)T * DIM);
        float* bch    = ws_bch.ensure((size_t)T * (3 * DIM));
        float* bh     = ws_bh.ensure((size_t)T * DIM);
        float* cv     = ws_cv.ensure((size_t)T * DIM);
        float* qkv    = ws_qkv.ensure((size_t)T * (NUM_HEADS * HD + 2 * NUM_KV * HD)); // [T, 384]
        float* g_buf  = ws_g_buf.ensure((size_t)T * NUM_HEADS);
        float* Q      = ws_Q.ensure((size_t)NUM_HEADS * T * HD);
        float* K      = ws_K.ensure((size_t)NUM_KV    * T * HD);
        float* V      = ws_V.ensure((size_t)NUM_KV    * T * HD);
        float* attn   = ws_attn.ensure((size_t)T * DIM);
        float* m13    = ws_m13.ensure((size_t)T * (2 * FFN_DIM));
        float* swi    = ws_swi.ensure((size_t)T * FFN_DIM);

        auto add_post_norm = [&](const float* src, const float* nw, float* dst) {
            ops.K->lfm_add_post_norm(ops.pool, src, nw, dst, T, DIM);
        };

        for (int i = 0; i < NUM_LAYERS; ++i) {
            const auto& L = layers[i];
            ops.rmsnorm_rows(x, L.op_in_norm->f32(), h, T, DIM, 1e-5f);

            if (L.is_attn) {
                ops.linear(h, *L.qkv, nullptr, qkv, T, 0.0f);
                ops.linear(h, *L.g,   nullptr, g_buf, T, 0.0f);

                const float* qnw = L.q_norm->f32();
                const float* knw = L.k_norm->f32();
                ops.pool.parallel_for(T, [&](int, int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const float* row = qkv + (size_t)t * 384;
                        const float* cs = rope_cos + (size_t)t * 16;
                        const float* sn = rope_sin + (size_t)t * 16;
                        for (int hh = 0; hh < NUM_HEADS; ++hh) {
                            float* dq = Q + ((size_t)hh * T + t) * HD;
                            ops.rmsnorm_row(row + hh * HD, qnw, dq, HD, 1e-5f);
                            for (int d = 0; d < 16; ++d) {
                                float a = dq[d], b = dq[d + 16];
                                dq[d]      = a * cs[d] - b * sn[d];
                                dq[d + 16] = b * cs[d] + a * sn[d];
                            }
                        }
                        for (int hk = 0; hk < NUM_KV; ++hk) {
                            float* dk = K + ((size_t)hk * T + t) * HD;
                            float* dv = V + ((size_t)hk * T + t) * HD;
                            ops.rmsnorm_row(row + 256 + hk * HD, knw, dk, HD, 1e-5f);
                            std::memcpy(dv, row + 320 + hk * HD, HD * sizeof(float));
                            for (int d = 0; d < 16; ++d) {
                                float a = dk[d], b = dk[d + 16];
                                dk[d]      = a * cs[d] - b * sn[d];
                                dk[d + 16] = b * cs[d] + a * sn[d];
                            }
                        }
                    }
                });

                ops.sdpa_f32(Q, K, V, attn, T, T, NUM_HEADS, NUM_KV, HD, WINDOW);

                // Per-head sigmoid gate multiply (portable FP32)
                ops.pool.parallel_for(T, [&](int, int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const float* gt = g_buf + (size_t)t * NUM_HEADS;
                        float* ar = attn + (size_t)t * DIM;
                        for (int hh = 0; hh < NUM_HEADS; ++hh) {
                            float sig = 1.0f / (1.0f + std::exp(-gt[hh]));
                            float* ah = ar + hh * HD;
                            for (int d = 0; d < HD; ++d) ah[d] *= sig;
                        }
                    }
                });

                ops.linear(attn, *L.o, nullptr, op_out, T, 0.0f);
            } else {
                // ShortConv: b, c, h = chunk(in_proj(h), 3) -> out_proj(c * dwconv7(b * h))
                ops.linear(h, *L.conv_in, nullptr, bch, T, 0.0f);
                ops.K->lfm_shortconv_dw7(ops.pool, bch, L.conv_dw->f32(), bh, cv, T, DIM);
                ops.linear(cv, *L.conv_out, nullptr, op_out, T, 0.0f);
            }

            add_post_norm(op_out, L.op_out_norm->f32(), x);

            // Sandwich FFN
            ops.rmsnorm_rows(x, L.ffn_in_norm->f32(), h, T, DIM, 1e-5f);
            ops.linear(h, *L.w13, nullptr, m13, T, 0.0f);
            ops.swiglu_fused_rows(m13, swi, T, FFN_DIM);
            ops.linear(swi, *L.w2, nullptr, op_out, T, 0.0f);
            add_post_norm(op_out, L.ffn_out_norm->f32(), x);
        }

        // Final norm + head -> [T, 1282] (641 log_mag + 641 phase)
        ops.rmsnorm_rows(x, norm_w->f32(), h, T, DIM, 1e-5f);
        float* head_out = ws_head_out.ensure((size_t)T * (N_FFT + 2));
        ops.linear(h, *head_w, head_b, head_out, T, 0.0f);

        // Parallel 1280-pt irfft * hann per STFT frame!
        float* frames = ws_frames.ensure((size_t)T * N_FFT);
        ops.pool.parallel_for(T, [&](int, int t0, int t1) {
            float re[641], im[641];
            for (int t = t0; t < t1; ++t) {
                const float* lm = head_out + (size_t)t * 1282;
                const float* ph = lm + 641;
                for (int b = 0; b < 641; ++b) {
                    float m = std::exp(std::min(lm[b], MAX_LOG_MAG));
                    float p = ph[b];
                    re[b] = m * std::cos(p);
                    im[b] = m * std::sin(p);
                }
                fft_plan.irfft_windowed(re, im, frames + (size_t)t * N_FFT);
            }
        });

        // Overlap-add + window-square envelope normalization + trim + output_gain=0.92
        const int full_sz = (T - 1) * HOP + N_FFT;
        const int trim    = (N_FFT - HOP) / 2; // 480
        float* ola = ws_ola.ensure((size_t)full_sz);
        float* env = ws_env.ensure((size_t)full_sz);
        std::memset(ola, 0, (size_t)full_sz * sizeof(float));
        std::memset(env, 0, (size_t)full_sz * sizeof(float));
        ops.K->lfm_ola_accum(frames, fft_plan.hann_sq, ola, env, T, HOP, N_FFT);
        const int out_n = full_sz - 2 * trim; // == T * HOP == T_lat * 960
        audio_out.resize((size_t)out_n);
        for (int i = 0; i < out_n; ++i) {
            audio_out[(size_t)i] = (ola[(size_t)(i + trim)] / env[(size_t)(i + trim)]) * OUTPUT_GAIN;
        }
    }
};

// ============================================================================
// 2. DACVAE 48 kHz Pure-CPU FP32 Encoder (for native --ref-wav without Python!)
// ============================================================================
struct DacvaeEncoderCpu {
    static constexpr int SAMPLE_RATE = 48000;
    static constexpr int HOP_LENGTH  = 1920;

    const IlfmCodecStore* store = nullptr;
    bool bound = false;
    mutable AlignedVec<float> ws_col, ws_cur, ws_buf1, ws_buf2, ws_q64;

    void bind(const IlfmCodecStore& s) {
        store = &s;
        bound = false;
        if (!s.find("enc.in_conv.w")) return;
        const int strides[4] = {2, 8, 10, 12};
        const int cin[4]     = {64, 128, 256, 512};
        const int cout[4]    = {128, 256, 512, 1024};
        (void)s.req_2d("enc.in_conv.w", 64, 7, DMASK_LINEAR_F32);
        (void)s.req_1d("enc.in_conv.b", 64);
        for (int bi = 0; bi < 4; ++bi) {
            std::string bp = "enc.b" + std::to_string(bi);
            for (int ri = 0; ri < 3; ++ri) {
                std::string rp = bp + ".r" + std::to_string(ri);
                (void)s.req_1d(rp + ".s0.a",  (uint32_t)cin[bi]);
                (void)s.req_1d(rp + ".s0.ia", (uint32_t)cin[bi]);
                (void)s.req_2d(rp + ".c0.w",  (uint32_t)cin[bi], (uint32_t)(7 * cin[bi]), DMASK_LINEAR_F32);
                (void)s.req_1d(rp + ".c0.b",  (uint32_t)cin[bi]);
                (void)s.req_1d(rp + ".s1.a",  (uint32_t)cin[bi]);
                (void)s.req_1d(rp + ".s1.ia", (uint32_t)cin[bi]);
                (void)s.req_2d(rp + ".c1.w",  (uint32_t)cin[bi], (uint32_t)cin[bi], DMASK_LINEAR_F32);
                (void)s.req_1d(rp + ".c1.b",  (uint32_t)cin[bi]);
            }
            (void)s.req_1d(bp + ".s_down.a",  (uint32_t)cin[bi]);
            (void)s.req_1d(bp + ".s_down.ia", (uint32_t)cin[bi]);
            (void)s.req_2d(bp + ".down.w",    (uint32_t)cout[bi], (uint32_t)(2 * strides[bi] * cin[bi]), DMASK_LINEAR_F32);
            (void)s.req_1d(bp + ".down.b",    (uint32_t)cout[bi]);
        }
        (void)s.req_1d("enc.out_snake.a",  1024);
        (void)s.req_1d("enc.out_snake.ia", 1024);
        (void)s.req_2d("enc.out_conv.w",   1024, 3 * 1024, DMASK_LINEAR_F32);
        (void)s.req_1d("enc.out_conv.b",   1024);
        (void)s.req_2d("quant.in_proj.w",  64, 1024, DMASK_LINEAR_F32);
        (void)s.req_1d("quant.in_proj.b",  64);
        bound = true;
    }

    void run_snake(CpuOpsCtx& ops, const std::string& name, const float* in, float* out, int T, int C) const {
        const float* a  = store->req_1d(name + ".a",  (uint32_t)C).f32();
        const float* ia = store->req_1d(name + ".ia", (uint32_t)C).f32();
        ops.snake1d(in, a, ia, out, T, C);
    }

    void run_conv1d(CpuOpsCtx& ops, const std::string& name, const float* x, float* y,
                    int T_in, int C_in, int C_out, int K, int stride, int dil, int pad,
                    bool add_res = false) const {
        const auto& w = store->req_2d(name + ".w", (uint32_t)C_out, (uint32_t)(K * C_in), DMASK_LINEAR_F32);
        const auto& b = store->req_1d(name + ".b", (uint32_t)C_out);
        const int T_out = (T_in + 2 * pad - dil * (K - 1) - 1) / stride + 1;
        const float beta = add_res ? 1.0f : 0.0f;

        if (K == 1 && stride == 1 && pad == 0) {
            ops.linear(x, w, &b, y, T_out, beta);
            return;
        }

        // Strip-tiled Channel-Last im2col: caps scratch < 16 MiB
        const int col_k = K * C_in;
        const int max_strip = std::max(1, (int)((4 * 1024 * 1024) / (size_t)col_k));
        float* col = ws_col.ensure((size_t)std::min(T_out, max_strip) * col_k);

        for (int t0 = 0; t0 < T_out; t0 += max_strip) {
            int ts = std::min(max_strip, T_out - t0);
            ops.pool.parallel_for(ts, [&](int, int i0, int i1) {
                for (int i = i0; i < i1; ++i) {
                    float* dst = col + (size_t)i * col_k;
                    int out_t = t0 + i;
                    for (int k = 0; k < K; ++k) {
                        int src_t = out_t * stride - pad + k * dil;
                        if (src_t >= 0 && src_t < T_in) {
                            std::memcpy(dst + (size_t)k * C_in, x + (size_t)src_t * C_in, (size_t)C_in * sizeof(float));
                        } else {
                            std::memset(dst + (size_t)k * C_in, 0, (size_t)C_in * sizeof(float));
                        }
                    }
                }
            });
            ops.linear(col, w, &b, y + (size_t)t0 * C_out, ts, beta);
        }
    }

    void run_resunit(CpuOpsCtx& ops, const std::string& pfx, float* x, float* buf1, float* buf2,
                     int T, int C, int dil) const {
        int pad = 3 * dil;
        run_snake(ops, pfx + ".s0", x, buf1, T, C);
        run_conv1d(ops, pfx + ".c0", buf1, buf2, T, C, C, 7, 1, dil, pad, false);
        run_snake(ops, pfx + ".s1", buf2, buf1, T, C);
        run_conv1d(ops, pfx + ".c1", buf1, x, T, C, C, 1, 1, 1, 0, true);
    }

    // Encode 48 kHz mono float32 waveform (after LUFS norm!) -> latent [T_lat, 32]
    std::vector<float> encode_48k(CpuOpsCtx& ops, const std::vector<float>& wav_48k, int& out_T_lat) const {
        if (!bound) throw std::runtime_error("48 kHz DACVAE encoder not present in loaded .ilfm codec");
        if (wav_48k.empty()) { out_T_lat = 0; return {}; }
        size_t n = wav_48k.size();
        size_t rem = n % HOP_LENGTH;
        size_t pad_r = rem ? (HOP_LENGTH - rem) : 0;
        std::vector<float> padded(n + pad_r);
        std::memcpy(padded.data(), wav_48k.data(), n * sizeof(float));
        for (size_t i = 0; i < pad_r; ++i) {
            int src_idx = (n >= 2) ? (int)(n - 2 - (i % (n - 1))) : 0;
            padded[n + i] = wav_48k[(size_t)std::max(0, src_idx)];
        }
        out_T_lat = (int)(padded.size() / HOP_LENGTH);

        // Chunked encode with PAD=8 frames (bit-exact vs unchunked, keeps working set in L3 V-Cache!)
        const int CHUNK = 32, PAD = 8;
        std::vector<float> lat_out((size_t)out_T_lat * 32);
        const int strides[4] = {2, 8, 10, 12};
        const int cin[4]     = {64, 128, 256, 512};
        const int cout[4]    = {128, 256, 512, 1024};
        const int dils[3]    = {1, 3, 9};

        for (int f0 = 0; f0 < out_T_lat; f0 += CHUNK) {
            int f1 = std::min(out_T_lat, f0 + CHUNK);
            int c0 = std::max(0, f0 - PAD);
            int c1 = std::min(out_T_lat, f1 + PAD);
            int cf = c1 - c0;
            int c_samp = cf * HOP_LENGTH;

            float* cur  = ws_cur.ensure((size_t)c_samp * 64);
            float* buf1 = ws_buf1.ensure((size_t)c_samp * 64);
            float* buf2 = ws_buf2.ensure((size_t)c_samp * 64);

            run_conv1d(ops, "enc.in_conv", padded.data() + (size_t)c0 * HOP_LENGTH, cur,
                       c_samp, 1, 64, 7, 1, 1, 3);
            int cur_T = c_samp;

            for (int bi = 0; bi < 4; ++bi) {
                std::string bp = "enc.b" + std::to_string(bi);
                for (int ri = 0; ri < 3; ++ri) {
                    run_resunit(ops, bp + ".r" + std::to_string(ri), ws_cur.data(), buf1, buf2, cur_T, cin[bi], dils[ri]);
                }
                run_snake(ops, bp + ".s_down", ws_cur.data(), buf1, cur_T, cin[bi]);
                int s = strides[bi];
                int nxt_T = cur_T / s;
                buf2 = ws_buf2.ensure((size_t)nxt_T * cout[bi]);
                run_conv1d(ops, bp + ".down", buf1, buf2, cur_T, cin[bi], cout[bi], 2 * s, s, 1, s / 2);
                cur_T = nxt_T;
                ws_cur.swap(ws_buf2);
                buf1 = ws_buf1.ensure((size_t)cur_T * cout[bi]);
                buf2 = ws_buf2.ensure((size_t)cur_T * cout[bi]);
            }

            run_snake(ops, "enc.out_snake", ws_cur.data(), buf1, cur_T, 1024);
            run_conv1d(ops, "enc.out_conv", buf1, buf2, cur_T, 1024, 1024, 3, 1, 1, 1);
            float* q64 = ws_q64.ensure((size_t)cur_T * 64);
            run_conv1d(ops, "quant.in_proj", buf2, q64, cur_T, 1024, 64, 1, 1, 1, 0);

            int skip = f0 - c0, valid = f1 - f0;
            for (int k = 0; k < valid; ++k) {
                std::memcpy(lat_out.data() + (size_t)(f0 + k) * 32,
                            q64 + (size_t)(skip + k) * 64, 32 * sizeof(float));
            }
        }
        return lat_out;
    }
};

// ============================================================================
// 3. Semantic-DACVAE 48 kHz Pure-CPU 100% FP32 Decoder (84M, hop=1920)
//    - Sacred Vocoder Invariant: 100% FP32 everywhere!
//    - Strip-tiled im2col Conv1d + zero-atomic ConvTranspose1d col2im + SIMD Snake1d
//    - Overlap-discard chunking (CHUNK=128, PAD=10 > 7.14 RF): bit-exact & cache-friendly!
// ============================================================================
struct DacvaeDecoder48kCpu {
    static constexpr int SAMPLE_RATE = 48000;
    static constexpr int HOP_LENGTH  = 1920; // 12 * 10 * 8 * 2
    static constexpr int CHUNK_LAT   = 128;
    static constexpr int PAD_LAT     = 10;
    static constexpr int RF_PAD      = PAD_LAT;

    const IlfmCodecStore* store = nullptr;
    bool bound = false;
    mutable AlignedVec<float> ws_col, ws_buf_a, ws_cur, ws_buf1, ws_buf2, ws_chunk_wav;

    void bind(const IlfmCodecStore& s) {
        store = &s;
        bound = false;
        if (!s.has_dacvae48k()) return;
        const int dec_strides[4] = {12, 10, 8, 2};
        const int dec_cin[4]     = {1536, 768, 384, 192};
        const int dec_cout[4]    = {768,  384, 192, 96};
        (void)s.req_2d("quant.out_proj.w", 1024, 32, DMASK_LINEAR_F32);
        (void)s.req_1d("quant.out_proj.b", 1024);
        (void)s.req_2d("dac.in_conv.w",    1536, 7 * 1024, DMASK_LINEAR_F32);
        (void)s.req_1d("dac.in_conv.b",    1536);
        for (int bi = 0; bi < 4; ++bi) {
            std::string bp = "dac.b" + std::to_string(bi);
            (void)s.req_1d(bp + ".s_up.a",  (uint32_t)dec_cin[bi]);
            (void)s.req_1d(bp + ".s_up.ia", (uint32_t)dec_cin[bi]);
            (void)s.req_2d(bp + ".up.w",    (uint32_t)(2 * dec_strides[bi] * dec_cout[bi]), (uint32_t)dec_cin[bi], DMASK_LINEAR_F32);
            (void)s.req_1d(bp + ".up.b",    (uint32_t)dec_cout[bi]);
            for (int ri = 0; ri < 3; ++ri) {
                std::string rp = bp + ".r" + std::to_string(ri);
                (void)s.req_1d(rp + ".s0.a",  (uint32_t)dec_cout[bi]);
                (void)s.req_1d(rp + ".s0.ia", (uint32_t)dec_cout[bi]);
                (void)s.req_2d(rp + ".c0.w",  (uint32_t)dec_cout[bi], (uint32_t)(7 * dec_cout[bi]), DMASK_LINEAR_F32);
                (void)s.req_1d(rp + ".c0.b",  (uint32_t)dec_cout[bi]);
                (void)s.req_1d(rp + ".s1.a",  (uint32_t)dec_cout[bi]);
                (void)s.req_1d(rp + ".s1.ia", (uint32_t)dec_cout[bi]);
                (void)s.req_2d(rp + ".c1.w",  (uint32_t)dec_cout[bi], (uint32_t)dec_cout[bi], DMASK_LINEAR_F32);
                (void)s.req_1d(rp + ".c1.b",  (uint32_t)dec_cout[bi]);
            }
        }
        (void)s.req_1d("dac.out_snake.a",  96);
        (void)s.req_1d("dac.out_snake.ia", 96);
        (void)s.req_2d("dac.out_conv.w",   1, 7 * 96, DMASK_F32);
        (void)s.req_1d("dac.out_conv.b",   1);
        bound = true;
    }

    void run_snake(CpuOpsCtx& ops, const std::string& name, const float* in, float* out, int T, int C) const {
        const float* a  = store->req_1d(name + ".a",  (uint32_t)C).f32();
        const float* ia = store->req_1d(name + ".ia", (uint32_t)C).f32();
        ops.snake1d(in, a, ia, out, T, C);
    }

    void run_conv1d(CpuOpsCtx& ops, const std::string& name, const float* x, float* y,
                    int T_in, int C_in, int C_out, int K, int dil, int pad,
                    bool add_res = false) const {
        const auto& w = store->req_2d(name + ".w", (uint32_t)C_out, (uint32_t)(K * C_in), DMASK_LINEAR_F32);
        const auto& b = store->req_1d(name + ".b", (uint32_t)C_out);
        const float beta = add_res ? 1.0f : 0.0f;

        if (K == 1 && pad == 0) {
            ops.linear(x, w, &b, y, T_in, beta);
            return;
        }

        const int col_k = K * C_in;
        const int max_strip = std::max(1, (int)((4 * 1024 * 1024) / (size_t)col_k));
        float* col = ws_col.ensure((size_t)std::min(T_in, max_strip) * col_k);

        for (int t0 = 0; t0 < T_in; t0 += max_strip) {
            int ts = std::min(max_strip, T_in - t0);
            ops.pool.parallel_for(ts, [&](int, int i0, int i1) {
                for (int i = i0; i < i1; ++i) {
                    float* dst = col + (size_t)i * col_k;
                    int out_t = t0 + i;
                    for (int k = 0; k < K; ++k) {
                        int src_t = out_t - pad + k * dil;
                        if (src_t >= 0 && src_t < T_in) {
                            std::memcpy(dst + (size_t)k * C_in, x + (size_t)src_t * C_in, (size_t)C_in * sizeof(float));
                        } else {
                            std::memset(dst + (size_t)k * C_in, 0, (size_t)C_in * sizeof(float));
                        }
                    }
                }
            });
            ops.linear(col, w, &b, y + (size_t)t0 * C_out, ts, beta);
        }
    }

    // Zero-atomic deterministic strip-tiled ConvTranspose1d (K == 2 * stride, pad == stride / 2)
    void run_convtr1d(CpuOpsCtx& ops, const std::string& name, const float* x, float* y,
                      int T_in, int C_in, int C_out, int stride) const {
        const int K = 2 * stride;
        const int M_out = K * C_out;
        const auto& w = store->req_2d(name + ".w", (uint32_t)M_out, (uint32_t)C_in, DMASK_LINEAR_F32); // [2*S*C_out, C_in]
        const auto& b = store->req_1d(name + ".b", (uint32_t)C_out); // [C_out]
        const float* bp = b.f32();
        const int pad = stride >> 1;

        const int max_rows = std::max(3, (int)((4 * 1024 * 1024) / (size_t)M_out));
        const int step_in  = std::max(1, max_rows - 2);
        float* col = ws_col.ensure((size_t)std::min(T_in, max_rows) * M_out);

        for (int s0 = 0; s0 < T_in; s0 += step_in) {
            int s1    = std::min(T_in, s0 + step_in);
            int q_beg = std::max(0, s0 - 1);
            int q_end = std::min(T_in, s1 + 1);
            int n_in  = q_end - q_beg;
            col = ws_col.ensure((size_t)n_in * M_out);

            ops.linear(x + (size_t)q_beg * C_in, w, nullptr, col, n_in, 0.0f);

            int t_out0 = s0 * stride;
            int ts_out = (s1 - s0) * stride;
            ops.pool.parallel_for(ts_out, [&](int, int i0, int i1) {
                for (int lt = i0; lt < i1; ++lt) {
                    int t_out = t_out0 + lt;
                    int u = t_out + pad;
                    int q = u / stride;
                    int r = u - q * stride;
                    float* dst = y + (size_t)t_out * C_out;
                    const float* a = (q < T_in) ? (col + ((size_t)(q - q_beg) * K + r) * C_out) : nullptr;
                    const float* c = (q > 0)    ? (col + ((size_t)(q - 1 - q_beg) * K + (r + stride)) * C_out) : nullptr;
                    if (a && c) {
                        for (int ch = 0; ch < C_out; ++ch) dst[ch] = bp[ch] + a[ch] + c[ch];
                    } else if (a) {
                        for (int ch = 0; ch < C_out; ++ch) dst[ch] = bp[ch] + a[ch];
                    } else if (c) {
                        for (int ch = 0; ch < C_out; ++ch) dst[ch] = bp[ch] + c[ch];
                    } else {
                        std::memcpy(dst, bp, (size_t)C_out * sizeof(float));
                    }
                }
            });
        }
    }

    void run_resunit(CpuOpsCtx& ops, const std::string& pfx, float* x, float* buf1, float* buf2,
                     int T, int C, int dil) const {
        int pad = 3 * dil;
        run_snake(ops, pfx + ".s0", x, buf1, T, C);
        run_conv1d(ops, pfx + ".c0", buf1, buf2, T, C, C, 7, dil, pad, false);
        run_snake(ops, pfx + ".s1", buf2, buf1, T, C);
        run_conv1d(ops, pfx + ".c1", buf1, x, T, C, C, 1, 1, 0, true);
    }

    // Direct zero-im2col Conv1d(96 -> 1, K=7, pad=3) + Tanh()!
    void run_out_conv_tanh(CpuOpsCtx& ops, const float* x, float* y, int T) const {
        const float* w = store->req_2d("dac.out_conv.w", 1, 7 * 96, DMASK_F32).f32(); // [1, 7*96]
        const float  b = store->req_1d("dac.out_conv.b", 1).f32()[0];
        ops.pool.parallel_for(T, [&](int, int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float acc = b;
                for (int k = 0; k < 7; ++k) {
                    int ts = t - 3 + k;
                    if (ts >= 0 && ts < T) {
                        const float* xr = x + (size_t)ts * 96;
                        const float* wr = w + (size_t)k  * 96;
                        for (int c = 0; c < 96; ++c) acc += xr[c] * wr[c];
                    }
                }
                y[t] = std::tanh(acc);
            }
        });
    }

    // Decode latent [T_lat, 32] -> mono 48 kHz audio [T_lat * 1920] FP32
    void decode(CpuOpsCtx& ops, const float* lat, int T_lat, std::vector<float>& audio_out) const {
        if (!bound) throw std::runtime_error("48 kHz Semantic-DACVAE decoder not present in loaded .ilfm codec");
        if (T_lat <= 0) { audio_out.clear(); return; }
        audio_out.resize((size_t)T_lat * HOP_LENGTH);

        const int dec_strides[4] = {12, 10, 8, 2};
        const int dec_cin[4]     = {1536, 768, 384, 192};
        const int dec_cout[4]    = {768,  384, 192, 96};
        const int dils[3]        = {1, 3, 9};

        for (int f0 = 0; f0 < T_lat; f0 += CHUNK_LAT) {
            int f1 = std::min(T_lat, f0 + CHUNK_LAT);
            int c0 = std::max(0, f0 - PAD_LAT);
            int c1 = std::min(T_lat, f1 + PAD_LAT);
            int cf = c1 - c0;

            float* buf_a = ws_buf_a.ensure((size_t)cf * 1024);
            float* cur   = ws_cur.ensure((size_t)cf * 1536);
            run_conv1d(ops, "quant.out_proj", lat + (size_t)c0 * 32, buf_a, cf, 32, 1024, 1, 1, 0);
            run_conv1d(ops, "dac.in_conv", buf_a, cur, cf, 1024, 1536, 7, 1, 3);

            int cur_T = cf;
            for (int bi = 0; bi < 4; ++bi) {
                std::string bp = "dac.b" + std::to_string(bi);
                float* buf1 = ws_buf1.ensure((size_t)cur_T * dec_cin[bi]);
                run_snake(ops, bp + ".s_up", ws_cur.data(), buf1, cur_T, dec_cin[bi]);

                int nxt_T = cur_T * dec_strides[bi];
                float* buf2 = ws_buf2.ensure((size_t)nxt_T * dec_cout[bi]);
                run_convtr1d(ops, bp + ".up", buf1, buf2, cur_T, dec_cin[bi], dec_cout[bi], dec_strides[bi]);
                cur_T = nxt_T;
                ws_cur.swap(ws_buf2);

                buf1 = ws_buf1.ensure((size_t)cur_T * dec_cout[bi]);
                buf2 = ws_buf2.ensure((size_t)cur_T * dec_cout[bi]);
                for (int ri = 0; ri < 3; ++ri) {
                    run_resunit(ops, bp + ".r" + std::to_string(ri), ws_cur.data(), buf1, buf2, cur_T, dec_cout[bi], dils[ri]);
                }
            }

            float* buf1 = ws_buf1.ensure((size_t)cur_T * 96);
            run_snake(ops, "dac.out_snake", ws_cur.data(), buf1, cur_T, 96);
            float* chunk_wav = ws_chunk_wav.ensure((size_t)cur_T);
            run_out_conv_tanh(ops, buf1, chunk_wav, cur_T);

            size_t skip_s  = (size_t)(f0 - c0) * HOP_LENGTH;
            size_t valid_s = (size_t)(f1 - f0) * HOP_LENGTH;
            std::memcpy(audio_out.data() + (size_t)f0 * HOP_LENGTH, chunk_wav + skip_s, valid_s * sizeof(float));
        }
    }
};

} // namespace ird_cpu
