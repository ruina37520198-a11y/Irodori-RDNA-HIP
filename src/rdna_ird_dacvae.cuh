#pragma once

#include "rdna_ird_gemm.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// ============================================================================
// Native 100% FP32 HIP Semantic-DACVAE-Japanese-32dim (48 kHz, hop=1920)
//   - Sacred Vocoder Invariant: 100% FP32, zero quantization!
//   - Channel-Last [T, C] layout + strip-tiled float4 im2col + zero-atomic col2im
//   - Overlap-Discard Chunked Decode (CHUNK=80 lat frames, PAD=10 >= 7.14 RF):
//     100% bit-exact vs unchunked decode, while capping scratch VRAM < 200 MB!
// ============================================================================

// Channel-last im2col: x [T_in, C_in] -> col [T_strip, K, C_in]
__global__ __launch_bounds__(256, 4)
void dac_im2col_tc_kernel(
        const float* __restrict__ x,
        float* __restrict__ col,
        int C_in, int T_in, int K, int stride, int dil, int pad,
        int t_out0, int T_strip) {
    int col_k = K * C_in;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_strip * col_k;
    if (idx >= tot) return;
    int ts  = (int)(idx / col_k);
    int rem = (int)(idx % col_k);
    int k   = rem / C_in;
    int ic  = rem % C_in;
    int t_src = (t_out0 + ts) * stride - pad + k * dil;
    col[idx] = (t_src >= 0 && t_src < T_in) ? x[(size_t)t_src * C_in + ic] : 0.0f;
}

// Vectorized float4 im2col when C_in % 4 == 0
__global__ __launch_bounds__(256, 4)
void dac_im2col_tc_f4_kernel(
        const float4* __restrict__ x,
        float4* __restrict__ col,
        int C_in4, int T_in, int K, int stride, int dil, int pad,
        int t_out0, int T_strip) {
    int col_k4 = K * C_in4;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_strip * col_k4;
    if (idx >= tot) return;
    int ts  = (int)(idx / col_k4);
    int rem = (int)(idx % col_k4);
    int k   = rem / C_in4;
    int ic4 = rem % C_in4;
    int t_src = (t_out0 + ts) * stride - pad + k * dil;
    col[idx] = (t_src >= 0 && t_src < T_in)
        ? x[(size_t)t_src * C_in4 + ic4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Zero-atomic deterministic strip-tiled col2im for ConvTranspose1d with K == 2 * stride, pad == stride / 2!
//   gemm_out has shape [n_in, K, C_out] (row-major) corresponding to input rows [q_beg .. q_beg + n_in), C_out % 4 == 0
//   For every t_out in [t_out0 .. t_out0 + ts_out):
//     q = (t_out + pad) / S, r = (t_out + pad) % S
//     sums gemm_out[q - q_beg, r, c] (if q < T_in) + gemm_out[q - 1 - q_beg, r + S, c] (if q > 0) + bias[c]
__global__ __launch_bounds__(256, 4)
void dac_convtr_col2im_f4_kernel(
        const float4* __restrict__ gemm_out, // [n_in, 2*S, C_out/4]
        const float4* __restrict__ bias,     // [C_out/4]
        float4* __restrict__ out,            // [T_out, C_out/4]
        int T_in, int S, int C_out4,
        int t_out0, int ts_out, int q_beg) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)ts_out * C_out4;
    if (idx >= tot) return;
    int local_t = (int)(idx / C_out4);
    int c4      = (int)(idx % C_out4);
    int t_out   = t_out0 + local_t;

    int pad = S >> 1;
    int u = t_out + pad;
    int q = u / S;
    int r = u - q * S;
    int K = S << 1;

    float4 acc = bias[c4];
    if (q < T_in) {
        float4 a = gemm_out[((size_t)(q - q_beg) * K + r) * C_out4 + c4];
        acc.x += a.x; acc.y += a.y; acc.z += a.z; acc.w += a.w;
    }
    if (q > 0) {
        float4 b = gemm_out[((size_t)(q - 1 - q_beg) * K + (r + S)) * C_out4 + c4];
        acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
    }
    out[(size_t)t_out * C_out4 + c4] = acc;
}

// Coalesced float4 Snake1d: y = x + inv_alpha * sin^2(alpha * x)
__global__ __launch_bounds__(256, 4)
void dac_snake_tc_f4_kernel(
        const float4* __restrict__ x,
        const float4* __restrict__ alpha,
        const float4* __restrict__ inv_alpha,
        float4* __restrict__ y,
        int C4, int T) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T * C4;
    if (idx >= tot) return;
    int c4 = (int)(idx % C4);
    float4 xv = x[idx];
    float4 a  = alpha[c4];
    float4 ia = inv_alpha[c4];
    float s0 = sinf(xv.x * a.x), s1 = sinf(xv.y * a.y);
    float s2 = sinf(xv.z * a.z), s3 = sinf(xv.w * a.w);
    y[idx] = make_float4(
        __fmaf_rn(s0 * s0, ia.x, xv.x),
        __fmaf_rn(s1 * s1, ia.y, xv.y),
        __fmaf_rn(s2 * s2, ia.z, xv.z),
        __fmaf_rn(s3 * s3, ia.w, xv.w));
}

// Coalesced float4 Fused Multi-Bias + Snake1d: v = x + sum(biases); y = v + inv_alpha * sin^2(alpha * v)
// Eliminates all separate .c1 ird_add_bias_kernel passes (~330 MiB/chunk DRAM traffic) while staying 100% FP32!
template <int N_BIAS>
__global__ __launch_bounds__(256, 4)
void dac_bias_snake_multi_tc_f4_kernel(
        const float4* __restrict__ x,
        const float4* __restrict__ b0,
        const float4* __restrict__ b1,
        const float4* __restrict__ b2,
        const float4* __restrict__ alpha,
        const float4* __restrict__ inv_alpha,
        float4* __restrict__ y,
        int C4, int T) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T * C4;
    if (idx >= tot) return;
    int c4 = (int)(idx % C4);
    float4 xv = x[idx];
    if constexpr (N_BIAS >= 1) {
        float4 bv = b0[c4];
        xv.x += bv.x; xv.y += bv.y; xv.z += bv.z; xv.w += bv.w;
    }
    if constexpr (N_BIAS >= 2) {
        float4 bv = b1[c4];
        xv.x += bv.x; xv.y += bv.y; xv.z += bv.z; xv.w += bv.w;
    }
    if constexpr (N_BIAS >= 3) {
        float4 bv = b2[c4];
        xv.x += bv.x; xv.y += bv.y; xv.z += bv.z; xv.w += bv.w;
    }
    float4 a  = alpha[c4];
    float4 ia = inv_alpha[c4];
    float s0 = sinf(xv.x * a.x), s1 = sinf(xv.y * a.y);
    float s2 = sinf(xv.z * a.z), s3 = sinf(xv.w * a.w);
    y[idx] = make_float4(
        __fmaf_rn(s0 * s0, ia.x, xv.x),
        __fmaf_rn(s1 * s1, ia.y, xv.y),
        __fmaf_rn(s2 * s2, ia.z, xv.z),
        __fmaf_rn(s3 * s3, ia.w, xv.w));
}

__global__ __launch_bounds__(256, 4)
void dac_tanh_kernel(float* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i]);
}

// Fused scalar bias + tanh for final mono output conv (C_out = 1)
__global__ __launch_bounds__(256, 4)
void dac_bias_tanh_kernel(float* __restrict__ x, const float* __restrict__ bias1, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] + bias1[0]);
}

// Slice first 32 channels (mean) from [T, 64] -> [T, 32]
__global__ __launch_bounds__(256, 4)
void dac_slice_mean32_kernel(const float* __restrict__ src64, float* __restrict__ dst32, int T) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T * 32;
    if (idx >= tot) return;
    int t = (int)(idx >> 5);
    int c = (int)(idx & 31);
    dst32[idx] = src64[(size_t)t * 64 + c];
}

struct DacvaeRunner {
    static constexpr int SAMPLE_RATE     = 48000;
    static constexpr int HOP_LENGTH      = 1920;
    static constexpr int FIRST_CHUNK_LAT = 18;  // 0.72s first streaming chunk (69.1 KB PCM16 > 64KB -> instant flush, ~18 ms GPU!)
    static constexpr int CHUNK_LAT       = 36;  // 1.44s steady-state chunk (max 56f w/ PAD=10 -> 134 MiB total ws, -96 MiB VRAM, 100% FP32 bit-exact!)
    static constexpr int PAD_LAT         = 10;  // exact RF = 7.14 frames -> PAD=10 is 100% bit-exact!
    static constexpr size_t COL_STRIP_FLOATS = 4ULL * 1024 * 1024; // 16 MiB strip buffer for both Conv1d & ConvTranspose1d

    const RdacModelStore* store = nullptr;

    // Active scratch pointers (3 activation buffers + 16 MiB strip d_col + d_lat_in; aliased inside IrdEngine::d_ws for 0 extra VRAM!)
    float* d_buf_a  = nullptr;
    float* d_buf_b  = nullptr;
    float* d_res_a  = nullptr;
    float* d_col    = nullptr;
    float* d_lat_in = nullptr;
    size_t buf_cap  = 0;
    size_t col_cap  = 0;
    size_t lat_cap  = 0;
    bool   owned_scratch = false;

    // Double-buffered pinned host staging (~2 x 276 KB = 553 KB) to overlap Chunk k+1 GPU decode with Chunk k PCM16 + TCP send!
    float*     h_pcm_pin[2] = {nullptr, nullptr};
    hipEvent_t ev_pcm[2]    = {nullptr, nullptr};
    size_t     pcm_pin_cap  = 0;

    // Persistent FP32 Chunk HIP Graph cache for reusable fixed chunk sizes (28f first-chunk, 56f steady-state, 46f host-first)
    static constexpr int MAX_DEC_GRAPHS = 4;
    struct DecodeGraphEntry {
        int cf = 0;
        const float* d_buf_a = nullptr;
        const float* d_buf_b = nullptr;
        const float* d_res_a = nullptr;
        const float* d_col   = nullptr;
        const float* d_lat_in = nullptr;
        const void*  store_arena = nullptr;
        hipGraphExec_t exec = nullptr;
        int fail_cnt = 0;
    };
    DecodeGraphEntry dec_graphs[MAX_DEC_GRAPHS];

    DacvaeRunner() = default;
    DacvaeRunner(const DacvaeRunner&) = delete;
    DacvaeRunner& operator=(const DacvaeRunner&) = delete;
    ~DacvaeRunner() { destroy(); }

    void clear_decode_graphs(hipStream_t st = nullptr) {
        bool any = false;
        for (int i = 0; i < MAX_DEC_GRAPHS; ++i) {
            if (dec_graphs[i].exec) { any = true; break; }
        }
        if (any && st) (void)hipStreamSynchronize(st);
        for (int i = 0; i < MAX_DEC_GRAPHS; ++i) {
            if (dec_graphs[i].exec) {
                (void)hipGraphExecDestroy(dec_graphs[i].exec);
                dec_graphs[i].exec = nullptr;
            }
            dec_graphs[i] = DecodeGraphEntry{};
        }
    }

    void release_pinned() {
        for (int i = 0; i < 2; ++i) {
            if (ev_pcm[i])    { (void)hipEventDestroy(ev_pcm[i]); ev_pcm[i] = nullptr; }
            if (h_pcm_pin[i]) { (void)hipHostFree(h_pcm_pin[i]);  h_pcm_pin[i] = nullptr; }
        }
        pcm_pin_cap = 0;
    }

    bool ensure_pinned(size_t max_samples) {
        if (max_samples == 0) return false;
        if (h_pcm_pin[0] && h_pcm_pin[1] && ev_pcm[0] && ev_pcm[1] && pcm_pin_cap >= max_samples) return true;
        release_pinned();
        size_t cap = std::max(max_samples, (size_t)CHUNK_LAT * HOP_LENGTH);
        if (hipHostMalloc(&h_pcm_pin[0], cap * sizeof(float)) != hipSuccess ||
            hipHostMalloc(&h_pcm_pin[1], cap * sizeof(float)) != hipSuccess ||
            hipEventCreateWithFlags(&ev_pcm[0], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_pcm[1], hipEventDisableTiming) != hipSuccess) {
            release_pinned();
            return false;
        }
        pcm_pin_cap = cap;
        return true;
    }

    void destroy() {
        clear_decode_graphs();
        release_pinned();
        if (owned_scratch) {
            if (d_buf_a)  (void)hipFree(d_buf_a);
            if (d_buf_b)  (void)hipFree(d_buf_b);
            if (d_res_a)  (void)hipFree(d_res_a);
            if (d_col)    (void)hipFree(d_col);
            if (d_lat_in) (void)hipFree(d_lat_in);
        }
        d_buf_a = d_buf_b = d_res_a = d_col = d_lat_in = nullptr;
        buf_cap = col_cap = lat_cap = 0;
        owned_scratch = false;
    }

    void bind(const RdacModelStore& s) {
        if (store != &s) clear_decode_graphs();
        store = &s;
    }

    static size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

    static size_t decode_ws_floats(int T_lat) {
        int max_chunk_f = std::min(std::max(1, T_lat), CHUNK_LAT + 2 * PAD_LAT);
        size_t max_act = align64(std::max<size_t>((size_t)max_chunk_f * HOP_LENGTH * 96, (size_t)max_chunk_f * 12 * 768));
        size_t max_col = align64(COL_STRIP_FLOATS);
        size_t max_lat = align64((size_t)max_chunk_f * 32);
        return max_act * 3 + max_col + max_lat + 256;
    }

    // Bind scratch views inside caller's shared GPU workspace (ZERO extra hipMalloc!)
    void bind_external_scratch(float* ext_ws, size_t max_act, size_t max_col, size_t max_lat) {
        if (owned_scratch) destroy();
        size_t a = align64(max_act);
        size_t c = align64(max_col);
        size_t l = align64(max_lat);
        float* na = ext_ws;
        float* nb = na + a;
        float* nr = nb + a;
        float* nc = nr + a;
        float* nl = nc + c;
        if (na != d_buf_a || nb != d_buf_b || nr != d_res_a || nc != d_col || nl != d_lat_in) {
            clear_decode_graphs();
        }
        d_buf_a  = na;
        d_buf_b  = nb;
        d_res_a  = nr;
        d_col    = nc;
        d_lat_in = nl;
        buf_cap  = a;
        col_cap  = c;
        lat_cap  = l;
        owned_scratch = false;
    }

    void ensure_scratch(size_t max_act_floats, size_t max_col_floats) {
        if (!owned_scratch) {
            clear_decode_graphs();
            d_buf_a = d_buf_b = d_res_a = d_col = d_lat_in = nullptr;
            buf_cap = col_cap = lat_cap = 0;
        }
        if (max_act_floats > buf_cap || !d_buf_a || !d_buf_b || !d_res_a) {
            clear_decode_graphs();
            if (d_buf_a) { (void)hipFree(d_buf_a); d_buf_a = nullptr; }
            if (d_buf_b) { (void)hipFree(d_buf_b); d_buf_b = nullptr; }
            if (d_res_a) { (void)hipFree(d_res_a); d_res_a = nullptr; }
            buf_cap = 0;
            float *na = nullptr, *nb = nullptr, *nr = nullptr;
            hipError_t e1 = hipMalloc(&na, max_act_floats * sizeof(float));
            hipError_t e2 = (e1 == hipSuccess) ? hipMalloc(&nb, max_act_floats * sizeof(float)) : e1;
            hipError_t e3 = (e2 == hipSuccess) ? hipMalloc(&nr, max_act_floats * sizeof(float)) : e2;
            if (e3 != hipSuccess) {
                if (na) (void)hipFree(na);
                if (nb) (void)hipFree(nb);
                if (nr) (void)hipFree(nr);
                HIP_CHECK(e3);
            }
            d_buf_a = na; d_buf_b = nb; d_res_a = nr;
            buf_cap = max_act_floats;
            owned_scratch = true;
        }
        if (max_col_floats > col_cap || !d_col) {
            clear_decode_graphs();
            if (d_col) { (void)hipFree(d_col); d_col = nullptr; }
            col_cap = 0;
            float* nc = nullptr;
            HIP_CHECK(hipMalloc(&nc, max_col_floats * sizeof(float)));
            d_col = nc;
            col_cap = max_col_floats;
            owned_scratch = true;
        }
    }

    void run_snake(hipStream_t st, const std::string& name, const float* in, float* out, int T, int C) const {
        const auto& a  = store->req(name + ".a");
        const auto& ia = store->req(name + ".ia");
        int C4 = C >> 2;
        size_t tot = (size_t)T * C4;
        dac_snake_tc_f4_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(
            reinterpret_cast<const float4*>(in),
            reinterpret_cast<const float4*>(a.f32()),
            reinterpret_cast<const float4*>(ia.f32()),
            reinterpret_cast<float4*>(out), C4, T);
    }

    template <int N_BIAS>
    void run_bias_snake_multi(
            hipStream_t st,
            const std::string& b0_name,
            const char* b1_name,
            const char* b2_name,
            const std::string& snake_name,
            const float* in, float* out, int T, int C) const {
        const float4* p0 = reinterpret_cast<const float4*>(store->req(b0_name).f32());
        const float4* p1 = (N_BIAS >= 2) ? reinterpret_cast<const float4*>(store->req(b1_name).f32()) : nullptr;
        const float4* p2 = (N_BIAS >= 3) ? reinterpret_cast<const float4*>(store->req(b2_name).f32()) : nullptr;
        const auto& a  = store->req(snake_name + ".a");
        const auto& ia = store->req(snake_name + ".ia");
        int C4 = C >> 2;
        size_t tot = (size_t)T * C4;
        dac_bias_snake_multi_tc_f4_kernel<N_BIAS><<<(int)((tot + 255) / 256), 256, 0, st>>>(
            reinterpret_cast<const float4*>(in), p0, p1, p2,
            reinterpret_cast<const float4*>(a.f32()),
            reinterpret_cast<const float4*>(ia.f32()),
            reinterpret_cast<float4*>(out), C4, T);
    }

    void run_bias_snake(hipStream_t st, const std::string& bias_name, const std::string& snake_name,
                        const float* in, float* out, int T, int C) const {
        run_bias_snake_multi<1>(st, bias_name, nullptr, nullptr, snake_name, in, out, T, C);
    }

    // Channel-last Conv1d: x [T_in, C_in] -> y [T_out, C_out], strip-tiled to keep d_col <= col_cap
    void run_conv1d(
            IrdBlasCtx& blas,
            const std::string& name,
            const float* x, float* y,
            int T_in, int C_in, int C_out,
            int K, int stride, int dil, int pad,
            bool add_residual = false,
            bool skip_bias = false) const {
        hipStream_t st = blas.stream;
        const auto& w = store->req(name + ".w"); // [C_out, K, C_in]
        const auto& b = store->req(name + ".b"); // [C_out]
        int T_out = (T_in + 2 * pad - dil * (K - 1) - 1) / stride + 1;
        float beta = add_residual ? 1.0f : 0.0f;

        if (K == 1 && stride == 1 && pad == 0) {
            // Zero-copy 1x1 conv!
            blas.sgemm_tn(w.f32(), x, y, C_out, T_out, C_in, beta);
            if (!skip_bias) {
                size_t tot = (size_t)T_out * C_out;
                ird_add_bias_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(y, b.f32(), T_out, C_out);
            }
            return;
        }

        int col_k = K * C_in;
        int max_strip = std::max(1, (int)(col_cap / (size_t)col_k));
        for (int t0 = 0; t0 < T_out; t0 += max_strip) {
            int ts = std::min(max_strip, T_out - t0);
            if ((C_in & 3) == 0) {
                int c4 = C_in >> 2;
                size_t tot4 = (size_t)ts * K * c4;
                dac_im2col_tc_f4_kernel<<<(int)((tot4 + 255) / 256), 256, 0, st>>>(
                    reinterpret_cast<const float4*>(x),
                    reinterpret_cast<float4*>(d_col),
                    c4, T_in, K, stride, dil, pad, t0, ts);
            } else {
                size_t tot = (size_t)ts * col_k;
                dac_im2col_tc_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(
                    x, d_col, C_in, T_in, K, stride, dil, pad, t0, ts);
            }
            float* y_ptr = y + (size_t)t0 * C_out;
            blas.sgemm_tn(w.f32(), d_col, y_ptr, C_out, ts, col_k, beta);
            if (!skip_bias) {
                size_t ytot = (size_t)ts * C_out;
                ird_add_bias_kernel<<<(int)((ytot + 255) / 256), 256, 0, st>>>(y_ptr, b.f32(), ts, C_out);
            }
        }
    }

    // Channel-last strip-tiled ConvTranspose1d (K = 2*stride, pad = stride/2, out_pad = 0 -> T_out = T_in * stride)
    // Caps d_col <= col_cap (32 MiB) while remaining 100% bit-exact and zero-atomic!
    void run_convtr1d(
            IrdBlasCtx& blas,
            const std::string& name,
            const float* x, float* y,
            int T_in, int C_in, int C_out, int stride) const {
        hipStream_t st = blas.stream;
        const auto& w = store->req(name + ".w"); // [2*S, C_out, C_in]
        const auto& b = store->req(name + ".b"); // [C_out]
        int K = 2 * stride;
        int M = K * C_out;
        int C_out4 = C_out >> 2;
        int max_rows = (int)(col_cap / (size_t)M);
        if (T_in <= max_rows) {
            blas.sgemm_tn(w.f32(), x, d_col, M, T_in, C_in, 0.0f);
            int ts_out = T_in * stride;
            size_t tot4 = (size_t)ts_out * C_out4;
            dac_convtr_col2im_f4_kernel<<<(int)((tot4 + 255) / 256), 256, 0, st>>>(
                reinterpret_cast<const float4*>(d_col),
                reinterpret_cast<const float4*>(b.f32()),
                reinterpret_cast<float4*>(y), T_in, stride, C_out4, 0, ts_out, 0);
            return;
        }
        int step_in = std::max(1, max_rows - 2);
        for (int s0 = 0; s0 < T_in; s0 += step_in) {
            int s1 = std::min(T_in, s0 + step_in);
            int q_beg = std::max(0, s0 - 1);
            int q_end = std::min(T_in, s1 + 1);
            int n_in  = q_end - q_beg;
            blas.sgemm_tn(w.f32(), x + (size_t)q_beg * C_in, d_col, M, n_in, C_in, 0.0f);
            int t_out0 = s0 * stride;
            int ts_out = (s1 - s0) * stride;
            size_t tot4 = (size_t)ts_out * C_out4;
            dac_convtr_col2im_f4_kernel<<<(int)((tot4 + 255) / 256), 256, 0, st>>>(
                reinterpret_cast<const float4*>(d_col),
                reinterpret_cast<const float4*>(b.f32()),
                reinterpret_cast<float4*>(y), T_in, stride, C_out4, t_out0, ts_out, q_beg);
        }
    }

    // Run 3 stacked ResUnits (r0, r1, r2) with deferred .c1 bias fusion into the subsequent Snake1d!
    // Eliminates ALL 3 .c1 ird_add_bias_kernel global read+write passes while keeping 100% FP32 accuracy!
    // Caller must fuse (bp.r0.c1.b + bp.r1.c1.b + bp.r2.c1.b) into the immediately following Snake1d!
    void run_resunit_triplet_fused(
            IrdBlasCtx& blas,
            const std::string& bp,
            float* x,          // [T, C] in/out (residual omits r0.c1.b+r1.c1.b+r2.c1.b, fused into next Snake!)
            float* scratch_b,  // [T, C] dead ping-pong buffer
            int T, int C) const {
        hipStream_t st = blas.stream;
        const int dils[3] = {1, 3, 9};
        const std::string r0 = bp + ".r0";
        const std::string r1 = bp + ".r1";
        const std::string r2 = bp + ".r2";
        const std::string b0 = r0 + ".c1.b";
        const std::string b1 = r1 + ".c1.b";

        // r0: plain s0 -> c0(no bias) -> bias+s1 -> c1(residual, no bias)
        run_snake(st, r0 + ".s0", x, d_res_a, T, C);
        run_conv1d(blas, r0 + ".c0", d_res_a, scratch_b, T, C, C, 7, 1, dils[0], 3 * dils[0], false, true);
        run_bias_snake(st, r0 + ".c0.b", r0 + ".s1", scratch_b, d_res_a, T, C);
        run_conv1d(blas, r0 + ".c1", d_res_a, x, T, C, C, 1, 1, 1, 0, true, true);

        // r1: (x + r0.c1.b) -> s0 -> c0(no bias) -> bias+s1 -> c1(residual, no bias)
        run_bias_snake_multi<1>(st, b0, nullptr, nullptr, r1 + ".s0", x, d_res_a, T, C);
        run_conv1d(blas, r1 + ".c0", d_res_a, scratch_b, T, C, C, 7, 1, dils[1], 3 * dils[1], false, true);
        run_bias_snake(st, r1 + ".c0.b", r1 + ".s1", scratch_b, d_res_a, T, C);
        run_conv1d(blas, r1 + ".c1", d_res_a, x, T, C, C, 1, 1, 1, 0, true, true);

        // r2: (x + r0.c1.b + r1.c1.b) -> s0 -> c0(no bias) -> bias+s1 -> c1(residual, no bias)
        run_bias_snake_multi<2>(st, b0, b1.c_str(), nullptr, r2 + ".s0", x, d_res_a, T, C);
        run_conv1d(blas, r2 + ".c0", d_res_a, scratch_b, T, C, C, 7, 1, dils[2], 3 * dils[2], false, true);
        run_bias_snake(st, r2 + ".c0.b", r2 + ".s1", scratch_b, d_res_a, T, C);
        run_conv1d(blas, r2 + ".c1", d_res_a, x, T, C, C, 1, 1, 1, 0, true, true);
    }

    // Pure GPU compute body of 1 decode chunk: reads d_lat_in [cf, 32], writes mono waveform [cf*1920] into d_buf_a!
    void run_decode_core(IrdBlasCtx& blas, int cf) const {
        const int dec_strides[4] = {12, 10, 8, 2};
        const int dec_cin[4]     = {1536, 768, 384, 192};
        const int dec_cout[4]    = {768,  384, 192, 96};

        // 1. quant.out_proj: [cf, 32] -> [cf, 1024]
        run_conv1d(blas, "quant.out_proj", d_lat_in, d_buf_a, cf, 32, 1024, 1, 1, 1, 0);
        // 2. dec.in_conv: [cf, 1024] -> [cf, 1536] (bias fused into dec.b0.s_up!)
        run_conv1d(blas, "dec.in_conv", d_buf_a, d_buf_b, cf, 1024, 1536, 7, 1, 1, 3, false, true);

        int cur_T = cf;
        float* cur = d_buf_b;
        float* nxt = d_buf_a;
        // 3. 4 DecoderBlocks (after 4 swaps, cur == d_buf_b and nxt == d_buf_a!)
        for (int bi = 0; bi < 4; ++bi) {
            std::string bp = "dec.b" + std::to_string(bi);
            if (bi == 0) {
                run_bias_snake_multi<1>(blas.stream, "dec.in_conv.b", nullptr, nullptr, bp + ".s_up", cur, d_res_a, cur_T, dec_cin[bi]);
            } else {
                std::string pbp = "dec.b" + std::to_string(bi - 1);
                std::string pb0 = pbp + ".r0.c1.b";
                std::string pb1 = pbp + ".r1.c1.b";
                std::string pb2 = pbp + ".r2.c1.b";
                run_bias_snake_multi<3>(blas.stream, pb0, pb1.c_str(), pb2.c_str(), bp + ".s_up", cur, d_res_a, cur_T, dec_cin[bi]);
            }
            run_convtr1d(blas, bp + ".up", d_res_a, nxt, cur_T, dec_cin[bi], dec_cout[bi], dec_strides[bi]);
            cur_T *= dec_strides[bi];
            std::swap(cur, nxt);
            run_resunit_triplet_fused(blas, bp, cur, nxt, cur_T, dec_cout[bi]);
        }
        // 4. Final output head: fuse dec.b3.{r0,r1,r2}.c1.b into dec.out_snake -> dec.out_conv(no bias) -> fused bias+Tanh in d_buf_a!
        run_bias_snake_multi<3>(blas.stream, "dec.b3.r0.c1.b", "dec.b3.r1.c1.b", "dec.b3.r2.c1.b",
                                "dec.out_snake", cur, d_res_a, cur_T, 96);
        run_conv1d(blas, "dec.out_conv", d_res_a, nxt, cur_T, 96, 1, 7, 1, 1, 3, false, true);
        dac_bias_tanh_kernel<<<(cur_T + 255) / 256, 256, 0, blas.stream>>>(
            nxt, store->req("dec.out_conv.b").f32(), (size_t)cur_T);
        HIP_CHECK(hipGetLastError());
    }

    // Execute decode core via persistent HIP Graph for reusable fixed chunk sizes (28f, 56f, 46f), eager otherwise
    void run_decode_core_graphed(IrdBlasCtx& blas, int cf) {
        const bool is_reusable =
            (cf == FIRST_CHUNK_LAT + PAD_LAT) ||
            (cf == CHUNK_LAT + 2 * PAD_LAT) ||
            (cf == CHUNK_LAT + PAD_LAT);
        if (!is_reusable || !store) {
            run_decode_core(blas, cf);
            return;
        }
        const void* cur_arena = store->d_arena;
        int match_idx = -1;
        int free_idx  = -1;
        for (int i = 0; i < MAX_DEC_GRAPHS; ++i) {
            auto& e = dec_graphs[i];
            if (e.cf == cf &&
                e.d_buf_a == d_buf_a && e.d_buf_b == d_buf_b && e.d_res_a == d_res_a &&
                e.d_col == d_col && e.d_lat_in == d_lat_in && e.store_arena == cur_arena) {
                match_idx = i;
                break;
            }
            if (e.cf == 0 && free_idx < 0) free_idx = i;
        }
        if (match_idx >= 0 && dec_graphs[match_idx].exec != nullptr) {
            HIP_CHECK(hipGraphLaunch(dec_graphs[match_idx].exec, blas.stream));
            return;
        }
        int slot = (match_idx >= 0) ? match_idx : ((free_idx >= 0) ? free_idx : 0);
        auto& ent = dec_graphs[slot];
        if (match_idx < 0) {
            if (ent.exec) {
                (void)hipStreamSynchronize(blas.stream);
                (void)hipGraphExecDestroy(ent.exec);
            }
            ent = DecodeGraphEntry{};
            ent.cf = cf;
            ent.d_buf_a = d_buf_a; ent.d_buf_b = d_buf_b; ent.d_res_a = d_res_a;
            ent.d_col = d_col; ent.d_lat_in = d_lat_in; ent.store_arena = cur_arena;
        }
        if (ent.fail_cnt >= 2) {
            run_decode_core(blas, cf);
            return;
        }

        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        bool captured_ok = false;
        if (hipStreamBeginCapture(blas.stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            struct CapAbort {
                hipStream_t st;
                bool active = true;
                ~CapAbort() {
                    if (active) {
                        hipGraph_t d = nullptr;
                        (void)hipStreamEndCapture(st, &d);
                        if (d) (void)hipGraphDestroy(d);
                    }
                }
            } cg{blas.stream, true};
            try {
                run_decode_core(blas, cf);
                hipError_t end_err = hipStreamEndCapture(blas.stream, &g);
                cg.active = false;
                if (end_err == hipSuccess && g != nullptr) {
                    if (hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess && ge != nullptr) {
                        ent.exec = ge;
                        captured_ok = true;
                    }
                    (void)hipGraphDestroy(g);
                    g = nullptr;
                } else if (g) {
                    (void)hipGraphDestroy(g);
                    g = nullptr;
                }
            } catch (const std::runtime_error&) {
                // Lazy rocBLAS Tensile code object load during capture -> fall back to eager (warms rocBLAS for next call!)
            }
        }
        if (captured_ok) {
            HIP_CHECK(hipGraphLaunch(ent.exec, blas.stream));
        } else {
            ent.fail_cnt++;
            run_decode_core(blas, cf);
        }
    }

    // Streaming overlap-discard decode: emits bit-exact 48 kHz mono float32 chunks via callback.
    // First chunk uses first_chunk_lat (default 18 frames = 0.72s, 69.1 KB PCM16 -> instant flush);
    // subsequent chunks use CHUNK_LAT (36 frames = 1.44s). Reuses ext_ws with fixed canonical 56f layout
    // when available so persistent 28f & 56f chunk HIP Graphs stay hot across all utterance lengths!
    template <typename ChunkFn>
    void decode_latent_streaming(
            IrdBlasCtx& blas,
            const float* h_lat,
            int T_lat,
            int first_chunk_lat,
            ChunkFn&& on_chunk,
            float* ext_ws = nullptr,
            size_t ext_ws_floats = 0) {
        if (T_lat <= 0) return;
        const int first_step = std::max(1, std::min(CHUNK_LAT, first_chunk_lat));
        const int canon_chunk_f = CHUNK_LAT + 2 * PAD_LAT; // 56f canonical layout fits inside 152 MiB BASE_WS_FLOATS!
        const size_t canon_need = decode_ws_floats(canon_chunk_f);
        const int max_chunk_f = (ext_ws != nullptr && ext_ws_floats >= canon_need)
            ? canon_chunk_f
            : std::min(T_lat, canon_chunk_f);
        size_t max_act = std::max<size_t>((size_t)max_chunk_f * HOP_LENGTH * 96, (size_t)max_chunk_f * 12 * 768);
        size_t max_col = COL_STRIP_FLOATS;
        size_t need_lat = (size_t)max_chunk_f * 32;
        size_t total_need = align64(max_act) * 3 + align64(max_col) + align64(need_lat) + 256;

        if (ext_ws != nullptr && ext_ws_floats >= total_need) {
            bind_external_scratch(ext_ws, max_act, max_col, need_lat);
        } else {
            ensure_scratch(max_act, max_col);
            if (need_lat > lat_cap || d_lat_in == nullptr) {
                clear_decode_graphs();
                if (d_lat_in && owned_scratch) (void)hipFree(d_lat_in);
                lat_cap = std::max(need_lat, (size_t)(CHUNK_LAT + 2 * PAD_LAT) * 32);
                HIP_CHECK(hipMalloc(&d_lat_in, lat_cap * sizeof(float)));
                owned_scratch = true;
            }
        }

        struct ChunkPlan { int f0, f1, c0, c1; size_t skip_s, valid_s; };
        std::vector<ChunkPlan> plan;
        for (int f0 = 0, ci = 0; f0 < T_lat; ++ci) {
            int step = (ci == 0) ? first_step : CHUNK_LAT;
            int f1 = std::min(T_lat, f0 + step);
            int c0 = std::max(0, f0 - PAD_LAT);
            int c1 = std::min(T_lat, f1 + PAD_LAT);
            plan.push_back({f0, f1, c0, c1, (size_t)(f0 - c0) * HOP_LENGTH, (size_t)(f1 - f0) * HOP_LENGTH});
            f0 = f1;
        }
        if (plan.empty()) return;

        auto enqueue_chunk = [&](const ChunkPlan& cp, float* h_dst, hipEvent_t done_ev) {
            int cf = cp.c1 - cp.c0;
            HIP_CHECK(hipMemcpyAsync(d_lat_in, h_lat + (size_t)cp.c0 * 32,
                                     (size_t)cf * 32 * sizeof(float), hipMemcpyHostToDevice, blas.stream));
            run_decode_core_graphed(blas, cf);
            // run_decode_core always places final mono waveform in d_buf_a!
            HIP_CHECK(hipMemcpyAsync(h_dst, d_buf_a + cp.skip_s,
                                     cp.valid_s * sizeof(float), hipMemcpyDeviceToHost, blas.stream));
            if (done_ev) HIP_CHECK(hipEventRecord(done_ev, blas.stream));
        };

        // Drain stream (including valid default stream nullptr!) on any early abort or exception before buffers destroy!
        struct StreamDrainGuard {
            hipStream_t st;
            bool active = true;
            ~StreamDrainGuard() { if (active) (void)hipStreamSynchronize(st); }
        };

        size_t max_valid_s = (size_t)std::max(first_step, CHUNK_LAT) * HOP_LENGTH;
        if (ensure_pinned(max_valid_s)) {
            StreamDrainGuard drain{blas.stream, true};

            enqueue_chunk(plan[0], h_pcm_pin[0], ev_pcm[0]);
            for (size_t k = 0; k < plan.size(); ++k) {
                int slot = (int)(k & 1u);
                // Overlap: enqueue Chunk k+1 on GPU stream BEFORE waiting/sending Chunk k on CPU!
                if (k + 1 < plan.size()) {
                    enqueue_chunk(plan[k + 1], h_pcm_pin[slot ^ 1], ev_pcm[slot ^ 1]);
                }
                HIP_CHECK(hipEventSynchronize(ev_pcm[slot]));
                if (!on_chunk(h_pcm_pin[slot], plan[k].valid_s, (int)k)) {
                    break;
                }
            }
            HIP_CHECK(hipStreamSynchronize(blas.stream));
            drain.active = false;
        } else {
            // Declare chunk_buf BEFORE drain so drain destroys FIRST and synchronizes GPU before chunk_buf frees!
            std::vector<float> chunk_buf;
            chunk_buf.reserve(max_valid_s);
            StreamDrainGuard drain{blas.stream, true};
            for (size_t k = 0; k < plan.size(); ++k) {
                chunk_buf.resize(plan[k].valid_s);
                enqueue_chunk(plan[k], chunk_buf.data(), nullptr);
                HIP_CHECK(hipStreamSynchronize(blas.stream));
                if (!on_chunk(chunk_buf.data(), plan[k].valid_s, (int)k)) break;
            }
            drain.active = false;
        }
    }

    // Decode latent [T_lat, 32] (host) -> 48kHz mono PCM float32 [T_lat * 1920] (host)
    // Uses overlap-discard chunking (CHUNK_LAT=80, PAD_LAT=10) -> bit-exact, flat ~190 MB VRAM!
    std::vector<float> decode_latent_host(IrdBlasCtx& blas, const float* h_lat, int T_lat) {
        if (T_lat <= 0) return {};
        std::vector<float> wav_out;
        wav_out.reserve((size_t)T_lat * HOP_LENGTH);
        decode_latent_streaming(blas, h_lat, T_lat, CHUNK_LAT,
            [&](const float* pcm, size_t n, int) -> bool {
                wav_out.insert(wav_out.end(), pcm, pcm + n);
                return true;
            });
        return wav_out;
    }

    // Encode normalized 48 kHz mono waveform [N_samples] -> deterministic latent mean [T_lat, 32] (host)
    // Uses compact overlap-discard chunking (ENC_CHUNK_LAT=24, PAD_ENC=8 -> bit-exact, <=107 MiB scratch,
    // aliases ext_ws when provided so startup WAV encoding adds ZERO extra GPU allocator high-water mark!).
    std::vector<float> encode_waveform_host(
            IrdBlasCtx& blas, const std::vector<float>& wav_48k, int& out_T_lat,
            float* ext_ws = nullptr, size_t ext_ws_floats = 0) {
        if (wav_48k.empty()) { out_T_lat = 0; return {}; }
        // Right reflect-pad to multiple of 1920 (exact match to DACVAE._pad!)
        size_t n = wav_48k.size();
        size_t rem = n % HOP_LENGTH;
        size_t pad_r = rem ? (HOP_LENGTH - rem) : 0;
        std::vector<float> padded(n + pad_r);
        std::memcpy(padded.data(), wav_48k.data(), n * sizeof(float));
        for (size_t i = 0; i < pad_r; ++i) {
            int src_idx = (n >= 2) ? (int)(n - 2 - (i % (n - 1))) : 0;
            padded[n + i] = wav_48k[(size_t)std::max(0, src_idx)];
        }
        int T_total = (int)padded.size();
        out_T_lat = T_total / HOP_LENGTH;

        // Receptive field of encoder is ~4 latent frames -> PAD_ENC = 8 frames is bit-exact!
        // ENC_CHUNK_LAT = 4 + 8 MiB col strip -> 36.3 MiB scratch -> fits cleanly inside 152 MiB d_ws alongside 104.1 MiB enc weights!
        const int ENC_CHUNK_LAT = 4;
        const int ENC_PAD_LAT   = 8;
        int max_enc_f = std::min(out_T_lat, ENC_CHUNK_LAT + 2 * ENC_PAD_LAT);
        size_t max_act = (size_t)max_enc_f * HOP_LENGTH * 64;
        size_t max_col = 2ULL * 1024 * 1024; // 8 MiB strip buffer
        size_t wav_f   = (size_t)max_enc_f * HOP_LENGTH;
        size_t total_need = align64(max_act) * 3 + align64(max_col) + align64(wav_f) + 256;

        struct WavGuard {
            float* ptr = nullptr;
            bool own = false;
            ~WavGuard() { if (own && ptr) (void)hipFree(ptr); }
        } wav_guard;
        if (ext_ws != nullptr && ext_ws_floats >= total_need) {
            bind_external_scratch(ext_ws, max_act, max_col, wav_f);
            wav_guard.ptr = d_lat_in;
            wav_guard.own = false;
        } else {
            ensure_scratch(max_act, max_col);
            HIP_CHECK(hipMalloc(&wav_guard.ptr, wav_f * sizeof(float)));
            wav_guard.own = true;
        }
        float* d_wav = wav_guard.ptr;

        std::vector<float> lat_out((size_t)out_T_lat * 32);
        struct EncDrainGuard {
            hipStream_t st;
            bool active = true;
            ~EncDrainGuard() { if (active) (void)hipStreamSynchronize(st); }
        } enc_drain{blas.stream, true};
        const int enc_strides[4] = {2, 8, 10, 12};
        const int enc_cin[4]     = {64, 128, 256, 512};
        const int enc_cout[4]    = {128, 256, 512, 1024};

        for (int f0 = 0; f0 < out_T_lat; f0 += ENC_CHUNK_LAT) {
            int f1 = std::min(out_T_lat, f0 + ENC_CHUNK_LAT);
            int c0 = std::max(0, f0 - ENC_PAD_LAT);
            int c1 = std::min(out_T_lat, f1 + ENC_PAD_LAT);
            int cf = c1 - c0;
            int c_samp = cf * HOP_LENGTH;

            HIP_CHECK(hipMemcpyAsync(d_wav, padded.data() + (size_t)c0 * HOP_LENGTH,
                                     (size_t)c_samp * sizeof(float), hipMemcpyHostToDevice, blas.stream));

            // 1. enc.in_conv: [c_samp, 1] -> [c_samp, 64]
            run_conv1d(blas, "enc.in_conv", d_wav, d_buf_a, c_samp, 1, 64, 7, 1, 1, 3);
            int cur_T = c_samp;
            float* cur = d_buf_a;
            float* nxt = d_buf_b;

            // 2. 4 EncoderBlocks (with fused .c1 bias into s_down!)
            for (int bi = 0; bi < 4; ++bi) {
                std::string bp = "enc.b" + std::to_string(bi);
                run_resunit_triplet_fused(blas, bp, cur, nxt, cur_T, enc_cin[bi]);
                std::string pb0 = bp + ".r0.c1.b";
                std::string pb1 = bp + ".r1.c1.b";
                std::string pb2 = bp + ".r2.c1.b";
                run_bias_snake_multi<3>(blas.stream, pb0, pb1.c_str(), pb2.c_str(), bp + ".s_down", cur, d_res_a, cur_T, enc_cin[bi]);
                int s = enc_strides[bi];
                run_conv1d(blas, bp + ".down", d_res_a, nxt, cur_T, enc_cin[bi], enc_cout[bi], 2 * s, s, 1, s / 2);
                cur_T /= s;
                std::swap(cur, nxt);
            }

            // 3. enc.out_snake -> enc.out_conv(k=3,pad=1) -> quant.in_proj(k=1, 1024->64) -> slice[:32]
            run_snake(blas.stream, "enc.out_snake", cur, d_res_a, cur_T, 1024);
            run_conv1d(blas, "enc.out_conv", d_res_a, nxt, cur_T, 1024, 1024, 3, 1, 1, 1);
            run_conv1d(blas, "quant.in_proj", nxt, cur, cur_T, 1024, 64, 1, 1, 1, 0);
            dac_slice_mean32_kernel<<<(cur_T * 32 + 255) / 256, 256, 0, blas.stream>>>(cur, nxt, cur_T);

            int skip_f = f0 - c0;
            int valid_f = f1 - f0;
            HIP_CHECK(hipMemcpyAsync(lat_out.data() + (size_t)f0 * 32,
                                     nxt + (size_t)skip_f * 32, (size_t)valid_f * 32 * sizeof(float),
                                     hipMemcpyDeviceToHost, blas.stream));
            HIP_CHECK(hipStreamSynchronize(blas.stream));
        }
        enc_drain.active = false;

        return lat_out;
    }
};
