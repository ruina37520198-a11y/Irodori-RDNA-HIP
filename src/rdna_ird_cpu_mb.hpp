#pragma once

// ============================================================================
// Native Multi-Threaded AVX-512 / AVX2 + F16C CPU ModernBERT-JA-310M Runner
//   - Streams each 450 MiB FP16 weight matrix from DDR5 ONCE per forward pass
//     (weights stay in 64-byte aligned Host RAM, ZERO GPU VRAM, ZERO WDDM!)
//   - Supports batched dual-sequence forward (text + untagged) reading weights
//     ONLY ONCE for both sequences!
//   - Runtime CPUID dispatch: AVX-512F + F16C + FMA (Zen 5) -> AVX2 + F16C -> scalar
//   - Persistent condition-variable thread pool: 0% idle CPU!
// ============================================================================

#include "rdna_ird_encoders.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
  #ifdef _MSC_VER
    #include <intrin.h>
  #else
    #include <cpuid.h>
  #endif
  #define IRD_CPU_X86 1
#else
  #define IRD_CPU_X86 0
#endif

namespace ird_cpu {

enum class IsaLevel { Scalar = 0, Avx2 = 1, Avx512 = 2 };

inline IsaLevel detect_isa() {
#if IRD_CPU_X86
    auto cpuid_fn = [](uint32_t leaf, uint32_t sub, uint32_t out[4]) {
    #ifdef _MSC_VER
        __cpuidex(reinterpret_cast<int*>(out), (int)leaf, (int)sub);
    #else
        __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
    #endif
    };
    uint32_t r[4] = {};
    cpuid_fn(0, 0, r);
    uint32_t max_leaf = r[0];
    if (max_leaf < 7) return IsaLevel::Scalar;

    cpuid_fn(1, 0, r);
    bool has_osxsave = (r[2] & (1u << 27)) != 0;
    bool has_fma     = (r[2] & (1u << 12)) != 0;
    bool has_f16c    = (r[2] & (1u << 29)) != 0;
    bool has_avx     = (r[2] & (1u << 28)) != 0;
    if (!has_osxsave || !has_fma || !has_f16c || !has_avx) return IsaLevel::Scalar;

    uint64_t xcr0 = 0;
    #ifdef _MSC_VER
    xcr0 = _xgetbv(0);
    #else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    xcr0 = ((uint64_t)edx << 32) | eax;
    #endif
    bool os_avx = (xcr0 & 0x6u) == 0x6u;
    if (!os_avx) return IsaLevel::Scalar;

    cpuid_fn(7, 0, r);
    bool has_avx2    = (r[1] & (1u << 5))  != 0;
    bool has_avx512f = (r[1] & (1u << 16)) != 0;
    bool os_avx512   = (xcr0 & 0xE6u) == 0xE6u;
    if (has_avx512f && os_avx512) return IsaLevel::Avx512;
    if (has_avx2) return IsaLevel::Avx2;
#endif
    return IsaLevel::Scalar;
}

inline float fp16_to_f32_scalar(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res;
    std::memcpy(&res, &f, 4);
    return res;
}

// ============================================================================
// Fast Persistent Spin-Then-Park Thread Pool (~50 us spin -> 0% idle CPU!)
// ============================================================================
class ThreadPool {
public:
    ThreadPool() = default;
    ~ThreadPool() { shutdown(); }

    void init(int n_threads) {
        std::lock_guard<std::mutex> init_lk(submit_mtx_);
        shutdown_locked();
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 4;
        if (n_threads <= 0) n_threads = std::min(6, hw);
        int target_threads = std::max(1, std::min(n_threads, hw));
        stop_ = false;
        gen_.store(0, std::memory_order_relaxed);
        remaining_.store(0, std::memory_order_relaxed);
        cur_job_ = nullptr;
        try {
            workers_.reserve((size_t)(target_threads - 1));
            for (int t = 1; t < target_threads; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
            num_threads_.store(target_threads, std::memory_order_release);
        } catch (...) {
            shutdown_locked();
            throw;
        }
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(submit_mtx_);
        shutdown_locked();
    }

    int size() const { return num_threads_.load(std::memory_order_acquire); }

    // Partition [0, total_work) evenly across threads (caller thread runs chunk 0)
    // Exception-safe: serializes submissions, captures worker exceptions, and always drains
    // workers before unwinding stack-resident job!
    template <typename Fn>
    void parallel_for(int total_work, Fn&& fn) {
        if (total_work <= 0) return;
        // Run inline if pool is single-threaded, trivial work, or called nested from inside a worker (prevents deadlock!)
        if (total_work == 1 || tl_in_pool_depth() > 0 || num_threads_.load(std::memory_order_acquire) <= 1) {
            fn(0, 0, total_work);
            return;
        }
        std::lock_guard<std::mutex> submit_lk(submit_mtx_);
        int nt = num_threads_.load(std::memory_order_acquire);
        if (nt <= 1) {
            fn(0, 0, total_work);
            return;
        }
        int active = std::min(nt, total_work);
        std::exception_ptr first_exc = nullptr;
        std::mutex exc_mtx;
        std::function<void(int)> job = [&](int tid) {
            if (tid >= active) return;
            struct DepthGuard {
                DepthGuard()  { ++tl_in_pool_depth(); }
                ~DepthGuard() { --tl_in_pool_depth(); }
            } dg;
            int base = total_work / active;
            int rem  = total_work % active;
            int b = tid * base + std::min(tid, rem);
            int e = b + base + (tid < rem ? 1 : 0);
            try {
                fn(tid, b, e);
            } catch (...) {
                std::lock_guard<std::mutex> elk(exc_mtx);
                if (!first_exc) first_exc = std::current_exception();
            }
        };
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cur_job_ = &job;
            remaining_.store(nt - 1, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        struct DrainGuard {
            ThreadPool* self;
            ~DrainGuard() {
                if (self->remaining_.load(std::memory_order_acquire) > 0) {
                    std::unique_lock<std::mutex> lk(self->mtx_);
                    self->cv_done_.wait(lk, [&]() { return self->remaining_.load(std::memory_order_acquire) == 0; });
                }
                self->cur_job_ = nullptr;
            }
        } drain{this};

        if (parked_.load(std::memory_order_acquire) > 0) {
            cv_work_.notify_all();
        }
        job(0);
        // Short spin before blocking on cv_done_ avoids kernel wakeup overhead on tight layer barriers
        for (int sp = 0; sp < 400 && remaining_.load(std::memory_order_acquire) > 0; ++sp) {
#if IRD_CPU_X86
            _mm_pause();
#endif
        }
        if (remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        cur_job_ = nullptr;
        if (first_exc) std::rethrow_exception(first_exc);
    }

private:
    void shutdown_locked() {
        if (workers_.empty()) {
            num_threads_.store(1, std::memory_order_release);
            gen_.store(0, std::memory_order_relaxed);
            stop_ = false;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        num_threads_.store(1, std::memory_order_release);
        gen_.store(0, std::memory_order_relaxed);
        parked_.store(0, std::memory_order_relaxed);
        stop_ = false;
    }

    static int& tl_in_pool_depth() {
        static thread_local int depth = 0;
        return depth;
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            // Brief ~40-60 us atomic spin eliminates 125-250 Windows CV barriers per forward pass (0% idle CPU after park!)
            for (int sp = 0; sp < 800 && gen_.load(std::memory_order_acquire) == seen; ++sp) {
#if IRD_CPU_X86
                _mm_pause();
#endif
            }
            std::function<void(int)>* job = nullptr;
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g != seen) {
                std::lock_guard<std::mutex> lk(mtx_);
                seen = gen_.load(std::memory_order_acquire);
                if (stop_) return;
                job = cur_job_;
            } else {
                std::unique_lock<std::mutex> lk(mtx_);
                parked_.fetch_add(1, std::memory_order_release);
                cv_work_.wait(lk, [&]() { return gen_.load(std::memory_order_acquire) != seen; });
                parked_.fetch_sub(1, std::memory_order_release);
                seen = gen_.load(std::memory_order_acquire);
                if (stop_) return;
                job = cur_job_;
            }
            if (job) {
                try { (*job)(tid); } catch (...) {}
            }
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    std::atomic<int> num_threads_{1};
    std::vector<std::thread> workers_;
    std::mutex submit_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(int)>* cur_job_ = nullptr;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> remaining_{0};
    std::atomic<int> parked_{0};
    bool stop_ = false;
};

#if IRD_CPU_X86
__attribute__((target("avx512f,fma")))
static inline float dot64_avx512(const float* __restrict__ a, const float* __restrict__ b) {
    __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(a + 0),  _mm512_loadu_ps(b + 0));
    __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(a + 16), _mm512_loadu_ps(b + 16));
    __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(a + 32), _mm512_loadu_ps(b + 32));
    __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(a + 48), _mm512_loadu_ps(b + 48));
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

__attribute__((target("avx512f,fma")))
static inline void axpy64_avx512(float* __restrict__ out, const float* __restrict__ v, float w) {
    __m512 vw = _mm512_set1_ps(w);
    _mm512_storeu_ps(out + 0,  _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + 0),  _mm512_loadu_ps(out + 0)));
    _mm512_storeu_ps(out + 16, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + 16), _mm512_loadu_ps(out + 16)));
    _mm512_storeu_ps(out + 32, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + 32), _mm512_loadu_ps(out + 32)));
    _mm512_storeu_ps(out + 48, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + 48), _mm512_loadu_ps(out + 48)));
}

// High-precision AVX-512F GeGLU-erf vector helper (Abramowitz-Stegun 7.1.26 + Cody-Waite exp + VSCALEFPS, max erf err < 5e-7)
__attribute__((target("avx512f,fma")))
static inline __m512 geglu_erf_vec16_avx512(__m512 x, __m512 gate) {
    const __m512 v_inv_sqrt2 = _mm512_set1_ps(0.7071067811865475244f);
    const __m512 v_half      = _mm512_set1_ps(0.5f);
    const __m512 v_one       = _mm512_set1_ps(1.0f);
    const __m512 v_p         = _mm512_set1_ps(0.3275911f);
    const __m512 v_a1        = _mm512_set1_ps(0.254829592f);
    const __m512 v_a2        = _mm512_set1_ps(-0.284496736f);
    const __m512 v_a3        = _mm512_set1_ps(1.421413741f);
    const __m512 v_a4        = _mm512_set1_ps(-1.453152027f);
    const __m512 v_a5        = _mm512_set1_ps(1.061405429f);
    const __m512 v_log2e     = _mm512_set1_ps(1.4426950408889634f);
    const __m512 v_ln2_hi    = _mm512_set1_ps(0.693359375f);
    const __m512 v_ln2_lo    = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 v_c2        = _mm512_set1_ps(0.5f);
    const __m512 v_c3        = _mm512_set1_ps(0.1666666716337204f);
    const __m512 v_c4        = _mm512_set1_ps(0.0416666679084301f);
    const __m512 v_c5        = _mm512_set1_ps(0.008333333767950535f);
    const __m512 v_c6        = _mm512_set1_ps(0.0013888889225199819f);
    const __m512 v_min_y     = _mm512_set1_ps(-80.0f);
    const __m512i v_sign_m   = _mm512_set1_epi32(0x80000000);
    const __m512i v_abs_m    = _mm512_set1_epi32(0x7FFFFFFF);

    __m512 z = _mm512_mul_ps(x, v_inv_sqrt2);
    __m512i zi = _mm512_castps_si512(z);
    __m512 sign = _mm512_castsi512_ps(_mm512_and_si512(zi, v_sign_m));
    __m512 az   = _mm512_castsi512_ps(_mm512_and_si512(zi, v_abs_m));

    __m512 t = _mm512_div_ps(v_one, _mm512_fmadd_ps(v_p, az, v_one));
    __m512 poly = _mm512_fmadd_ps(v_a5, t, v_a4);
    poly = _mm512_fmadd_ps(poly, t, v_a3);
    poly = _mm512_fmadd_ps(poly, t, v_a2);
    poly = _mm512_fmadd_ps(poly, t, v_a1);
    poly = _mm512_mul_ps(poly, t);

    __m512 y = _mm512_max_ps(_mm512_fnmadd_ps(az, az, _mm512_setzero_ps()), v_min_y);
    __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(y, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, v_ln2_hi, y);
    r = _mm512_fnmadd_ps(kf, v_ln2_lo, r);
    __m512 ep = _mm512_fmadd_ps(v_c6, r, v_c5);
    ep = _mm512_fmadd_ps(ep, r, v_c4);
    ep = _mm512_fmadd_ps(ep, r, v_c3);
    ep = _mm512_fmadd_ps(ep, r, v_c2);
    ep = _mm512_fmadd_ps(ep, r, v_one);
    ep = _mm512_fmadd_ps(ep, r, v_one);
    __m512 exp_neg_z2 = _mm512_scalef_ps(ep, kf);

    __m512 erf_abs = _mm512_fnmadd_ps(poly, exp_neg_z2, v_one);
    __m512 erf_z   = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(erf_abs), _mm512_castps_si512(sign)));
    __m512 g = _mm512_mul_ps(_mm512_mul_ps(v_half, x), _mm512_add_ps(v_one, erf_z));
    return _mm512_mul_ps(g, gate);
}

__attribute__((target("avx512f,fma")))
static inline void geglu_erf_row_avx512(const float* __restrict__ row, float* __restrict__ dst, int ff_dim) {
    int c = 0;
    for (; c + 15 < ff_dim; c += 16) {
        __m512 x = _mm512_loadu_ps(row + c);
        __m512 gate = _mm512_loadu_ps(row + ff_dim + c);
        _mm512_storeu_ps(dst + c, geglu_erf_vec16_avx512(x, gate));
    }
    for (; c < ff_dim; ++c) {
        float x = row[c];
        float g = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
        dst[c] = g * row[ff_dim + c];
    }
}

__attribute__((target("avx512f,fma")))
static inline void layernorm_row_avx512(const float* __restrict__ xr, const float* __restrict__ w, float* __restrict__ yr, int D, float eps) {
    __m512 vs = _mm512_setzero_ps();
    int d = 0;
    for (; d + 15 < D; d += 16) vs = _mm512_add_ps(vs, _mm512_loadu_ps(xr + d));
    float s1 = _mm512_reduce_add_ps(vs);
    for (; d < D; ++d) s1 += xr[d];
    float mean = s1 / (float)D;

    __m512 vm = _mm512_set1_ps(mean);
    __m512 vs2 = _mm512_setzero_ps();
    d = 0;
    for (; d + 15 < D; d += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(xr + d), vm);
        vs2 = _mm512_fmadd_ps(diff, diff, vs2);
    }
    float s2 = _mm512_reduce_add_ps(vs2);
    for (; d < D; ++d) { float v = xr[d] - mean; s2 += v * v; }
    float inv = 1.0f / std::sqrt(s2 / (float)D + eps);

    __m512 vi = _mm512_set1_ps(inv);
    d = 0;
    for (; d + 15 < D; d += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(xr + d), vm);
        _mm512_storeu_ps(yr + d, _mm512_mul_ps(_mm512_mul_ps(diff, vi), _mm512_loadu_ps(w + d)));
    }
    for (; d < D; ++d) yr[d] = (xr[d] - mean) * inv * w[d];
}

__attribute__((target("avx512f,f16c")))
static inline void fp16_row_to_f32_avx512(const uint16_t* __restrict__ src, float* __restrict__ dst, int D) {
    int d = 0;
    for (; d + 15 < D; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(src + d))));
    }
    for (; d < D; ++d) dst[d] = fp16_to_f32_scalar(src[d]);
}

__attribute__((target("avx512f,fma")))
static inline void rope64_head_avx512(
        const float* __restrict__ qp, const float* __restrict__ kp, const float* __restrict__ vp,
        const float* __restrict__ cs, const float* __restrict__ sn,
        float* __restrict__ qo, float* __restrict__ ko, float* __restrict__ vo) {
    for (int d = 0; d < 32; d += 16) {
        __m512 vc = _mm512_loadu_ps(cs + d);
        __m512 vs = _mm512_loadu_ps(sn + d);
        __m512 q0 = _mm512_loadu_ps(qp + d), q1 = _mm512_loadu_ps(qp + d + 32);
        __m512 k0 = _mm512_loadu_ps(kp + d), k1 = _mm512_loadu_ps(kp + d + 32);
        _mm512_storeu_ps(qo + d,      _mm512_fmsub_ps(q0, vc, _mm512_mul_ps(q1, vs)));
        _mm512_storeu_ps(qo + d + 32, _mm512_fmadd_ps(q1, vc, _mm512_mul_ps(q0, vs)));
        _mm512_storeu_ps(ko + d,      _mm512_fmsub_ps(k0, vc, _mm512_mul_ps(k1, vs)));
        _mm512_storeu_ps(ko + d + 32, _mm512_fmadd_ps(k1, vc, _mm512_mul_ps(k0, vs)));
        _mm512_storeu_ps(vo + d,      _mm512_loadu_ps(vp + d));
        _mm512_storeu_ps(vo + d + 32, _mm512_loadu_ps(vp + d + 32));
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum8_avx2_core(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static inline float dot64_avx2(const float* __restrict__ a, const float* __restrict__ b) {
    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a + 0),  _mm256_loadu_ps(b + 0));
    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8),  _mm256_loadu_ps(b + 8));
    __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16));
    __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 32), _mm256_loadu_ps(b + 32), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 40), _mm256_loadu_ps(b + 40), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 48), _mm256_loadu_ps(b + 48), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 56), _mm256_loadu_ps(b + 56), s3);
    return hsum8_avx2_core(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

__attribute__((target("avx2,fma")))
static inline void axpy64_avx2(float* __restrict__ out, const float* __restrict__ v, float w) {
    __m256 vw = _mm256_set1_ps(w);
    for (int d = 0; d < 64; d += 8) {
        _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
    }
}

__attribute__((target("avx2,fma")))
static inline __m256 geglu_erf_vec8_avx2(__m256 x, __m256 gate) {
    const __m256 v_inv_sqrt2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 v_half      = _mm256_set1_ps(0.5f);
    const __m256 v_one       = _mm256_set1_ps(1.0f);
    const __m256 v_p         = _mm256_set1_ps(0.3275911f);
    const __m256 v_a1        = _mm256_set1_ps(0.254829592f);
    const __m256 v_a2        = _mm256_set1_ps(-0.284496736f);
    const __m256 v_a3        = _mm256_set1_ps(1.421413741f);
    const __m256 v_a4        = _mm256_set1_ps(-1.453152027f);
    const __m256 v_a5        = _mm256_set1_ps(1.061405429f);
    const __m256 v_log2e     = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi    = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo    = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_c2        = _mm256_set1_ps(0.5f);
    const __m256 v_c3        = _mm256_set1_ps(0.1666666716337204f);
    const __m256 v_c4        = _mm256_set1_ps(0.0416666679084301f);
    const __m256 v_c5        = _mm256_set1_ps(0.008333333767950535f);
    const __m256 v_c6        = _mm256_set1_ps(0.0013888889225199819f);
    const __m256 v_min_y     = _mm256_set1_ps(-80.0f);
    const __m256i v_sign_m   = _mm256_set1_epi32(0x80000000);
    const __m256i v_abs_m    = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_bias     = _mm256_set1_epi32(127);

    __m256 z = _mm256_mul_ps(x, v_inv_sqrt2);
    __m256i zi = _mm256_castps_si256(z);
    __m256 sign = _mm256_castsi256_ps(_mm256_and_si256(zi, v_sign_m));
    __m256 az   = _mm256_castsi256_ps(_mm256_and_si256(zi, v_abs_m));

    __m256 t = _mm256_div_ps(v_one, _mm256_fmadd_ps(v_p, az, v_one));
    __m256 poly = _mm256_fmadd_ps(v_a5, t, v_a4);
    poly = _mm256_fmadd_ps(poly, t, v_a3);
    poly = _mm256_fmadd_ps(poly, t, v_a2);
    poly = _mm256_fmadd_ps(poly, t, v_a1);
    poly = _mm256_mul_ps(poly, t);

    __m256 y = _mm256_max_ps(_mm256_fnmadd_ps(az, az, _mm256_setzero_ps()), v_min_y);
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(y, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, v_ln2_hi, y);
    r = _mm256_fnmadd_ps(kf, v_ln2_lo, r);
    __m256 ep = _mm256_fmadd_ps(v_c6, r, v_c5);
    ep = _mm256_fmadd_ps(ep, r, v_c4);
    ep = _mm256_fmadd_ps(ep, r, v_c3);
    ep = _mm256_fmadd_ps(ep, r, v_c2);
    ep = _mm256_fmadd_ps(ep, r, v_one);
    ep = _mm256_fmadd_ps(ep, r, v_one);
    __m256i pow2k = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), v_bias), 23);
    __m256 exp_neg_z2 = _mm256_mul_ps(ep, _mm256_castsi256_ps(pow2k));

    __m256 erf_abs = _mm256_fnmadd_ps(poly, exp_neg_z2, v_one);
    __m256 erf_z   = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(erf_abs), _mm256_castps_si256(sign)));
    __m256 g = _mm256_mul_ps(_mm256_mul_ps(v_half, x), _mm256_add_ps(v_one, erf_z));
    return _mm256_mul_ps(g, gate);
}

__attribute__((target("avx2,fma")))
static inline void geglu_erf_row_avx2(const float* __restrict__ row, float* __restrict__ dst, int ff_dim) {
    int c = 0;
    for (; c + 7 < ff_dim; c += 8) {
        __m256 x = _mm256_loadu_ps(row + c);
        __m256 gate = _mm256_loadu_ps(row + ff_dim + c);
        _mm256_storeu_ps(dst + c, geglu_erf_vec8_avx2(x, gate));
    }
    for (; c < ff_dim; ++c) {
        float x = row[c];
        float g = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
        dst[c] = g * row[ff_dim + c];
    }
}

__attribute__((target("avx2,fma")))
static inline void layernorm_row_avx2(const float* __restrict__ xr, const float* __restrict__ w, float* __restrict__ yr, int D, float eps) {
    __m256 vs = _mm256_setzero_ps();
    int d = 0;
    for (; d + 7 < D; d += 8) vs = _mm256_add_ps(vs, _mm256_loadu_ps(xr + d));
    float s1 = hsum8_avx2_core(vs);
    for (; d < D; ++d) s1 += xr[d];
    float mean = s1 / (float)D;

    __m256 vm = _mm256_set1_ps(mean);
    __m256 vs2 = _mm256_setzero_ps();
    d = 0;
    for (; d + 7 < D; d += 8) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(xr + d), vm);
        vs2 = _mm256_fmadd_ps(diff, diff, vs2);
    }
    float s2 = hsum8_avx2_core(vs2);
    for (; d < D; ++d) { float v = xr[d] - mean; s2 += v * v; }
    float inv = 1.0f / std::sqrt(s2 / (float)D + eps);

    __m256 vi = _mm256_set1_ps(inv);
    d = 0;
    for (; d + 7 < D; d += 8) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(xr + d), vm);
        _mm256_storeu_ps(yr + d, _mm256_mul_ps(_mm256_mul_ps(diff, vi), _mm256_loadu_ps(w + d)));
    }
    for (; d < D; ++d) yr[d] = (xr[d] - mean) * inv * w[d];
}

__attribute__((target("avx2,f16c")))
static inline void fp16_row_to_f32_avx2(const uint16_t* __restrict__ src, float* __restrict__ dst, int D) {
    int d = 0;
    for (; d + 7 < D; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src + d))));
    }
    for (; d < D; ++d) dst[d] = fp16_to_f32_scalar(src[d]);
}

__attribute__((target("avx2,fma")))
static inline void rope64_head_avx2(
        const float* __restrict__ qp, const float* __restrict__ kp, const float* __restrict__ vp,
        const float* __restrict__ cs, const float* __restrict__ sn,
        float* __restrict__ qo, float* __restrict__ ko, float* __restrict__ vo) {
    for (int d = 0; d < 32; d += 8) {
        __m256 vc = _mm256_loadu_ps(cs + d);
        __m256 vs = _mm256_loadu_ps(sn + d);
        __m256 q0 = _mm256_loadu_ps(qp + d), q1 = _mm256_loadu_ps(qp + d + 32);
        __m256 k0 = _mm256_loadu_ps(kp + d), k1 = _mm256_loadu_ps(kp + d + 32);
        _mm256_storeu_ps(qo + d,      _mm256_fmsub_ps(q0, vc, _mm256_mul_ps(q1, vs)));
        _mm256_storeu_ps(qo + d + 32, _mm256_fmadd_ps(q1, vc, _mm256_mul_ps(q0, vs)));
        _mm256_storeu_ps(ko + d,      _mm256_fmsub_ps(k0, vc, _mm256_mul_ps(k1, vs)));
        _mm256_storeu_ps(ko + d + 32, _mm256_fmadd_ps(k1, vc, _mm256_mul_ps(k0, vs)));
        _mm256_storeu_ps(vo + d,      _mm256_loadu_ps(vp + d));
        _mm256_storeu_ps(vo + d + 32, _mm256_loadu_ps(vp + d + 32));
    }
}
#endif

// ============================================================================
// High-Throughput FP16-Weight Linear Kernels: Y[M, N] = beta*Y + X[M, K] @ W[N, K]^T
//   Key insight: tile 4 rows of W into L1D cache (4*K floats <= 48 KB) and
//   reuse across ALL M tokens -> reads 450 MiB ModernBERT weights ONLY ONCE!
// ============================================================================

#if IRD_CPU_X86
__attribute__((target("avx512f,f16c,fma")))
inline void linear_f16_rows_avx512(
        const float* __restrict__ X,     // [M, K]
        const uint16_t* __restrict__ W,  // [N, K] (row-major FP16)
        float* __restrict__ Y,           // [M, N]
        int M, int N, int K, int n_beg, int n_end, float beta) {
    // Process 4 output rows at a time; K is always a multiple of 64 (768 or 3072)
    // K_BLK=768 -> 4 * 768 * 4B = 12 KB fits cleanly in Zen 5 48 KB L1D and eliminates 3x horizontal reductions!
    constexpr int K_BLK = 768;
    alignas(64) float wf[4][K_BLK];

    int n = n_beg;
    for (; n + 3 < n_end; n += 4) {
        const uint16_t* w0 = W + (size_t)(n + 0) * K;
        const uint16_t* w1 = W + (size_t)(n + 1) * K;
        const uint16_t* w2 = W + (size_t)(n + 2) * K;
        const uint16_t* w3 = W + (size_t)(n + 3) * K;

        if (beta == 0.0f) {
            for (int m = 0; m < M; ++m) {
                float* ym = Y + (size_t)m * N + n;
                ym[0] = 0.0f; ym[1] = 0.0f; ym[2] = 0.0f; ym[3] = 0.0f;
            }
        } else if (beta != 1.0f) {
            for (int m = 0; m < M; ++m) {
                float* ym = Y + (size_t)m * N + n;
                ym[0] *= beta; ym[1] *= beta; ym[2] *= beta; ym[3] *= beta;
            }
        }

        for (int k0 = 0; k0 < K; k0 += K_BLK) {
            int k_len = std::min(K_BLK, K - k0);
            // Convert 4 weight strips F16 -> F32 ONCE into L1D cache
            for (int k = 0; k < k_len; k += 16) {
                _mm512_store_ps(&wf[0][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w0 + k0 + k))));
                _mm512_store_ps(&wf[1][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w1 + k0 + k))));
                _mm512_store_ps(&wf[2][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w2 + k0 + k))));
                _mm512_store_ps(&wf[3][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w3 + k0 + k))));
            }

            // Dot against 4 tokens simultaneously (16 ZMM accumulators out of 32!)
            int m = 0;
            for (; m + 3 < M; m += 4) {
                const float* x0 = X + (size_t)(m + 0) * K + k0;
                const float* x1 = X + (size_t)(m + 1) * K + k0;
                const float* x2 = X + (size_t)(m + 2) * K + k0;
                const float* x3 = X + (size_t)(m + 3) * K + k0;

                __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();

                for (int k = 0; k < k_len; k += 16) {
                    __m512 vw0 = _mm512_load_ps(&wf[0][k]);
                    __m512 vw1 = _mm512_load_ps(&wf[1][k]);
                    __m512 vw2 = _mm512_load_ps(&wf[2][k]);
                    __m512 vw3 = _mm512_load_ps(&wf[3][k]);

                    __m512 vx0 = _mm512_loadu_ps(x0 + k);
                    a00 = _mm512_fmadd_ps(vx0, vw0, a00);
                    a01 = _mm512_fmadd_ps(vx0, vw1, a01);
                    a02 = _mm512_fmadd_ps(vx0, vw2, a02);
                    a03 = _mm512_fmadd_ps(vx0, vw3, a03);

                    __m512 vx1 = _mm512_loadu_ps(x1 + k);
                    a10 = _mm512_fmadd_ps(vx1, vw0, a10);
                    a11 = _mm512_fmadd_ps(vx1, vw1, a11);
                    a12 = _mm512_fmadd_ps(vx1, vw2, a12);
                    a13 = _mm512_fmadd_ps(vx1, vw3, a13);

                    __m512 vx2 = _mm512_loadu_ps(x2 + k);
                    a20 = _mm512_fmadd_ps(vx2, vw0, a20);
                    a21 = _mm512_fmadd_ps(vx2, vw1, a21);
                    a22 = _mm512_fmadd_ps(vx2, vw2, a22);
                    a23 = _mm512_fmadd_ps(vx2, vw3, a23);

                    __m512 vx3 = _mm512_loadu_ps(x3 + k);
                    a30 = _mm512_fmadd_ps(vx3, vw0, a30);
                    a31 = _mm512_fmadd_ps(vx3, vw1, a31);
                    a32 = _mm512_fmadd_ps(vx3, vw2, a32);
                    a33 = _mm512_fmadd_ps(vx3, vw3, a33);
                }

                float* y0 = Y + (size_t)(m + 0) * N + n;
                float* y1 = Y + (size_t)(m + 1) * N + n;
                float* y2 = Y + (size_t)(m + 2) * N + n;
                float* y3 = Y + (size_t)(m + 3) * N + n;
                y0[0] += _mm512_reduce_add_ps(a00); y0[1] += _mm512_reduce_add_ps(a01);
                y0[2] += _mm512_reduce_add_ps(a02); y0[3] += _mm512_reduce_add_ps(a03);
                y1[0] += _mm512_reduce_add_ps(a10); y1[1] += _mm512_reduce_add_ps(a11);
                y1[2] += _mm512_reduce_add_ps(a12); y1[3] += _mm512_reduce_add_ps(a13);
                y2[0] += _mm512_reduce_add_ps(a20); y2[1] += _mm512_reduce_add_ps(a21);
                y2[2] += _mm512_reduce_add_ps(a22); y2[3] += _mm512_reduce_add_ps(a23);
                y3[0] += _mm512_reduce_add_ps(a30); y3[1] += _mm512_reduce_add_ps(a31);
                y3[2] += _mm512_reduce_add_ps(a32); y3[3] += _mm512_reduce_add_ps(a33);
            }
            for (; m < M; ++m) {
                const float* xm = X + (size_t)m * K + k0;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int k = 0; k < k_len; k += 16) {
                    __m512 vx = _mm512_loadu_ps(xm + k);
                    a0 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf[0][k]), a0);
                    a1 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf[1][k]), a1);
                    a2 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf[2][k]), a2);
                    a3 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf[3][k]), a3);
                }
                float* ym = Y + (size_t)m * N + n;
                ym[0] += _mm512_reduce_add_ps(a0); ym[1] += _mm512_reduce_add_ps(a1);
                ym[2] += _mm512_reduce_add_ps(a2); ym[3] += _mm512_reduce_add_ps(a3);
            }
        }
    }
    for (; n < n_end; ++n) {
        const uint16_t* wn = W + (size_t)n * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wn + k))), acc);
            }
            float s = _mm512_reduce_add_ps(acc);
            float& dst = Y[(size_t)m * N + n];
            dst = (beta == 0.0f) ? s : (dst * beta + s);
        }
    }
}

__attribute__((target("avx2,f16c,fma")))
static inline float hsum8_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,f16c,fma")))
inline void linear_f16_rows_avx2(
        const float* __restrict__ X,
        const uint16_t* __restrict__ W,
        float* __restrict__ Y,
        int M, int N, int K, int n_beg, int n_end, float beta) {
    constexpr int K_BLK = 768;
    alignas(32) float wf[4][K_BLK];
    int n = n_beg;
    for (; n + 3 < n_end; n += 4) {
        const uint16_t* w0 = W + (size_t)(n + 0) * K;
        const uint16_t* w1 = W + (size_t)(n + 1) * K;
        const uint16_t* w2 = W + (size_t)(n + 2) * K;
        const uint16_t* w3 = W + (size_t)(n + 3) * K;
        if (beta == 0.0f) {
            for (int m = 0; m < M; ++m) { float* ym = Y + (size_t)m * N + n; ym[0] = ym[1] = ym[2] = ym[3] = 0.0f; }
        } else if (beta != 1.0f) {
            for (int m = 0; m < M; ++m) { float* ym = Y + (size_t)m * N + n; ym[0] *= beta; ym[1] *= beta; ym[2] *= beta; ym[3] *= beta; }
        }
        for (int k0 = 0; k0 < K; k0 += K_BLK) {
            int k_len = std::min(K_BLK, K - k0);
            for (int k = 0; k < k_len; k += 8) {
                _mm256_store_ps(&wf[0][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w0 + k0 + k))));
                _mm256_store_ps(&wf[1][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w1 + k0 + k))));
                _mm256_store_ps(&wf[2][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w2 + k0 + k))));
                _mm256_store_ps(&wf[3][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w3 + k0 + k))));
            }
            // 2x4 token-row microkernel (8 YMM accumulators out of 16 -> halves weight loads from L1D!)
            int m = 0;
            for (; m + 1 < M; m += 2) {
                const float* x0 = X + (size_t)(m + 0) * K + k0;
                const float* x1 = X + (size_t)(m + 1) * K + k0;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                for (int k = 0; k < k_len; k += 8) {
                    __m256 vw0 = _mm256_load_ps(&wf[0][k]);
                    __m256 vw1 = _mm256_load_ps(&wf[1][k]);
                    __m256 vw2 = _mm256_load_ps(&wf[2][k]);
                    __m256 vw3 = _mm256_load_ps(&wf[3][k]);
                    __m256 vx0 = _mm256_loadu_ps(x0 + k);
                    a00 = _mm256_fmadd_ps(vx0, vw0, a00); a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                    a02 = _mm256_fmadd_ps(vx0, vw2, a02); a03 = _mm256_fmadd_ps(vx0, vw3, a03);
                    __m256 vx1 = _mm256_loadu_ps(x1 + k);
                    a10 = _mm256_fmadd_ps(vx1, vw0, a10); a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                    a12 = _mm256_fmadd_ps(vx1, vw2, a12); a13 = _mm256_fmadd_ps(vx1, vw3, a13);
                }
                float* y0 = Y + (size_t)(m + 0) * N + n;
                float* y1 = Y + (size_t)(m + 1) * N + n;
                y0[0] += hsum8_avx2(a00); y0[1] += hsum8_avx2(a01); y0[2] += hsum8_avx2(a02); y0[3] += hsum8_avx2(a03);
                y1[0] += hsum8_avx2(a10); y1[1] += hsum8_avx2(a11); y1[2] += hsum8_avx2(a12); y1[3] += hsum8_avx2(a13);
            }
            for (; m < M; ++m) {
                const float* xm = X + (size_t)m * K + k0;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                for (int k = 0; k < k_len; k += 8) {
                    __m256 vx = _mm256_loadu_ps(xm + k);
                    a0 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf[0][k]), a0);
                    a1 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf[1][k]), a1);
                    a2 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf[2][k]), a2);
                    a3 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf[3][k]), a3);
                }
                float* ym = Y + (size_t)m * N + n;
                ym[0] += hsum8_avx2(a0); ym[1] += hsum8_avx2(a1); ym[2] += hsum8_avx2(a2); ym[3] += hsum8_avx2(a3);
            }
        }
    }
    for (; n < n_end; ++n) {
        const uint16_t* wn = W + (size_t)n * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wn + k))), acc);
            }
            float s = hsum8_avx2(acc);
            float& dst = Y[(size_t)m * N + n];
            dst = (beta == 0.0f) ? s : (dst * beta + s);
        }
    }
}

__attribute__((target("avx512f,fma")))
static inline void wi_dot_4x4_avx512(
        const float (* __restrict__ wf)[768],
        const float* __restrict__ x0, const float* __restrict__ x1,
        const float* __restrict__ x2, const float* __restrict__ x3,
        int K, float out16[16]) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
    for (int k = 0; k < K; k += 16) {
        __m512 vw0 = _mm512_load_ps(&wf[0][k]);
        __m512 vw1 = _mm512_load_ps(&wf[1][k]);
        __m512 vw2 = _mm512_load_ps(&wf[2][k]);
        __m512 vw3 = _mm512_load_ps(&wf[3][k]);

        __m512 vx0 = _mm512_loadu_ps(x0 + k);
        a00 = _mm512_fmadd_ps(vx0, vw0, a00); a01 = _mm512_fmadd_ps(vx0, vw1, a01);
        a02 = _mm512_fmadd_ps(vx0, vw2, a02); a03 = _mm512_fmadd_ps(vx0, vw3, a03);

        __m512 vx1 = _mm512_loadu_ps(x1 + k);
        a10 = _mm512_fmadd_ps(vx1, vw0, a10); a11 = _mm512_fmadd_ps(vx1, vw1, a11);
        a12 = _mm512_fmadd_ps(vx1, vw2, a12); a13 = _mm512_fmadd_ps(vx1, vw3, a13);

        __m512 vx2 = _mm512_loadu_ps(x2 + k);
        a20 = _mm512_fmadd_ps(vx2, vw0, a20); a21 = _mm512_fmadd_ps(vx2, vw1, a21);
        a22 = _mm512_fmadd_ps(vx2, vw2, a22); a23 = _mm512_fmadd_ps(vx2, vw3, a23);

        __m512 vx3 = _mm512_loadu_ps(x3 + k);
        a30 = _mm512_fmadd_ps(vx3, vw0, a30); a31 = _mm512_fmadd_ps(vx3, vw1, a31);
        a32 = _mm512_fmadd_ps(vx3, vw2, a32); a33 = _mm512_fmadd_ps(vx3, vw3, a33);
    }
    out16[ 0] = _mm512_reduce_add_ps(a00); out16[ 1] = _mm512_reduce_add_ps(a01);
    out16[ 2] = _mm512_reduce_add_ps(a02); out16[ 3] = _mm512_reduce_add_ps(a03);
    out16[ 4] = _mm512_reduce_add_ps(a10); out16[ 5] = _mm512_reduce_add_ps(a11);
    out16[ 6] = _mm512_reduce_add_ps(a12); out16[ 7] = _mm512_reduce_add_ps(a13);
    out16[ 8] = _mm512_reduce_add_ps(a20); out16[ 9] = _mm512_reduce_add_ps(a21);
    out16[10] = _mm512_reduce_add_ps(a22); out16[11] = _mm512_reduce_add_ps(a23);
    out16[12] = _mm512_reduce_add_ps(a30); out16[13] = _mm512_reduce_add_ps(a31);
    out16[14] = _mm512_reduce_add_ps(a32); out16[15] = _mm512_reduce_add_ps(a33);
}

// Fused Wi [2*FF_DIM, K] + GeGLU-erf -> Y_act [M, FF_DIM] in AVX-512 registers!
// Eliminates [M, 6144] h_wi_ intermediate traffic AND 25 thread-pool barriers per forward pass!
// Requires K <= 768 and K % 16 == 0 (ModernBERT H_DIM = 768 -> fits completely in 24 KiB L1D!).
__attribute__((target("avx512f,f16c,fma")))
inline void linear_wi_geglu_f16_avx512(
        const float* __restrict__ X,     // [M, K]
        const uint16_t* __restrict__ W,  // [2*FF_DIM, K] FP16
        float* __restrict__ Y_act,       // [M, FF_DIM]
        int M, int FF_DIM, int K, int c_beg, int c_end) {
    constexpr int MAX_K = 768;
    alignas(64) float wf_in[4][MAX_K];
    alignas(64) float wf_gt[4][MAX_K];
    const uint16_t* W_gt = W + (size_t)FF_DIM * K;

    int c = c_beg;
    for (; c + 3 < c_end; c += 4) {
        const uint16_t* wi0 = W + (size_t)(c + 0) * K;
        const uint16_t* wi1 = W + (size_t)(c + 1) * K;
        const uint16_t* wi2 = W + (size_t)(c + 2) * K;
        const uint16_t* wi3 = W + (size_t)(c + 3) * K;
        const uint16_t* wg0 = W_gt + (size_t)(c + 0) * K;
        const uint16_t* wg1 = W_gt + (size_t)(c + 1) * K;
        const uint16_t* wg2 = W_gt + (size_t)(c + 2) * K;
        const uint16_t* wg3 = W_gt + (size_t)(c + 3) * K;
        for (int k = 0; k < K; k += 16) {
            _mm512_store_ps(&wf_in[0][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wi0 + k))));
            _mm512_store_ps(&wf_in[1][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wi1 + k))));
            _mm512_store_ps(&wf_in[2][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wi2 + k))));
            _mm512_store_ps(&wf_in[3][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wi3 + k))));
            _mm512_store_ps(&wf_gt[0][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wg0 + k))));
            _mm512_store_ps(&wf_gt[1][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wg1 + k))));
            _mm512_store_ps(&wf_gt[2][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wg2 + k))));
            _mm512_store_ps(&wf_gt[3][k], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wg3 + k))));
        }

        int m = 0;
        alignas(64) float in16[16], gt16[16], res16[16];
        for (; m + 3 < M; m += 4) {
            const float* x0 = X + (size_t)(m + 0) * K;
            const float* x1 = X + (size_t)(m + 1) * K;
            const float* x2 = X + (size_t)(m + 2) * K;
            const float* x3 = X + (size_t)(m + 3) * K;
            wi_dot_4x4_avx512(wf_in, x0, x1, x2, x3, K, in16);
            wi_dot_4x4_avx512(wf_gt, x0, x1, x2, x3, K, gt16);
            _mm512_store_ps(res16, geglu_erf_vec16_avx512(_mm512_load_ps(in16), _mm512_load_ps(gt16)));
            _mm_storeu_ps(Y_act + (size_t)(m + 0) * FF_DIM + c, _mm_load_ps(res16 + 0));
            _mm_storeu_ps(Y_act + (size_t)(m + 1) * FF_DIM + c, _mm_load_ps(res16 + 4));
            _mm_storeu_ps(Y_act + (size_t)(m + 2) * FF_DIM + c, _mm_load_ps(res16 + 8));
            _mm_storeu_ps(Y_act + (size_t)(m + 3) * FF_DIM + c, _mm_load_ps(res16 + 12));
        }
        if (m < M) {
            int rem = M - m; // 1..3
            std::memset(in16, 0, sizeof(in16));
            std::memset(gt16, 0, sizeof(gt16));
            for (int r = 0; r < rem; ++r) {
                const float* xm = X + (size_t)(m + r) * K;
                __m512 ai0 = _mm512_setzero_ps(), ai1 = _mm512_setzero_ps(), ai2 = _mm512_setzero_ps(), ai3 = _mm512_setzero_ps();
                __m512 ag0 = _mm512_setzero_ps(), ag1 = _mm512_setzero_ps(), ag2 = _mm512_setzero_ps(), ag3 = _mm512_setzero_ps();
                for (int k = 0; k < K; k += 16) {
                    __m512 vx = _mm512_loadu_ps(xm + k);
                    ai0 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_in[0][k]), ai0);
                    ai1 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_in[1][k]), ai1);
                    ai2 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_in[2][k]), ai2);
                    ai3 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_in[3][k]), ai3);
                    ag0 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_gt[0][k]), ag0);
                    ag1 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_gt[1][k]), ag1);
                    ag2 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_gt[2][k]), ag2);
                    ag3 = _mm512_fmadd_ps(vx, _mm512_load_ps(&wf_gt[3][k]), ag3);
                }
                in16[r * 4 + 0] = _mm512_reduce_add_ps(ai0); in16[r * 4 + 1] = _mm512_reduce_add_ps(ai1);
                in16[r * 4 + 2] = _mm512_reduce_add_ps(ai2); in16[r * 4 + 3] = _mm512_reduce_add_ps(ai3);
                gt16[r * 4 + 0] = _mm512_reduce_add_ps(ag0); gt16[r * 4 + 1] = _mm512_reduce_add_ps(ag1);
                gt16[r * 4 + 2] = _mm512_reduce_add_ps(ag2); gt16[r * 4 + 3] = _mm512_reduce_add_ps(ag3);
            }
            _mm512_store_ps(res16, geglu_erf_vec16_avx512(_mm512_load_ps(in16), _mm512_load_ps(gt16)));
            for (int r = 0; r < rem; ++r) {
                _mm_storeu_ps(Y_act + (size_t)(m + r) * FF_DIM + c, _mm_load_ps(res16 + r * 4));
            }
        }
    }
    for (; c < c_end; ++c) {
        const uint16_t* wi = W + (size_t)c * K;
        const uint16_t* wg = W_gt + (size_t)c * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            __m512 ai = _mm512_setzero_ps(), ag = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                __m512 vx = _mm512_loadu_ps(xm + k);
                ai = _mm512_fmadd_ps(vx, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wi + k))), ai);
                ag = _mm512_fmadd_ps(vx, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(wg + k))), ag);
            }
            float xv = _mm512_reduce_add_ps(ai);
            float gv = _mm512_reduce_add_ps(ag);
            Y_act[(size_t)m * FF_DIM + c] = 0.5f * xv * (1.0f + std::erff(xv * 0.7071067811865475244f)) * gv;
        }
    }
}

__attribute__((target("avx2,fma")))
static inline void wi_dot_2x4_avx2(
        const float (* __restrict__ wf)[768],
        const float* __restrict__ x0, const float* __restrict__ x1,
        int K, float out8[8]) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 8) {
        __m256 vw0 = _mm256_load_ps(&wf[0][k]);
        __m256 vw1 = _mm256_load_ps(&wf[1][k]);
        __m256 vw2 = _mm256_load_ps(&wf[2][k]);
        __m256 vw3 = _mm256_load_ps(&wf[3][k]);
        __m256 vx0 = _mm256_loadu_ps(x0 + k);
        a00 = _mm256_fmadd_ps(vx0, vw0, a00); a01 = _mm256_fmadd_ps(vx0, vw1, a01);
        a02 = _mm256_fmadd_ps(vx0, vw2, a02); a03 = _mm256_fmadd_ps(vx0, vw3, a03);
        __m256 vx1 = _mm256_loadu_ps(x1 + k);
        a10 = _mm256_fmadd_ps(vx1, vw0, a10); a11 = _mm256_fmadd_ps(vx1, vw1, a11);
        a12 = _mm256_fmadd_ps(vx1, vw2, a12); a13 = _mm256_fmadd_ps(vx1, vw3, a13);
    }
    out8[0] = hsum8_avx2(a00); out8[1] = hsum8_avx2(a01); out8[2] = hsum8_avx2(a02); out8[3] = hsum8_avx2(a03);
    out8[4] = hsum8_avx2(a10); out8[5] = hsum8_avx2(a11); out8[6] = hsum8_avx2(a12); out8[7] = hsum8_avx2(a13);
}

__attribute__((target("avx2,f16c,fma")))
inline void linear_wi_geglu_f16_avx2(
        const float* __restrict__ X,
        const uint16_t* __restrict__ W,
        float* __restrict__ Y_act,
        int M, int FF_DIM, int K, int c_beg, int c_end) {
    constexpr int MAX_K = 768;
    alignas(32) float wf_in[4][MAX_K];
    alignas(32) float wf_gt[4][MAX_K];
    const uint16_t* W_gt = W + (size_t)FF_DIM * K;

    int c = c_beg;
    for (; c + 3 < c_end; c += 4) {
        const uint16_t* wi0 = W + (size_t)(c + 0) * K;
        const uint16_t* wi1 = W + (size_t)(c + 1) * K;
        const uint16_t* wi2 = W + (size_t)(c + 2) * K;
        const uint16_t* wi3 = W + (size_t)(c + 3) * K;
        const uint16_t* wg0 = W_gt + (size_t)(c + 0) * K;
        const uint16_t* wg1 = W_gt + (size_t)(c + 1) * K;
        const uint16_t* wg2 = W_gt + (size_t)(c + 2) * K;
        const uint16_t* wg3 = W_gt + (size_t)(c + 3) * K;
        for (int k = 0; k < K; k += 8) {
            _mm256_store_ps(&wf_in[0][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wi0 + k))));
            _mm256_store_ps(&wf_in[1][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wi1 + k))));
            _mm256_store_ps(&wf_in[2][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wi2 + k))));
            _mm256_store_ps(&wf_in[3][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wi3 + k))));
            _mm256_store_ps(&wf_gt[0][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wg0 + k))));
            _mm256_store_ps(&wf_gt[1][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wg1 + k))));
            _mm256_store_ps(&wf_gt[2][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wg2 + k))));
            _mm256_store_ps(&wf_gt[3][k], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wg3 + k))));
        }

        int m = 0;
        alignas(32) float in8[8], gt8[8], res8[8];
        for (; m + 1 < M; m += 2) {
            const float* x0 = X + (size_t)(m + 0) * K;
            const float* x1 = X + (size_t)(m + 1) * K;
            wi_dot_2x4_avx2(wf_in, x0, x1, K, in8);
            wi_dot_2x4_avx2(wf_gt, x0, x1, K, gt8);
            _mm256_store_ps(res8, geglu_erf_vec8_avx2(_mm256_load_ps(in8), _mm256_load_ps(gt8)));
            _mm_storeu_ps(Y_act + (size_t)(m + 0) * FF_DIM + c, _mm_load_ps(res8 + 0));
            _mm_storeu_ps(Y_act + (size_t)(m + 1) * FF_DIM + c, _mm_load_ps(res8 + 4));
        }
        if (m < M) {
            const float* xm = X + (size_t)m * K;
            std::memset(in8, 0, sizeof(in8));
            std::memset(gt8, 0, sizeof(gt8));
            __m256 ai0 = _mm256_setzero_ps(), ai1 = _mm256_setzero_ps(), ai2 = _mm256_setzero_ps(), ai3 = _mm256_setzero_ps();
            __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps(), ag2 = _mm256_setzero_ps(), ag3 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 vx = _mm256_loadu_ps(xm + k);
                ai0 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_in[0][k]), ai0);
                ai1 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_in[1][k]), ai1);
                ai2 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_in[2][k]), ai2);
                ai3 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_in[3][k]), ai3);
                ag0 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_gt[0][k]), ag0);
                ag1 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_gt[1][k]), ag1);
                ag2 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_gt[2][k]), ag2);
                ag3 = _mm256_fmadd_ps(vx, _mm256_load_ps(&wf_gt[3][k]), ag3);
            }
            in8[0] = hsum8_avx2(ai0); in8[1] = hsum8_avx2(ai1); in8[2] = hsum8_avx2(ai2); in8[3] = hsum8_avx2(ai3);
            gt8[0] = hsum8_avx2(ag0); gt8[1] = hsum8_avx2(ag1); gt8[2] = hsum8_avx2(ag2); gt8[3] = hsum8_avx2(ag3);
            _mm256_store_ps(res8, geglu_erf_vec8_avx2(_mm256_load_ps(in8), _mm256_load_ps(gt8)));
            _mm_storeu_ps(Y_act + (size_t)m * FF_DIM + c, _mm_load_ps(res8 + 0));
        }
    }
    for (; c < c_end; ++c) {
        const uint16_t* wi = W + (size_t)c * K;
        const uint16_t* wg = W_gt + (size_t)c * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            __m256 ai = _mm256_setzero_ps(), ag = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 vx = _mm256_loadu_ps(xm + k);
                ai = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wi + k))), ai);
                ag = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(wg + k))), ag);
            }
            float xv = hsum8_avx2(ai);
            float gv = hsum8_avx2(ag);
            Y_act[(size_t)m * FF_DIM + c] = 0.5f * xv * (1.0f + std::erff(xv * 0.7071067811865475244f)) * gv;
        }
    }
}
#endif

inline void linear_wi_geglu_f16_scalar(
        const float* __restrict__ X,
        const uint16_t* __restrict__ W,
        float* __restrict__ Y_act,
        int M, int FF_DIM, int K, int c_beg, int c_end) {
    constexpr float INV_SQRT2 = 0.7071067811865475244f;
    const uint16_t* W_gt = W + (size_t)FF_DIM * K;
    for (int c = c_beg; c < c_end; ++c) {
        const uint16_t* wi = W + (size_t)c * K;
        const uint16_t* wg = W_gt + (size_t)c * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            float si = 0.0f, sg = 0.0f;
            for (int k = 0; k < K; ++k) {
                si += xm[k] * fp16_to_f32_scalar(wi[k]);
                sg += xm[k] * fp16_to_f32_scalar(wg[k]);
            }
            Y_act[(size_t)m * FF_DIM + c] = 0.5f * si * (1.0f + std::erff(si * INV_SQRT2)) * sg;
        }
    }
}

inline void linear_wi_geglu_f32_scalar(
        const float* __restrict__ X,
        const float* __restrict__ W,
        float* __restrict__ Y_act,
        int M, int FF_DIM, int K, int c_beg, int c_end) {
    constexpr float INV_SQRT2 = 0.7071067811865475244f;
    const float* W_gt = W + (size_t)FF_DIM * K;
    for (int c = c_beg; c < c_end; ++c) {
        const float* wi = W + (size_t)c * K;
        const float* wg = W_gt + (size_t)c * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            float si = 0.0f, sg = 0.0f;
            for (int k = 0; k < K; ++k) {
                si += xm[k] * wi[k];
                sg += xm[k] * wg[k];
            }
            Y_act[(size_t)m * FF_DIM + c] = 0.5f * si * (1.0f + std::erff(si * INV_SQRT2)) * sg;
        }
    }
}

inline void linear_f16_rows_scalar(
        const float* __restrict__ X,
        const uint16_t* __restrict__ W,
        float* __restrict__ Y,
        int M, int N, int K, int n_beg, int n_end, float beta) {
    for (int n = n_beg; n < n_end; ++n) {
        const uint16_t* wn = W + (size_t)n * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += xm[k] * fp16_to_f32_scalar(wn[k]);
            float& dst = Y[(size_t)m * N + n];
            dst = (beta == 0.0f) ? s : (dst * beta + s);
        }
    }
}

inline void linear_f32_rows_scalar(
        const float* __restrict__ X,
        const float* __restrict__ W,
        float* __restrict__ Y,
        int M, int N, int K, int n_beg, int n_end, float beta) {
    for (int n = n_beg; n < n_end; ++n) {
        const float* wn = W + (size_t)n * K;
        for (int m = 0; m < M; ++m) {
            const float* xm = X + (size_t)m * K;
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += xm[k] * wn[k];
            float& dst = Y[(size_t)m * N + n];
            dst = (beta == 0.0f) ? s : (dst * beta + s);
        }
    }
}

// ============================================================================
// CpuModernBertEngine: Executes ModernBertRunner on Host RAM via AVX-512/AVX2
// ============================================================================
class CpuModernBertEngine {
public:
    void init(int cpu_threads = 0) {
        std::lock_guard<std::mutex> lk(forward_mtx_);
        isa_ = detect_isa();
        pool_.init(cpu_threads);
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(forward_mtx_);
        pool_.shutdown();
    }

    int thread_count() const { return pool_.size(); }

    const char* isa_name() const {
        std::lock_guard<std::mutex> lk(forward_mtx_);
        if (isa_ == IsaLevel::Avx512) return "AVX-512+F16C";
        if (isa_ == IsaLevel::Avx2)   return "AVX2+F16C";
        return "Scalar";
    }

    void linear_parallel(
            const float* X, const GpuTensor& W, float* Y,
            int M, int N, int K, float beta = 0.0f) {
        int n_blocks = (N + 3) / 4;
        IsaLevel cur_isa = isa_;
        pool_.parallel_for(n_blocks, [&](int, int b0, int b1) {
            int n0 = b0 * 4;
            int n1 = std::min(N, b1 * 4);
            if (n0 >= n1) return;
            if (W.is_f16()) {
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(W.ptr);
#if IRD_CPU_X86
                if (cur_isa == IsaLevel::Avx512 && (K & 15) == 0) {
                    linear_f16_rows_avx512(X, wp, Y, M, N, K, n0, n1, beta);
                    return;
                }
                if (cur_isa == IsaLevel::Avx2 && (K & 7) == 0) {
                    linear_f16_rows_avx2(X, wp, Y, M, N, K, n0, n1, beta);
                    return;
                }
#endif
                linear_f16_rows_scalar(X, wp, Y, M, N, K, n0, n1, beta);
            } else {
                linear_f32_rows_scalar(X, W.f32(), Y, M, N, K, n0, n1, beta);
            }
        });
    }

    void linear_wi_geglu_parallel(
            const float* X, const GpuTensor& Wi, float* Y_act,
            int M, int FF_DIM, int K) {
        int c_blocks = (FF_DIM + 3) / 4;
        IsaLevel cur_isa = isa_;
        pool_.parallel_for(c_blocks, [&](int, int b0, int b1) {
            int c0 = b0 * 4;
            int c1 = std::min(FF_DIM, b1 * 4);
            if (c0 >= c1) return;
            if (Wi.is_f16()) {
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(Wi.ptr);
#if IRD_CPU_X86
                if (cur_isa == IsaLevel::Avx512 && K <= 768 && (K & 15) == 0) {
                    linear_wi_geglu_f16_avx512(X, wp, Y_act, M, FF_DIM, K, c0, c1);
                    return;
                }
                if (cur_isa == IsaLevel::Avx2 && K <= 768 && (K & 7) == 0) {
                    linear_wi_geglu_f16_avx2(X, wp, Y_act, M, FF_DIM, K, c0, c1);
                    return;
                }
#endif
                linear_wi_geglu_f16_scalar(X, wp, Y_act, M, FF_DIM, K, c0, c1);
            } else {
                linear_wi_geglu_f32_scalar(X, Wi.f32(), Y_act, M, FF_DIM, K, c0, c1);
            }
        });
    }

    void layernorm_nobias(const float* x, const float* w, float* out, int rows, int D, float eps) {
        IsaLevel cur_isa = isa_;
        auto run_rows = [&](int, int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* xr = x + (size_t)r * D;
                float* yr = out + (size_t)r * D;
#if IRD_CPU_X86
                if (cur_isa == IsaLevel::Avx512) { layernorm_row_avx512(xr, w, yr, D, eps); continue; }
                if (cur_isa == IsaLevel::Avx2)   { layernorm_row_avx2(xr, w, yr, D, eps);   continue; }
#endif
                double s1 = 0.0;
                for (int d = 0; d < D; ++d) s1 += xr[d];
                float mean = (float)(s1 / (double)D);
                double s2 = 0.0;
                for (int d = 0; d < D; ++d) { double v = xr[d] - mean; s2 += v * v; }
                float inv = 1.0f / std::sqrt((float)(s2 / (double)D) + eps);
                for (int d = 0; d < D; ++d) yr[d] = (xr[d] - mean) * inv * w[d];
            }
        };
        if (rows >= 4) pool_.parallel_for(rows, run_rows);
        else run_rows(0, 0, rows);
    }

    // Run ModernBERT on 1 or 2 packed independent sequences (reads 450 MiB weights ONLY ONCE!)
    // seq_lens: {S0} or {S0, S1}, ids_cat: length S_tot = sum(seq_lens), mask_cat: length S_tot
    void forward_packed(
            const ModernBertRunner& mb,
            const std::vector<int32_t>& ids_cat,
            const std::vector<uint8_t>& mask_cat,
            const std::vector<int>& seq_lens,
            std::vector<float>& out_cat) {
        std::lock_guard<std::mutex> fwd_lk(forward_mtx_);
        const IsaLevel isa = isa_;
        constexpr int H_DIM = ModernBertRunner::H_DIM;
        constexpr int FF_DIM = ModernBertRunner::FF_DIM;
        constexpr int HEADS = 12;
        constexpr int HD = 64;
        constexpr float EPS = ModernBertRunner::NORM_EPS;

        int M = (int)ids_cat.size();
        out_cat.resize((size_t)M * H_DIM);
        if (M <= 0) return;
        if ((int)mask_cat.size() != M)
            throw std::runtime_error("CpuModernBertEngine: ids/mask size mismatch");
        int sum_sl = 0;
        for (int sl : seq_lens) {
            if (sl < 0 || sl > M - sum_sl)
                throw std::runtime_error("CpuModernBertEngine: invalid/overflowing sequence length");
            sum_sl += sl;
        }
        if (sum_sl != M)
            throw std::runtime_error("CpuModernBertEngine: seq_lens sum != ids size");

        // Validate host placement, non-null ptr, dtypes, and exact shapes before inference
        auto chk_norm = [](const GpuTensor* g, const char* lbl) {
            if (!g || !g->ptr || !g->is_host || g->dtype != RIRD_DTYPE_F32 ||
                g->ndim != 1 || (int)g->dims[0] != H_DIM)
                throw std::runtime_error(std::string("CpuModernBertEngine: invalid host FP32 norm: ") + lbl);
        };
        auto chk_mat = [](const GpuTensor* g, int rows, int cols, const char* lbl) {
            if (!g || !g->ptr || !g->is_host || (!g->is_f16() && g->dtype != RIRD_DTYPE_F32) ||
                g->ndim != 2 || (int)g->dims[0] != rows || (int)g->dims[1] != cols)
                throw std::runtime_error(std::string("CpuModernBertEngine: invalid host matrix: ") + lbl);
        };
        if (!mb.tok_emb || !mb.tok_emb->ptr || !mb.tok_emb->is_host ||
            (!mb.tok_emb->is_f16() && mb.tok_emb->dtype != RIRD_DTYPE_F32) ||
            mb.tok_emb->ndim != 2 || (int)mb.tok_emb->dims[1] != H_DIM)
            throw std::runtime_error("CpuModernBertEngine: invalid host tok_emb");
        chk_norm(mb.emb_norm, "emb_norm");
        chk_norm(mb.final_norm, "final_norm");
        for (int li = 0; li < ModernBertRunner::N_LAYERS; ++li) {
            const auto& L = mb.layers[li];
            if (L.attn_norm) chk_norm(L.attn_norm, "attn_norm");
            chk_norm(L.mlp_norm, "mlp_norm");
            chk_mat(L.Wqkv, 3 * H_DIM, H_DIM, "Wqkv");
            chk_mat(L.Wo, H_DIM, H_DIM, "Wo");
            chk_mat(L.Wi, 2 * FF_DIM, H_DIM, "Wi");
            chk_mat(L.mlp_Wo, H_DIM, FF_DIM, "mlp_Wo");
        }

        int vocab_sz = (int)mb.tok_emb->dims[0];
        for (int r = 0; r < M; ++r) {
            if (ids_cat[r] < 0 || ids_cat[r] >= vocab_sz)
                throw std::runtime_error("CpuModernBertEngine: token ID out of vocab range");
        }

        // Reusable scratch buffers (no h_wi_ needed: Wi + GeGLU-erf is fused in SIMD registers!)
        h_norm_.resize((size_t)M * H_DIM);
        h_qkv_.resize((size_t)M * 3 * H_DIM);
        h_Q_.resize((size_t)M * H_DIM);
        h_K_.resize((size_t)M * H_DIM);
        h_V_.resize((size_t)M * H_DIM);
        h_act_.resize((size_t)M * FF_DIM);

        // 1. Parallel + SIMD Embedding lookup + emb_norm
        if (mb.tok_emb->is_f16()) {
            const uint16_t* tbl = reinterpret_cast<const uint16_t*>(mb.tok_emb->ptr);
            pool_.parallel_for(M, [&](int, int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const uint16_t* src = tbl + (size_t)ids_cat[r] * H_DIM;
                    float* dst = h_norm_.data() + (size_t)r * H_DIM;
#if IRD_CPU_X86
                    if (isa == IsaLevel::Avx512) { fp16_row_to_f32_avx512(src, dst, H_DIM); continue; }
                    if (isa == IsaLevel::Avx2)   { fp16_row_to_f32_avx2(src, dst, H_DIM);   continue; }
#endif
                    for (int d = 0; d < H_DIM; ++d) dst[d] = fp16_to_f32_scalar(src[d]);
                }
            });
        } else {
            const float* tbl = mb.tok_emb->f32();
            for (int r = 0; r < M; ++r) {
                std::memcpy(h_norm_.data() + (size_t)r * H_DIM, tbl + (size_t)ids_cat[r] * H_DIM, H_DIM * sizeof(float));
            }
        }
        layernorm_nobias(h_norm_.data(), mb.emb_norm->f32(), out_cat.data(), M, H_DIM, EPS);

        // Grow-only cached RoPE sin/cos tables (zero per-request recomputation!)
        int max_S = 0;
        for (int sl : seq_lens) max_S = std::max(max_S, sl);
        if (max_S > rope_cached_S_) {
            cos_full_.resize((size_t)max_S * 32);
            sin_full_.resize((size_t)max_S * 32);
            cos_loc_.resize((size_t)max_S * 32);
            sin_loc_.resize((size_t)max_S * 32);
            for (int d = 0; d < 32; ++d) {
                float inv_f = 1.0f / std::pow(160000.0f, (float)(d * 2) / 64.0f);
                float inv_l = 1.0f / std::pow(10000.0f,  (float)(d * 2) / 64.0f);
                for (int s = 0; s < max_S; ++s) {
                    float af = (float)s * inv_f;
                    float al = (float)s * inv_l;
                    cos_full_[(size_t)s * 32 + d] = std::cos(af);
                    sin_full_[(size_t)s * 32 + d] = std::sin(af);
                    cos_loc_[(size_t)s * 32 + d]  = std::cos(al);
                    sin_loc_[(size_t)s * 32 + d]  = std::sin(al);
                }
            }
            rope_cached_S_ = max_S;
        }

        // Reusable per-worker attention score buffers (0 heap allocations inside layer loop!)
        if ((int)worker_scores_.size() < pool_.size()) {
            worker_scores_.resize((size_t)pool_.size());
        }
        for (auto& ws : worker_scores_) {
            if ((int)ws.size() < max_S) ws.resize((size_t)max_S);
        }

        // Sequence start offsets in packed batch
        std::vector<int> seq_offs(seq_lens.size(), 0);
        for (size_t si = 1; si < seq_lens.size(); ++si) seq_offs[si] = seq_offs[si - 1] + seq_lens[si - 1];

        // 2. 25 ModernBERT layers
        for (int li = 0; li < ModernBertRunner::N_LAYERS; ++li) {
            const auto& L = mb.layers[li];
            const float* attn_in = out_cat.data();
            if (L.attn_norm) {
                layernorm_nobias(out_cat.data(), L.attn_norm->f32(), h_norm_.data(), M, H_DIM, EPS);
                attn_in = h_norm_.data();
            }

            // QKV projection (packed across all sequences!)
            linear_parallel(attn_in, *L.Wqkv, h_qkv_.data(), M, 3 * H_DIM, H_DIM, 0.0f);

            // Split QKV + RoPE per sequence, then bidirectional (global or sliding-window) attention
            const float* ctab = L.is_full ? cos_full_.data() : cos_loc_.data();
            const float* stab = L.is_full ? sin_full_.data() : sin_loc_.data();
            int win = L.is_full ? 0 : ModernBertRunner::LOCAL_HALF;

            for (size_t si = 0; si < seq_lens.size(); ++si) {
                int off = seq_offs[si];
                int S   = seq_lens[si];
                // Parallel + SIMD QKV split & RoPE across sequence tokens
                pool_.parallel_for(S, [&](int, int s0, int s1) {
                    for (int s = s0; s < s1; ++s) {
                        const float* base = h_qkv_.data() + (size_t)(off + s) * 2304;
                        const float* cs = ctab + (size_t)s * 32;
                        const float* sn = stab + (size_t)s * 32;
                        for (int h = 0; h < HEADS; ++h) {
                            const float* qp = base + 0    + h * HD;
                            const float* kp = base + 768  + h * HD;
                            const float* vp = base + 1536 + h * HD;
                            float* qo = h_Q_.data() + ((size_t)(off + s) * HEADS + h) * HD;
                            float* ko = h_K_.data() + ((size_t)(off + s) * HEADS + h) * HD;
                            float* vo = h_V_.data() + ((size_t)(off + s) * HEADS + h) * HD;
#if IRD_CPU_X86
                            if (isa == IsaLevel::Avx512) { rope64_head_avx512(qp, kp, vp, cs, sn, qo, ko, vo); continue; }
                            if (isa == IsaLevel::Avx2)   { rope64_head_avx2(qp, kp, vp, cs, sn, qo, ko, vo);   continue; }
#endif
                            for (int d = 0; d < 32; ++d) {
                                float q0 = qp[d], q1 = qp[d + 32];
                                float k0 = kp[d], k1 = kp[d + 32];
                                qo[d]      = q0 * cs[d] - q1 * sn[d];
                                qo[d + 32] = q1 * cs[d] + q0 * sn[d];
                                ko[d]      = k0 * cs[d] - k1 * sn[d];
                                ko[d + 32] = k1 * cs[d] + k0 * sn[d];
                                vo[d]      = vp[d];
                                vo[d + 32] = vp[d + 32];
                            }
                        }
                    }
                });
                // Attention parallelized over heads (12 heads, AVX-512 + AVX2 vectorized!)
                pool_.parallel_for(HEADS, [&](int tid, int h0, int h1) {
                    float* scores = worker_scores_[(size_t)tid].data();
                    for (int h = h0; h < h1; ++h) {
                        for (int qi = 0; qi < S; ++qi) {
                            const float* qv = h_Q_.data() + ((size_t)(off + qi) * HEADS + h) * HD;
                            int j0 = (win > 0) ? std::max(0, qi - win) : 0;
                            int j1 = (win > 0) ? std::min(S, qi + win + 1) : S;
                            float mx = -1e30f;
                            for (int kj = j0; kj < j1; ++kj) {
                                if (!mask_cat[off + kj]) { scores[kj] = -1e30f; continue; }
                                const float* kv = h_K_.data() + ((size_t)(off + kj) * HEADS + h) * HD;
                                float dot = 0.0f;
#if IRD_CPU_X86
                                if (isa == IsaLevel::Avx512) {
                                    dot = dot64_avx512(qv, kv);
                                } else if (isa == IsaLevel::Avx2) {
                                    dot = dot64_avx2(qv, kv);
                                } else
#endif
                                {
                                    for (int d = 0; d < HD; ++d) dot += qv[d] * kv[d];
                                }
                                dot *= 0.125f; // 1/sqrt(64)
                                scores[kj] = dot;
                                if (dot > mx) mx = dot;
                            }
                            float sum = 0.0f;
                            for (int kj = j0; kj < j1; ++kj) {
                                float w = (scores[kj] > -1e20f) ? std::exp(scores[kj] - mx) : 0.0f;
                                scores[kj] = w;
                                sum += w;
                            }
                            float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                            float* ao = h_norm_.data() + ((size_t)(off + qi) * HEADS + h) * HD;
                            std::memset(ao, 0, HD * sizeof(float));
                            for (int kj = j0; kj < j1; ++kj) {
                                float w = scores[kj] * inv;
                                if (w == 0.0f) continue;
                                const float* vv = h_V_.data() + ((size_t)(off + kj) * HEADS + h) * HD;
#if IRD_CPU_X86
                                if (isa == IsaLevel::Avx512) {
                                    axpy64_avx512(ao, vv, w);
                                } else if (isa == IsaLevel::Avx2) {
                                    axpy64_avx2(ao, vv, w);
                                } else
#endif
                                {
                                    for (int d = 0; d < HD; ++d) ao[d] += w * vv[d];
                                }
                            }
                        }
                    }
                });
            }

            // Output proj + residual: out_cat += h_norm_ @ Wo^T
            linear_parallel(h_norm_.data(), *L.Wo, out_cat.data(), M, H_DIM, H_DIM, 1.0f);

            // MLP: LayerNorm -> Fused Wi (768 -> 6144) + GeGLU-erf (in SIMD registers, 0 h_wi_ traffic, -25 barriers!) -> Wo (3072 -> 768) + residual
            layernorm_nobias(out_cat.data(), L.mlp_norm->f32(), h_norm_.data(), M, H_DIM, EPS);
            linear_wi_geglu_parallel(h_norm_.data(), *L.Wi, h_act_.data(), M, FF_DIM, H_DIM);

            linear_parallel(h_act_.data(), *L.mlp_Wo, out_cat.data(), M, H_DIM, FF_DIM, 1.0f);
        }

        // 3. Final LayerNorm + mask zeroing
        layernorm_nobias(out_cat.data(), mb.final_norm->f32(), h_norm_.data(), M, H_DIM, EPS);
        std::memcpy(out_cat.data(), h_norm_.data(), (size_t)M * H_DIM * sizeof(float));
        for (int r = 0; r < M; ++r) {
            if (!mask_cat[r]) {
                std::memset(out_cat.data() + (size_t)r * H_DIM, 0, H_DIM * sizeof(float));
            }
        }
    }

private:
    mutable std::mutex forward_mtx_;
    IsaLevel isa_ = IsaLevel::Scalar;
    ThreadPool pool_;
    std::vector<float> h_norm_, h_qkv_, h_Q_, h_K_, h_V_, h_act_;
    std::vector<float> cos_full_, sin_full_, cos_loc_, sin_loc_;
    int rope_cached_S_ = 0;
    std::vector<std::vector<float>> worker_scores_;
};

} // namespace ird_cpu
