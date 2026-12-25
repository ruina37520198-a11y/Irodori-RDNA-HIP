#pragma once

// ============================================================================
// v2.2 Universal Multi-ISA Pure-CPU Runtime Dispatch & Lock-Free ThreadPool
//   - ZERO AVX/AVX2/AVX-512 intrinsics in this header (strictly x86-64 baseline!)
//   - 5-Tier Runtime CPUID + OS XCR0 Dispatch (zero illegal instructions on ANY x86-64 CPU):
//       1. AVX512_FULL  : Zen 4/5 (Ryzen 7000-9000), Intel Sapphire/Granite Rapids
//                         (AVX-512F+BW+VL+DQ+BF16+VNNI) -> 100% Zen 5 peak!
//       2. AVX512_VNNI  : Intel 10th/11th Gen Ice/Tiger/Rocket Lake
//                         (AVX-512F+BW+VL+DQ+VNNI, F32-upcast BF16)
//       3. AVX2_VNNI    : Intel 12th/13th/14th Gen Alder/Raptor Lake & Core Ultra 100/200S
//                         (AVX2+FMA+F16C + VEX 256-bit vpdpbusd)
//       4. AVX2_FMA     : Ryzen 1000-5000 (Zen 1-3), Intel 4th-10th Gen Haswell-Comet Lake
//                         (AVX2+FMA + bit-exact saturation-free W8A8 vpmaddubsw)
//       5. SCALAR       : Portable x86-64 SSE2 fallback (ancient CPUs / restricted VMs)
//   - Lock-Free Spin-Then-Park ThreadPool with seq_cst slow-path barriers (zero lost wakeups!)
//   - Physical Core & Intel Hybrid P-Core auto-detection via GetLogicalProcessorInformationEx
// ============================================================================

#include "ird_cpu_format.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
  #include <emmintrin.h> // SSE2 _mm_pause() only (guaranteed on 100% of x86-64 CPUs!)
  #ifdef _MSC_VER
    #include <intrin.h>
  #else
    #include <cpuid.h>
  #endif
  #define IRD_X86_64 1
#else
  #define IRD_X86_64 0
#endif

namespace ird_cpu {

// ============================================================================
// CPU Topology & ISA Capability Detection (CPUID + OS XCR0 XGETBV)
// ============================================================================
struct CpuTopology {
    int logical_cores  = 1;
    int physical_cores = 1;
    int p_cores        = 1;
    bool is_hybrid     = false;
    std::vector<uint32_t> p_core_cpu_sets;
};

#ifdef _WIN32
static inline void detect_hybrid_pcore_cpusets(CpuTopology& topo) {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) return;
    using GetCpuSetInfoFn = BOOL (WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
    auto fn = reinterpret_cast<GetCpuSetInfoFn>(GetProcAddress(k32, "GetSystemCpuSetInformation"));
    if (!fn) return;
    ULONG len = 0;
    fn(nullptr, 0, &len, GetCurrentProcess(), 0);
    if (len == 0) return;
    std::vector<uint8_t> buf(len);
    if (!fn(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()), len, &len, GetCurrentProcess(), 0)) return;
    uint8_t max_eff = 0, min_eff = 255;
    size_t off = 0;
    while (off + sizeof(DWORD) <= len) {
        auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + off);
        if (info->Size == 0 || off + info->Size > len) break;
        if (info->Type == CpuSetInformation) {
            uint8_t ec = info->CpuSet.EfficiencyClass;
            if (ec > max_eff) max_eff = ec;
            if (ec < min_eff) min_eff = ec;
        }
        off += info->Size;
    }
    if (max_eff > min_eff) {
        topo.is_hybrid = true;
        off = 0;
        while (off + sizeof(DWORD) <= len) {
            auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + off);
            if (info->Size == 0 || off + info->Size > len) break;
            if (info->Type == CpuSetInformation && info->CpuSet.EfficiencyClass == max_eff) {
                topo.p_core_cpu_sets.push_back((uint32_t)info->CpuSet.Id);
            }
            off += info->Size;
        }
    }
}

static inline bool apply_perf_thread_policy(const std::vector<uint32_t>& p_core_sets) {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) return false;
    HANDLE hth = GetCurrentThread();
    bool ok = true;
    // 1. Disable Windows 11 EcoQoS throttling on compute threads (ThreadPowerThrottling == 3)
    using SetThreadInfoFn = BOOL (WINAPI*)(HANDLE, THREAD_INFORMATION_CLASS, LPVOID, DWORD);
    auto set_info = reinterpret_cast<SetThreadInfoFn>(GetProcAddress(k32, "SetThreadInformation"));
    if (set_info) {
#ifdef THREAD_POWER_THROTTLING_CURRENT_VERSION
        THREAD_POWER_THROTTLING_STATE pts{};
        pts.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        pts.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        pts.StateMask   = 0;
        const THREAD_INFORMATION_CLASS tic = ThreadPowerThrottling;
#else
        struct IrdPowerThrottle {
            ULONG Version;
            ULONG ControlMask;
            ULONG StateMask;
        } pts{1u, 1u, 0u};
        const THREAD_INFORMATION_CLASS tic = static_cast<THREAD_INFORMATION_CLASS>(3);
#endif
        if (!set_info(hth, tic, &pts, (DWORD)sizeof(pts))) {
            ok = false;
        }
    }
    // 2. Bind to P-core CPU sets on hybrid (Intel P+E) CPUs
    if (!p_core_sets.empty()) {
        using SetCpuSetsFn = BOOL (WINAPI*)(HANDLE, const ULONG*, ULONG);
        auto set_sets = reinterpret_cast<SetCpuSetsFn>(GetProcAddress(k32, "SetThreadSelectedCpuSets"));
        if (set_sets) {
            static_assert(sizeof(ULONG) == sizeof(uint32_t), "ULONG size mismatch");
            if (!set_sets(hth, reinterpret_cast<const ULONG*>(p_core_sets.data()), (ULONG)p_core_sets.size())) {
                ok = false;
            }
        }
    }
    return ok;
}
#endif

inline CpuTopology detect_cpu_topology() {
    CpuTopology topo;
    int hw = (int)std::thread::hardware_concurrency();
    if (hw <= 0) hw = 4;
    topo.logical_cores  = hw;
    topo.physical_cores = hw;
    topo.p_cores        = hw;

#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            int phys = 0;
            uint8_t max_eff = 0, min_eff = 255;
            std::vector<uint8_t> effs;
            size_t off = 0;
            while (off < len) {
                auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (info->Size == 0) break;
                if (info->Relationship == RelationProcessorCore) {
                    ++phys;
                    uint8_t ec = info->Processor.EfficiencyClass;
                    effs.push_back(ec);
                    if (ec > max_eff) max_eff = ec;
                    if (ec < min_eff) min_eff = ec;
                }
                off += info->Size;
            }
            if (phys > 0) {
                topo.physical_cores = phys;
                if (max_eff > min_eff) {
                    topo.is_hybrid = true;
                    int pc = 0;
                    for (uint8_t ec : effs) if (ec == max_eff) ++pc;
                    topo.p_cores = std::max(1, pc);
                } else {
                    topo.p_cores = phys;
                }
            }
        }
    }
    detect_hybrid_pcore_cpusets(topo);
#endif
    return topo;
}

enum class IsaTier : int {
    Scalar      = 0,
    Avx2        = 1,
    Avx2Vnni    = 2,
    Avx512Vnni  = 3,
    Avx512Full  = 4,
};

inline const char* isa_tier_name(IsaTier t) {
    switch (t) {
        case IsaTier::Avx512Full: return "AVX512_FULL";
        case IsaTier::Avx512Vnni: return "AVX512_VNNI";
        case IsaTier::Avx2Vnni:   return "AVX2_VNNI";
        case IsaTier::Avx2:       return "AVX2_FMA";
        default:                  return "SCALAR";
    }
}

struct CpuCaps {
    bool os_avx       = false;
    bool os_avx512    = false;
    bool has_fma      = false;
    bool has_f16c     = false;
    bool has_avx2     = false;
    bool has_avx_vnni = false;
    bool has_avx512f  = false;
    bool has_avx512bw = false;
    bool has_avx512vl = false;
    bool has_avx512dq = false;
    bool has_avx512vnni = false;
    bool has_avx512bf16 = false;
    IsaTier best_tier = IsaTier::Scalar;
    CpuTopology topo;
    std::string brand;

    bool supports(IsaTier t) const {
        switch (t) {
            case IsaTier::Scalar:     return true;
            case IsaTier::Avx2:       return os_avx && has_avx2 && has_fma && has_f16c;
            case IsaTier::Avx2Vnni:   return supports(IsaTier::Avx2) && has_avx_vnni;
            case IsaTier::Avx512Vnni: return supports(IsaTier::Avx2) && os_avx512 &&
                                             has_avx512f && has_avx512bw && has_avx512vl &&
                                             has_avx512dq && has_avx512vnni;
            case IsaTier::Avx512Full: return supports(IsaTier::Avx512Vnni) && has_avx512bf16;
        }
        return false;
    }
};

inline CpuCaps detect_cpu_caps() {
    CpuCaps c;
    c.topo = detect_cpu_topology();
#if IRD_X86_64
    auto cpuid_fn = [](uint32_t leaf, uint32_t sub, uint32_t out[4]) {
    #ifdef _MSC_VER
        __cpuidex(reinterpret_cast<int*>(out), (int)leaf, (int)sub);
    #else
        __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
    #endif
    };

    uint32_t r[4] = {};
    // Brand string
    cpuid_fn(0x80000000u, 0, r);
    if (r[0] >= 0x80000004u) {
        char b[49] = {};
        for (uint32_t i = 0; i < 3; ++i) {
            cpuid_fn(0x80000002u + i, 0, r);
            std::memcpy(b + i * 16, r, 16);
        }
        std::string s(b);
        size_t p0 = s.find_first_not_of(" \t");
        size_t p1 = s.find_last_not_of(" \t");
        if (p0 != std::string::npos) c.brand = s.substr(p0, p1 - p0 + 1);
    }

    cpuid_fn(0, 0, r);
    uint32_t max_leaf = r[0];
    if (max_leaf < 7) return c;

    cpuid_fn(1, 0, r);
    bool has_osxsave = (r[2] & (1u << 27)) != 0;
    bool has_avx     = (r[2] & (1u << 28)) != 0;
    c.has_fma        = (r[2] & (1u << 12)) != 0;
    c.has_f16c       = (r[2] & (1u << 29)) != 0;
    if (!has_osxsave || !has_avx) return c;

    uint64_t xcr0 = 0;
    #ifdef _MSC_VER
    xcr0 = _xgetbv(0);
    #else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    xcr0 = ((uint64_t)edx << 32) | eax;
    #endif
    c.os_avx    = (xcr0 & 0x06u) == 0x06u; // XMM + YMM
    c.os_avx512 = (xcr0 & 0xE6u) == 0xE6u; // XMM + YMM + OPMASK + ZMM_Hi256 + Hi16_ZMM

    cpuid_fn(7, 0, r);
    uint32_t max_sub7 = r[0];
    c.has_avx2       = (r[1] & (1u << 5))  != 0;
    c.has_avx512f    = (r[1] & (1u << 16)) != 0;
    c.has_avx512dq   = (r[1] & (1u << 17)) != 0;
    c.has_avx512bw   = (r[1] & (1u << 30)) != 0;
    c.has_avx512vl   = (r[1] & (1u << 31)) != 0;
    c.has_avx512vnni = (r[2] & (1u << 11)) != 0;

    if (max_sub7 >= 1) {
        cpuid_fn(7, 1, r);
        c.has_avx_vnni   = (r[0] & (1u << 4)) != 0;
        c.has_avx512bf16 = (r[0] & (1u << 5)) != 0;
    }

    if      (c.supports(IsaTier::Avx512Full)) c.best_tier = IsaTier::Avx512Full;
    else if (c.supports(IsaTier::Avx512Vnni)) c.best_tier = IsaTier::Avx512Vnni;
    else if (c.supports(IsaTier::Avx2Vnni))   c.best_tier = IsaTier::Avx2Vnni;
    else if (c.supports(IsaTier::Avx2))       c.best_tier = IsaTier::Avx2;
    else                                      c.best_tier = IsaTier::Scalar;
#endif
    return c;
}

inline IsaTier parse_isa_override(const std::string& name, const CpuCaps& caps) {
    std::string low = name;
    for (char& ch : low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    if (low.empty() || low == "auto") return caps.best_tier;
    IsaTier req = IsaTier::Scalar;
    if      (low == "avx512" || low == "avx512_full") req = IsaTier::Avx512Full;
    else if (low == "avx512_vnni")                    req = IsaTier::Avx512Vnni;
    else if (low == "avx2_vnni")                      req = IsaTier::Avx2Vnni;
    else if (low == "avx2" || low == "avx2_fma")      req = IsaTier::Avx2;
    else if (low == "scalar")                         req = IsaTier::Scalar;
    else throw std::runtime_error("Unknown --isa value: " + name + " (expected auto|avx512|avx512_vnni|avx2_vnni|avx2|scalar)");

    if (!caps.supports(req)) {
        throw std::runtime_error("Requested --isa " + std::string(isa_tier_name(req)) +
                                 " is not supported by this CPU/OS (best available: " +
                                 std::string(isa_tier_name(caps.best_tier)) + ")");
    }
    return req;
}

// ============================================================================
// Lock-Free Hot-Path Spin-Then-Park ThreadPool (Zero Lost Wakeups!)
// ============================================================================
class ThreadPool {
public:
    ThreadPool() = default;
    ~ThreadPool() { shutdown(); }

    void init(int n_threads, const CpuTopology& topo = detect_cpu_topology()) {
        std::lock_guard<std::mutex> lk(submit_mtx_);
        shutdown_locked();
        int hw = std::max(1, topo.logical_cores);
        int auto_t = std::max(1, std::min(8, topo.p_cores > 0 ? topo.p_cores : topo.physical_cores));
        int target = (n_threads <= 0) ? auto_t : std::max(1, std::min(n_threads, hw));

        // Adaptive spin budget: full low-latency spin within logical cores on >=6-core CPUs;
        // gentler spin on <=4-core laptops or when oversubscribed.
        bool full_spin = (target <= topo.logical_cores) && (topo.physical_cores >= 6 || target <= topo.physical_cores);
        spin_caller_ = full_spin ? 8000  : 2000;
        spin_worker_ = full_spin ? 10000 : 2500;

        p_core_sets_.clear();
        if (topo.is_hybrid && !topo.p_core_cpu_sets.empty() && target <= (int)topo.p_core_cpu_sets.size()) {
            p_core_sets_ = topo.p_core_cpu_sets;
        }
#ifdef _WIN32
        apply_perf_thread_policy(p_core_sets_);
#endif

        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        remaining_.store(0, std::memory_order_relaxed);
        parked_.store(0, std::memory_order_relaxed);
        caller_waiting_.store(false, std::memory_order_relaxed);
        workers_.reserve((size_t)(target - 1));
        for (int t = 1; t < target; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
        num_threads_.store(target, std::memory_order_release);
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(submit_mtx_);
        shutdown_locked();
    }

    int size() const { return num_threads_.load(std::memory_order_acquire); }

    template <typename Fn>
    void parallel_for(int total_work, Fn&& fn) {
        if (total_work <= 0) return;
        int nt = num_threads_.load(std::memory_order_acquire);
        if (total_work == 1 || nt <= 1 || tl_depth() > 0) {
            fn(0, 0, total_work);
            return;
        }
        std::lock_guard<std::mutex> slk(submit_mtx_);
        int active = std::min(nt, total_work);

        using RawFn = typename std::remove_reference<Fn>::type;
        struct Ctx {
            RawFn* fn_ptr;
            int total;
            int active;
            std::exception_ptr first_exc;
            std::mutex exc_mtx;
        } ctx{&fn, total_work, active, nullptr, {}};

        auto trampoline = [](void* raw, int tid) {
            auto* c = static_cast<Ctx*>(raw);
            if (tid >= c->active) return;
            struct D { D() { ++tl_depth(); } ~D() { --tl_depth(); } } dg;
            int base = c->total / c->active;
            int rem  = c->total % c->active;
            int b = tid * base + std::min(tid, rem);
            int e = b + base + (tid < rem ? 1 : 0);
            try {
                (*(c->fn_ptr))(tid, b, e);
            } catch (...) {
                std::lock_guard<std::mutex> elk(c->exc_mtx);
                if (!c->first_exc) c->first_exc = std::current_exception();
            }
        };

        job_fn_.store(trampoline, std::memory_order_relaxed);
        job_ctx_.store(&ctx, std::memory_order_relaxed);
        remaining_.store(nt - 1, std::memory_order_relaxed);
        // seq_cst ensures gen_ increment is globally visible before checking parked_ (zero lost wakeup!)
        gen_.fetch_add(1, std::memory_order_seq_cst);

        if (parked_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_work_.notify_all();
        }

        trampoline(&ctx, 0);

        // Lock-free hot-path spin wait
        for (int sp = 0; sp < spin_caller_ && remaining_.load(std::memory_order_acquire) > 0; ++sp) {
            cpu_pause();
        }
        if (remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(mtx_);
            // seq_cst store before checking remaining_ prevents x86 StoreLoad lost wakeup!
            caller_waiting_.store(true, std::memory_order_seq_cst);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_seq_cst) == 0; });
            caller_waiting_.store(false, std::memory_order_relaxed);
        }
        job_fn_.store(nullptr, std::memory_order_relaxed);
        job_ctx_.store(nullptr, std::memory_order_relaxed);
        if (ctx.first_exc) std::rethrow_exception(ctx.first_exc);
    }

private:
    static inline void cpu_pause() {
#if IRD_X86_64
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void shutdown_locked() {
        if (workers_.empty()) {
            num_threads_.store(1, std::memory_order_release);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true, std::memory_order_seq_cst);
            gen_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_work_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
        num_threads_.store(1, std::memory_order_release);
        gen_.store(0, std::memory_order_relaxed);
        parked_.store(0, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
    }

    static int& tl_depth() { static thread_local int d = 0; return d; }

    void worker_loop(int tid) {
#ifdef _WIN32
        apply_perf_thread_policy(p_core_sets_);
#endif
        uint64_t seen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            for (int sp = 0; sp < spin_worker_ && g == seen; ++sp) {
                cpu_pause();
                g = gen_.load(std::memory_order_acquire);
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(mtx_);
                // seq_cst guarantees parked_ > 0 is visible before re-checking gen_!
                parked_.fetch_add(1, std::memory_order_seq_cst);
                cv_work_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                parked_.fetch_sub(1, std::memory_order_release);
                g = gen_.load(std::memory_order_acquire);
            }
            seen = g;
            if (stop_.load(std::memory_order_acquire)) return;

            auto fn  = job_fn_.load(std::memory_order_relaxed);
            void* cx = job_ctx_.load(std::memory_order_relaxed);
            if (fn) fn(cx, tid);

            if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (caller_waiting_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    using TrampolineFn = void(*)(void*, int);

    std::atomic<int> num_threads_{1};
    int spin_caller_ = 8000;
    int spin_worker_ = 10000;
    std::vector<uint32_t> p_core_sets_;
    std::vector<std::thread> workers_;
    std::mutex submit_mtx_, mtx_;
    std::condition_variable cv_work_, cv_done_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> parked_{0};
    alignas(64) std::atomic<bool> caller_waiting_{false};
    std::atomic<bool> stop_{false};
    std::atomic<TrampolineFn> job_fn_{nullptr};
    std::atomic<void*> job_ctx_{nullptr};
};

// Defined in ird_kernels_scalar.cpp (-march=x86-64) so SIMD TUs throw without STL COMDATs
[[noreturn]] void throw_bad_alloc_scalar();

// ============================================================================
// Persistent 64-Byte Aligned Scratch Vector (Cross-Platform, Strongly Exception-Safe)
// ============================================================================
template <typename T>
struct AlignedVec {
    T* ptr = nullptr;
    size_t cap = 0;
    AlignedVec() = default;
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec& operator=(const AlignedVec&) = delete;
    ~AlignedVec() { free_buf(); }
    T* ensure(size_t n) {
        if (n > cap) {
            constexpr size_t MAX_SZ = (std::numeric_limits<size_t>::max)();
            if (n > (MAX_SZ - 63u) / sizeof(T)) throw std::bad_alloc();
            size_t raw_bytes = n * sizeof(T);
            size_t bytes = ((raw_bytes + 63u) & ~size_t(63u));
            if (bytes == 0) bytes = 64;
#ifdef _WIN32
            T* new_ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
#else
            T* new_ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
#endif
            if (!new_ptr) throw std::bad_alloc();
            free_buf();
            ptr = new_ptr;
            cap = bytes / sizeof(T);
        }
        return ptr;
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    void swap(AlignedVec& other) noexcept {
        std::swap(ptr, other.ptr);
        std::swap(cap, other.cap);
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

// ============================================================================
// Portable Scalar Helpers (Zero AVX/AVX2/AVX-512 instructions!)
// ============================================================================
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline void silu_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + std::exp(-v));
    }
}

static inline void pack_k_head_t16_f32(const float* __restrict__ Kh, float* __restrict__ Kt, int Sk, int HD, float scale) {
    const int n_kb = (Sk + 15) / 16;
    for (int kb = 0; kb < n_kb; ++kb) {
        int j0 = kb * 16, jn = std::min(16, Sk - j0);
        float* dst = Kt + (size_t)kb * HD * 16;
        for (int d = 0; d < HD; ++d) {
            float* row = dst + (size_t)d * 16;
            for (int j = 0; j < jn; ++j) row[j] = Kh[(size_t)(j0 + j) * HD + d] * scale;
            for (int j = jn; j < 16; ++j) row[j] = 0.0f;
        }
    }
}

// ============================================================================
// Multi-ISA Dispatched Kernel Table (implemented in isolated ISA .cpp TUs!)
// ============================================================================
struct CpuOpsCtx;

struct KernelTable {
    const char* name = "SCALAR";

    void (*pack_a_bf16_block8)(
        const float* X, uint32_t* dst_panel, int m0, int M, int K, int K_pairs) = nullptr;

    void (*pack_a_u8_block8)(
        const float* X, uint32_t* dst_panel, float* x_scale, int m0, int M, int K, int K_quads) = nullptr;

    void (*pack_a_u8_g80_block8)(
        const float* X, uint32_t* dst_panel, float* x_scale_g, int m0, int M, int K, int n_groups) = nullptr;

    void (*gemm_bf16_pack16)(
        const uint32_t* Ap, const uint16_t* W, const float* bias, float* Y,
        int M, int N, int K_pairs, int mb_beg, int mb_end, int s_beg, int s_end, float beta) = nullptr;

    void (*gemm_i8_pack16)(
        const uint32_t* Ap, const float* x_scale,
        const int8_t* W, const float* w_scale, const int32_t* w_rowsum,
        const float* bias, float* Y,
        int M, int N, int K_quads, int mb_beg, int mb_end, int s_beg, int s_end, float beta) = nullptr;

    void (*gemm_i8_g80_pack16)(
        const uint32_t* Ap, const float* x_scale_g,
        const int8_t* W, const float* w_scale_g, const int32_t* w_rowsum_g,
        const float* bias, float* Y,
        int M, int N, int n_groups, int mb_beg, int mb_end, int s_beg, int s_end, float beta) = nullptr;

    void (*gemm_bf16_w13_swiglu)(
        const uint32_t* Ap, const uint16_t* W, float* Swi,
        int M, int FF, int K_pairs, int s_beg, int s_end) = nullptr;

    void (*gemm_i8_w13_swiglu)(
        const uint32_t* Ap, const float* x_scale,
        const int8_t* W, const float* w_scale, const int32_t* w_rowsum,
        float* Swi, int M, int FF, int K_quads, int s_beg, int s_end) = nullptr;

    void (*gemm_i8_g80_w13_swiglu)(
        const uint32_t* Ap, const float* x_scale_g,
        const int8_t* W, const float* w_scale_g, const int32_t* w_rowsum_g,
        float* Swi, int M, int FF, int n_groups, int s_beg, int s_end) = nullptr;

    void (*gemm_f32_pack16_direct)(
        const float* X, const float* W, const float* bias, float* Y,
        int M, int N, int K, int m_beg, int m_end, int s_beg, int s_end, float beta) = nullptr;

    void (*gemm_f32_raw_rows)(
        const float* X, const float* W, const float* bias, float* Y,
        int M, int N, int K, int n_beg, int n_end, float beta) = nullptr;

    void (*rmsnorm_row)(const float* x, const float* w, float* y, int D, float eps) = nullptr;
    void (*layernorm_nobias_row)(const float* x, const float* w, float* y, int D, float eps) = nullptr;

    void (*swiglu_fused_rows)(ThreadPool& pool, const float* w13, float* dst, int M, int FF) = nullptr;
    void (*geglu_erf_rows)(ThreadPool& pool, const float* wi, float* dst, int M, int FF) = nullptr;

    void (*sdpa_f32)(
        ThreadPool& pool, const float* Q, const float* K, const float* V,
        float* Kt_buf, bool k_is_prepacked,
        float* Out, int Sq, int Sk, int H_q, int H_kv, int HD, int window_half) = nullptr;

    void (*mb_qkv_rope_packk)(
        ThreadPool& pool,
        const float* qkv, const float* cos_tab, const float* sin_tab,
        float* Q, float* Kt_f32, float* V,
        int S, int HEADS) = nullptr;

    void (*dit_qkv_rope_packk)(
        ThreadPool& pool,
        const float* qkvg, const float* q_norm, const float* k_norm,
        const float* rope_cos, const float* rope_sin,
        float* Q, float* Kt_self_f32, float* V_self,
        int S, int HEADS) = nullptr;

    void (*sdpa_dit_zerocopy_gated)(
        CpuOpsCtx& ops,
        const float* Q, const float* Kt_self_f32, const float* V_self,
        const float* Kt_ctx_f32, const float* V_ctx,
        const float* qkvg, float* Out, int Sq, int Sk_ctx, int H) = nullptr;

    // DiT fused residual + AdaLN / out_norm / fused AdaLN+pack_a helpers
    void (*dit_apply_adaln)(
        ThreadPool& pool, const float* src, const float* shift, const float* scale,
        float* dst, int S, int DIM) = nullptr;

    void (*dit_fused_res_next_adaln)(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, float* h, int S, int DIM) = nullptr;

    void (*dit_fused_res_out_norm)(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* nw, float* h, int S, int DIM) = nullptr;

    void (*dit_adaln_pack_bf16)(
        ThreadPool& pool, const float* x, const float* shift, const float* scale,
        uint32_t* dst_ap, int S, int DIM) = nullptr;

    void (*dit_adaln_pack_g80)(
        ThreadPool& pool, const float* x, const float* shift, const float* scale,
        uint32_t* dst_ap, float* dst_scale_g, int S, int DIM, int n_groups) = nullptr;

    void (*dit_res_adaln_pack_bf16)(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, uint32_t* dst_ap, int S, int DIM) = nullptr;

    void (*dit_res_adaln_pack_g80)(
        ThreadPool& pool, float* x, const float* sub, const float* gate,
        const float* shift, const float* scale, uint32_t* dst_ap, float* dst_scale_g,
        int S, int DIM, int n_groups) = nullptr;

    // LFM Fast-Decoder hot loops (100% FP32!)
    void (*lfm_add_post_norm)(
        ThreadPool& pool, const float* src, const float* nw, float* dst, int T, int DIM) = nullptr;

    void (*lfm_shortconv_dw7)(
        ThreadPool& pool, const float* bch, const float* dw, float* bh, float* cv, int T, int DIM) = nullptr;

    void (*lfm_ola_accum)(
        const float* frames, const float* hann_sq, float* ola, float* env, int T, int HOP, int N_FFT) = nullptr;

    // 100% FP32 SIMD Snake1d: y = x + inv_alpha * sin^2(alpha * x) (accelerates DACVAE enc & 48k dec!)
    void (*snake1d)(
        ThreadPool& pool, const float* in, const float* alpha, const float* inv_alpha,
        float* out, int T, int C) = nullptr;
};

// Declared here, defined in separate ISA-isolated translation units:
const KernelTable* get_kernels_scalar();
#if IRD_X86_64
const KernelTable* get_kernels_avx2();
const KernelTable* get_kernels_avx2_vnni();
const KernelTable* get_kernels_avx512_vnni();
const KernelTable* get_kernels_avx512_full();
#endif

inline const KernelTable* select_kernel_table(IsaTier tier) {
#if IRD_X86_64
    switch (tier) {
        case IsaTier::Avx512Full: return get_kernels_avx512_full();
        case IsaTier::Avx512Vnni: return get_kernels_avx512_vnni();
        case IsaTier::Avx2Vnni:   return get_kernels_avx2_vnni();
        case IsaTier::Avx2:       return get_kernels_avx2();
        default:                  return get_kernels_scalar();
    }
#else
    (void)tier;
    return get_kernels_scalar();
#endif
}

// ============================================================================
// Unified CpuOpsCtx (Dispatches every op through K->*)
// ============================================================================
struct CpuOpsCtx {
    CpuCaps caps;
    IsaTier isa = IsaTier::Scalar;
    const KernelTable* K = nullptr;
    ThreadPool pool;

    AlignedVec<uint32_t> a_pack32;
    AlignedVec<float>    a_scale;
    AlignedVec<float>    kt_scratch;

    void init(int n_threads = 0, const std::string& isa_override = "auto") {
        caps = detect_cpu_caps();
        isa  = parse_isa_override(isa_override, caps);
        K    = select_kernel_table(isa);
        pool.init(n_threads, caps.topo);
    }

    inline void rmsnorm_row(const float* x, const float* w, float* y, int D, float eps = 1e-5f) const {
        K->rmsnorm_row(x, w, y, D, eps);
    }

    inline void rmsnorm_rows(const float* X, const float* w, float* Y, int M, int D, float eps = 1e-5f) {
        if (M >= 32) {
            pool.parallel_for(M, [&](int, int m0, int m1) {
                for (int m = m0; m < m1; ++m) K->rmsnorm_row(X + (size_t)m * D, w, Y + (size_t)m * D, D, eps);
            });
        } else {
            for (int m = 0; m < M; ++m) K->rmsnorm_row(X + (size_t)m * D, w, Y + (size_t)m * D, D, eps);
        }
    }

    inline void layernorm_nobias_row(const float* x, const float* w, float* y, int D, float eps = 1e-5f) const {
        K->layernorm_nobias_row(x, w, y, D, eps);
    }

    inline void layernorm_nobias_rows(const float* X, const float* w, float* Y, int M, int D, float eps = 1e-5f) {
        if (M >= 16) {
            pool.parallel_for(M, [&](int, int m0, int m1) {
                for (int m = m0; m < m1; ++m) K->layernorm_nobias_row(X + (size_t)m * D, w, Y + (size_t)m * D, D, eps);
            });
        } else {
            for (int m = 0; m < M; ++m) K->layernorm_nobias_row(X + (size_t)m * D, w, Y + (size_t)m * D, D, eps);
        }
    }

    inline void swiglu_fused_rows(const float* w13, float* dst, int M, int FF) {
        K->swiglu_fused_rows(pool, w13, dst, M, FF);
    }

    inline void geglu_erf_rows(const float* wi, float* dst, int M, int FF) {
        K->geglu_erf_rows(pool, wi, dst, M, FF);
    }

    inline void sdpa_f32(const float* Q, const float* Kc, const float* V, float* Out,
                         int Sq, int Sk, int H_q, int H_kv, int HD, int window_half = 0) {
        const int n_kb = (Sk + 15) / 16;
        float* Kt = kt_scratch.ensure((size_t)H_kv * std::max(1, n_kb) * HD * 16);
        K->sdpa_f32(pool, Q, Kc, V, Kt, false, Out, Sq, Sk, H_q, H_kv, HD, window_half);
    }

    inline void sdpa_f32_prepacked_k(const float* Q, float* Kt_prepacked, const float* V, float* Out,
                                     int Sq, int Sk, int H_q, int H_kv, int HD, int window_half = 0) {
        K->sdpa_f32(pool, Q, nullptr, V, Kt_prepacked, true, Out, Sq, Sk, H_q, H_kv, HD, window_half);
    }

    inline void mb_qkv_rope_packk(
            const float* qkv, const float* cos_tab, const float* sin_tab,
            float* Q, float* Kt_f32, float* V, int S, int HEADS) {
        K->mb_qkv_rope_packk(pool, qkv, cos_tab, sin_tab, Q, Kt_f32, V, S, HEADS);
    }

    inline void dit_qkv_rope_packk(
            const float* qkvg, const float* q_norm, const float* k_norm,
            const float* rope_cos, const float* rope_sin,
            float* Q, float* Kt_self_f32, float* V_self, int S, int HEADS) {
        K->dit_qkv_rope_packk(pool, qkvg, q_norm, k_norm, rope_cos, rope_sin, Q, Kt_self_f32, V_self, S, HEADS);
    }

    inline void sdpa_dit_zerocopy_gated(
            const float* Q, const float* Kt_self_f32, const float* V_self,
            const float* Kt_ctx_f32, const float* V_ctx,
            const float* qkvg, float* Out, int Sq, int Sk_ctx, int H) {
        K->sdpa_dit_zerocopy_gated(*this, Q, Kt_self_f32, V_self, Kt_ctx_f32, V_ctx, qkvg, Out, Sq, Sk_ctx, H);
    }

    inline void snake1d(const float* in, const float* alpha, const float* inv_alpha, float* out, int T, int C) {
        K->snake1d(pool, in, alpha, inv_alpha, out, T, C);
    }

    void linear(const float* X, const CpuTensor& W, const CpuTensor* bias_t,
                float* Y, int M, float beta = 0.0f) {
        if (M <= 0) return;
        if (W.ndim != 2 || W.rows() <= 0 || W.cols() <= 0) {
            throw std::runtime_error("Invalid linear weight tensor shape: " + W.name);
        }
        const int N = W.rows();
        const int Kdim = W.cols();
        if (bias_t) {
            if (bias_t->dtype != DTYPE_F32 || bias_t->ndim != 1 || bias_t->rows() != N) {
                throw std::runtime_error("Invalid linear bias tensor: " + bias_t->name);
            }
        }
        const float* bias = bias_t ? bias_t->f32() : nullptr;
        const int nt = pool.size();
        const int M_blocks = (M + 7) / 8;

        if (W.dtype == DTYPE_BF16_PACK) {
            const int K_pairs = (Kdim + 1) >> 1;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_pairs * 8);
            if (M_blocks >= 4) {
                pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
                    for (int mb = b0; mb < b1; ++mb)
                        K->pack_a_bf16_block8(X, ap + (size_t)mb * K_pairs * 8, mb * 8, M, Kdim, K_pairs);
                });
            } else {
                for (int mb = 0; mb < M_blocks; ++mb)
                    K->pack_a_bf16_block8(X, ap + (size_t)mb * K_pairs * 8, mb * 8, M, Kdim, K_pairs);
            }
            const int n_strips = (N + 15) / 16;
            const int n_tiles48 = (n_strips + 2) / 3;
            if (n_tiles48 >= nt * 2 || M_blocks < 4) {
                pool.parallel_for(n_tiles48, [&](int, int t0, int t1) {
                    K->gemm_bf16_pack16(ap, W.bf16(), bias, Y, M, N, K_pairs, 0, M_blocks, t0 * 3, std::min(n_strips, t1 * 3), beta);
                });
            } else {
                int m_chunks = std::max(1, std::min(M_blocks, (nt * 2 + n_tiles48 - 1) / std::max(1, n_tiles48)));
                pool.parallel_for(m_chunks * n_tiles48, [&](int, int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        int mc = idx / n_tiles48, ti = idx % n_tiles48;
                        int mb0 = (mc * M_blocks) / m_chunks, mb1 = ((mc + 1) * M_blocks) / m_chunks;
                        K->gemm_bf16_pack16(ap, W.bf16(), bias, Y, M, N, K_pairs, mb0, mb1, ti * 3, std::min(n_strips, ti * 3 + 3), beta);
                    }
                });
            }
        } else if (W.dtype == DTYPE_I8_PACK) {
            const int K_quads = (Kdim + 3) >> 2;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_quads * 8);
            float*    as = a_scale.ensure((size_t)M_blocks * 8);
            if (M_blocks >= 4) {
                pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
                    for (int mb = b0; mb < b1; ++mb)
                        K->pack_a_u8_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, K_quads);
                });
            } else {
                for (int mb = 0; mb < M_blocks; ++mb)
                    K->pack_a_u8_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, K_quads);
            }
            const int n_strips = (N + 15) / 16;
            const int n_tiles48 = (n_strips + 2) / 3;
            const float*   ws = W.i8_scales();
            const int32_t* wr = W.i8_rowsums();
            if (n_tiles48 >= nt * 2 || M_blocks < 4) {
                pool.parallel_for(n_tiles48, [&](int, int t0, int t1) {
                    K->gemm_i8_pack16(ap, as, W.i8(), ws, wr, bias, Y, M, N, K_quads, 0, M_blocks, t0 * 3, std::min(n_strips, t1 * 3), beta);
                });
            } else {
                int m_chunks = std::max(1, std::min(M_blocks, (nt * 2 + n_tiles48 - 1) / std::max(1, n_tiles48)));
                pool.parallel_for(m_chunks * n_tiles48, [&](int, int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        int mc = idx / n_tiles48, ti = idx % n_tiles48;
                        int mb0 = (mc * M_blocks) / m_chunks, mb1 = ((mc + 1) * M_blocks) / m_chunks;
                        K->gemm_i8_pack16(ap, as, W.i8(), ws, wr, bias, Y, M, N, K_quads, mb0, mb1, ti * 3, std::min(n_strips, ti * 3 + 3), beta);
                    }
                });
            }
        } else if (W.dtype == DTYPE_I8_G80_PACK) {
            const int n_groups = W.i8_g80_ngroups();
            const int K_quads = n_groups * 20;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_quads * 8);
            float*    as = a_scale.ensure((size_t)M_blocks * 8 * n_groups);
            if (M_blocks >= 4) {
                pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
                    for (int mb = b0; mb < b1; ++mb)
                        K->pack_a_u8_g80_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, n_groups);
                });
            } else {
                for (int mb = 0; mb < M_blocks; ++mb)
                    K->pack_a_u8_g80_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, n_groups);
            }
            const int n_strips = (N + 15) / 16;
            const int n_tiles48 = (n_strips + 2) / 3;
            const float*   ws = W.i8_g80_scales();
            const int32_t* wr = W.i8_g80_rowsums();
            if (n_tiles48 >= nt * 2 || M_blocks < 4) {
                pool.parallel_for(n_tiles48, [&](int, int t0, int t1) {
                    K->gemm_i8_g80_pack16(ap, as, W.i8(), ws, wr, bias, Y, M, N, n_groups, 0, M_blocks, t0 * 3, std::min(n_strips, t1 * 3), beta);
                });
            } else {
                int m_chunks = std::max(1, std::min(M_blocks, (nt * 2 + n_tiles48 - 1) / std::max(1, n_tiles48)));
                pool.parallel_for(m_chunks * n_tiles48, [&](int, int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        int mc = idx / n_tiles48, ti = idx % n_tiles48;
                        int mb0 = (mc * M_blocks) / m_chunks, mb1 = ((mc + 1) * M_blocks) / m_chunks;
                        K->gemm_i8_g80_pack16(ap, as, W.i8(), ws, wr, bias, Y, M, N, n_groups, mb0, mb1, ti * 3, std::min(n_strips, ti * 3 + 3), beta);
                    }
                });
            }
        } else if (W.dtype == DTYPE_F32_PACK) {
            const int n_strips = (N + 15) / 16;
            const int n_tiles32 = (n_strips + 1) / 2;
            if (n_tiles32 >= nt * 2 || M < 32) {
                pool.parallel_for(n_tiles32, [&](int, int t0, int t1) {
                    K->gemm_f32_pack16_direct(X, W.f32(), bias, Y, M, N, Kdim, 0, M, t0 * 2, std::min(n_strips, t1 * 2), beta);
                });
            } else {
                int m_chunks = std::max(1, std::min((M + 15) / 16, (nt * 4 + n_tiles32 - 1) / std::max(1, n_tiles32)));
                pool.parallel_for(m_chunks * n_tiles32, [&](int, int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        int mc = idx / n_tiles32, ti = idx % n_tiles32;
                        int mb0 = (mc * M) / m_chunks, mb1 = ((mc + 1) * M) / m_chunks;
                        K->gemm_f32_pack16_direct(X, W.f32(), bias, Y, M, N, Kdim, mb0, mb1, ti * 2, std::min(n_strips, ti * 2 + 2), beta);
                    }
                });
            }
        } else if (W.dtype == DTYPE_F32) {
            if ((int64_t)M * N * Kdim >= 131072 && N >= nt * 4) {
                pool.parallel_for(N, [&](int, int n0, int n1) {
                    K->gemm_f32_raw_rows(X, W.f32(), bias, Y, M, N, Kdim, n0, n1, beta);
                });
            } else {
                K->gemm_f32_raw_rows(X, W.f32(), bias, Y, M, N, Kdim, 0, N, beta);
            }
        } else {
            throw std::runtime_error("Unsupported linear weight dtype: " + W.name);
        }
    }

    // Zero-m13 Fused W13 + SwiGLU: X [M, K] -> Swi [M, FF] directly!
    void linear_w13_swiglu(const float* X, const CpuTensor& W13, float* Swi, int M) {
        if (M <= 0) return;
        if (W13.ndim != 2 || W13.rows() < 2 || (W13.rows() % 2) != 0 || W13.cols() <= 0) {
            throw std::runtime_error("Invalid W13 weight tensor shape: " + W13.name);
        }
        const int FF = W13.rows() / 2;
        const int Kdim = W13.cols();
        const int M_blocks = (M + 7) / 8;
        const int n_ff_strips = FF / 16;

        if (W13.dtype == DTYPE_BF16_PACK && (FF % 16) == 0) {
            const int K_pairs = (Kdim + 1) >> 1;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_pairs * 8);
            if (M_blocks >= 4) {
                pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
                    for (int mb = b0; mb < b1; ++mb)
                        K->pack_a_bf16_block8(X, ap + (size_t)mb * K_pairs * 8, mb * 8, M, Kdim, K_pairs);
                });
            } else {
                for (int mb = 0; mb < M_blocks; ++mb)
                    K->pack_a_bf16_block8(X, ap + (size_t)mb * K_pairs * 8, mb * 8, M, Kdim, K_pairs);
            }
            pool.parallel_for(n_ff_strips, [&](int, int s0, int s1) {
                K->gemm_bf16_w13_swiglu(ap, W13.bf16(), Swi, M, FF, K_pairs, s0, s1);
            });
        } else if (W13.dtype == DTYPE_I8_PACK && (FF % 16) == 0) {
            const int K_quads = (Kdim + 3) >> 2;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_quads * 8);
            float*    as = a_scale.ensure((size_t)M_blocks * 8);
            if (M_blocks >= 4) {
                pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
                    for (int mb = b0; mb < b1; ++mb)
                        K->pack_a_u8_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, K_quads);
                });
            } else {
                for (int mb = 0; mb < M_blocks; ++mb)
                    K->pack_a_u8_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, K_quads);
            }
            const float*   ws = W13.i8_scales();
            const int32_t* wr = W13.i8_rowsums();
            pool.parallel_for(n_ff_strips, [&](int, int s0, int s1) {
                K->gemm_i8_w13_swiglu(ap, as, W13.i8(), ws, wr, Swi, M, FF, K_quads, s0, s1);
            });
        } else if (W13.dtype == DTYPE_I8_G80_PACK && (FF % 16) == 0) {
            const int n_groups = W13.i8_g80_ngroups();
            const int K_quads = n_groups * 20;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_quads * 8);
            float*    as = a_scale.ensure((size_t)M_blocks * 8 * n_groups);
            if (M_blocks >= 4) {
                pool.parallel_for(M_blocks, [&](int, int b0, int b1) {
                    for (int mb = b0; mb < b1; ++mb)
                        K->pack_a_u8_g80_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, n_groups);
                });
            } else {
                for (int mb = 0; mb < M_blocks; ++mb)
                    K->pack_a_u8_g80_block8(X, ap + (size_t)mb * K_quads * 8, as, mb * 8, M, Kdim, n_groups);
            }
            const float*   ws = W13.i8_g80_scales();
            const int32_t* wr = W13.i8_g80_rowsums();
            pool.parallel_for(n_ff_strips, [&](int, int s0, int s1) {
                K->gemm_i8_g80_w13_swiglu(ap, as, W13.i8(), ws, wr, Swi, M, FF, n_groups, s0, s1);
            });
        } else {
            std::vector<float> tmp((size_t)M * (2 * FF));
            linear(X, W13, nullptr, tmp.data(), M, 0.0f);
            swiglu_fused_rows(tmp.data(), Swi, M, FF);
        }
    }
    // Fused AdaLN + pack_a into persistent a_pack32 / a_scale (eliminates h DRAM round-trip + barrier!)
    bool dit_adaln_and_pack(
            const float* x, const float* shift, const float* scale,
            const CpuTensor& next_w, int S, int DIM) {
        const int M_blocks = (S + 7) / 8;
        if (next_w.dtype == DTYPE_BF16_PACK && next_w.cols() == DIM) {
            const int K_pairs = (DIM + 1) >> 1;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_pairs * 8);
            K->dit_adaln_pack_bf16(pool, x, shift, scale, ap, S, DIM);
            return true;
        }
        if (next_w.dtype == DTYPE_I8_G80_PACK && next_w.cols() == DIM) {
            const int n_groups = next_w.i8_g80_ngroups();
            const int K_quads = n_groups * 20;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_quads * 8);
            float*    as = a_scale.ensure((size_t)M_blocks * 8 * n_groups);
            K->dit_adaln_pack_g80(pool, x, shift, scale, ap, as, S, DIM, n_groups);
            return true;
        }
        return false;
    }

    bool dit_res_adaln_and_pack(
            float* x, const float* sub, const float* gate,
            const float* shift, const float* scale,
            const CpuTensor& next_w, int S, int DIM) {
        const int M_blocks = (S + 7) / 8;
        if (next_w.dtype == DTYPE_BF16_PACK && next_w.cols() == DIM) {
            const int K_pairs = (DIM + 1) >> 1;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_pairs * 8);
            K->dit_res_adaln_pack_bf16(pool, x, sub, gate, shift, scale, ap, S, DIM);
            return true;
        }
        if (next_w.dtype == DTYPE_I8_G80_PACK && next_w.cols() == DIM) {
            const int n_groups = next_w.i8_g80_ngroups();
            const int K_quads = n_groups * 20;
            uint32_t* ap = a_pack32.ensure((size_t)M_blocks * K_quads * 8);
            float*    as = a_scale.ensure((size_t)M_blocks * 8 * n_groups);
            K->dit_res_adaln_pack_g80(pool, x, sub, gate, shift, scale, ap, as, S, DIM, n_groups);
            return true;
        }
        return false;
    }

    // Consume already-packed a_pack32 / a_scale from dit_*_and_pack() (ZERO re-packing!)
    void linear_prepacked(const CpuTensor& W, const CpuTensor* bias_t, float* Y, int M, float beta = 0.0f) {
        if (M <= 0) return;
        if (W.ndim != 2 || W.rows() <= 0 || W.cols() <= 0) {
            throw std::runtime_error("Invalid prepacked weight tensor shape: " + W.name);
        }
        const int N = W.rows();
        const int Kdim = W.cols();
        if (bias_t) {
            if (bias_t->dtype != DTYPE_F32 || bias_t->ndim != 1 || bias_t->rows() != N) {
                throw std::runtime_error("Invalid prepacked bias tensor: " + bias_t->name);
            }
        }
        const float* bias = bias_t ? bias_t->f32() : nullptr;
        const int nt = pool.size();
        const int M_blocks = (M + 7) / 8;
        const int n_strips = (N + 15) / 16;
        const int n_tiles48 = (n_strips + 2) / 3;

        if (W.dtype == DTYPE_BF16_PACK) {
            const int K_pairs = (Kdim + 1) >> 1;
            const uint32_t* ap = a_pack32.data();
            if (n_tiles48 >= nt * 2 || M_blocks < 4) {
                pool.parallel_for(n_tiles48, [&](int, int t0, int t1) {
                    K->gemm_bf16_pack16(ap, W.bf16(), bias, Y, M, N, K_pairs, 0, M_blocks, t0 * 3, std::min(n_strips, t1 * 3), beta);
                });
            } else {
                int m_chunks = std::max(1, std::min(M_blocks, (nt * 2 + n_tiles48 - 1) / std::max(1, n_tiles48)));
                pool.parallel_for(m_chunks * n_tiles48, [&](int, int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        int mc = idx / n_tiles48, ti = idx % n_tiles48;
                        int mb0 = (mc * M_blocks) / m_chunks, mb1 = ((mc + 1) * M_blocks) / m_chunks;
                        K->gemm_bf16_pack16(ap, W.bf16(), bias, Y, M, N, K_pairs, mb0, mb1, ti * 3, std::min(n_strips, ti * 3 + 3), beta);
                    }
                });
            }
        } else if (W.dtype == DTYPE_I8_G80_PACK) {
            const int n_groups = W.i8_g80_ngroups();
            const uint32_t* ap = a_pack32.data();
            const float*    as = a_scale.data();
            const float*    ws = W.i8_g80_scales();
            const int32_t*  wr = W.i8_g80_rowsums();
            if (n_tiles48 >= nt * 2 || M_blocks < 4) {
                pool.parallel_for(n_tiles48, [&](int, int t0, int t1) {
                    K->gemm_i8_g80_pack16(ap, as, W.i8(), ws, wr, bias, Y, M, N, n_groups, 0, M_blocks, t0 * 3, std::min(n_strips, t1 * 3), beta);
                });
            } else {
                int m_chunks = std::max(1, std::min(M_blocks, (nt * 2 + n_tiles48 - 1) / std::max(1, n_tiles48)));
                pool.parallel_for(m_chunks * n_tiles48, [&](int, int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        int mc = idx / n_tiles48, ti = idx % n_tiles48;
                        int mb0 = (mc * M_blocks) / m_chunks, mb1 = ((mc + 1) * M_blocks) / m_chunks;
                        K->gemm_i8_g80_pack16(ap, as, W.i8(), ws, wr, bias, Y, M, N, n_groups, mb0, mb1, ti * 3, std::min(n_strips, ti * 3 + 3), beta);
                    }
                });
            }
        } else {
            throw std::runtime_error("Unsupported prepacked linear weight dtype: " + W.name);
        }
    }

    void linear_w13_swiglu_prepacked(const CpuTensor& W13, float* Swi, int M) {
        if (M <= 0) return;
        if (W13.ndim != 2 || W13.rows() < 2 || (W13.rows() % 2) != 0 || W13.cols() <= 0) {
            throw std::runtime_error("Invalid prepacked W13 tensor shape: " + W13.name);
        }
        const int FF = W13.rows() / 2;
        const int Kdim = W13.cols();
        const int n_ff_strips = FF / 16;
        if (W13.dtype == DTYPE_BF16_PACK && (FF % 16) == 0) {
            const int K_pairs = (Kdim + 1) >> 1;
            const uint32_t* ap = a_pack32.data();
            pool.parallel_for(n_ff_strips, [&](int, int s0, int s1) {
                K->gemm_bf16_w13_swiglu(ap, W13.bf16(), Swi, M, FF, K_pairs, s0, s1);
            });
        } else if (W13.dtype == DTYPE_I8_G80_PACK && (FF % 16) == 0) {
            const int n_groups = W13.i8_g80_ngroups();
            const uint32_t* ap = a_pack32.data();
            const float*    as = a_scale.data();
            const float*    ws = W13.i8_g80_scales();
            const int32_t*  wr = W13.i8_g80_rowsums();
            pool.parallel_for(n_ff_strips, [&](int, int s0, int s1) {
                K->gemm_i8_g80_w13_swiglu(ap, as, W13.i8(), ws, wr, Swi, M, FF, n_groups, s0, s1);
            });
        } else {
            throw std::runtime_error("Unsupported prepacked W13 weight dtype/shape: " + W13.name);
        }
    }
};

} // namespace ird_cpu
