#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

// ============================================================================
// RDNA 4 (gfx1200, gfx1201) + RDNA 3 (gfx1100, gfx1101, gfx1102, gfx1103) ISA
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
  #define RDNA_IRD_GFX12 1
  #define RDNA_IRD_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
  #define RDNA_IRD_GFX12 0
  #define RDNA_IRD_GFX11 1
#else
  #define RDNA_IRD_GFX12 0
  #define RDNA_IRD_GFX11 0
#endif

#ifdef __HIP_DEVICE_COMPILE__
  #if defined(__AMDGCN_WAVEFRONT_SIZE)
    static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Wave32 required");
  #elif defined(__AMDGCN_WAVEFRONT_SIZE__)
    static_assert(__AMDGCN_WAVEFRONT_SIZE__ == 32, "Wave32 required");
  #else
    static_assert(RDNA_IRD_GFX12 || RDNA_IRD_GFX11, "Wave32 RDNA 3/4 target required");
  #endif
#endif

struct IrdHipError : public std::runtime_error {
    hipError_t code;
    IrdHipError(hipError_t c, const std::string& msg) : std::runtime_error(msg), code(c) {}
    bool is_oom() const noexcept { return code == hipErrorOutOfMemory; }
};

struct IrdRocblasError : public std::runtime_error {
    rocblas_status status;
    IrdRocblasError(rocblas_status st, const std::string& msg) : std::runtime_error(msg), status(st) {}
};

#define HIP_CHECK(expr) do { \
    hipError_t _err = (expr); \
    if (_err != hipSuccess) { \
        std::string _msg = std::string("[HIP ERROR] ") + hipGetErrorString(_err) + " (" + std::to_string((int)_err) + ")"; \
        if (_err == hipErrorOutOfMemory) _msg += " [out of memory]"; \
        throw IrdHipError(_err, _msg); \
    } \
} while (0)

#define HIP_CHECK_KERNEL() HIP_CHECK(hipGetLastError())

#define ROCBLAS_CHECK(expr) do { \
    rocblas_status _st = (expr); \
    if (_st != rocblas_status_success) { \
        throw IrdRocblasError(_st, std::string("[rocBLAS ERROR] status=") + std::to_string((int)_st)); \
    } \
} while (0)

typedef float    ird_v8f  __attribute__((ext_vector_type(8)));
typedef _Float16 ird_v8h  __attribute__((ext_vector_type(8)));
typedef _Float16 ird_v16h __attribute__((ext_vector_type(16)));

// Wave32 reductions
__device__ __forceinline__ float warp_reduce_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float warp_reduce_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

// Exact FP32 activations (Sacred Invariant: exact erf GELU, overflow-safe softplus)
__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_erf_f(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ int wmma_out_row(int i, int ln_h) {
#if RDNA_IRD_GFX12
    return (ln_h << 3) + i;
#else
    return (i << 1) + ln_h;
#endif
}
