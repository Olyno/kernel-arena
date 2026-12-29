#pragma once

// PTX L2 cache-hint helpers for streaming SM121a FITQ 2.0 weight cp.async loads.
// Modes: 0 = default cp.async.cg, 1 = L2::evict_first, 2 = L2::128B,
//        3 = L2::128B + L2::evict_first.

#include "fitq_decode.cuh"

namespace fitq2 {

constexpr int CACHE_HINT_DEFAULT = 0;
constexpr int CACHE_HINT_EVICT_FIRST = 1;
constexpr int CACHE_HINT_L2_128B = 2;
constexpr int CACHE_HINT_EVICT_128B = 3;

__device__ __forceinline__ uint64_t fitq_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// The widest (>20-word, fq3) mode prefetches future weight lines into L2
// while the current slab is decoded; 16/20-word modes stay on staged cp.async alone.
__device__ __forceinline__ void fitq_prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

template <int CACHE_HINT>
__device__ __forceinline__ void cp_async16_cg_hint(
    void* dst,
    const void* src,
    const uint64_t pol
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    if constexpr (CACHE_HINT == CACHE_HINT_EVICT_FIRST) {
        asm volatile(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
            :: "r"(sa), "l"(src), "l"(pol)
        );
    } else if constexpr (CACHE_HINT == CACHE_HINT_L2_128B) {
        asm volatile(
            "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
            :: "r"(sa), "l"(src)
        );
    } else if constexpr (CACHE_HINT == CACHE_HINT_EVICT_128B) {
        asm volatile(
            "cp.async.cg.shared.global.L2::128B.L2::cache_hint [%0], [%1], 16, %2;\n"
            :: "r"(sa), "l"(src), "l"(pol)
        );
    } else {
        (void)pol;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
    }
#else
    (void)pol;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

}  // namespace fitq2
