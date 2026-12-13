#pragma once
#include <cmath>
#include <cstdint>
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif

// SYCL Champion extracted from engine/backend/sycl_xmx_kernels.hpp.
namespace nie_arena {
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
inline void launch_xmx_bf16_gemm(
    sycl::queue& q, const float* a, const float* w, float* out, int m, int n, int k
) {
    q.parallel_for(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n)), [=](sycl::id<2> idx) {
        const int row = static_cast<int>(idx[0]);
        const int col = static_cast<int>(idx[1]);
        float acc = 0.0f;
        for (int i = 0; i < k; ++i) {
            acc += static_cast<float>(sycl::half(a[row * k + i])) * static_cast<float>(sycl::half(w[col * k + i]));
        }
        out[row * n + col] = acc;
    });
}
#endif
}
