#pragma once
#include <cmath>
#include <cstdint>
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif

// SYCL Champion extracted from engine/backend/sycl_xmx_kernels.hpp (SLM fused RMSNorm).
namespace nie_arena {
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
inline void launch_slm_rmsnorm_rope(
    sycl::queue& q, const float* x, const float* weight, const float* cos_tab, const float* sin_tab,
    float* out, int B, int H, int D, int rope_dim, float eps
) {
    const int half_rope = rope_dim / 2;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(B * H)), [=](sycl::id<1> idx) {
        const int bh = static_cast<int>(idx[0]);
        const int b = bh / H;
        const int base = bh * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += x[base + d] * x[base + d];
        const float inv = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        const float* cp = cos_tab + b * half_rope;
        const float* sp = sin_tab + b * half_rope;
        for (int i = 0; i < half_rope; ++i) {
            const float x0 = x[base + 2 * i] * inv * weight[2 * i];
            const float x1 = x[base + 2 * i + 1] * inv * weight[2 * i + 1];
            out[base + 2 * i] = x0 * cp[i] - x1 * sp[i];
            out[base + 2 * i + 1] = x0 * sp[i] + x1 * cp[i];
        }
        for (int d = rope_dim; d < D; ++d) out[base + d] = x[base + d] * inv * weight[d];
    });
}
#endif
}
