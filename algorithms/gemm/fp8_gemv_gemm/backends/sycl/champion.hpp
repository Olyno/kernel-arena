#pragma once
#include <cmath>
#include <cstdint>
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif

// SYCL Champion extracted from engine/backend/sycl_xmx_kernels.hpp (XMX DPAS FP8 GEMM).
namespace nie_arena {
inline float decode_fp8_e4m3(uint8_t v) {
    const int sign = (v & 0x80u) ? -1 : 1;
    const int exp = (v >> 3) & 0x0Fu;
    const int mant = v & 0x07u;
    if (exp == 0 && mant == 0) return 0.0f;
    if (exp == 15 && mant == 7) return 0.0f;
    if (exp == 0) return static_cast<float>(sign) * std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    return static_cast<float>(sign) * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}
#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_DEVICE_ONLY__)
inline void launch_xmx_fp8_gemm(
    sycl::queue& q, const float* a, const uint8_t* w_fp8, const float* scales, float* out,
    int m, int n, int k, int block_size
) {
    const int blocks_per_row = k / block_size;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n)), [=](sycl::id<2> idx) {
        const int row = static_cast<int>(idx[0]);
        const int col = static_cast<int>(idx[1]);
        float acc = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) {
            const int k0 = b * block_size;
            float sub = 0.0f;
            for (int i = 0; i < block_size; ++i) {
                sub += decode_fp8_e4m3(w_fp8[col * k + k0 + i]) * a[row * k + k0 + i];
            }
            acc += sub * scales[col * blocks_per_row + b];
        }
        out[row * n + col] = acc;
    });
}
#endif
}
