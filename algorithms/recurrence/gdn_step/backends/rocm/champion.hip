#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (nie_hip_gdn_flashqla_fused_kernel).
__global__ void hip_gdn_step_kernel(
    const float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int B, int H, int D
) {
#if defined(__HIPCC__)
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (h >= B * H || j >= D) return;
    const float* s_ptr = state + static_cast<size_t>(h) * D * D;
    const float* q_ptr = q + static_cast<size_t>(h) * D;
    const float* k_ptr = k + static_cast<size_t>(h) * D;
    const float a = alpha[h];
    const float b = beta[h];
    float pred = 0.0f;
    for (int i = 0; i < D; ++i) pred += s_ptr[i * D + j] * k_ptr[i];
    const float dj = b * (v[static_cast<size_t>(h) * D + j] - a * pred);
    float acc = 0.0f;
    for (int i = 0; i < D; ++i) acc += (a * s_ptr[i * D + j] + dj * k_ptr[i]) * q_ptr[i];
    out[static_cast<size_t>(h) * D + j] = acc;
#else
    (void)state; (void)q; (void)k; (void)v; (void)alpha; (void)beta; (void)out; (void)B; (void)H; (void)D;
#endif
}
