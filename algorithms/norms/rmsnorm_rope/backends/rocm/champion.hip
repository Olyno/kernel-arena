#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip.
__global__ void hip_rmsnorm_rope_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ out,
    int B, int H, int D, int rope_dim, float eps
) {
#if defined(__HIPCC__)
    const int bh = blockIdx.x;
    const int b = bh / H;
    if (b >= B || threadIdx.x != 0) return;
    const int base = bh * D;
    const int half_rope = rope_dim >> 1;
    float sq = 0.0f;
    for (int d = 0; d < D; ++d) sq += x[base + d] * x[base + d];
    const float inv = rsqrtf(sq / static_cast<float>(D) + eps);
    const float* cp = cos_tab + b * half_rope;
    const float* sp = sin_tab + b * half_rope;
    for (int i = 0; i < half_rope; ++i) {
        const float x0 = x[base + 2 * i] * inv * weight[2 * i];
        const float x1 = x[base + 2 * i + 1] * inv * weight[2 * i + 1];
        out[base + 2 * i] = x0 * cp[i] - x1 * sp[i];
        out[base + 2 * i + 1] = x0 * sp[i] + x1 * cp[i];
    }
    for (int d = rope_dim; d < D; ++d) out[base + d] = x[base + d] * inv * weight[d];
#else
    (void)x; (void)weight; (void)cos_tab; (void)sin_tab; (void)out;
    (void)B; (void)H; (void)D; (void)rope_dim; (void)eps;
#endif
}
