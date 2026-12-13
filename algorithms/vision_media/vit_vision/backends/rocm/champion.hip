#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (vision linear GELU).
__global__ void hip_vit_vision_linear_gelu_kernel(
    const float* __restrict__ a,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int m, int n, int k
) {
#if defined(__HIPCC__)
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    float acc = bias ? bias[col] : 0.0f;
    for (int i = 0; i < k; ++i) acc += a[static_cast<size_t>(row) * k + i] * w[static_cast<size_t>(col) * k + i];
    out[static_cast<size_t>(row) * n + col] = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865475f));
#else
    (void)a; (void)w; (void)bias; (void)out; (void)m; (void)n; (void)k;
#endif
}
