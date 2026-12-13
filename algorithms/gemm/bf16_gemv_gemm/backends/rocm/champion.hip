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
#include <string.h>

__device__ inline float hip_round_bf16(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float out = 0.0f;
    memcpy(&out, &u, sizeof(out));
    return out;
}

__global__ void hip_bf16_gemm_kernel(
    const float* __restrict__ a,
    const float* __restrict__ w,
    float* __restrict__ out,
    int m, int n, int k
) {
#if defined(__HIPCC__)
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) {
        acc += hip_round_bf16(a[row * k + i]) * hip_round_bf16(w[col * k + i]);
    }
    out[row * n + col] = acc;
#else
    (void)a; (void)w; (void)out; (void)m; (void)n; (void)k;
#endif
}
