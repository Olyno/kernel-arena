#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (hipkittens_gemm_fp8_kernel).
__device__ inline float hip_fp8_e4m3(uint8_t v) {
    const int sign = (v & 0x80u) ? -1 : 1;
    const int exp = (v >> 3) & 0x0Fu;
    const int mant = v & 0x07u;
    if (exp == 0 && mant == 0) return 0.0f;
    if (exp == 15 && mant == 7) return 0.0f;
    if (exp == 0) return static_cast<float>(sign) * ldexpf(static_cast<float>(mant) / 8.0f, -6);
    return static_cast<float>(sign) * ldexpf(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

template <int TILE_M, int TILE_N, int TILE_K>
__global__ void hipkittens_gemm_fp8_kernel(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k, int block_size
) {
#if defined(__HIPCC__)
    __shared__ float smem_a[TILE_M][TILE_K];
    __shared__ float smem_b[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE_M + ty;
    const int col = blockIdx.x * TILE_N + tx;
    const int blocks_per_row = k / block_size;
    float acc = 0.0f;

    for (int k0 = 0; k0 < k; k0 += TILE_K) {
        const int ak = k0 + tx;
        smem_a[ty][tx] = (row < m && ak < k) ? a[row * k + ak] : 0.0f;
        const int bk = k0 + ty;
        smem_b[tx][ty] = (col < n && bk < k)
            ? hip_fp8_e4m3(b_fp8[col * k + bk]) * scales[col * blocks_per_row + (bk / block_size)]
            : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE_K; ++i) acc += smem_a[ty][i] * smem_b[tx][i];
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = acc;
#else
    (void)a; (void)b_fp8; (void)scales; (void)c; (void)m; (void)n; (void)k; (void)block_size;
#endif
}
