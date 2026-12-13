#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (hipkittens_gemm_mxfp4_kernel).
__device__ inline float hip_mxfp4_e2m1(uint8_t nib) {
    static const float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

template <int TILE_M, int TILE_N, int TILE_K>
__global__ void hipkittens_gemm_nvfp4_kernel(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_packed,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k, int group_size
) {
#if defined(__HIPCC__)
    __shared__ float smem_a[TILE_M][TILE_K];
    __shared__ float smem_b[TILE_N][TILE_K];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE_M + ty;
    const int col = blockIdx.x * TILE_N + tx;
    const int groups = k / group_size;
    const int packed_stride = (k + 1) / 2;
    float acc = 0.0f;

    for (int k0 = 0; k0 < k; k0 += TILE_K) {
        const int kk = k0 + tx;
        smem_a[ty][tx] = (row < m && kk < k) ? a[row * k + kk] : 0.0f;
        const int bk = k0 + ty;
        float b_val = 0.0f;
        if (col < n && bk < k) {
            const uint8_t packed = b_packed[col * packed_stride + (bk >> 1)];
            const uint8_t nib = ((bk & 1) == 0) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
            b_val = hip_mxfp4_e2m1(nib) * scales[col * groups + (bk / group_size)];
        }
        smem_b[tx][ty] = b_val;
        __syncthreads();
        for (int i = 0; i < TILE_K; ++i) acc += smem_a[ty][i] * smem_b[tx][i];
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = acc;
#else
    (void)a; (void)b_packed; (void)scales; (void)c; (void)m; (void)n; (void)k; (void)group_size;
#endif
}
