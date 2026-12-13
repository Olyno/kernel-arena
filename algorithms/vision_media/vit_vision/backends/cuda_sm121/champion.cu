#include <cuda_runtime.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_vision.cu (nie_vision_linear_f32_kernel).
static constexpr int VIS_BM = 32;
static constexpr int VIS_BN = 32;
static constexpr int VIS_BK = 16;

__global__ void __launch_bounds__(256) vit_vision_linear_gelu_kernel(
    const float* __restrict__ a,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ c,
    int m, int n, int k
) {
    __shared__ float as[VIS_BM][VIS_BK + 1];
    __shared__ float bs[VIS_BN][VIS_BK + 1];

    const int ty = static_cast<int>(threadIdx.y);
    const int tx = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * VIS_BM + ty * 2;
    const int col0 = static_cast<int>(blockIdx.x) * VIS_BN + tx * 2;
    const int tid = ty * 16 + tx;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    const int la_r = tid >> 4;
    const int la_c = tid & 15;

    for (int k0 = 0; k0 < k; k0 += VIS_BK) {
        const int kc = k0 + la_c;
        const int r_a0 = static_cast<int>(blockIdx.y) * VIS_BM + la_r;
        const int r_a1 = r_a0 + 16;
        as[la_r][la_c] = (r_a0 < m && kc < k) ? a[static_cast<size_t>(r_a0) * k + kc] : 0.0f;
        as[la_r + 16][la_c] = (r_a1 < m && kc < k) ? a[static_cast<size_t>(r_a1) * k + kc] : 0.0f;

        const int r_b0 = static_cast<int>(blockIdx.x) * VIS_BN + la_r;
        const int r_b1 = r_b0 + 16;
        bs[la_r][la_c] = (r_b0 < n && kc < k) ? w[static_cast<size_t>(r_b0) * k + kc] : 0.0f;
        bs[la_r + 16][la_c] = (r_b1 < n && kc < k) ? w[static_cast<size_t>(r_b1) * k + kc] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < VIS_BK; ++kk) {
            const float a0 = as[ty * 2][kk];
            const float a1 = as[ty * 2 + 1][kk];
            const float b0 = bs[tx * 2][kk];
            const float b1 = bs[tx * 2 + 1][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    constexpr float kInvSqrt2 = 0.7071067811865475f;
    auto gelu = [&](float v) { return 0.5f * v * (1.0f + erff(v * kInvSqrt2)); };
    if (row0 < m && col0 < n) c[static_cast<size_t>(row0) * n + col0] = gelu(acc00 + bias[col0]);
    if (row0 < m && col0 + 1 < n) c[static_cast<size_t>(row0) * n + col0 + 1] = gelu(acc01 + bias[col0 + 1]);
    if (row0 + 1 < m && col0 < n) c[static_cast<size_t>(row0 + 1) * n + col0] = gelu(acc10 + bias[col0]);
    if (row0 + 1 < m && col0 + 1 < n) c[static_cast<size_t>(row0 + 1) * n + col0 + 1] = gelu(acc11 + bias[col0 + 1]);
}

extern "C" void vit_vision_cuda_launch(
    int m, int n, int k, const float* a, const float* w, const float* bias, float* out, cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((n + VIS_BN - 1) / VIS_BN, (m + VIS_BM - 1) / VIS_BM);
    vit_vision_linear_gelu_kernel<<<grid, block, 0, stream>>>(a, w, bias, out, m, n, k);
}
