#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (rmsnorm_hyper_down_fused_kernel).
__global__ void rmsnorm_hyper_down_fused_hip(
    const float* __restrict__ hidden,
    const float* __restrict__ norm_w,
    const float* __restrict__ down_w,
    float* __restrict__ out,
    int rows, int hc, int hidden_size, int low_rank, float eps
) {
#if defined(__HIPCC__)
    __shared__ float sh_ss[256];
    __shared__ float sh_rinv[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows || hc > 8) return;
    const int cols = hc * hidden_size;
    const size_t rbase = static_cast<size_t>(row) * cols;
    for (int s = 0; s < hc; ++s) {
        const size_t soff = static_cast<size_t>(s) * hidden_size;
        float ss = 0.0f;
        for (int c = tid; c < hidden_size; c += blockDim.x) {
            const float xv = hidden[rbase + soff + c];
            ss += xv * xv;
        }
        sh_ss[tid] = ss;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) sh_ss[tid] += sh_ss[tid + stride];
            __syncthreads();
        }
        if (tid == 0) sh_rinv[s] = rsqrtf(sh_ss[0] / static_cast<float>(hidden_size) + eps);
        __syncthreads();
    }
    const float silu_scale = 1.0f / static_cast<float>(hc);
    for (int o = tid; o < low_rank; o += blockDim.x) {
        const float* dw = down_w + static_cast<size_t>(o) * cols;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float rinv = sh_rinv[s];
            const size_t soff = static_cast<size_t>(s) * hidden_size;
            for (int c = 0; c < hidden_size; ++c) {
                const float nx = hidden[rbase + soff + c] * rinv * (1.0f + norm_w[soff + c]);
                acc += nx * dw[soff + c];
            }
        }
        const float v = acc * silu_scale;
        out[static_cast<size_t>(row) * low_rank + o] = v / (1.0f + expf(-v));
    }
#else
    (void)hidden; (void)norm_w; (void)down_w; (void)out; (void)rows; (void)hc; (void)hidden_size; (void)low_rank; (void)eps;
#endif
}
