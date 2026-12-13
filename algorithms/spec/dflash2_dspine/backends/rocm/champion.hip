#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (nie_hip_early_probe_hidden_kernel).
__global__ void nie_hip_early_probe_hidden_kernel(
    const float* __restrict__ hidden,
    const int32_t* __restrict__ parent_idx,
    float* __restrict__ out,
    int rows, int dim
) {
#if defined(__HIPCC__)
    __shared__ float sh_cur[256], sh_ref[256], sh_dot[256];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const int pf = parent_idx[r];
    const float* cur = hidden + static_cast<size_t>(r) * dim;
    const float* ref = (pf >= 0 && pf < rows) ? (hidden + static_cast<size_t>(pf) * dim) : cur;
    float sc = 0.0f, sr = 0.0f, dt = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float vc = cur[i], vr = ref[i];
        sc += vc * vc; sr += vr * vr; dt += vc * vr;
    }
    sh_cur[tid] = sc; sh_ref[tid] = sr; sh_dot[tid] = dt;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) { sh_cur[tid] += sh_cur[tid + s]; sh_ref[tid] += sh_ref[tid + s]; sh_dot[tid] += sh_dot[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        out[r * 2 + 0] = sqrtf(sh_cur[0] / static_cast<float>(dim));
        const float denom = sqrtf(sh_cur[0] * sh_ref[0]);
        out[r * 2 + 1] = (denom > 1e-12f) ? (sh_dot[0] / denom) : 0.0f;
    }
#else
    (void)hidden; (void)parent_idx; (void)out; (void)rows; (void)dim;
#endif
}
