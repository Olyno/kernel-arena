#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_early_abort.cu & dspine_gpu.cu.
__global__ void __launch_bounds__(256, 2) dflash2_dspine_probe_sm121_kernel(
    int rows, int dim,
    const float* __restrict__ hidden,
    const int32_t* __restrict__ parent_idx,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (r >= rows) return;

    const int pf = parent_idx[r];
    const float* cur = hidden + static_cast<size_t>(r) * dim;
    const float* ref = (pf >= 0 && pf < rows) ? (hidden + static_cast<size_t>(pf) * dim) : cur;

    float sc = 0.0f, sr = 0.0f, dt = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float vc = cur[i];
        const float vr = ref[i];
        sc += vc * vc;
        sr += vr * vr;
        dt += vc * vr;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sc += __shfl_xor_sync(0xffffffffu, sc, off);
        sr += __shfl_xor_sync(0xffffffffu, sr, off);
        dt += __shfl_xor_sync(0xffffffffu, dt, off);
    }

    __shared__ float sh_c[8], sh_r[8], sh_d[8];
    if (lane == 0) {
        sh_c[warp] = sc;
        sh_r[warp] = sr;
        sh_d[warp] = dt;
    }
    __syncthreads();

    if (tid == 0) {
        float tc = 0.0f, tr = 0.0f, td = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tc += sh_c[w];
            tr += sh_r[w];
            td += sh_d[w];
        }
        out[r * 2 + 0] = sqrtf(tc / static_cast<float>(dim));
        const float denom = sqrtf(tc * tr);
        out[r * 2 + 1] = (denom > 1e-12f) ? (td / denom) : 0.0f;
    }
}

extern "C" void dflash2_dspine_cuda_launch(
    int rows, int dim, const float* hidden, const int32_t* parent_idx, float* out, cudaStream_t stream
) {
    dflash2_dspine_probe_sm121_kernel<<<rows, 256, 0, stream>>>(rows, dim, hidden, parent_idx, out);
}
