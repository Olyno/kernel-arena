#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (hip_monomoe_ffn_fused_kernel).
__global__ void hip_monomoe_ffn_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ e_gate_w,
    const float* __restrict__ e_up_w,
    const float* __restrict__ e_down_w,
    float* __restrict__ out,
    int tokens, int hidden, int inter, int top_k
) {
#if defined(__HIPCC__)
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= tokens || inter > 2048) return;
    __shared__ float lds_act[2048];
    const float* xr = x + static_cast<size_t>(row) * hidden;
    float* yr = out + static_cast<size_t>(row) * hidden;
    for (int c = tid; c < hidden; c += blockDim.x) yr[c] = 0.0f;
    __syncthreads();

    for (int ki = 0; ki < top_k; ++ki) {
        const int ex = expert_ids[row * top_k + ki];
        const float wt = expert_weights[row * top_k + ki];
        const float* gw = e_gate_w + static_cast<size_t>(ex) * inter * hidden;
        const float* uw = e_up_w + static_cast<size_t>(ex) * inter * hidden;
        const float* dw = e_down_w + static_cast<size_t>(ex) * hidden * inter;
        for (int j = tid; j < inter; j += blockDim.x) {
            float ga = 0.0f, ua = 0.0f;
            for (int c = 0; c < hidden; ++c) {
                ga += gw[j * hidden + c] * xr[c];
                ua += uw[j * hidden + c] * xr[c];
            }
            lds_act[j] = (ga / (1.0f + expf(-ga))) * ua;
        }
        __syncthreads();
        for (int c = tid; c < hidden; c += blockDim.x) {
            float da = 0.0f;
            for (int j = 0; j < inter; ++j) da += dw[c * inter + j] * lds_act[j];
            yr[c] += wt * da;
        }
        __syncthreads();
    }
#else
    (void)x; (void)expert_ids; (void)expert_weights; (void)e_gate_w; (void)e_up_w; (void)e_down_w;
    (void)out; (void)tokens; (void)hidden; (void)inter; (void)top_k;
#endif
}
