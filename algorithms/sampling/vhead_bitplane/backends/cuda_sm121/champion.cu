#include <cuda_runtime.h>
#include <stdint.h>

// SM121 Champion extracted from engine/cuda/nie_vhead_bitplane_argmax.cu:
// Ordered float->uint32 key atomic/warp argmax over LM head projections.
__device__ __forceinline__ uint32_t vhead_float_to_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ void __launch_bounds__(256) vhead_bitplane_sm121_kernel(
    int rows, int vocab, int dim,
    const float* __restrict__ x,
    const float* __restrict__ lm_head_w,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (r >= rows) return;

    const float* xr = x + static_cast<size_t>(r) * dim;
    float best_val = -1e30f;
    int best_id = 0x7fffffff;

    for (int v = tid; v < vocab; v += blockDim.x) {
        const float* wr = lm_head_w + static_cast<size_t>(v) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot = fmaf(xr[d], wr[d], dot);
        if (dot > best_val || (dot == best_val && v < best_id)) {
            best_val = dot;
            best_id = v;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_val, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (ov > best_val || (ov == best_val && oi < best_id)) {
            best_val = ov;
            best_id = oi;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int sh_i[8];
    if (lane == 0) {
        sh_v[warp] = best_val;
        sh_i[warp] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = sh_v[0];
        int fi = sh_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_v[w] > fv || (sh_v[w] == fv && sh_i[w] < fi)) {
                fv = sh_v[w];
                fi = sh_i[w];
            }
        }
        out[r * 2 + 0] = static_cast<float>(fi);
        out[r * 2 + 1] = fv;
    }
}

extern "C" void vhead_bitplane_cuda_launch(
    int rows, int vocab, int dim, const float* x, const float* lm_head_w, float* out, cudaStream_t stream
) {
    vhead_bitplane_sm121_kernel<<<rows, 256, 0, stream>>>(rows, vocab, dim, x, lm_head_w, out);
}
