// ROCm HIP Champion for sampling/vhead_bitplane:
// Wave-cooperative ordered float->uint32 bitplane argmax over LM-head projections.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

template <int WAVE_SIZE>
__global__ void hip_vhead_bitplane_kernel(
    int rows, int vocab, int dim,
    const float* __restrict__ x,
    const float* __restrict__ lm_head_w,
    float* __restrict__ out
) {
#if defined(__HIPCC__)
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % WAVE_SIZE;
    const int wave = tid / WAVE_SIZE;
    if (r >= rows) return;

    const float* xr = x + static_cast<size_t>(r) * dim;
    float best_val = -1e30f;
    int best_id = 0x7fffffff;

    for (int v = tid; v < vocab; v += static_cast<int>(blockDim.x)) {
        const float* wr = lm_head_w + static_cast<size_t>(v) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) {
            dot = fmaf(xr[d], wr[d], dot);
        }
        if (dot > best_val || (dot == best_val && v < best_id)) {
            best_val = dot;
            best_id = v;
        }
    }

    for (int off = WAVE_SIZE >> 1; off > 0; off >>= 1) {
        const float ov = __shfl_down(best_val, off, WAVE_SIZE);
        const int oi = __shfl_down(best_id, off, WAVE_SIZE);
        if (ov > best_val || (ov == best_val && oi < best_id)) {
            best_val = ov;
            best_id = oi;
        }
    }

    __shared__ float sh_v[16];
    __shared__ int sh_i[16];
    if (lane == 0) {
        sh_v[wave] = best_val;
        sh_i[wave] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        const int n_waves = static_cast<int>(blockDim.x) / WAVE_SIZE;
        float fv = sh_v[0];
        int fi = sh_i[0];
        for (int w = 1; w < n_waves; ++w) {
            if (sh_v[w] > fv || (sh_v[w] == fv && sh_i[w] < fi)) {
                fv = sh_v[w];
                fi = sh_i[w];
            }
        }
        out[r * 2 + 0] = static_cast<float>(fi);
        out[r * 2 + 1] = fv;
    }
#else
    (void)rows; (void)vocab; (void)dim; (void)x; (void)lm_head_w; (void)out;
#endif
}
