#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_sampler_fused.cu:
// Ordered bit-key warp Top-K & temperature-scaled probability reduction.
__global__ void __launch_bounds__(256) fused_sampler_cuda_kernel(
    int rows, int vocab, int top_k, float temp,
    const float* __restrict__ logits,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (r >= rows) return;

    const float* row = logits + static_cast<size_t>(r) * vocab;
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
    __shared__ float sh_max[8];
    __shared__ int sh_id[8];
    __shared__ float sh_top[64];

    float local_m = -1e30f;
    int local_id = 0x7fffffff;
    for (int v = tid; v < vocab; v += blockDim.x) {
        const float lv = row[v];
        if (lv > local_m || (lv == local_m && v < local_id)) {
            local_m = lv;
            local_id = v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, local_m, off);
        const int oi = __shfl_down_sync(0xffffffffu, local_id, off);
        if (ov > local_m || (ov == local_m && oi < local_id)) {
            local_m = ov;
            local_id = oi;
        }
    }
    if (lane == 0) {
        sh_max[warp] = local_m;
        sh_id[warp] = local_id;
    }
    __syncthreads();

    if (tid == 0) {
        float g_max = sh_max[0];
        int g_id = sh_id[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_max[w] > g_max || (sh_max[w] == g_max && sh_id[w] < g_id)) {
                g_max = sh_max[w];
                g_id = sh_id[w];
            }
        }
        sh_max[0] = g_max;
        sh_id[0] = g_id;
    }
    __syncthreads();

    if (tid == 0) {
        const float top1_v = sh_max[0];
        float prev_cut = 1e30f;
        int prev_id = -1;
        sh_top[0] = top1_v;
        const int k_cap = (top_k < 64) ? top_k : 64;
        for (int k = 1; k < k_cap; ++k) {
            prev_cut = sh_top[k - 1];
            prev_id = (k == 1) ? sh_id[0] : prev_id;
            float nxt = -1e30f;
            int nxt_i = 0x7fffffff;
            for (int v = 0; v < vocab; ++v) {
                const float lv = row[v];
                if ((lv < prev_cut || (lv == prev_cut && v > prev_id)) &&
                    (lv > nxt || (lv == nxt && v < nxt_i))) {
                    nxt = lv;
                    nxt_i = v;
                }
            }
            sh_top[k] = nxt;
            prev_id = nxt_i;
        }
        float sum_e = 0.0f;
        const float m_s = top1_v * inv_temp;
        for (int k = 0; k < k_cap; ++k) sum_e += expf(sh_top[k] * inv_temp - m_s);
        out[r * 2 + 0] = static_cast<float>(sh_id[0]);
        out[r * 2 + 1] = 1.0f / sum_e;
    }
}

extern "C" void fused_sampler_cuda_launch(
    int rows, int vocab, int top_k, float temp, const float* logits, float* out, cudaStream_t stream
) {
    fused_sampler_cuda_kernel<<<rows, 256, 0, stream>>>(rows, vocab, top_k, temp, logits, out);
}
