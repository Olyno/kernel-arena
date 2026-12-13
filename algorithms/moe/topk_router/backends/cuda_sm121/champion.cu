#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Champion extracted from engine/cuda/nie_act_router.cu:
// Zero-SMEM warp-register softmax + top-K selection (up to 512 experts per warp).
__global__ void __launch_bounds__(32) topk_router_sm121_kernel(
    int num_tokens,
    int num_experts,
    int top_k,
    const float* __restrict__ logits,
    float* __restrict__ out
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_tokens) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const float* row_logits = logits + static_cast<size_t>(row) * num_experts;

    float lv[16];
    float local_max = -1e30f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = i * 32 + lane;
        const float v = (idx < num_experts) ? row_logits[idx] : -1e30f;
        lv[i] = v;
        if (v > local_max) local_max = v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }

    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = i * 32 + lane;
        const float p = (idx < num_experts) ? expf(lv[i] - local_max) : 0.0f;
        lv[i] = p;
        local_sum += p;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    }
    const float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) lv[i] *= inv_sum;

    float top_sum = 0.0f;
    float* o_ptr = out + static_cast<size_t>(row) * top_k * 2;
    for (int r = 0; r < top_k; ++r) {
        float best_v = -1.0f;
        int best_i = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = i * 32 + lane;
            if (idx < num_experts && (lv[i] > best_v || (lv[i] == best_v && idx < best_i))) {
                best_v = lv[i];
                best_i = idx;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            o_ptr[r * 2] = static_cast<float>(best_i);
            o_ptr[r * 2 + 1] = best_v;
        }
        top_sum += best_v;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i * 32 + lane == best_i) lv[i] = -1.0f;
        }
    }
    if (lane == 0 && top_sum > 0.0f) {
        const float inv_top = 1.0f / top_sum;
        for (int r = 0; r < top_k; ++r) o_ptr[r * 2 + 1] *= inv_top;
    }
}

extern "C" void topk_router_cuda_launch(
    int num_tokens, int num_experts, int top_k,
    const float* logits, float* out, cudaStream_t stream
) {
    topk_router_sm121_kernel<<<num_tokens, 32, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
}
