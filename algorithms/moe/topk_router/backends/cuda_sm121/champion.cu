// SM121 Challenger (`topk_router_vec4_exp2`) for moe/topk_router:
// 1. Specializes VEC_ITERS (4 for E<=128, 8 for E<=256, 16 for E<=512) to cut register/loop overhead.
// 2. Coalesced float4 vectorized loads when num_experts <= 128 and aligned, preserving exact tie-break idx.
// 3. Hardware exp2f softmax + 2-warp CTAs (64 threads -> 64 balanced CTAs) + parallel Top-K output. Zero spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

template <int NE_PER_LANE, bool USE_FLOAT4>
__global__ void __launch_bounds__(64, 4) topk_router_opt_kernel(
    int num_tokens,
    int num_experts,
    int top_k,
    const float* __restrict__ logits,
    float* __restrict__ out
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 2 + warp_in_blk;
    if (row >= num_tokens) return;

    const float* row_logits = logits + static_cast<size_t>(row) * num_experts;
    float lv[NE_PER_LANE];
    int li[NE_PER_LANE];
    float local_max = -1e30f;

    if (USE_FLOAT4 && NE_PER_LANE == 4) {
        const int base = lane * 4;
        if (base + 3 < num_experts) {
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(row_logits) + lane);
            lv[0] = v4.x;
            lv[1] = v4.y;
            lv[2] = v4.z;
            lv[3] = v4.w;
        } else {
            lv[0] = (base + 0 < num_experts) ? __ldg(row_logits + base + 0) : -1e30f;
            lv[1] = (base + 1 < num_experts) ? __ldg(row_logits + base + 1) : -1e30f;
            lv[2] = (base + 2 < num_experts) ? __ldg(row_logits + base + 2) : -1e30f;
            lv[3] = (base + 3 < num_experts) ? __ldg(row_logits + base + 3) : -1e30f;
        }
        li[0] = base + 0; li[1] = base + 1; li[2] = base + 2; li[3] = base + 3;
        local_max = fmaxf(fmaxf(lv[0], lv[1]), fmaxf(lv[2], lv[3]));
    } else {
#pragma unroll
        for (int i = 0; i < NE_PER_LANE; ++i) {
            const int idx = i * 32 + lane;
            const float v = (idx < num_experts) ? __ldg(row_logits + idx) : -1e30f;
            lv[i] = v;
            li[i] = idx;
            local_max = fmaxf(local_max, v);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }

    constexpr float kLog2E = 1.4426950408889634f;
    const float max_l2e = local_max * kLog2E;
    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < NE_PER_LANE; ++i) {
        const float p = (li[i] < num_experts) ? exp2f(fmaf(lv[i], kLog2E, -max_l2e)) : 0.0f;
        lv[i] = p;
        local_sum += p;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    }
    const float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
#pragma unroll
    for (int i = 0; i < NE_PER_LANE; ++i) lv[i] *= inv_sum;

    __shared__ int sh_idx[2][32];
    __shared__ float sh_val[2][32];
    float top_sum = 0.0f;

    for (int r = 0; r < top_k; ++r) {
        float best_v = -1.0f;
        int best_i = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < NE_PER_LANE; ++i) {
            if (li[i] < num_experts && (lv[i] > best_v || (lv[i] == best_v && li[i] < best_i))) {
                best_v = lv[i];
                best_i = li[i];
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
        if (lane == 0 && r < 32) {
            sh_idx[warp_in_blk][r] = best_i;
            sh_val[warp_in_blk][r] = best_v;
        }
        top_sum += best_v;
#pragma unroll
        for (int i = 0; i < NE_PER_LANE; ++i) {
            if (li[i] == best_i) lv[i] = -1.0f;
        }
    }
    __syncwarp();

    float* o_ptr = out + static_cast<size_t>(row) * top_k * 2;
    const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
    if (top_k <= 32) {
        if (lane < top_k) {
            o_ptr[lane * 2] = static_cast<float>(sh_idx[warp_in_blk][lane]);
            o_ptr[lane * 2 + 1] = sh_val[warp_in_blk][lane] * inv_top;
        }
    }
}

}  // namespace

extern "C" void topk_router_cuda_launch(
    int num_tokens, int num_experts, int top_k,
    const float* logits, float* out, cudaStream_t stream
) {
    const int grid = (num_tokens + 1) / 2;
    const bool align4 = ((num_experts & 3) == 0) && ((((uintptr_t)logits) & 15u) == 0u);
    if (num_experts <= 128 && top_k <= 32) {
        if (align4) topk_router_opt_kernel<4, true><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
        else topk_router_opt_kernel<4, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
    } else if (num_experts <= 256 && top_k <= 32) {
        topk_router_opt_kernel<8, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
    } else {
        topk_router_opt_kernel<16, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
    }
}
