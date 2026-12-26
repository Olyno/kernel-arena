// Single-CTA SM121a sigmoid + bias-shifted top-k expert router with active union bitmap.
// Supports M=1..32, num_experts<=128, top_k<=16, norm_topk_prob, routed_scaling_factor.
// Zero PTX spills, zero global atomics, exact lower-index tie breaking.
#include "sigmoid_bias_router.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kMaxExperts = 128;
constexpr int kMaxTopK = 16;
constexpr int kMaxTokens = 32;
constexpr float kNormEps = 1e-8f;
constexpr float kNegInf = -3.402823466e+38f;

template <int BLOCK_WARPS, bool USE_FLOAT4>
__global__ void __launch_bounds__(BLOCK_WARPS * 32) topk_router_sigmoid_bias_union_kernel(
    int num_tokens,
    int num_experts,
    int top_k,
    int norm_topk_prob,
    float routed_scaling_factor,
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_weights,
    uint32_t* __restrict__ out_union_bits,
    int32_t* __restrict__ out_union_ids,
    int32_t* __restrict__ out_union_cnt
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    __shared__ uint32_t sh_bits[4];
    __shared__ int32_t sh_idx[BLOCK_WARPS][kMaxTopK];
    __shared__ float sh_val[BLOCK_WARPS][kMaxTopK];

    if (BLOCK_WARPS > 1) {
        if (warp_id == 0 && lane < 4) sh_bits[lane] = 0u;
        __syncthreads();
    }

    uint32_t local_bits[4] = {0u, 0u, 0u, 0u};

    if (warp_id < num_tokens) {
        const float* row_logits = logits + static_cast<size_t>(warp_id) * num_experts;
        const int base = lane * 4;
        float raw_sc[4];
        float sel_sc[4];
        int exp_id[4];

        if (USE_FLOAT4) {
            const float4 lg4 = __ldg(reinterpret_cast<const float4*>(row_logits) + lane);
            const float4 b4 = (bias != nullptr)
                ? __ldg(reinterpret_cast<const float4*>(bias) + lane)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float lg_arr[4] = {lg4.x, lg4.y, lg4.z, lg4.w};
            const float b_arr[4] = {b4.x, b4.y, b4.z, b4.w};

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int eid = base + i;
                const float sc = 1.0f / (1.0f + expf(-lg_arr[i]));
                exp_id[i] = eid;
                raw_sc[i] = sc;
                sel_sc[i] = sc + b_arr[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int eid = base + i;
                exp_id[i] = eid;
                if (eid < num_experts) {
                    const float lg = __ldg(row_logits + eid);
                    const float b = (bias != nullptr) ? __ldg(bias + eid) : 0.0f;
                    const float sc = 1.0f / (1.0f + expf(-lg));
                    raw_sc[i] = sc;
                    sel_sc[i] = sc + b;
                } else {
                    raw_sc[i] = 0.0f;
                    sel_sc[i] = kNegInf;
                }
            }
        }

        float top_sum = 0.0f;

        for (int slot = 0; slot < top_k; ++slot) {
            float best_sel = kNegInf;
            float best_raw = 0.0f;
            int best_id = 0x7fffffff;

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const bool valid = (exp_id[i] < num_experts);
                const bool better = (sel_sc[i] > best_sel)
                    || (sel_sc[i] == best_sel && exp_id[i] < best_id);
                if (valid && better) {
                    best_sel = sel_sc[i];
                    best_raw = raw_sc[i];
                    best_id = exp_id[i];
                }
            }

#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
                const float ov_raw = __shfl_xor_sync(0xffffffffu, best_raw, off);
                const int oi = __shfl_xor_sync(0xffffffffu, best_id, off);
                if (ov_sel > best_sel || (ov_sel == best_sel && oi < best_id)) {
                    best_sel = ov_sel;
                    best_raw = ov_raw;
                    best_id = oi;
                }
            }

            if (lane == 0) {
                sh_idx[warp_id][slot] = best_id;
                sh_val[warp_id][slot] = best_raw;
                if (best_id >= 0 && best_id < kMaxExperts) {
                    const int word_idx = best_id >> 5;
                    const uint32_t bit = 1u << (best_id & 31);
                    if (BLOCK_WARPS > 1) {
                        atomicOr(&sh_bits[word_idx], bit);
                    } else {
                        local_bits[word_idx] |= bit;
                    }
                }
            }
            top_sum += best_raw;

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (exp_id[i] == best_id) sel_sc[i] = kNegInf;
            }
        }
        __syncwarp();

        const float denom = (top_sum > kNormEps) ? top_sum : kNormEps;
        const float weight_scale = (norm_topk_prob != 0)
            ? (routed_scaling_factor / denom)
            : routed_scaling_factor;

        if (lane < top_k) {
            const size_t out_off = static_cast<size_t>(warp_id) * top_k + lane;
            out_indices[out_off] = sh_idx[warp_id][lane];
            out_weights[out_off] = sh_val[warp_id][lane] * weight_scale;
        }
    }

    if (BLOCK_WARPS > 1) {
        __syncthreads();
    }

    if (warp_id == 0) {
        const uint32_t sh_w = (BLOCK_WARPS > 1 && lane < 4) ? sh_bits[lane] : 0u;
        const uint32_t words[4] = {
            (BLOCK_WARPS > 1) ? __shfl_sync(0xffffffffu, sh_w, 0) : __shfl_sync(0xffffffffu, local_bits[0], 0),
            (BLOCK_WARPS > 1) ? __shfl_sync(0xffffffffu, sh_w, 1) : __shfl_sync(0xffffffffu, local_bits[1], 0),
            (BLOCK_WARPS > 1) ? __shfl_sync(0xffffffffu, sh_w, 2) : __shfl_sync(0xffffffffu, local_bits[2], 0),
            (BLOCK_WARPS > 1) ? __shfl_sync(0xffffffffu, sh_w, 3) : __shfl_sync(0xffffffffu, local_bits[3], 0)
        };

        if (out_union_bits != nullptr && lane < 4) {
            out_union_bits[lane] = words[lane];
        }

        if (out_union_ids != nullptr || out_union_cnt != nullptr) {
            int running = 0;

#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t word = words[w];
                const int has_bit = static_cast<int>((word >> lane) & 1u);
                if (out_union_ids != nullptr && has_bit != 0) {
                    const uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
                    const int dst = running + __popc(word & lower_mask);
                    if (dst < num_experts) {
                        out_union_ids[dst] = w * 32 + lane;
                    }
                }
                running += __popc(word);
            }

            if (out_union_cnt != nullptr && lane == 0) {
                *out_union_cnt = running;
            }
        }
    }
}

template <int BLOCK_WARPS>
void launch_specialized(
    int num_tokens,
    int num_experts,
    int top_k,
    int norm_topk_prob,
    float routed_scaling_factor,
    const float* logits,
    const float* bias,
    int32_t* out_indices,
    float* out_weights,
    uint32_t* out_union_bits,
    int32_t* out_union_ids,
    int32_t* out_union_cnt,
    cudaStream_t stream
) {
    const bool logits_aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    const bool bias_aligned = (bias == nullptr)
        || ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);
    const bool use_float4 = (num_experts == kMaxExperts) && logits_aligned && bias_aligned;

    if (use_float4) {
        topk_router_sigmoid_bias_union_kernel<BLOCK_WARPS, true>
            <<<1, BLOCK_WARPS * 32, 0, stream>>>(
                num_tokens,
                num_experts,
                top_k,
                norm_topk_prob,
                routed_scaling_factor,
                logits,
                bias,
                out_indices,
                out_weights,
                out_union_bits,
                out_union_ids,
                out_union_cnt
            );
    } else {
        topk_router_sigmoid_bias_union_kernel<BLOCK_WARPS, false>
            <<<1, BLOCK_WARPS * 32, 0, stream>>>(
                num_tokens,
                num_experts,
                top_k,
                norm_topk_prob,
                routed_scaling_factor,
                logits,
                bias,
                out_indices,
                out_weights,
                out_union_bits,
                out_union_ids,
                out_union_cnt
            );
    }
}

}  // namespace

extern "C" int topk_router_sigmoid_bias_union_launch(
    int num_tokens,
    int num_experts,
    int top_k,
    int norm_topk_prob,
    float routed_scaling_factor,
    const float* logits,
    const float* bias,
    int32_t* out_indices,
    float* out_weights,
    uint32_t* out_union_bits,
    int32_t* out_union_ids,
    int32_t* out_union_cnt,
    nie_router_stream_t stream
) {
    if (
        num_tokens < 1
        || num_tokens > kMaxTokens
        || num_experts < 1
        || num_experts > kMaxExperts
        || top_k < 1
        || top_k > kMaxTopK
        || top_k > num_experts
        || logits == nullptr
        || out_indices == nullptr
        || out_weights == nullptr
    ) {
        return 1;
    }

    if (num_tokens == 1) {
        launch_specialized<1>(
            num_tokens, num_experts, top_k, norm_topk_prob, routed_scaling_factor,
            logits, bias, out_indices, out_weights,
            out_union_bits, out_union_ids, out_union_cnt, stream
        );
    } else if (num_tokens <= 8) {
        launch_specialized<8>(
            num_tokens, num_experts, top_k, norm_topk_prob, routed_scaling_factor,
            logits, bias, out_indices, out_weights,
            out_union_bits, out_union_ids, out_union_cnt, stream
        );
    } else if (num_tokens <= 16) {
        launch_specialized<16>(
            num_tokens, num_experts, top_k, norm_topk_prob, routed_scaling_factor,
            logits, bias, out_indices, out_weights,
            out_union_bits, out_union_ids, out_union_cnt, stream
        );
    } else {
        launch_specialized<32>(
            num_tokens, num_experts, top_k, norm_topk_prob, routed_scaling_factor,
            logits, bias, out_indices, out_weights,
            out_union_bits, out_union_ids, out_union_cnt, stream
        );
    }

    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}
