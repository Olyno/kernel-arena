/* sigmoid_bias_router.h — C ABI for single-CTA SM121a sigmoid + bias top-k MoE router. */
#ifndef NIE_TOPK_ROUTER_SIGMOID_BIAS_UNION_H
#define NIE_TOPK_ROUTER_SIGMOID_BIAS_UNION_H

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
typedef cudaStream_t nie_router_stream_t;
#else
typedef void* nie_router_stream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Launch single-CTA sigmoid + e_score_correction_bias top-k expert router.
 *
 * Constraints:
 *   1 <= num_tokens  <= 32
 *   1 <= num_experts <= 128
 *   1 <= top_k       <= min(16, num_experts)
 *
 * Semantics:
 *   scores[e] = sigmoid(logits[t, e])
 *   select top-k indices maximizing scores[e] + (bias ? bias[e] : 0), tie-break lower ID
 *   gather unbiased scores[eid] for each selected slot
 *   if norm_topk_prob != 0: divide by max(sum(selected), 1e-8f)
 *   multiply each selected weight by routed_scaling_factor
 *   emit union bitmap over all tokens in out_union_bits[0..3] (optional NULL),
 *   ascending unique active IDs in out_union_ids[0..cnt-1] (optional NULL),
 *   and unique count in *out_union_cnt (optional NULL).
 *
 * Returns 0 on success, non-zero on invalid arguments or CUDA launch failure. */
int topk_router_sigmoid_bias_union_launch(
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
);

#ifdef __cplusplus
}
#endif

#endif
