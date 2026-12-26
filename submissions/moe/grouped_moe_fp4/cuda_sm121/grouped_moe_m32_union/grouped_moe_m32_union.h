// C ABI for the M=1..32 unique-expert grouped NVFP4 MoE kernel with optional
// fused residual bias (CATS masked fold) and low-rank VeRA epilogue.
// Directly promotable as a standalone engine module without changing the legacy
// grouped_moe_fp4 challenge ABI.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GroupedMoeM32UnionDesc {
    int tokens;
    int hidden;
    int moe_inter;
    int n_experts;
    int top_k;
    const float* x;                  // [tokens, hidden]
    const int32_t* expert_ids;       // [tokens, top_k]
    const float* expert_weights;     // [tokens, top_k]
    const uint8_t* gate_w_fp4;       // [n_experts, moe_inter, hidden / 2], low nibble = even col
    const uint8_t* gate_scales_e4m3; // [n_experts, moe_inter, hidden / 16]
    const float* gate_scale2;        // [n_experts], nullable (defaults to 1.0f)
    const uint8_t* up_w_fp4;         // [n_experts, moe_inter, hidden / 2]
    const uint8_t* up_scales_e4m3;   // [n_experts, moe_inter, hidden / 16]
    const float* up_scale2;          // [n_experts], nullable (defaults to 1.0f)
    const uint8_t* down_w_fp4;       // [n_experts, hidden, moe_inter / 2]
    const uint8_t* down_scales_e4m3; // [n_experts, hidden, moe_inter / 16]
    const float* down_scale2;        // [n_experts], nullable (defaults to 1.0f)
    const float* cats_fold_bias;     // [hidden], nullable
    const float* vera_u;             // [hidden, vera_rank], nullable
    const float* vera_v;             // [vera_rank, hidden], nullable
    const float* vera_d;             // [n_experts, vera_rank], nullable
    int vera_rank;                   // 0 disables VeRA residual
    float* out;                      // [tokens, hidden]
} GroupedMoeM32UnionDesc;

// Required caller-owned device workspace bytes (256-byte aligned base pointer).
size_t grouped_moe_m32_union_ws_bytes(
    int tokens,
    int moe_inter,
    int n_experts,
    int top_k,
    int vera_rank
);

// Graph-capture-safe launch (zero cudaMalloc/cudaFree/host sync inside).
// Returns 0 on success, -1 on invalid args, -2 on undersized/misaligned workspace,
// or positive CUDA error code on launch failure.
int grouped_moe_m32_union_launch(
    const GroupedMoeM32UnionDesc* desc,
    void* ws,
    size_t ws_bytes,
    void* stream
);

// Flat-argument C wrapper for ctypes/FFI callers avoiding struct padding concerns.
int grouped_moe_m32_union_run_cuda(
    int tokens,
    int hidden,
    int moe_inter,
    int n_experts,
    int top_k,
    const float* x,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* gate_w_fp4,
    const uint8_t* gate_scales_e4m3,
    const float* gate_scale2,
    const uint8_t* up_w_fp4,
    const uint8_t* up_scales_e4m3,
    const float* up_scale2,
    const uint8_t* down_w_fp4,
    const uint8_t* down_scales_e4m3,
    const float* down_scale2,
    const float* cats_fold_bias,
    const float* vera_u,
    const float* vera_v,
    const float* vera_d,
    int vera_rank,
    float* out,
    void* ws,
    size_t ws_bytes,
    void* stream
);

#ifdef __cplusplus
}
#endif
