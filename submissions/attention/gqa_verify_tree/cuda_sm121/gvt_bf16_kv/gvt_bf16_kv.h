#pragma once

// Geometry-parameterized C ABI for SM121a BF16/FP16 KV m16n8k16 tree-verify GQA.
// Supports linear causal, 5-bit packed remap (-1), and sentinel -2 parent-index trees.

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// kv_dtype: 0 = BF16, 1 = FP16.
// Selects split-KV factor purely from geometry and SM count.
int gvt_kv16_select_split_kv(
    int q_tokens,
    int q_heads,
    int kv_heads,
    int prefix_len,
    int sm_count
);

// Launches BF16/FP16 KV Tensor-Core tree-verify attention.
// When split_kv > 1, callers pass workspace (pm, pl, po) sized for
// split_kv * q_tokens * q_heads floats (pm, pl) and * head_dim floats (po).
int gvt_kv16_tree_verify_launch(
    int kv_dtype,
    int q_tokens,
    int q_heads,
    int kv_heads,
    int head_dim,
    int prefix_len,
    int window_left,
    int split_kv,
    const float* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_draft,
    const void* v_draft,
    const int32_t* tree_remap,
    float* pm,
    float* pl,
    float* po,
    float* out,
    cudaStream_t stream
);

// Graph-safe variant supporting optional device position (`pos_d`) and circular
// prefix ring addressing (`ring_cap > 0`, pow2 bitmask fast path).
int gvt_kv16_tree_verify_ring_launch(
    int kv_dtype,
    int q_tokens,
    int q_heads,
    int kv_heads,
    int head_dim,
    int prefix_len,
    const int32_t* pos_d,
    int ring_cap,
    int window_left,
    int split_kv,
    const float* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_draft,
    const void* v_draft,
    const int32_t* tree_remap,
    float* pm,
    float* pl,
    float* po,
    float* out,
    cudaStream_t stream
);

// Baseline FP32 KV launcher wrapping the unmodified query-tiled reference kernel.
int gvt_fp32_baseline_launch(
    int q_tokens,
    int q_heads,
    int kv_heads,
    int head_dim,
    int prefix_len,
    int window_left,
    const float* q,
    const float* k_prefix,
    const float* v_prefix,
    const float* k_draft,
    const float* v_draft,
    const int32_t* tree_remap,
    float* out,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
