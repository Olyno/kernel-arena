#pragma once

// Geometry-parameterized C ABI for SM121a M=32 FITQ 2.0 (fq3) bandwidth kernels.
// Parameterized strictly by (M, N, K, mode, sm_count) with zero model branches.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Deterministic wave-balanced SPLIT_K selector for M=17..32 mode=2 projections.
int fitq2_m32_select_split_k(int n_tiles, int total_st, int bn_tiles, int sm_count);

// Geometry-only projection selector returning (bm_tiles << 16) | (bn_tiles << 8) | split_k for M=1..256.
int fitq2_m32_select_proj_cfg(int M, int N, int K, int sm_count);

// Geometry-only SwiGLU tile selector returning (bm_tiles << 8) | bn_tiles for M=1..256.
int fitq2_m32_select_swiglu_tile(int M, int N, int dual_x, int sm_count);

// Baseline wrappers (exact mirror of champion kernels for head-to-head parity & timing).
int fitq2_m32_swiglu_baseline_launch(
    int M, int N, int K, float unit_g, float unit_u, int dual_x,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
);

int fitq2_m32_tc_baseline_launch(
    int M, int N, int K, float unit, int split_k,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x,
    float* partial_out, float* out, cudaStream_t stream
);

int fitq2_m32_prep_x_rot_baseline_launch(
    int M, int K, int eff_block,
    const float* in_scale, const float* signs, const float* x,
    __half* x_h, float* partial_sum, float* sum_x, cudaStream_t stream
);

// Optimized SM121a M=1..256 fq3 fused SwiGLU launcher (BM=2/4, BN=4/8; 0 spills, 0 stack).
int fitq2_m32_swiglu_opt_launch(
    int M, int N, int K, float unit_g, float unit_u, int dual_x,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
);

// Explicit tile override (bm_tiles in {2,4}, bn_tiles in {4,8}) for parity & head-to-head benches.
int fitq2_m32_swiglu_tile_launch(
    int bm_tiles, int bn_tiles,
    int M, int N, int K, float unit_g, float unit_u, int dual_x,
    const uint32_t* streams_g, const uint32_t* streams_u,
    const float* s_row_g, const float* s_row_u,
    const __half* x_h_g, const __half* x_h_u,
    const float* sum_x_g, const float* sum_x_u,
    float* out, cudaStream_t stream
);

// use_atomic=1 uses zeroed out + atomicAdd (eliminates splitk_reduce launch);
// use_atomic=0 uses partial_out + vectorized float4 deterministic reduction.
int fitq2_m32_tc_opt_launch(
    int M, int N, int K, float unit, int split_k, int use_atomic,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x,
    float* partial_out, float* out, cudaStream_t stream
);

// Zero-memset residual-accumulating split-K projection (red.relaxed.gpu.global.add.f32).
// Caller must supply pre-initialized/residual `out`; eliminates cudaMemsetAsync + reduce launches.
int fitq2_m32_tc_accum_opt_launch(
    int M, int N, int K, float unit, int split_k,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x,
    float* out, cudaStream_t stream
);

// Geometry-dispatched M=1..256 fq3 projection launcher (use_accum=1 skips memset via red.add).
int fitq2_m32_tc_proj_opt_launch(
    int M, int N, int K, float unit, int use_accum,
    const uint32_t* streams, const float* s_row,
    const __half* x_h, const float* sum_x,
    float* partial_out, float* out, cudaStream_t stream
);

// Single-launch deterministic last-CTA prep_x_rot (counters must start zeroed; auto-resets).
int fitq2_m32_prep_x_rot_opt_launch(
    int M, int K, int eff_block,
    const float* in_scale, const float* signs, const float* x,
    __half* x_h, float* partial_sum, unsigned int* counters, float* sum_x,
    cudaStream_t stream
);

// Benchmark helper: measures avg us per call rotating over n_bufs device weight buffers.
int fitq2_m32_bench_rotating_us(
    int kind, int M, int N, int K, int split_k, int use_atomic, int dual_x,
    int n_bufs, uint32_t* const* weight_ptrs, const uint32_t* weight_u_off_words,
    const float* s_row, const __half* x_h_g, const __half* x_h_u,
    const float* sum_x, const float* x_f32, float* partial_out,
    unsigned int* counters, float* out,
    int warmup, int iters, float* out_us, cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
