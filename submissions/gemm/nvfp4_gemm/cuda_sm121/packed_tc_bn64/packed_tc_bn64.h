#pragma once

// Geometry-parameterized C ABI for SM121a packed-tile NVFP4 Tensor-Core GEMM
// (144-uint4 tile layout: 32 N-rows x 128 K-cols). Combines XOR-swizzled 16 KiB
// activation tiles (3 CTAs/SM at M=32), BN=64 256-thread activation reuse for
// single/multi-output projections, flat zero-stack multi-output descriptors, and
// 128-thread swizzled fused SwiGLU.

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PtcFlatMulti4 {
    const uint4* t0;
    const uint4* t1;
    const uint4* t2;
    const uint4* t3;
    float* y0;
    float* y1;
    float* y2;
    float* y3;
    float s0;
    float s1;
    float s2;
    float s3;
    int r0;
    int r1;
    int r2;
    int r3;
    int e0;
    int e1;
    int e2;
    int e3;
    int n_outs;
} PtcFlatMulti4;

int ptc_pack_tiles(
    const uint8_t* codes,
    const uint8_t* scales,
    uint4* out_tiles,
    int rows,
    int cols,
    cudaStream_t stream
);

int ptc_bn64_single_launch(
    const uint16_t* x_bf16,
    const uint4* tiles,
    float scale2,
    void* y_out,
    int m,
    int n,
    int k,
    int ystride,
    int out_bf16,
    cudaStream_t stream
);

int ptc_bn64_multi4_launch(
    const uint16_t* x_bf16,
    int m,
    int k,
    int n_outs,
    const uint4* const* tiles,
    const float* scale2,
    const int* rows,
    float* const* y_out,
    cudaStream_t stream
);

int ptc_swz_swiglu_launch(
    const uint16_t* x_bf16,
    const uint4* g_tiles,
    float g_scale2,
    const uint4* u_tiles,
    float u_scale2,
    uint16_t* y_bf16,
    int m,
    int n,
    int k,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
