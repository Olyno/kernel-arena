#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_qsa_kv_tier.cu & nie_qsa_common.cuh:
// 1-warp per 64-element group (2 elements/lane) warp-max INT8 symmetric quant+pack.
__global__ void __launch_bounds__(32, 8) kv_quant_pack_sm121_kernel(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const float* __restrict__ k_src,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    const int hg = static_cast<int>(blockIdx.y);
    const int groups = head_dim / group_size;
    const int kvh = hg / groups;
    const int g = hg % groups;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (r >= rows || kvh >= n_kv_heads) return;

    const size_t goff = ((static_cast<size_t>(r) * n_kv_heads + kvh) * head_dim) + static_cast<size_t>(g) * group_size;
    const float k0 = k_src[goff + lane];
    const float k1 = k_src[goff + lane + 32];
    float amax = fmaxf(fabsf(k0), fabsf(k1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    const float sc = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int8_t q0 = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, k0 * inv))));
    const int8_t q1 = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, k1 * inv))));
    out[goff + lane] = static_cast<float>(q0) * sc;
    out[goff + lane + 32] = static_cast<float>(q1) * sc;
}

extern "C" void kv_quant_pack_cuda_launch(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const float* k_src, float* out, cudaStream_t stream
) {
    const int groups = head_dim / group_size;
    dim3 grid(rows, n_kv_heads * groups);
    kv_quant_pack_sm121_kernel<<<grid, 32, 0, stream>>>(rows, n_kv_heads, head_dim, group_size, k_src, out);
}
