#include <cuda_runtime.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_qsa_common.cuh (nie_qsa_fwht8_lane) +
// 64-point warp-shuffle butterfly (0 shared memory, 2 elements/lane).
__device__ __forceinline__ float fwht_warp_step(float v, int lane, int mask) {
    const float other = __shfl_xor_sync(0xffffffffu, v, mask);
    return (lane & mask) ? (other - v) : (v + other);
}

__global__ void __launch_bounds__(128) wht_hadamard_sm121_kernel(
    int num_vectors,
    int block_size,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    (void)block_size;
    const int warp_id = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    if (warp_id >= num_vectors) return;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const float* in_ptr = x + static_cast<size_t>(warp_id) * 64u;
    float* out_ptr = out + static_cast<size_t>(warp_id) * 64u;

    const float v0 = in_ptr[lane * 2];
    const float v1 = in_ptr[lane * 2 + 1];
    float s0 = v0 + v1;
    float s1 = v0 - v1;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        s0 = fwht_warp_step(s0, lane, mask);
        s1 = fwht_warp_step(s1, lane, mask);
    }

    constexpr float kInvSqrt64 = 0.125f;
    out_ptr[lane * 2] = s0 * kInvSqrt64;
    out_ptr[lane * 2 + 1] = s1 * kInvSqrt64;
}

extern "C" void wht_hadamard_cuda_launch(
    int num_vectors, int block_size, const float* x, float* out, cudaStream_t stream
) {
    const int warps_per_blk = 4;
    const int blocks = (num_vectors + warps_per_blk - 1) / warps_per_blk;
    wht_hadamard_sm121_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(num_vectors, block_size, x, out);
}
