#include <cuda_runtime.h>
#include <math.h>

// SM121 Flash-Hadamard challenger (ILP=2 vectors/warp, 128 threads/CTA, vectorized float2 __ldg).
__device__ __forceinline__ float fh_shfl_xor(float v, int lane, int mask) {
    const float other = __shfl_xor_sync(0xffffffffu, v, mask);
    return (lane & mask) ? (other - v) : (v + other);
}

__global__ void __launch_bounds__(128) flash_hadamard_ilp2_sm121_kernel(
    int num_vectors,
    int block_size,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    (void)block_size;
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int warp_base = (tid >> 5) * 2;
    if (warp_base >= num_vectors) return;

    const int lane = tid & 31;
    const float2* __restrict__ x2 = reinterpret_cast<const float2*>(x);
    float2* __restrict__ out2 = reinterpret_cast<float2*>(out);

    const float2 v0 = __ldg(x2 + static_cast<size_t>(warp_base) * 32u + static_cast<size_t>(lane));
    float s0_a = v0.x + v0.y;
    float s1_a = v0.x - v0.y;

    float s0_b = 0.0f, s1_b = 0.0f;
    const bool has_b = (warp_base + 1) < num_vectors;
    if (has_b) {
        const float2 v1 = __ldg(x2 + static_cast<size_t>(warp_base + 1) * 32u + static_cast<size_t>(lane));
        s0_b = v1.x + v1.y;
        s1_b = v1.x - v1.y;
    }

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        s0_a = fh_shfl_xor(s0_a, lane, mask);
        s1_a = fh_shfl_xor(s1_a, lane, mask);
        if (has_b) {
            s0_b = fh_shfl_xor(s0_b, lane, mask);
            s1_b = fh_shfl_xor(s1_b, lane, mask);
        }
    }

    constexpr float kInvSqrt64 = 0.125f;
    out2[static_cast<size_t>(warp_base) * 32u + static_cast<size_t>(lane)] =
        make_float2(s0_a * kInvSqrt64, s1_a * kInvSqrt64);
    if (has_b) {
        out2[static_cast<size_t>(warp_base + 1) * 32u + static_cast<size_t>(lane)] =
            make_float2(s0_b * kInvSqrt64, s1_b * kInvSqrt64);
    }
}

extern "C" void wht_hadamard_cuda_launch(
    int num_vectors, int block_size, const float* x, float* out, cudaStream_t stream
) {
    constexpr int kWarpsPerBlk = 4;
    const int total_warps = (num_vectors + 1) / 2;
    const int blocks = (total_warps + kWarpsPerBlk - 1) / kWarpsPerBlk;
    flash_hadamard_ilp2_sm121_kernel<<<blocks, kWarpsPerBlk * 32, 0, stream>>>(
        num_vectors, block_size, x, out
    );
}
