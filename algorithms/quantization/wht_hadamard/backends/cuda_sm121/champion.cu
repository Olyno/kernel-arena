// SM121 Flash-Hadamard Challenger (`flash_hadamard_halfwarp_f4`):
// Maps each 64-point vector onto 16 contiguous threads (2 vectors per 32-thread warp side-by-side)
// with coalesced float4 (16B) loads/stores, in-register 4-point WHT eliminating 2 shuffle stages,
// and only 4 warp-shuffle stages (mask=1..8) -> 16 shfl_xor vs 20 in 32-thread ILP=2. Zero spills.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float fh_shfl_xor(float v, int lane, int mask) {
    const float other = __shfl_xor_sync(0xffffffffu, v, mask);
    return (lane & mask) ? (other - v) : (v + other);
}

__device__ __forceinline__ float4 fh_wht64_hw(float4 v, int lane16) {
    const float t0 = v.x + v.y;
    const float t1 = v.x - v.y;
    const float t2 = v.z + v.w;
    const float t3 = v.z - v.w;
    float r0 = t0 + t2;
    float r1 = t1 + t3;
    float r2 = t0 - t2;
    float r3 = t1 - t3;
#pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        r0 = fh_shfl_xor(r0, lane16, mask);
        r1 = fh_shfl_xor(r1, lane16, mask);
        r2 = fh_shfl_xor(r2, lane16, mask);
        r3 = fh_shfl_xor(r3, lane16, mask);
    }
    constexpr float kInvSqrt64 = 0.125f;
    return make_float4(r0 * kInvSqrt64, r1 * kInvSqrt64, r2 * kInvSqrt64, r3 * kInvSqrt64);
}

template <int VEC_PER_HW>
__global__ void __launch_bounds__(128) flash_hadamard_hw_f4_kernel(
    int num_vectors,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int hw_idx = (tid >> 4) * VEC_PER_HW;
    if (hw_idx >= num_vectors) return;

    const int lane16 = tid & 15;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out);

    float4 v[VEC_PER_HW];
#pragma unroll
    for (int u = 0; u < VEC_PER_HW; ++u) {
        const int vec = hw_idx + u;
        v[u] = (vec < num_vectors) ? __ldg(x4 + static_cast<size_t>(vec) * 16u + lane16)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (int u = 0; u < VEC_PER_HW; ++u) {
        v[u] = fh_wht64_hw(v[u], lane16);
    }
#pragma unroll
    for (int u = 0; u < VEC_PER_HW; ++u) {
        const int vec = hw_idx + u;
        if (vec < num_vectors) {
            out4[static_cast<size_t>(vec) * 16u + lane16] = v[u];
        }
    }
}

__global__ void __launch_bounds__(128) flash_hadamard_generic_kernel(
    int num_vectors,
    int block_size,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    extern __shared__ float sh[];
    const int vec = static_cast<int>(blockIdx.x);
    if (vec >= num_vectors) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* src = x + static_cast<size_t>(vec) * block_size;
    float* dst = out + static_cast<size_t>(vec) * block_size;
    for (int i = tid; i < block_size; i += blockDim.x) sh[i] = src[i];
    __syncthreads();
    for (int step = 1; step < block_size; step <<= 1) {
        for (int i = tid; i < (block_size >> 1); i += blockDim.x) {
            const int blk = i / step;
            const int rem = i - blk * step;
            const int a_idx = blk * (step << 1) + rem;
            const int b_idx = a_idx + step;
            const float a = sh[a_idx];
            const float b = sh[b_idx];
            sh[a_idx] = a + b;
            sh[b_idx] = a - b;
        }
        __syncthreads();
    }
    const float inv_s = rsqrtf(static_cast<float>(block_size));
    for (int i = tid; i < block_size; i += blockDim.x) dst[i] = sh[i] * inv_s;
}

}  // namespace

extern "C" void wht_hadamard_cuda_launch(
    int num_vectors, int block_size, const float* x, float* out, cudaStream_t stream
) {
    if (num_vectors <= 0 || block_size <= 0) return;
    if (block_size == 64 && ((((uintptr_t)x | (uintptr_t)out) & 15u) == 0u)) {
        constexpr int kVecPerHw = 2;  // 16 vectors/CTA @ 128 threads -> 256 CTAs (4x48 + ...)
        const int half_warps = (num_vectors + kVecPerHw - 1) / kVecPerHw;
        const int blocks = (half_warps + 7) / 8;
        flash_hadamard_hw_f4_kernel<kVecPerHw><<<blocks, 128, 0, stream>>>(num_vectors, x, out);
        return;
    }
    int threads = 32;
    while (threads < (block_size >> 1) && threads < 256) threads <<= 1;
    flash_hadamard_generic_kernel<<<num_vectors, threads, static_cast<size_t>(block_size) * sizeof(float), stream>>>(
        num_vectors, block_size, x, out
    );
}
