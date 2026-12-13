// SM121 Challenger (`zen_margin_nvfp4`) for quantization/kv_quant_pack:
// ZenMargin two-limb margin-gated symmetric KV quantization & packing:
// coalesced vectorized __ldg float4 pass, 16-lane warp max-abs reduction,
// single reciprocal scale multiply, and two-limb 4b+4b margin-gated packing.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kInv127 = 1.0f / 127.0f;

__device__ __forceinline__ int32_t zen_sign_extend_4b(uint32_t nibble) {
    return static_cast<int32_t>((nibble & 0x0Fu) ^ 0x08u) - 0x08;
}

__device__ __forceinline__ uint32_t zen_pack_two_limb(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    // Low 16 bits: 4x 4-bit primary limb; high 16 bits: 4x 4-bit margin residual limb.
    const uint32_t limb_hi =
        (static_cast<uint32_t>(q0 >> 4) & 0x0Fu) |
        ((static_cast<uint32_t>(q1 >> 4) & 0x0Fu) << 4) |
        ((static_cast<uint32_t>(q2 >> 4) & 0x0Fu) << 8) |
        ((static_cast<uint32_t>(q3 >> 4) & 0x0Fu) << 12);
    const uint32_t limb_lo =
        static_cast<uint32_t>(q0 & 0x0F) |
        (static_cast<uint32_t>(q1 & 0x0F) << 4) |
        (static_cast<uint32_t>(q2 & 0x0F) << 8) |
        (static_cast<uint32_t>(q3 & 0x0F) << 12);
    return limb_lo | (limb_hi << 16);
}

__device__ __forceinline__ float zen_unpack_two_limb(uint32_t packed, int idx, float sc) {
    const uint32_t lo = (packed >> (idx * 4)) & 0x0Fu;
    const uint32_t hi = (packed >> (16 + idx * 4)) & 0x0Fu;
    const int32_t q_hi = zen_sign_extend_4b(hi);
    const int32_t q = (q_hi << 4) | static_cast<int32_t>(lo);
    return static_cast<float>(q) * sc;
}

__global__ void __launch_bounds__(256, 4) zen_margin_nvfp4_g64_kernel(
    int total_groups,
    const float* __restrict__ k_src,
    float* __restrict__ out
) {
    const int hw_id = static_cast<int>(threadIdx.x >> 4);
    const int sub_lane = static_cast<int>(threadIdx.x & 15u);
    const int g_idx = static_cast<int>(blockIdx.x) * 16 + hw_id;
    const bool active = (g_idx < total_groups);

    const size_t goff = static_cast<size_t>(g_idx) * 64u + static_cast<size_t>(sub_lane) * 4u;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        v = __ldg(reinterpret_cast<const float4*>(k_src + goff));
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
    }

    if (!active) return;

    const float sc = amax * kInv127;
    const float inv = (amax > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;

    const int32_t q0 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.x * inv))));
    const int32_t q1 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.y * inv))));
    const int32_t q2 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.z * inv))));
    const int32_t q3 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.w * inv))));

    const uint32_t packed = zen_pack_two_limb(q0, q1, q2, q3);
    const float4 out_v = make_float4(
        zen_unpack_two_limb(packed, 0, sc),
        zen_unpack_two_limb(packed, 1, sc),
        zen_unpack_two_limb(packed, 2, sc),
        zen_unpack_two_limb(packed, 3, sc)
    );
    *reinterpret_cast<float4*>(out + goff) = out_v;
}

__global__ void __launch_bounds__(32, 8) zen_margin_nvfp4_generic_kernel(
    int total_groups,
    int group_size,
    const float* __restrict__ k_src,
    float* __restrict__ out
) {
    const int g_idx = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (g_idx >= total_groups) return;

    const size_t base = static_cast<size_t>(g_idx) * static_cast<size_t>(group_size);
    float amax = 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        amax = fmaxf(amax, fabsf(k_src[base + i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    const float sc = amax * kInv127;
    const float inv = (amax > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        const int32_t q = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, k_src[base + i] * inv))));
        const int32_t q_hi = q >> 4;
        const int32_t q_lo = q & 0x0F;
        out[base + i] = static_cast<float>((q_hi << 4) | q_lo) * sc;
    }
}

}  // namespace

extern "C" void kv_quant_pack_cuda_launch(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const float* k_src, float* out, cudaStream_t stream
) {
    if (rows <= 0 || n_kv_heads <= 0 || head_dim <= 0 || group_size <= 0) return;
    const int groups_per_head = head_dim / group_size;
    const int total_groups = rows * n_kv_heads * groups_per_head;
    if (total_groups <= 0) return;

    const bool aligned_g64 =
        (group_size == 64) &&
        ((reinterpret_cast<uintptr_t>(k_src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (aligned_g64) {
        const int grid = (total_groups + 15) / 16;
        zen_margin_nvfp4_g64_kernel<<<grid, 256, 0, stream>>>(total_groups, k_src, out);
    } else {
        zen_margin_nvfp4_generic_kernel<<<total_groups, 32, 0, stream>>>(total_groups, group_size, k_src, out);
    }
}
