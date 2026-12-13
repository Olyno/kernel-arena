// SM121 Challenger (`aqua_kv_res2b`) for quantization/kv_quant_pack:
// AQUA-KV (arXiv:2501.19392) warp-cooperative base + 2-bit residual symmetric quantization & packing.
// Uses coalesced float4 vector loads/stores, 16-lane half-warp butterfly __shfl_xor_sync reductions,
// zero shared memory, and zero register spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int32_t aqua_sign_extend_6b(uint32_t bits6) {
    return static_cast<int32_t>((bits6 & 0x3Fu) ^ 0x20u) - 0x20;
}

__device__ __forceinline__ float aqua_reconstruct_res2b(
    uint32_t packed_base6, uint32_t packed_res2, int lane_elem, float sc
) {
    const uint32_t b6 = (packed_base6 >> (lane_elem * 6)) & 0x3Fu;
    const uint32_t r2 = (packed_res2 >> (lane_elem * 2)) & 0x03u;
    const int32_t q = (aqua_sign_extend_6b(b6) << 2) | static_cast<int32_t>(r2);
    return static_cast<float>(q) * sc;
}

__global__ void __launch_bounds__(128, 4) aqua_kv_res2b_g64_kernel(
    int total_groups,
    const float* __restrict__ k_src,
    float* __restrict__ out
) {
    const int hw_id = static_cast<int>(threadIdx.x >> 4);
    const int sub_lane = static_cast<int>(threadIdx.x & 15u);
    const int g_idx = static_cast<int>(blockIdx.x) * 8 + hw_id;
    const bool active = (g_idx < total_groups);

    const size_t goff = static_cast<size_t>(g_idx) * 64u + static_cast<size_t>(sub_lane) * 4u;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        v = *reinterpret_cast<const float4*>(k_src + goff);
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
    }

    if (!active) return;

    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;

    const int32_t q0 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.x * inv))));
    const int32_t q1 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.y * inv))));
    const int32_t q2 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.z * inv))));
    const int32_t q3 = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v.w * inv))));

    const uint32_t packed_base6 =
        (static_cast<uint32_t>(q0 >> 2) & 0x3Fu) |
        ((static_cast<uint32_t>(q1 >> 2) & 0x3Fu) << 6) |
        ((static_cast<uint32_t>(q2 >> 2) & 0x3Fu) << 12) |
        ((static_cast<uint32_t>(q3 >> 2) & 0x3Fu) << 18);
    const uint32_t packed_res2 =
        static_cast<uint32_t>(q0 & 3) |
        (static_cast<uint32_t>(q1 & 3) << 2) |
        (static_cast<uint32_t>(q2 & 3) << 4) |
        (static_cast<uint32_t>(q3 & 3) << 6);

    const float4 out_v = make_float4(
        aqua_reconstruct_res2b(packed_base6, packed_res2, 0, sc),
        aqua_reconstruct_res2b(packed_base6, packed_res2, 1, sc),
        aqua_reconstruct_res2b(packed_base6, packed_res2, 2, sc),
        aqua_reconstruct_res2b(packed_base6, packed_res2, 3, sc)
    );
    *reinterpret_cast<float4*>(out + goff) = out_v;
}

__global__ void __launch_bounds__(32, 8) aqua_kv_res2b_generic_kernel(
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

    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        const int32_t q = static_cast<int32_t>(rintf(fmaxf(-127.0f, fminf(127.0f, k_src[base + i] * inv))));
        const int32_t q_base = q >> 2;
        const int32_t q_res = q & 3;
        out[base + i] = static_cast<float>((q_base << 2) | q_res) * sc;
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
        const int grid = (total_groups + 7) / 8;
        aqua_kv_res2b_g64_kernel<<<grid, 128, 0, stream>>>(total_groups, k_src, out);
    } else {
        aqua_kv_res2b_generic_kernel<<<total_groups, 32, 0, stream>>>(total_groups, group_size, k_src, out);
    }
}
