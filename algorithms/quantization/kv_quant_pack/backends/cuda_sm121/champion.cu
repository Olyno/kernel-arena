// SM121 Challenger (`kv_quant_8grp`) for quantization/kv_quant_pack:
// 8 groups/CTA (128 threads -> 64 balanced CTAs covering all 48 SMs), direct int8 rounding,
// coalesced float4 __ldg / stores. Zero spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kInv127 = 1.0f / 127.0f;

__global__ void __launch_bounds__(128, 4) kv_quant_g64_8grp_kernel(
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
    if (active) v = __ldg(reinterpret_cast<const float4*>(k_src + goff));

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
    }
    if (!active) return;

    const float sc = amax * kInv127;
    const float inv = (amax > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;

    const float q0 = rintf(fmaxf(-127.0f, fminf(127.0f, v.x * inv)));
    const float q1 = rintf(fmaxf(-127.0f, fminf(127.0f, v.y * inv)));
    const float q2 = rintf(fmaxf(-127.0f, fminf(127.0f, v.z * inv)));
    const float q3 = rintf(fmaxf(-127.0f, fminf(127.0f, v.w * inv)));

    *reinterpret_cast<float4*>(out + goff) = make_float4(q0 * sc, q1 * sc, q2 * sc, q3 * sc);
}

__global__ void __launch_bounds__(32, 8) kv_quant_fb2_kernel(
    int total_groups, int group_size, const float* __restrict__ k_src, float* __restrict__ out
) {
    const int g_idx = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (g_idx >= total_groups) return;
    const size_t base = static_cast<size_t>(g_idx) * group_size;
    float amax = 0.0f;
    for (int i = lane; i < group_size; i += 32) amax = fmaxf(amax, fabsf(k_src[base + i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc = amax * kInv127;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        const float q = rintf(fmaxf(-127.0f, fminf(127.0f, k_src[base + i] * inv)));
        out[base + i] = q * sc;
    }
}

}  // namespace

extern "C" void kv_quant_pack_cuda_launch(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const float* k_src, float* out, cudaStream_t stream
) {
    const int total = rows * n_kv_heads * head_dim;
    const int total_groups = total / group_size;
    if (group_size == 64 && ((((uintptr_t)k_src | (uintptr_t)out) & 15u) == 0u)) {
        kv_quant_g64_8grp_kernel<<<(total_groups + 7) / 8, 128, 0, stream>>>(total_groups, k_src, out);
    } else {
        kv_quant_fb2_kernel<<<total_groups, 32, 0, stream>>>(total_groups, group_size, k_src, out);
    }
}
