// Packed INT8 KV storage through consumption (`kv_roundtrip`) for quantization/kv_quant_pack:
// a producer kernel writes exact int8 codes + float per-group scales into stream-ordered
// packed buffers, and a consumer kernel re-materialises dequantised floats from that packed
// storage (never a fused single pass). 12 groups/CTA float4 fast path for aligned
// group_size == 64 + warp-per-group fallback for any group_size or unaligned base.
// The stored group scale is `amax * (1/127)`, not `__fdiv_rn(amax, 127)`: for normal floats
// the two round differently on a measurable fraction of mantissas (verified exhaustively),
// so the multiply form is required for bitwise parity with the fused champion. Zero spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kInv127 = 1.0f / 127.0f;

__global__ void __launch_bounds__(192, 4) kv_rt_pack_g64_kernel(
    int total_groups,
    const float* __restrict__ k_src,
    int8_t* __restrict__ codes,
    float* __restrict__ scales
) {
    const int hw_id = static_cast<int>(threadIdx.x >> 4);
    const int sub_lane = static_cast<int>(threadIdx.x & 15u);
    const int g_idx = static_cast<int>(blockIdx.x) * 12 + hw_id;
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

    const float inv = (amax > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;
    char4 q;
    q.x = (int8_t)rintf(fmaxf(-127.0f, fminf(127.0f, v.x * inv)));
    q.y = (int8_t)rintf(fmaxf(-127.0f, fminf(127.0f, v.y * inv)));
    q.z = (int8_t)rintf(fmaxf(-127.0f, fminf(127.0f, v.z * inv)));
    q.w = (int8_t)rintf(fmaxf(-127.0f, fminf(127.0f, v.w * inv)));
    *reinterpret_cast<char4*>(codes + goff) = q;
    if (sub_lane == 0) scales[g_idx] = amax * kInv127;
}

__global__ void __launch_bounds__(192, 4) kv_rt_unpack_g64_kernel(
    int total_groups,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ out
) {
    const int hw_id = static_cast<int>(threadIdx.x >> 4);
    const int sub_lane = static_cast<int>(threadIdx.x & 15u);
    const int g_idx = static_cast<int>(blockIdx.x) * 12 + hw_id;
    if (g_idx >= total_groups) return;

    const size_t goff = static_cast<size_t>(g_idx) * 64u + static_cast<size_t>(sub_lane) * 4u;
    const float sc = __ldg(scales + g_idx);
    const char4 c = *reinterpret_cast<const char4*>(codes + goff);
    *reinterpret_cast<float4*>(out + goff) =
        make_float4((float)c.x * sc, (float)c.y * sc, (float)c.z * sc, (float)c.w * sc);
}

__global__ void __launch_bounds__(32, 8) kv_rt_pack_fb_kernel(
    int total_groups, int group_size,
    const float* __restrict__ k_src,
    int8_t* __restrict__ codes, float* __restrict__ scales
) {
    const int g_idx = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (g_idx >= total_groups) return;
    const size_t base = static_cast<size_t>(g_idx) * group_size;
    float amax = 0.0f;
    for (int i = lane; i < group_size; i += 32) amax = fmaxf(amax, fabsf(k_src[base + i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        const float qf = rintf(fmaxf(-127.0f, fminf(127.0f, k_src[base + i] * inv)));
        codes[base + i] = (int8_t)qf;
    }
    if (lane == 0) scales[g_idx] = amax * kInv127;
}

__global__ void __launch_bounds__(32, 8) kv_rt_unpack_fb_kernel(
    int total_groups, int group_size,
    const int8_t* __restrict__ codes, const float* __restrict__ scales,
    float* __restrict__ out
) {
    const int g_idx = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (g_idx >= total_groups) return;
    const size_t base = static_cast<size_t>(g_idx) * group_size;
    const float sc = __ldg(scales + g_idx);
    for (int i = lane; i < group_size; i += 32) out[base + i] = (float)codes[base + i] * sc;
}

}  // namespace

extern "C" void kv_roundtrip_pack_cuda_launch(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const float* k_src, int8_t* codes, float* scales, cudaStream_t stream
) {
    if (rows <= 0 || n_kv_heads <= 0 || head_dim <= 0 || group_size <= 0) return;
    const int total = rows * n_kv_heads * head_dim;
    const int total_groups = total / group_size;
    if (total_groups <= 0) return;
    const bool g64 = (group_size == 64) && ((((uintptr_t)k_src) & 15u) == 0u) &&
        ((((uintptr_t)codes) & 3u) == 0u) && ((((uintptr_t)scales) & 3u) == 0u);
    if (g64) {
        kv_rt_pack_g64_kernel<<<(total_groups + 11) / 12, 192, 0, stream>>>(total_groups, k_src, codes, scales);
    } else {
        kv_rt_pack_fb_kernel<<<total_groups, 32, 0, stream>>>(total_groups, group_size, k_src, codes, scales);
    }
}

extern "C" void kv_roundtrip_unpack_cuda_launch(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const int8_t* codes, const float* scales, float* out, cudaStream_t stream
) {
    if (rows <= 0 || n_kv_heads <= 0 || head_dim <= 0 || group_size <= 0) return;
    const int total = rows * n_kv_heads * head_dim;
    const int total_groups = total / group_size;
    if (total_groups <= 0) return;
    const bool g64 = (group_size == 64) && ((((uintptr_t)out) & 15u) == 0u) &&
        ((((uintptr_t)codes) & 3u) == 0u) && ((((uintptr_t)scales) & 3u) == 0u);
    if (g64) {
        kv_rt_unpack_g64_kernel<<<(total_groups + 11) / 12, 192, 0, stream>>>(total_groups, codes, scales, out);
    } else {
        kv_rt_unpack_fb_kernel<<<total_groups, 32, 0, stream>>>(total_groups, group_size, codes, scales, out);
    }
}

// Stream-ordered packed buffers: per-stream isolated (graph-capture safe), never a shared
// mutable global buffer, so concurrent streams can run this entry point at the same time.
extern "C" void kv_quant_pack_cuda_launch(
    int rows, int n_kv_heads, int head_dim, int group_size,
    const float* k_src, float* out, cudaStream_t stream
) {
    if (rows <= 0 || n_kv_heads <= 0 || head_dim <= 0 || group_size <= 0) return;
    const int total = rows * n_kv_heads * head_dim;
    const int total_groups = total / group_size;
    if (total_groups <= 0) return;
    int8_t* codes = nullptr;
    float* scales = nullptr;
    if (cudaMallocAsync(reinterpret_cast<void**>(&codes), (size_t)total * sizeof(int8_t), stream) != cudaSuccess) {
        return;
    }
    if (cudaMallocAsync(reinterpret_cast<void**>(&scales), (size_t)total_groups * sizeof(float), stream) != cudaSuccess) {
        cudaFreeAsync(codes, stream);
        return;
    }
    kv_roundtrip_pack_cuda_launch(rows, n_kv_heads, head_dim, group_size, k_src, codes, scales, stream);
    kv_roundtrip_unpack_cuda_launch(rows, n_kv_heads, head_dim, group_size, codes, scales, out, stream);
    cudaFreeAsync(codes, stream);
    cudaFreeAsync(scales, stream);
}
