#pragma once
// SM121 Challenger (`moe_reuse`) for moe/grouped_moe_fp4:
// Counts expert occupancy, scans offsets, and compacts repeated-expert tiles (occupancy >= 2,
// up to 4 routes per tile) on-device with zero host syncs and read-only expert_ids. Singleton
// routes keep the direct-vector gate+up path intact. Repeated-expert tiles compute 4 output rows
// per warp, decode each E2M1 weight nibble once via the constant LUT, and reuse decoded weights
// across all routes in the tile while sharing input loads across all 4 rows. Exact per-lane
// down partials preserve route-slot order, FMA chain, warp shuffle reduction, and the single
// float4 output store bitwise identically to the champion.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr size_t kMaxLanePartialBytes = 128u * 1024u * 1024u;
constexpr int kTileR = 4;

__device__ __forceinline__ float gmoe_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ void gmoe_dec8(uint32_t w, float d[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = gmoe_e2m1(w >> (i * 4));
}

__device__ __forceinline__ float gmoe_dot_u2_f4(uint2 w2, float4 a0, float4 a1, float4 a2, float4 a3) {
    const float v[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                         a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
    const uint32_t w[2] = {w2.x, w2.y};
    float s = gmoe_e2m1(w[0]) * a0.x;
#pragma unroll
    for (int i = 1; i < 16; ++i) s = fmaf(gmoe_e2m1(w[i >> 3] >> ((i & 7) * 4)), v[i], s);
    return s;
}

__device__ __forceinline__ float gmoe_dot8_f(const float d[8], float4 a, float4 b) {
    float s = d[0] * a.x;
    s = fmaf(d[1], a.y, s); s = fmaf(d[2], a.z, s); s = fmaf(d[3], a.w, s);
    s = fmaf(d[4], b.x, s); s = fmaf(d[5], b.y, s); s = fmaf(d[6], b.z, s); s = fmaf(d[7], b.w, s);
    return s;
}

__device__ __forceinline__ float gmoe_dot8_n(const float d[8], float4 a, float4 b, float s) {
    s = fmaf(d[0], a.x, s); s = fmaf(d[1], a.y, s); s = fmaf(d[2], a.z, s); s = fmaf(d[3], a.w, s);
    s = fmaf(d[4], b.x, s); s = fmaf(d[5], b.y, s); s = fmaf(d[6], b.z, s); s = fmaf(d[7], b.w, s);
    return s;
}

__device__ __forceinline__ void gmoe_gu_acc(
    float& ga, float& ua, const uint4 gw, const float2 gsc, const uint4 uw, const float2 usc,
    float4 a0, float4 a1, float4 a2, float4 a3, float4 b0, float4 b1, float4 b2, float4 b3
) {
    ga = fmaf(gmoe_dot_u2_f4(make_uint2(gw.x, gw.y), a0, a1, a2, a3), gsc.x, ga);
    ga = fmaf(gmoe_dot_u2_f4(make_uint2(gw.z, gw.w), b0, b1, b2, b3), gsc.y, ga);
    ua = fmaf(gmoe_dot_u2_f4(make_uint2(uw.x, uw.y), a0, a1, a2, a3), usc.x, ua);
    ua = fmaf(gmoe_dot_u2_f4(make_uint2(uw.z, uw.w), b0, b1, b2, b3), usc.y, ua);
}

__device__ __forceinline__ void gmoe_dn_acc(
    float& da, const uint4 w, const float2 sc,
    float4 a0, float4 a1, float4 a2, float4 a3, float4 b0, float4 b1, float4 b2, float4 b3
) {
    da = fmaf(gmoe_dot_u2_f4(make_uint2(w.x, w.y), a0, a1, a2, a3), sc.x, da);
    da = fmaf(gmoe_dot_u2_f4(make_uint2(w.z, w.w), b0, b1, b2, b3), sc.y, da);
}

__device__ __forceinline__ float gmoe_silu_mul(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

__device__ __forceinline__ float gmoe_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(256) gmoe_fill_kernel(int n, uint32_t pattern, uint32_t* __restrict__ p) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) p[i] = pattern;
}

__global__ void __launch_bounds__(256) gmoe_count_kernel(int routes, const int32_t* __restrict__ expert_ids, int* __restrict__ occ) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < routes) atomicAdd(occ + __ldg(expert_ids + i), 1);
}

// Exclusive scan over n_experts + compacts repeated-expert tiles (occ >= 2) into tile_meta[].
__global__ void __launch_bounds__(256) gmoe_prefix_tiles_kernel(
    int n_experts, const int* __restrict__ occ,
    int* __restrict__ offsets, int* __restrict__ cursor,
    int* __restrict__ n_tiles, int* __restrict__ tile_meta
) {
    __shared__ int buf[256], carry;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) { carry = 0; *n_tiles = 0; }
    __syncthreads();
    for (int base = 0; base < n_experts; base += 256) {
        const int idx = base + tid, val = (idx < n_experts) ? occ[idx] : 0;
        buf[tid] = val; __syncthreads();
        for (int s = 1; s < 256; s <<= 1) {
            const int add = (tid >= s) ? buf[tid - s] : 0;
            __syncthreads(); buf[tid] += add; __syncthreads();
        }
        const int excl = carry + buf[tid] - val;
        if (idx < n_experts) {
            offsets[idx] = excl; cursor[idx] = excl;
            if (val >= 2) {
                const int nt = (val + kTileR - 1) / kTileR, t0 = atomicAdd(n_tiles, nt);
                for (int q = 0; q < nt; ++q) {
                    const int p = q * kTileR, len = (val - p < kTileR) ? (val - p) : kTileR, m = (t0 + q) * 3;
                    tile_meta[m] = idx; tile_meta[m + 1] = excl + p; tile_meta[m + 2] = len;
                }
            }
        }
        __syncthreads();
        if (tid == 0) carry += buf[255];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) gmoe_scatter_kernel(
    int routes, const int32_t* __restrict__ expert_ids,
    const int* __restrict__ occ, int* __restrict__ cursor, int* __restrict__ bucket_routes
) {
    const int r = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= routes) return;
    const int ex = __ldg(expert_ids + r);
    if (__ldg(occ + ex) >= 2) bucket_routes[atomicAdd(cursor + ex, 1)] = r;
}

// Singleton direct-vector gate+up kernel (kept intact for occ[ex] == 1 routes).
__global__ void __launch_bounds__(256) gmoe_gate_up_dir_kernel(
    int tokens, int hidden, int inter, int top_k,
    const float* __restrict__ x, const int32_t* __restrict__ expert_ids, const int* __restrict__ occ,
    const uint8_t* __restrict__ gate_w_fp4, const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4, const float* __restrict__ up_scales,
    float* __restrict__ act_out
) {
    const int k = static_cast<int>(blockIdx.y), t = static_cast<int>(blockIdx.z);
    if (t >= tokens || k >= top_k) return;
    const int ex = __ldg(expert_ids + t * top_k + k);
    if (__ldg(occ + ex) != 1) return;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, j0 = static_cast<int>(blockIdx.x) * 32 + (tid >> 5) * 4;
    const float4* xt4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden);
    const int gh = hidden >> 4, gh2 = gh >> 1;
    const size_t gu_b = static_cast<size_t>(inter) * (hidden >> 1), gu_s = static_cast<size_t>(inter) * gh;
    const uint4* gp = reinterpret_cast<const uint4*>(gate_w_fp4 + static_cast<size_t>(ex) * gu_b + static_cast<size_t>(j0) * (hidden >> 1));
    const uint4* up = reinterpret_cast<const uint4*>(up_w_fp4 + static_cast<size_t>(ex) * gu_b + static_cast<size_t>(j0) * (hidden >> 1));
    const float2* gs = reinterpret_cast<const float2*>(gate_scales + static_cast<size_t>(ex) * gu_s + static_cast<size_t>(j0) * gh);
    const float2* us = reinterpret_cast<const float2*>(up_scales + static_cast<size_t>(ex) * gu_s + static_cast<size_t>(j0) * gh);
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f, ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
    for (int g2 = lane; g2 < gh2; g2 += 32) {
        const float4 a0 = __ldg(xt4 + g2 * 8), a1 = __ldg(xt4 + g2 * 8 + 1), a2 = __ldg(xt4 + g2 * 8 + 2), a3 = __ldg(xt4 + g2 * 8 + 3);
        const float4 b0 = __ldg(xt4 + g2 * 8 + 4), b1 = __ldg(xt4 + g2 * 8 + 5), b2 = __ldg(xt4 + g2 * 8 + 6), b3 = __ldg(xt4 + g2 * 8 + 7);
        gmoe_gu_acc(ga0, ua0, __ldg(gp + g2), __ldg(gs + g2), __ldg(up + g2), __ldg(us + g2), a0, a1, a2, a3, b0, b1, b2, b3);
        gmoe_gu_acc(ga1, ua1, __ldg(gp + gh2 + g2), __ldg(gs + gh2 + g2), __ldg(up + gh2 + g2), __ldg(us + gh2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
        gmoe_gu_acc(ga2, ua2, __ldg(gp + 2 * gh2 + g2), __ldg(gs + 2 * gh2 + g2), __ldg(up + 2 * gh2 + g2), __ldg(us + 2 * gh2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
        gmoe_gu_acc(ga3, ua3, __ldg(gp + 3 * gh2 + g2), __ldg(gs + 3 * gh2 + g2), __ldg(up + 3 * gh2 + g2), __ldg(us + 3 * gh2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
    }
    ga0 = gmoe_warp_sum(ga0); ua0 = gmoe_warp_sum(ua0); ga1 = gmoe_warp_sum(ga1); ua1 = gmoe_warp_sum(ua1);
    ga2 = gmoe_warp_sum(ga2); ua2 = gmoe_warp_sum(ua2); ga3 = gmoe_warp_sum(ga3); ua3 = gmoe_warp_sum(ua3);
    if (lane == 0) {
        *reinterpret_cast<float4*>(act_out + (static_cast<size_t>(t) * top_k + k) * inter + j0) =
            make_float4(gmoe_silu_mul(ga0, ua0), gmoe_silu_mul(ga1, ua1), gmoe_silu_mul(ga2, ua2), gmoe_silu_mul(ga3, ua3));
    }
}


}  // namespace
