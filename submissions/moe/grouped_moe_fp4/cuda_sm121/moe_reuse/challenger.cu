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

#include "moe_reuse_common.cuh"

namespace {

// 4 output rows x 2 routes per warp: shares inputs across 4 rows and decoded weights across 2 routes.
__device__ __forceinline__ void gmoe_gu_4x2(
    int hidden, int inter, int top_k, int j0, int lane, int gh2, int len, int r0, int r1,
    const float* __restrict__ x, const uint4* __restrict__ gp, const float2* __restrict__ gs,
    const uint4* __restrict__ up, const float2* __restrict__ us, float* __restrict__ act_out
) {
    const float4* xt0 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r0 / top_k) * hidden);
    const float4* xt1 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r1 / top_k) * hidden);
    float ga[4][2] = {{0,0},{0,0},{0,0},{0,0}}, ua[4][2] = {{0,0},{0,0},{0,0},{0,0}};
    for (int g2 = lane; g2 < gh2; g2 += 32) {
        const int off = g2 * 8;
        float4 x00 = __ldg(xt0 + off), x01 = __ldg(xt0 + off + 1), x10 = __ldg(xt1 + off), x11 = __ldg(xt1 + off + 1);
        float4 y00 = __ldg(xt0 + off + 2), y01 = __ldg(xt0 + off + 3), y10 = __ldg(xt1 + off + 2), y11 = __ldg(xt1 + off + 3);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wg = __ldg(gp + r * gh2 + g2), wu = __ldg(up + r * gh2 + g2);
            const float2 sg = __ldg(gs + r * gh2 + g2), su = __ldg(us + r * gh2 + g2);
            float d[8]; gmoe_dec8(wg.x, d);
            float s0 = gmoe_dot8_f(d, x00, x01), s1 = gmoe_dot8_f(d, x10, x11);
            gmoe_dec8(wg.y, d);
            ga[r][0] = fmaf(gmoe_dot8_n(d, y00, y01, s0), sg.x, ga[r][0]);
            ga[r][1] = fmaf(gmoe_dot8_n(d, y10, y11, s1), sg.x, ga[r][1]);
            gmoe_dec8(wu.x, d);
            s0 = gmoe_dot8_f(d, x00, x01); s1 = gmoe_dot8_f(d, x10, x11);
            gmoe_dec8(wu.y, d);
            ua[r][0] = fmaf(gmoe_dot8_n(d, y00, y01, s0), su.x, ua[r][0]);
            ua[r][1] = fmaf(gmoe_dot8_n(d, y10, y11, s1), su.x, ua[r][1]);
        }
        x00 = __ldg(xt0 + off + 4); x01 = __ldg(xt0 + off + 5); x10 = __ldg(xt1 + off + 4); x11 = __ldg(xt1 + off + 5);
        y00 = __ldg(xt0 + off + 6); y01 = __ldg(xt0 + off + 7); y10 = __ldg(xt1 + off + 6); y11 = __ldg(xt1 + off + 7);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wg = __ldg(gp + r * gh2 + g2), wu = __ldg(up + r * gh2 + g2);
            const float2 sg = __ldg(gs + r * gh2 + g2), su = __ldg(us + r * gh2 + g2);
            float d[8]; gmoe_dec8(wg.z, d);
            float s0 = gmoe_dot8_f(d, x00, x01), s1 = gmoe_dot8_f(d, x10, x11);
            gmoe_dec8(wg.w, d);
            ga[r][0] = fmaf(gmoe_dot8_n(d, y00, y01, s0), sg.y, ga[r][0]);
            ga[r][1] = fmaf(gmoe_dot8_n(d, y10, y11, s1), sg.y, ga[r][1]);
            gmoe_dec8(wu.z, d);
            s0 = gmoe_dot8_f(d, x00, x01); s1 = gmoe_dot8_f(d, x10, x11);
            gmoe_dec8(wu.w, d);
            ua[r][0] = fmaf(gmoe_dot8_n(d, y00, y01, s0), su.y, ua[r][0]);
            ua[r][1] = fmaf(gmoe_dot8_n(d, y10, y11, s1), su.y, ua[r][1]);
        }
    }
    const float o00 = gmoe_silu_mul(gmoe_warp_sum(ga[0][0]), gmoe_warp_sum(ua[0][0]));
    const float o10 = gmoe_silu_mul(gmoe_warp_sum(ga[1][0]), gmoe_warp_sum(ua[1][0]));
    const float o20 = gmoe_silu_mul(gmoe_warp_sum(ga[2][0]), gmoe_warp_sum(ua[2][0]));
    const float o30 = gmoe_silu_mul(gmoe_warp_sum(ga[3][0]), gmoe_warp_sum(ua[3][0]));
    const float o01 = gmoe_silu_mul(gmoe_warp_sum(ga[0][1]), gmoe_warp_sum(ua[0][1]));
    const float o11 = gmoe_silu_mul(gmoe_warp_sum(ga[1][1]), gmoe_warp_sum(ua[1][1]));
    const float o21 = gmoe_silu_mul(gmoe_warp_sum(ga[2][1]), gmoe_warp_sum(ua[2][1]));
    const float o31 = gmoe_silu_mul(gmoe_warp_sum(ga[3][1]), gmoe_warp_sum(ua[3][1]));
    if (lane == 0) {
        *reinterpret_cast<float4*>(act_out + static_cast<size_t>(r0) * inter + j0) = make_float4(o00, o10, o20, o30);
        if (len > 1) *reinterpret_cast<float4*>(act_out + static_cast<size_t>(r1) * inter + j0) = make_float4(o01, o11, o21, o31);
    }
}

// 4 output cols x M routes per warp: shares acts across 4 cols and decoded weights across M routes.
template <int M>
__device__ __forceinline__ void gmoe_dn_4xm(
    int hidden, int inter, int c_quad, int lane, int gi2, int len, const int* __restrict__ rs,
    const float* __restrict__ act_in, const uint4* __restrict__ dp, const float2* __restrict__ ds,
    float4* __restrict__ lane_partial
) {
    const float4* act[M];
    float da[4][M];
#pragma unroll
    for (int q = 0; q < M; ++q) act[q] = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(rs[q]) * inter);
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < M; ++q) da[r][q] = 0.0f;
    for (int g2 = lane; g2 < gi2; g2 += 32) {
        const int off = g2 * 8;
        float4 a0[M], a1[M], a2[M], a3[M];
#pragma unroll
        for (int q = 0; q < M; ++q) {
            a0[q] = __ldg(act[q] + off); a1[q] = __ldg(act[q] + off + 1);
            a2[q] = __ldg(act[q] + off + 2); a3[q] = __ldg(act[q] + off + 3);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 w = __ldg(dp + r * gi2 + g2); const float2 sc = __ldg(ds + r * gi2 + g2);
            float d[8], s[M];
            gmoe_dec8(w.x, d);
#pragma unroll
            for (int q = 0; q < M; ++q) s[q] = gmoe_dot8_f(d, a0[q], a1[q]);
            gmoe_dec8(w.y, d);
#pragma unroll
            for (int q = 0; q < M; ++q) da[r][q] = fmaf(gmoe_dot8_n(d, a2[q], a3[q], s[q]), sc.x, da[r][q]);
        }
        float4 b0[M], b1[M], b2[M], b3[M];
#pragma unroll
        for (int q = 0; q < M; ++q) {
            b0[q] = __ldg(act[q] + off + 4); b1[q] = __ldg(act[q] + off + 5);
            b2[q] = __ldg(act[q] + off + 6); b3[q] = __ldg(act[q] + off + 7);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 w = __ldg(dp + r * gi2 + g2); const float2 sc = __ldg(ds + r * gi2 + g2);
            float d[8], s[M];
            gmoe_dec8(w.z, d);
#pragma unroll
            for (int q = 0; q < M; ++q) s[q] = gmoe_dot8_f(d, b0[q], b1[q]);
            gmoe_dec8(w.w, d);
#pragma unroll
            for (int q = 0; q < M; ++q) da[r][q] = fmaf(gmoe_dot8_n(d, b2[q], b3[q], s[q]), sc.y, da[r][q]);
        }
    }
    const size_t h4 = static_cast<size_t>(hidden >> 2);
#pragma unroll
    for (int q = 0; q < M; ++q) {
        if (q < len) lane_partial[(static_cast<size_t>(rs[q]) * h4 + c_quad) * 32 + lane] = make_float4(da[0][q], da[1][q], da[2][q], da[3][q]);
    }
}

__global__ void __launch_bounds__(256) gmoe_gate_up_reuse_kernel(
    int hidden, int inter, int top_k,
    const float* __restrict__ x, const int* __restrict__ n_tiles, const int* __restrict__ tile_meta,
    const int* __restrict__ bucket_routes,
    const uint8_t* __restrict__ gate_w_fp4, const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4, const float* __restrict__ up_scales,
    float* __restrict__ act_out
) {
    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= __ldg(n_tiles)) return;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, j0 = static_cast<int>(blockIdx.x) * 32 + (tid >> 5) * 4;
    const int m = tile_id * 3, ex = __ldg(tile_meta + m), start = __ldg(tile_meta + m + 1), len = __ldg(tile_meta + m + 2);
    const int gh = hidden >> 4, gh2 = gh >> 1;
    const size_t gu_b = static_cast<size_t>(inter) * (hidden >> 1), gu_s = static_cast<size_t>(inter) * gh;
    const uint4* gp = reinterpret_cast<const uint4*>(gate_w_fp4 + static_cast<size_t>(ex) * gu_b + static_cast<size_t>(j0) * (hidden >> 1));
    const uint4* up = reinterpret_cast<const uint4*>(up_w_fp4 + static_cast<size_t>(ex) * gu_b + static_cast<size_t>(j0) * (hidden >> 1));
    const float2* gs = reinterpret_cast<const float2*>(gate_scales + static_cast<size_t>(ex) * gu_s + static_cast<size_t>(j0) * gh);
    const float2* us = reinterpret_cast<const float2*>(up_scales + static_cast<size_t>(ex) * gu_s + static_cast<size_t>(j0) * gh);
    const int* br = bucket_routes + start;
    for (int sub = 0; sub < len; sub += 2) {
        const int r0 = __ldg(br + sub);
        const int r1 = (sub + 1 < len) ? __ldg(br + sub + 1) : r0;
        gmoe_gu_4x2(hidden, inter, top_k, j0, lane, gh2, len - sub, r0, r1, x, gp, gs, up, us, act_out);
    }
}

__global__ void __launch_bounds__(256) gmoe_down_reuse_kernel(
    int hidden, int inter,
    const int* __restrict__ n_tiles, const int* __restrict__ tile_meta, const int* __restrict__ bucket_routes,
    const float* __restrict__ act_in, const uint8_t* __restrict__ down_w_fp4, const float* __restrict__ down_scales,
    float4* __restrict__ lane_partial
) {
    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= __ldg(n_tiles)) return;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, c_base = static_cast<int>(blockIdx.x) * 32 + (tid >> 5) * 4;
    const int m = tile_id * 3, ex = __ldg(tile_meta + m), start = __ldg(tile_meta + m + 1), len = __ldg(tile_meta + m + 2);
    const int gi = inter >> 4, gi2 = gi >> 1;
    const size_t dn_b = static_cast<size_t>(hidden) * (inter >> 1), dn_s = static_cast<size_t>(hidden) * gi;
    const uint4* dp = reinterpret_cast<const uint4*>(down_w_fp4 + static_cast<size_t>(ex) * dn_b + static_cast<size_t>(c_base) * (inter >> 1));
    const float2* ds = reinterpret_cast<const float2*>(down_scales + static_cast<size_t>(ex) * dn_s + static_cast<size_t>(c_base) * gi);
    const int* br = bucket_routes + start;
    int rs[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) rs[q] = __ldg(br + ((q < len) ? q : 0));
    gmoe_dn_4xm<4>(hidden, inter, c_base >> 2, lane, gi2, len, rs, act_in, dp, ds, lane_partial);
}

// Accumulates exact per-lane route contributions in slot order 0..top_k-1, matching champion bitwise.
__global__ void __launch_bounds__(256) gmoe_down_finalize_kernel(
    int tokens, int hidden, int inter, int top_k,
    const int32_t* __restrict__ expert_ids, const float* __restrict__ expert_weights,
    const int* __restrict__ occ, const float* __restrict__ act_in,
    const uint8_t* __restrict__ down_w_fp4, const float* __restrict__ down_scales,
    const float4* __restrict__ lane_partial, float* __restrict__ out
) {
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, t = static_cast<int>(blockIdx.y);
    if (t >= tokens) return;
    const int c_base = static_cast<int>(blockIdx.x) * 32 + (tid >> 5) * 4, gi = inter >> 4, gi2 = gi >> 1;
    const size_t h4 = static_cast<size_t>(hidden >> 2);
    const size_t dn_b = static_cast<size_t>(hidden) * (inter >> 1), dn_s = static_cast<size_t>(hidden) * gi;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int r = t * top_k + k, ex = __ldg(expert_ids + r);
        const float wt = __ldg(expert_weights + r);
        float4 p;
        if (__ldg(occ + ex) >= 2) {
            p = __ldg(lane_partial + (static_cast<size_t>(r) * h4 + (c_base >> 2)) * 32 + lane);
        } else {
            const uint4* dp = reinterpret_cast<const uint4*>(down_w_fp4 + static_cast<size_t>(ex) * dn_b + static_cast<size_t>(c_base) * (inter >> 1));
            const float2* ds = reinterpret_cast<const float2*>(down_scales + static_cast<size_t>(ex) * dn_s + static_cast<size_t>(c_base) * gi);
            const float4* act = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(r) * inter);
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            for (int g2 = lane; g2 < gi2; g2 += 32) {
                const float4 a0 = __ldg(act + g2 * 8), a1 = __ldg(act + g2 * 8 + 1), a2 = __ldg(act + g2 * 8 + 2), a3 = __ldg(act + g2 * 8 + 3);
                const float4 b0 = __ldg(act + g2 * 8 + 4), b1 = __ldg(act + g2 * 8 + 5), b2 = __ldg(act + g2 * 8 + 6), b3 = __ldg(act + g2 * 8 + 7);
                gmoe_dn_acc(da0, __ldg(dp + g2), __ldg(ds + g2), a0, a1, a2, a3, b0, b1, b2, b3);
                gmoe_dn_acc(da1, __ldg(dp + gi2 + g2), __ldg(ds + gi2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
                gmoe_dn_acc(da2, __ldg(dp + 2 * gi2 + g2), __ldg(ds + 2 * gi2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
                gmoe_dn_acc(da3, __ldg(dp + 3 * gi2 + g2), __ldg(ds + 3 * gi2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
            }
            p = make_float4(da0, da1, da2, da3);
        }
        tot0 = fmaf(wt, p.x, tot0); tot1 = fmaf(wt, p.y, tot1); tot2 = fmaf(wt, p.z, tot2); tot3 = fmaf(wt, p.w, tot3);
    }
    tot0 = gmoe_warp_sum(tot0); tot1 = gmoe_warp_sum(tot1); tot2 = gmoe_warp_sum(tot2); tot3 = gmoe_warp_sum(tot3);
    if (lane == 0) *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * hidden + c_base) = make_float4(tot0, tot1, tot2, tot3);
}

__device__ __forceinline__ float gmoe_gen_dot(const uint32_t* __restrict__ w4, const float* v, int gs) {
    float s = 0.0f;
    for (int u = 0; u < (gs >> 3); ++u) {
        const uint32_t w = __ldg(w4 + u);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            s = fmaf(gmoe_e2m1(w >> (b * 8)), v[u * 8 + b * 2], fmaf(gmoe_e2m1(w >> (b * 8 + 4)), v[u * 8 + b * 2 + 1], s));
        }
    }
    return s;
}

__global__ void __launch_bounds__(256) gmoe_generic_tk_kernel(
    int tokens, int hidden, int inter, int top_k, int group_size,
    const float* __restrict__ x, const int32_t* __restrict__ expert_ids, const float* __restrict__ expert_weights,
    const uint8_t* __restrict__ gate_w_fp4, const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4, const float* __restrict__ up_scales,
    const uint8_t* __restrict__ down_w_fp4, const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    float* smem_x = smem; float* smem_act = smem + hidden;
    const int t = static_cast<int>(blockIdx.x), k = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
    if (t >= tokens || k >= top_k) return;
    for (int i = tid; i < hidden; i += 256) smem_x[i] = __ldg(x + static_cast<size_t>(t) * hidden + i);
    __syncthreads();
    const int ex = __ldg(expert_ids + t * top_k + k), gh = hidden / group_size, gi = inter / group_size, u32_g = group_size >> 3;
    const float wt = __ldg(expert_weights + t * top_k + k);
    const size_t gu_b = static_cast<size_t>(inter) * (hidden >> 1), gu_s = static_cast<size_t>(inter) * gh;
    const size_t dn_b = static_cast<size_t>(hidden) * (inter >> 1), dn_s = static_cast<size_t>(hidden) * gi;
    for (int j = tid; j < inter; j += 256) {
        const uint32_t* gp4 = reinterpret_cast<const uint32_t*>(gate_w_fp4 + static_cast<size_t>(ex) * gu_b + static_cast<size_t>(j) * (hidden >> 1));
        const uint32_t* up4 = reinterpret_cast<const uint32_t*>(up_w_fp4 + static_cast<size_t>(ex) * gu_b + static_cast<size_t>(j) * (hidden >> 1));
        const float* gs = gate_scales + static_cast<size_t>(ex) * gu_s + static_cast<size_t>(j) * gh;
        const float* us = up_scales + static_cast<size_t>(ex) * gu_s + static_cast<size_t>(j) * gh;
        float ga = 0.0f, ua = 0.0f;
        for (int g = 0; g < gh; ++g) {
            ga = fmaf(gmoe_gen_dot(gp4 + g * u32_g, smem_x + g * group_size, group_size), __ldg(gs + g), ga);
            ua = fmaf(gmoe_gen_dot(up4 + g * u32_g, smem_x + g * group_size, group_size), __ldg(us + g), ua);
        }
        smem_act[j] = gmoe_silu_mul(ga, ua);
    }
    __syncthreads();
    for (int c = tid; c < hidden; c += 256) {
        const uint32_t* dp4 = reinterpret_cast<const uint32_t*>(down_w_fp4 + static_cast<size_t>(ex) * dn_b + static_cast<size_t>(c) * (inter >> 1));
        const float* ds = down_scales + static_cast<size_t>(ex) * dn_s + static_cast<size_t>(c) * gi;
        float da = 0.0f;
        for (int g = 0; g < gi; ++g) da = fmaf(gmoe_gen_dot(dp4 + g * u32_g, smem_act + g * group_size, group_size), __ldg(ds + g), da);
        atomicAdd(out + static_cast<size_t>(t) * hidden + c, wt * da);
    }
}

inline size_t gmoe_align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline bool gmoe_fast_ready(int group_size, int hidden, int inter, int tokens, int top_k) {
    const size_t lp_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(top_k) * static_cast<size_t>(hidden) * 32u * sizeof(float);
    return group_size == 16 && (hidden & 31) == 0 && (inter & 31) == 0 && lp_bytes <= kMaxLanePartialBytes;
}

}  // namespace

extern "C" void grouped_moe_fp4_cuda_launch(
    int tokens, int hidden, int inter, int n_experts, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || n_experts <= 0 || top_k <= 0) return;
    if (gmoe_fast_ready(group_size, hidden, inter, tokens, top_k)) {
        const int routes = tokens * top_k, max_tiles = (routes >> 1) > 0 ? (routes >> 1) : 1;
        const size_t lp_off = gmoe_align256(static_cast<size_t>(routes) * inter * sizeof(float));
        const size_t occ_off = gmoe_align256(lp_off + static_cast<size_t>(routes) * hidden * 32u * sizeof(float));
        const size_t off_off = gmoe_align256(occ_off + static_cast<size_t>(n_experts) * sizeof(int));
        const size_t cur_off = gmoe_align256(off_off + static_cast<size_t>(n_experts) * sizeof(int));
        const size_t br_off = gmoe_align256(cur_off + static_cast<size_t>(n_experts) * sizeof(int));
        const size_t nt_off = gmoe_align256(br_off + static_cast<size_t>(routes) * sizeof(int));
        const size_t tm_off = gmoe_align256(nt_off + sizeof(int));
        void* ws = nullptr;
        if (cudaMallocAsync(&ws, tm_off + static_cast<size_t>(max_tiles) * 3u * sizeof(int), stream) == cudaSuccess && ws != nullptr) {
            char* base = static_cast<char*>(ws);
            float* act = reinterpret_cast<float*>(base); float4* lp = reinterpret_cast<float4*>(base + lp_off);
            int* occ = reinterpret_cast<int*>(base + occ_off); int* offsets = reinterpret_cast<int*>(base + off_off);
            int* cursor = reinterpret_cast<int*>(base + cur_off); int* br = reinterpret_cast<int*>(base + br_off);
            int* n_tiles = reinterpret_cast<int*>(base + nt_off); int* tile_meta = reinterpret_cast<int*>(base + tm_off);
            gmoe_fill_kernel<<<(n_experts + 255) / 256, 256, 0, stream>>>(n_experts, 0u, reinterpret_cast<uint32_t*>(occ));
            gmoe_count_kernel<<<(routes + 255) / 256, 256, 0, stream>>>(routes, expert_ids, occ);
            gmoe_prefix_tiles_kernel<<<1, 256, 0, stream>>>(n_experts, occ, offsets, cursor, n_tiles, tile_meta);
            gmoe_scatter_kernel<<<(routes + 255) / 256, 256, 0, stream>>>(routes, expert_ids, occ, cursor, br);
            gmoe_gate_up_dir_kernel<<<dim3((inter + 31) / 32, top_k, tokens), 256, 0, stream>>>(tokens, hidden, inter, top_k, x, expert_ids, occ, gate_w_fp4, gate_scales, up_w_fp4, up_scales, act);
            if (routes >= 2) {
                gmoe_gate_up_reuse_kernel<<<dim3((inter + 31) / 32, max_tiles), 256, 0, stream>>>(hidden, inter, top_k, x, n_tiles, tile_meta, br, gate_w_fp4, gate_scales, up_w_fp4, up_scales, act);
                gmoe_down_reuse_kernel<<<dim3((hidden + 31) / 32, max_tiles), 256, 0, stream>>>(hidden, inter, n_tiles, tile_meta, br, act, down_w_fp4, down_scales, lp);
            }
            gmoe_down_finalize_kernel<<<dim3((hidden + 31) / 32, tokens), 256, 0, stream>>>(tokens, hidden, inter, top_k, expert_ids, expert_weights, occ, act, down_w_fp4, down_scales, lp, out);
            cudaFreeAsync(ws, stream);
            return;
        }
    }
    const int n_out = tokens * hidden;
    gmoe_fill_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(n_out, 0u, reinterpret_cast<uint32_t*>(out));
    gmoe_generic_tk_kernel<<<dim3(tokens, top_k), 256, static_cast<size_t>(hidden + inter) * sizeof(float), stream>>>(
        tokens, hidden, inter, top_k, group_size, x, expert_ids, expert_weights,
        gate_w_fp4, gate_scales, up_w_fp4, up_scales, down_w_fp4, down_scales, out);
}
