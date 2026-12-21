// SM121 Challenger (`moe_singleton`) for moe/grouped_moe_fp4:
// Counts route occupancy per expert on-device (zero + atomic histogram; never a host sync,
// never a token reorder), then dispatches each (token, slot) route to the direct-vector gate+up
// kernel when its expert holds exactly one token -- no staging barrier, no grouped preamble, the
// original packed E2M1 words and FP32 group scales are read straight from global. Routes whose
// expert is shared keep the padded-SMEM grouped kernel; both variants share one templated body,
// so lane-to-group assignment, decode values, FMA chain, activation and shuffle reduction are
// bitwise-identical to the frozen champion, whose down kernel is kept so the weighted cross-route
// sum and its single-store output order stay untouched. Scratch is one stream-ordered
// cudaMallocAsync block, keeping the launch capture-safe with no device-resident state.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float gmoe_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

// Dot of 16 nibbles (packed in `w2`) against 16 floats; every E2M1 value is exact in FP32, so
// this LUT chain reproduces the champion's f16x2 decode and its mul-then-FMA order bitwise.
__device__ __forceinline__ float gmoe_dot_u2_f4(uint2 w2, float4 a0, float4 a1, float4 a2, float4 a3) {
    const float v[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                         a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
    const uint32_t w[2] = {w2.x, w2.y};
    float s = gmoe_e2m1(w[0]) * a0.x;
#pragma unroll
    for (int i = 1; i < 16; ++i) {
        s = fmaf(gmoe_e2m1(w[i >> 3] >> ((i & 7) * 4)), v[i], s);
    }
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

// `pattern` is a bit pattern written to ints and floats alike (zero); grid-stride over items.
__global__ void __launch_bounds__(256) gmoe_fill_kernel(int n, uint32_t pattern, uint32_t* __restrict__ p) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) p[i] = pattern;
}

__global__ void __launch_bounds__(256) gmoe_count_kernel(int routes, const int32_t* __restrict__ expert_ids, int* __restrict__ occ) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < routes) atomicAdd(occ + __ldg(expert_ids + i), 1);
}

// One (token, slot) route, four adjacent inter outputs per warp; DIRECT reads the token
// vector straight from global, the grouped variant first stages it into padded shared memory.
template <bool DIRECT>
__device__ __forceinline__ void gmoe_gate_up_body(
    int hidden, int inter, int top_k, int t, int k, int ex,
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_w_fp4, const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4, const float* __restrict__ up_scales,
    float* __restrict__ act_out, float4* __restrict__ smem_x4
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int j0 = static_cast<int>(blockIdx.x) * 32 + (tid >> 5) * 4;
    const int lane = tid & 31;
    const float4* __restrict__ xt4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden);
    if (!DIRECT) {
        const int hidden4 = hidden >> 2;
        for (int i = tid; i < hidden4; i += 256) smem_x4[(i >> 3) * 9 + (i & 7)] = __ldg(xt4 + i);
        __syncthreads();
    }

    const int groups_h = hidden >> 4;
    const int groups_h2 = groups_h >> 1;
    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1), gu_sc_e = static_cast<size_t>(inter) * groups_h;
    const uint4* __restrict__ gp = reinterpret_cast<const uint4*>(
        gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j0) * (hidden >> 1));
    const uint4* __restrict__ up = reinterpret_cast<const uint4*>(
        up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j0) * (hidden >> 1));
    const float2* __restrict__ gs = reinterpret_cast<const float2*>(
        gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j0) * groups_h);
    const float2* __restrict__ us = reinterpret_cast<const float2*>(
        up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j0) * groups_h);

    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
    for (int g2 = lane; g2 < groups_h2; g2 += 32) {
        float4 a0, a1, a2, a3, b0, b1, b2, b3;
        if (DIRECT) {
            a0 = __ldg(xt4 + g2 * 8); a1 = __ldg(xt4 + g2 * 8 + 1);
            a2 = __ldg(xt4 + g2 * 8 + 2); a3 = __ldg(xt4 + g2 * 8 + 3);
            b0 = __ldg(xt4 + g2 * 8 + 4); b1 = __ldg(xt4 + g2 * 8 + 5);
            b2 = __ldg(xt4 + g2 * 8 + 6); b3 = __ldg(xt4 + g2 * 8 + 7);
        } else {
            a0 = smem_x4[g2 * 9]; a1 = smem_x4[g2 * 9 + 1];
            a2 = smem_x4[g2 * 9 + 2]; a3 = smem_x4[g2 * 9 + 3];
            b0 = smem_x4[g2 * 9 + 4]; b1 = smem_x4[g2 * 9 + 5];
            b2 = smem_x4[g2 * 9 + 6]; b3 = smem_x4[g2 * 9 + 7];
        }
        gmoe_gu_acc(ga0, ua0, __ldg(gp + g2), __ldg(gs + g2), __ldg(up + g2), __ldg(us + g2), a0, a1, a2, a3, b0, b1, b2, b3);
        gmoe_gu_acc(ga1, ua1, __ldg(gp + groups_h2 + g2), __ldg(gs + groups_h2 + g2),
                    __ldg(up + groups_h2 + g2), __ldg(us + groups_h2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
        gmoe_gu_acc(ga2, ua2, __ldg(gp + 2 * groups_h2 + g2), __ldg(gs + 2 * groups_h2 + g2),
                    __ldg(up + 2 * groups_h2 + g2), __ldg(us + 2 * groups_h2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
        gmoe_gu_acc(ga3, ua3, __ldg(gp + 3 * groups_h2 + g2), __ldg(gs + 3 * groups_h2 + g2),
                    __ldg(up + 3 * groups_h2 + g2), __ldg(us + 3 * groups_h2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ga0 += __shfl_xor_sync(0xffffffffu, ga0, off); ua0 += __shfl_xor_sync(0xffffffffu, ua0, off);
        ga1 += __shfl_xor_sync(0xffffffffu, ga1, off); ua1 += __shfl_xor_sync(0xffffffffu, ua1, off);
        ga2 += __shfl_xor_sync(0xffffffffu, ga2, off); ua2 += __shfl_xor_sync(0xffffffffu, ua2, off);
        ga3 += __shfl_xor_sync(0xffffffffu, ga3, off); ua3 += __shfl_xor_sync(0xffffffffu, ua3, off);
    }
    if (lane == 0) {
        const size_t base = (static_cast<size_t>(t) * top_k + k) * inter + j0;
        *reinterpret_cast<float4*>(act_out + base) = make_float4(
            gmoe_silu_mul(ga0, ua0), gmoe_silu_mul(ga1, ua1),
            gmoe_silu_mul(ga2, ua2), gmoe_silu_mul(ga3, ua3));
    }
}

__global__ void __launch_bounds__(256) gmoe_gate_up_dir_kernel(
    int tokens, int hidden, int inter, int top_k,
    const float* __restrict__ x, const int32_t* __restrict__ expert_ids, const int* __restrict__ occ,
    const uint8_t* __restrict__ gate_w_fp4, const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4, const float* __restrict__ up_scales,
    float* __restrict__ act_out
) {
    const int k = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    if (t >= tokens || k >= top_k) return;
    const int ex = __ldg(expert_ids + t * top_k + k);
    if (__ldg(occ + ex) != 1) return;
    gmoe_gate_up_body<true>(hidden, inter, top_k, t, k, ex, x,
                            gate_w_fp4, gate_scales, up_w_fp4, up_scales, act_out, nullptr);
}

__global__ void __launch_bounds__(256) gmoe_gate_up_grp_kernel(
    int tokens, int hidden, int inter, int top_k,
    const float* __restrict__ x, const int32_t* __restrict__ expert_ids, const int* __restrict__ occ,
    const uint8_t* __restrict__ gate_w_fp4, const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4, const float* __restrict__ up_scales,
    float* __restrict__ act_out
) {
    const int k = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    if (t >= tokens || k >= top_k) return;
    const int ex = __ldg(expert_ids + t * top_k + k);
    if (__ldg(occ + ex) == 1) return;
    extern __shared__ float4 smem_x4[];
    gmoe_gate_up_body<false>(hidden, inter, top_k, t, k, ex, x,
                             gate_w_fp4, gate_scales, up_w_fp4, up_scales, act_out, smem_x4);
}

// Weighted down projection kept numerically identical to the frozen champion: every token's
// top_k activation slices are staged once, routes are summed in slot order in registers, and the
// warp reduction plus the single float4 store fix the cross-route output order bitwise.
__global__ void __launch_bounds__(256) gmoe_down_u4_bf_kernel(
    int tokens, int hidden, int inter, int top_k,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ act_in,
    const uint8_t* __restrict__ down_w_fp4,
    const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int c_base = static_cast<int>(blockIdx.x) * 32 + (tid >> 5) * 4;
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= tokens) return;

    extern __shared__ float4 smem_a4[];
    const int tk_inter4 = (top_k * inter) >> 2;
    const float4* __restrict__ src_a4 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(t) * top_k * inter);
    for (int i = tid; i < tk_inter4; i += 256) smem_a4[(i >> 3) * 9 + (i & 7)] = src_a4[i];
    __syncthreads();

    const int groups_i = inter >> 4;
    const int groups_i2 = groups_i >> 1;
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1), dn_sc_e = static_cast<size_t>(hidden) * groups_i;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int ex = __ldg(expert_ids + t * top_k + k);
        const float wt = __ldg(expert_weights + t * top_k + k);
        const uint4* __restrict__ dp = reinterpret_cast<const uint4*>(
            down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c_base) * (inter >> 1));
        const float2* __restrict__ ds = reinterpret_cast<const float2*>(
            down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c_base) * groups_i);
        const float4* __restrict__ ka4 = smem_a4 + static_cast<size_t>(k) * groups_i2 * 9;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        for (int g2 = lane; g2 < groups_i2; g2 += 32) {
            const float4 a0 = ka4[g2 * 9], a1 = ka4[g2 * 9 + 1];
            const float4 a2 = ka4[g2 * 9 + 2], a3 = ka4[g2 * 9 + 3];
            const float4 b0 = ka4[g2 * 9 + 4], b1 = ka4[g2 * 9 + 5];
            const float4 b2 = ka4[g2 * 9 + 6], b3 = ka4[g2 * 9 + 7];
            gmoe_dn_acc(da0, __ldg(dp + g2), __ldg(ds + g2), a0, a1, a2, a3, b0, b1, b2, b3);
            gmoe_dn_acc(da1, __ldg(dp + groups_i2 + g2), __ldg(ds + groups_i2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
            gmoe_dn_acc(da2, __ldg(dp + 2 * groups_i2 + g2), __ldg(ds + 2 * groups_i2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
            gmoe_dn_acc(da3, __ldg(dp + 3 * groups_i2 + g2), __ldg(ds + 3 * groups_i2 + g2), a0, a1, a2, a3, b0, b1, b2, b3);
        }
        tot0 = fmaf(wt, da0, tot0); tot1 = fmaf(wt, da1, tot1);
        tot2 = fmaf(wt, da2, tot2); tot3 = fmaf(wt, da3, tot3);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot0 += __shfl_xor_sync(0xffffffffu, tot0, off); tot1 += __shfl_xor_sync(0xffffffffu, tot1, off);
        tot2 += __shfl_xor_sync(0xffffffffu, tot2, off); tot3 += __shfl_xor_sync(0xffffffffu, tot3, off);
    }
    if (lane == 0) {
        float* yt = out + static_cast<size_t>(t) * hidden + c_base;
        *reinterpret_cast<float4*>(yt) = make_float4(tot0, tot1, tot2, tot3);
    }
}

// Geometry-agnostic fallback (any hidden/inter/group_size, no scratch): one CTA per route,
// shared-memory token vector and activation, lockless atomicAdd into a pre-zeroed output.
__device__ __forceinline__ float gmoe_gen_dot(const uint32_t* __restrict__ w4, const float* v, int gs) {
    float s = 0.0f;
    for (int u = 0; u < (gs >> 3); ++u) {
        const uint32_t w = __ldg(w4 + u);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            s = fmaf(gmoe_e2m1(w >> (b * 8)), v[u * 8 + b * 2],
                     fmaf(gmoe_e2m1(w >> (b * 8 + 4)), v[u * 8 + b * 2 + 1], s));
        }
    }
    return s;
}

__global__ void __launch_bounds__(256) gmoe_generic_tk_kernel(
    int tokens, int hidden, int inter, int top_k, int group_size,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint8_t* __restrict__ gate_w_fp4, const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4, const float* __restrict__ up_scales,
    const uint8_t* __restrict__ down_w_fp4, const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    float* smem_x = smem;
    float* smem_act = smem + hidden;
    const int t = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= tokens || k >= top_k) return;

    const float* xt = x + static_cast<size_t>(t) * hidden;
    for (int i = tid; i < hidden; i += 256) smem_x[i] = __ldg(xt + i);
    __syncthreads();

    const int ex = __ldg(expert_ids + t * top_k + k);
    const float wt = __ldg(expert_weights + t * top_k + k);
    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1);
    const size_t gu_sc_e = static_cast<size_t>(inter) * (hidden / group_size);
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1);
    const size_t dn_sc_e = static_cast<size_t>(hidden) * (inter / group_size);
    const int groups_h = hidden / group_size;
    const int u32_g = group_size >> 3;

    for (int j = tid; j < inter; j += 256) {
        const uint32_t* __restrict__ gp4 = reinterpret_cast<const uint32_t*>(
            gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1));
        const uint32_t* __restrict__ up4 = reinterpret_cast<const uint32_t*>(
            up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1));
        const float* __restrict__ gs = gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
        const float* __restrict__ us = up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
        float ga = 0.0f, ua = 0.0f;
        for (int g = 0; g < groups_h; ++g) {
            ga = fmaf(gmoe_gen_dot(gp4 + g * u32_g, smem_x + g * group_size, group_size), __ldg(gs + g), ga);
            ua = fmaf(gmoe_gen_dot(up4 + g * u32_g, smem_x + g * group_size, group_size), __ldg(us + g), ua);
        }
        smem_act[j] = gmoe_silu_mul(ga, ua);
    }
    __syncthreads();

    float* yt = out + static_cast<size_t>(t) * hidden;
    const int groups_i = inter / group_size;
    for (int c = tid; c < hidden; c += 256) {
        const uint32_t* __restrict__ dp4 = reinterpret_cast<const uint32_t*>(
            down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c) * (inter >> 1));
        const float* __restrict__ ds = down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c) * groups_i;
        float da = 0.0f;
        for (int g = 0; g < groups_i; ++g) {
            da = fmaf(gmoe_gen_dot(dp4 + g * u32_g, smem_act + g * group_size, group_size), __ldg(ds + g), da);
        }
        atomicAdd(&yt[c], wt * da);
    }
}

inline size_t gmoe_align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline bool gmoe_fast_ready(int group_size, int hidden, int inter, int top_k) {
    const size_t smem_gu = static_cast<size_t>(hidden >> 5) * 9u * sizeof(float4);
    const size_t smem_dn = static_cast<size_t>((top_k * inter) >> 5) * 9u * sizeof(float4);
    return group_size == 16 && (hidden & 31) == 0 && (inter & 31) == 0 &&
           smem_gu <= 49152u && smem_dn <= 49152u;
}

void gmoe_run(
    int tokens, int hidden, int inter, int n_experts, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, cudaStream_t stream
) {
    if (gmoe_fast_ready(group_size, hidden, inter, top_k)) {
        const size_t act_bytes = static_cast<size_t>(tokens) * top_k * inter * sizeof(float);
        const size_t occ_off = gmoe_align256(act_bytes);
        void* ws = nullptr;
        if (cudaMallocAsync(&ws, occ_off + static_cast<size_t>(n_experts) * sizeof(int), stream) == cudaSuccess && ws != nullptr) {
            float* act = static_cast<float*>(ws);
            int* occ = reinterpret_cast<int*>(static_cast<char*>(ws) + occ_off);
            const dim3 gu_grid((inter + 31) / 32, top_k, tokens);
            const size_t smem_gu = static_cast<size_t>(hidden >> 5) * 9u * sizeof(float4);
            const size_t smem_dn = static_cast<size_t>((top_k * inter) >> 5) * 9u * sizeof(float4);
            const int routes = tokens * top_k;
            gmoe_fill_kernel<<<(n_experts + 255) / 256, 256, 0, stream>>>(n_experts, 0u, reinterpret_cast<uint32_t*>(occ));
            gmoe_count_kernel<<<(routes + 255) / 256, 256, 0, stream>>>(routes, expert_ids, occ);
            gmoe_gate_up_dir_kernel<<<gu_grid, 256, 0, stream>>>(
                tokens, hidden, inter, top_k, x, expert_ids, occ, gate_w_fp4, gate_scales, up_w_fp4, up_scales, act);
            gmoe_gate_up_grp_kernel<<<gu_grid, 256, smem_gu, stream>>>(
                tokens, hidden, inter, top_k, x, expert_ids, occ, gate_w_fp4, gate_scales, up_w_fp4, up_scales, act);
            gmoe_down_u4_bf_kernel<<<dim3((hidden + 31) / 32, tokens), 256, smem_dn, stream>>>(
                tokens, hidden, inter, top_k, expert_ids, expert_weights, act, down_w_fp4, down_scales, out);
            cudaFreeAsync(ws, stream);
            return;
        }
    }
    const int n_out = tokens * hidden;
    gmoe_fill_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(n_out, 0u, reinterpret_cast<uint32_t*>(out));
    const size_t smem = static_cast<size_t>(hidden + inter) * sizeof(float);
    gmoe_generic_tk_kernel<<<dim3(tokens, top_k), 256, smem, stream>>>(
        tokens, hidden, inter, top_k, group_size, x, expert_ids, expert_weights,
        gate_w_fp4, gate_scales, up_w_fp4, up_scales, down_w_fp4, down_scales, out);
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
    gmoe_run(tokens, hidden, inter, n_experts, top_k, group_size,
             x, expert_ids, expert_weights,
             gate_w_fp4, gate_scales, up_w_fp4, up_scales,
             down_w_fp4, down_scales, out, stream);
}
