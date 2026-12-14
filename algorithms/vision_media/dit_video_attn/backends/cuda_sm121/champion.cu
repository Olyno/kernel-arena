// SM121 Challenger (`dit_uint4_prefetch`) for vision_media/dit_video_attn:
// 1. Replaces 2-iter uint2 KV loads + integer div/mod with single 128-bit uint4 loads per thread
//    (shift-only dt=tid>>3, col16=tid&7 for D=128, BC=32).
// 2. Register double-buffers next-tile uint4 K/V __ldg fetches underneath QK^T & PV Tensor Core MMA.
// 3. Hoists tile_prec is_int8 branch outside inner unpack. Zero spills.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int div16_trunc(int v) {
    return (v + ((v >> 31) & 15)) >> 4;
}

__device__ __forceinline__ float ex2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f2_h2(float x, float y) {
    __half2 h2 = __float22half2_rn(make_float2(x, y));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint2 i8x4_to_h2x2(uint32_t u) {
    const uint32_t ub = u ^ 0x80808080u;
    const uint32_t raw0 = __byte_perm(ub, 0x0064u, 0x4140);
    const uint32_t raw1 = __byte_perm(ub, 0x0064u, 0x4342);
    const __half2 magic = __half2half2(__ushort_as_half(0x6480u));
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&raw0), magic);
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&raw1), magic);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ uint2 i4x4_to_h2x2(uint32_t u) {
    const uint32_t ub = u ^ 0x80808080u;
    const uint32_t neg = (~ub) & 0x80808080u;
    const uint32_t add = (neg >> 3) - (neg >> 7);
    const uint32_t q = ((ub + add) >> 4) & 0x0F0F0F0Fu;
    const uint32_t raw0 = __byte_perm(q, 0x0064u, 0x4140);
    const uint32_t raw1 = __byte_perm(q, 0x0064u, 0x4342);
    const __half2 magic = __half2half2(__ushort_as_half(0x6408u));
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&raw0), magic);
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&raw1), magic);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

template <int D_CONST>
__device__ __forceinline__ int swz_d_h(int row, int col8) {
    constexpr int kMask = ((D_CONST >> 3) >= 8) ? 7 : ((D_CONST >> 3) - 1);
    return (col8 ^ (row & kMask)) << 3;
}

template <int D_CONST, int BC_CONST>
__global__ void __launch_bounds__(256, 2) dit_uint4_prefetch_kernel(
    int seq_len, int heads, int tile_tokens,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec,
    float* __restrict__ out
) {
    static constexpr int BR = 128;
    static constexpr int N_KTILES = D_CONST / 16;
    static constexpr int N_BTILES = BC_CONST / 8;
    static constexpr int N_OTILES = D_CONST / 8;
    static constexpr int N_VTILES = BC_CONST / 16;

    __shared__ __align__(16) __half sQ[BR][D_CONST];
    __shared__ __align__(16) __half sK[BC_CONST][D_CONST];
    __shared__ __align__(16) __half sV[BC_CONST][D_CONST];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int kpair = (lane & 3) * 2;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= heads) return;

    const int q_cta_base = static_cast<int>(blockIdx.x) * BR;
    const int q_warp_base = q_cta_base + warp * 16;
    const int row0 = q_warp_base + group;
    const int row1 = q_warp_base + group + 8;

    const float q_scale = rsqrtf(static_cast<float>(D_CONST)) * 1.4426950408889634f;
    const int q_quads = (BR * D_CONST) >> 2;
    for (int i4 = tid; i4 < q_quads; i4 += 256) {
        const int r = i4 / (D_CONST >> 2);
        const int col4 = i4 % (D_CONST >> 2);
        const int qr = q_cta_base + r;
        const float4 f4 = (qr < seq_len)
            ? __ldg(reinterpret_cast<const float4*>(q + (static_cast<size_t>(qr) * heads + h) * D_CONST) + col4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int swz = swz_d_h<D_CONST>(r, col4 >> 1) + ((col4 & 1) << 2);
        *reinterpret_cast<uint2*>(&sQ[r][swz]) = make_uint2(
            pack_f2_h2(f4.x * q_scale, f4.y * q_scale),
            pack_f2_h2(f4.z * q_scale, f4.w * q_scale));
    }
    __syncthreads();

    float o_acc[N_OTILES][4];
#pragma unroll
    for (int n = 0; n < N_OTILES; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    const int n_tiles = seq_len / tile_tokens;
    constexpr bool kSingleUint4 = (BC_CONST * D_CONST == 256 * 16);

    const int ldm_q_row = warp * 16 + (lane & 15);
    const int ldm_q_col_off = (lane >> 4) & 1;
    const int ldm_k_row_in16 = ((lane >> 4) << 3) + (lane & 7);
    const int ldm_k_col_off = (lane >> 3) & 1;
    const int ldm_v_row = lane & 15;
    const int ldm_v_col_off = lane >> 4;

    uint4 cur_k4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_v4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kSingleUint4) {
        if (n_tiles > 0) {
            const int dt = tid >> 3;
            const int col16 = tid & 7;
            const size_t kv_off = (static_cast<size_t>(dt) * heads + h) * D_CONST + col16 * 16;
            cur_k4 = __ldg(reinterpret_cast<const uint4*>(k_q + kv_off));
            cur_v4 = __ldg(reinterpret_cast<const uint4*>(v_q + kv_off));
        }
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const size_t tile_idx = static_cast<size_t>(tile) * heads + h;
        const uint8_t is_int8 = __ldg(tile_prec + tile_idx);
        const float ks = __ldg(k_scale + tile_idx);
        const float vs = __ldg(v_scale + tile_idx);
        const float ks_eff = (is_int8 != 0u) ? ks : (16.0f * ks);
        const float vs_eff = (is_int8 != 0u) ? vs : (16.0f * vs);

        uint4 next_k4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_v4 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kSingleUint4) {
            const int dt = tid >> 3;
            const int col16 = tid & 7;
            const int col8_a = col16 * 2;
            const int col8_b = col8_a + 1;
            const int swza = swz_d_h<D_CONST>(dt, col8_a);
            const int swzb = swz_d_h<D_CONST>(dt, col8_b);

            if (tile + 1 < n_tiles) {
                const int nxt_tk = (tile + 1) * tile_tokens + dt;
                const size_t nxt_off = (static_cast<size_t>(nxt_tk) * heads + h) * D_CONST + col16 * 16;
                next_k4 = __ldg(reinterpret_cast<const uint4*>(k_q + nxt_off));
                next_v4 = __ldg(reinterpret_cast<const uint4*>(v_q + nxt_off));
            }

            if (is_int8 != 0u) {
                const uint2 kh0 = i8x4_to_h2x2(cur_k4.x);
                const uint2 kh1 = i8x4_to_h2x2(cur_k4.y);
                const uint2 kh2 = i8x4_to_h2x2(cur_k4.z);
                const uint2 kh3 = i8x4_to_h2x2(cur_k4.w);
                const uint2 vh0 = i8x4_to_h2x2(cur_v4.x);
                const uint2 vh1 = i8x4_to_h2x2(cur_v4.y);
                const uint2 vh2 = i8x4_to_h2x2(cur_v4.z);
                const uint2 vh3 = i8x4_to_h2x2(cur_v4.w);
                *reinterpret_cast<uint4*>(&sK[dt][swza]) = make_uint4(kh0.x, kh0.y, kh1.x, kh1.y);
                *reinterpret_cast<uint4*>(&sK[dt][swzb]) = make_uint4(kh2.x, kh2.y, kh3.x, kh3.y);
                *reinterpret_cast<uint4*>(&sV[dt][swza]) = make_uint4(vh0.x, vh0.y, vh1.x, vh1.y);
                *reinterpret_cast<uint4*>(&sV[dt][swzb]) = make_uint4(vh2.x, vh2.y, vh3.x, vh3.y);
            } else {
                const uint2 kh0 = i4x4_to_h2x2(cur_k4.x);
                const uint2 kh1 = i4x4_to_h2x2(cur_k4.y);
                const uint2 kh2 = i4x4_to_h2x2(cur_k4.z);
                const uint2 kh3 = i4x4_to_h2x2(cur_k4.w);
                const uint2 vh0 = i4x4_to_h2x2(cur_v4.x);
                const uint2 vh1 = i4x4_to_h2x2(cur_v4.y);
                const uint2 vh2 = i4x4_to_h2x2(cur_v4.z);
                const uint2 vh3 = i4x4_to_h2x2(cur_v4.w);
                *reinterpret_cast<uint4*>(&sK[dt][swza]) = make_uint4(kh0.x, kh0.y, kh1.x, kh1.y);
                *reinterpret_cast<uint4*>(&sK[dt][swzb]) = make_uint4(kh2.x, kh2.y, kh3.x, kh3.y);
                *reinterpret_cast<uint4*>(&sV[dt][swza]) = make_uint4(vh0.x, vh0.y, vh1.x, vh1.y);
                *reinterpret_cast<uint4*>(&sV[dt][swzb]) = make_uint4(vh2.x, vh2.y, vh3.x, vh3.y);
            }
            cur_k4 = next_k4;
            cur_v4 = next_v4;
        } else {
            const int kv_octs = (BC_CONST * D_CONST) >> 3;
            for (int idx8 = tid; idx8 < kv_octs; idx8 += 256) {
                const int dt = idx8 / (D_CONST >> 3);
                const int col8 = idx8 % (D_CONST >> 3);
                const int tk = tile * tile_tokens + dt;
                const size_t kv_off = (static_cast<size_t>(tk) * heads + h) * D_CONST + col8 * 8;
                const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(k_q + kv_off));
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(v_q + kv_off));
                const uint2 kh0 = (is_int8 != 0u) ? i8x4_to_h2x2(k2.x) : i4x4_to_h2x2(k2.x);
                const uint2 kh1 = (is_int8 != 0u) ? i8x4_to_h2x2(k2.y) : i4x4_to_h2x2(k2.y);
                const uint2 vh0 = (is_int8 != 0u) ? i8x4_to_h2x2(v2.x) : i4x4_to_h2x2(v2.x);
                const uint2 vh1 = (is_int8 != 0u) ? i8x4_to_h2x2(v2.y) : i4x4_to_h2x2(v2.y);
                const int swz = swz_d_h<D_CONST>(dt, col8);
                *reinterpret_cast<uint4*>(&sK[dt][swz]) = make_uint4(kh0.x, kh0.y, kh1.x, kh1.y);
                *reinterpret_cast<uint4*>(&sV[dt][swz]) = make_uint4(vh0.x, vh0.y, vh1.x, vh1.y);
            }
        }
        __syncthreads();

        float s_acc[N_BTILES][4];
#pragma unroll
        for (int bn = 0; bn < N_BTILES; ++bn) {
            s_acc[bn][0] = 0.0f; s_acc[bn][1] = 0.0f; s_acc[bn][2] = 0.0f; s_acc[bn][3] = 0.0f;
        }

#pragma unroll
        for (int kt = 0; kt < N_KTILES; ++kt) {
            uint32_t a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sQ[ldm_q_row][swz_d_h<D_CONST>(ldm_q_row, kt * 2 + ldm_q_col_off)]);
#pragma unroll
            for (int bp = 0; bp < (N_BTILES / 2); ++bp) {
                const int kr = bp * 16 + ldm_k_row_in16;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &sK[kr][swz_d_h<D_CONST>(kr, kt * 2 + ldm_k_col_off)]);
                mma_m16n8k16_f16_f32(s_acc[bp * 2 + 0], a, b0, b1);
                mma_m16n8k16_f16_f32(s_acc[bp * 2 + 1], a, b2, b3);
            }
        }

        float tile_m0 = -1e30f;
        float tile_m1 = -1e30f;
#pragma unroll
        for (int bn = 0; bn < N_BTILES; ++bn) {
            s_acc[bn][0] *= ks_eff; s_acc[bn][1] *= ks_eff;
            s_acc[bn][2] *= ks_eff; s_acc[bn][3] *= ks_eff;
            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[bn][0], s_acc[bn][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[bn][2], s_acc[bn][3]));
        }
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

        const float m0_new = fmaxf(m0, tile_m0);
        const float m1_new = fmaxf(m1, tile_m1);
        const float alpha0 = (l0 > 0.0f) ? ex2_f32(m0 - m0_new) : 0.0f;
        const float alpha1 = (l1 > 0.0f) ? ex2_f32(m1 - m1_new) : 0.0f;

        float row_l0 = 0.0f, row_l1 = 0.0f;
#pragma unroll
        for (int bn = 0; bn < N_BTILES; ++bn) {
            const float p0 = ex2_f32(s_acc[bn][0] - m0_new);
            const float p1 = ex2_f32(s_acc[bn][1] - m0_new);
            const float p2 = ex2_f32(s_acc[bn][2] - m1_new);
            const float p3 = ex2_f32(s_acc[bn][3] - m1_new);
            row_l0 += p0 + p1;
            row_l1 += p2 + p3;
            s_acc[bn][0] = p0 * vs_eff; s_acc[bn][1] = p1 * vs_eff;
            s_acc[bn][2] = p2 * vs_eff; s_acc[bn][3] = p3 * vs_eff;
        }
        row_l0 += __shfl_xor_sync(0xffffffffu, row_l0, 1);
        row_l0 += __shfl_xor_sync(0xffffffffu, row_l0, 2);
        row_l1 += __shfl_xor_sync(0xffffffffu, row_l1, 1);
        row_l1 += __shfl_xor_sync(0xffffffffu, row_l1, 2);

        l0 = l0 * alpha0 + row_l0;
        l1 = l1 * alpha1 + row_l1;
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int on = 0; on < N_OTILES; ++on) {
            o_acc[on][0] *= alpha0; o_acc[on][1] *= alpha0;
            o_acc[on][2] *= alpha1; o_acc[on][3] *= alpha1;
        }

#pragma unroll
        for (int vt = 0; vt < N_VTILES; ++vt) {
            const int bn0 = vt * 2, bn1 = vt * 2 + 1;
            uint32_t pa[4];
            pa[0] = pack_f2_h2(s_acc[bn0][0], s_acc[bn0][1]);
            pa[1] = pack_f2_h2(s_acc[bn0][2], s_acc[bn0][3]);
            pa[2] = pack_f2_h2(s_acc[bn1][0], s_acc[bn1][1]);
            pa[3] = pack_f2_h2(s_acc[bn1][2], s_acc[bn1][3]);
            const int vr = vt * 16 + ldm_v_row;
#pragma unroll
            for (int op = 0; op < (N_OTILES / 2); ++op) {
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                                  &sV[vr][swz_d_h<D_CONST>(vr, op * 2 + ldm_v_col_off)]);
                mma_m16n8k16_f16_f32(o_acc[op * 2 + 0], pa, vb0, vb1);
                mma_m16n8k16_f16_f32(o_acc[op * 2 + 1], pa, vb2, vb3);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? __fdividef(1.0f, l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __fdividef(1.0f, l1) : 0.0f;
    if (row0 < seq_len) {
        const size_t out0 = (static_cast<size_t>(row0) * heads + h) * D_CONST;
        for (int on = 0; on < N_OTILES; ++on) {
            const int d = on * 8 + kpair;
            *reinterpret_cast<float2*>(out + out0 + d) = make_float2(o_acc[on][0] * inv0, o_acc[on][1] * inv0);
        }
    }
    if (row1 < seq_len) {
        const size_t out1 = (static_cast<size_t>(row1) * heads + h) * D_CONST;
        for (int on = 0; on < N_OTILES; ++on) {
            const int d = on * 8 + kpair;
            *reinterpret_cast<float2*>(out + out1 + d) = make_float2(o_acc[on][2] * inv1, o_acc[on][3] * inv1);
        }
    }
}

__global__ void __launch_bounds__(128, 2) dit_fb6_kernel(
    int seq_len, int heads, int D, int tile_tokens,
    const float* __restrict__ q, const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec, float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
    if (tq >= seq_len || h >= heads) return;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int n_tiles = seq_len / tile_tokens;
    const size_t q_off = (static_cast<size_t>(tq) * heads + h) * D;
    __shared__ float sh_dot[128];
    for (int d = tid; d < D; d += 128) out[q_off + d] = 0.0f;
    __syncthreads();
    float m_i = -1e30f, l_i = 0.0f;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const size_t tile_idx = static_cast<size_t>(tile) * heads + h;
        const uint8_t is_int8 = tile_prec[tile_idx];
        const float ks = k_scale[tile_idx], vs = v_scale[tile_idx];
        for (int dt = 0; dt < tile_tokens; ++dt) {
            const int tk = tile * tile_tokens + dt;
            const size_t kv_off = (static_cast<size_t>(tk) * heads + h) * D;
            float part = 0.0f;
            for (int d = tid; d < D; d += 128) {
                const float kv = is_int8 ? (static_cast<float>(k_q[kv_off + d]) * ks)
                                         : (static_cast<float>(div16_trunc(k_q[kv_off + d])) * (16.0f * ks));
                part = fmaf(q[q_off + d], kv, part);
            }
            sh_dot[tid] = part;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) { if (tid < s) sh_dot[tid] += sh_dot[tid + s]; __syncthreads(); }
            const float sc = sh_dot[0] * inv_sqrt_d;
            const float m_new = fmaxf(m_i, sc);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l_i = l_i * alpha + p; m_i = m_new;
            for (int d = tid; d < D; d += 128) {
                const float vv = is_int8 ? (static_cast<float>(v_q[kv_off + d]) * vs)
                                         : (static_cast<float>(div16_trunc(v_q[kv_off + d])) * (16.0f * vs));
                out[q_off + d] = fmaf(out[q_off + d], alpha, p * vv);
            }
            __syncthreads();
        }
    }
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int d = tid; d < D; d += 128) out[q_off + d] *= inv_l;
}

}  // namespace

extern "C" void dit_video_attn_cuda_launch(
    int seq_len, int heads, int D, int tile_tokens,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, const uint8_t* tile_prec,
    float* out, cudaStream_t stream
) {
    const bool aligned = ((((uintptr_t)q | (uintptr_t)k_q | (uintptr_t)v_q | (uintptr_t)out) & 15u) == 0u);
    if (aligned && D == 128 && tile_tokens == 32 && (seq_len % tile_tokens == 0)) {
        dim3 grid((seq_len + 127) / 128, heads);
        dit_uint4_prefetch_kernel<128, 32><<<grid, 256, 0, stream>>>(
            seq_len, heads, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out);
    } else if (aligned && D == 32 && tile_tokens == 16 && (seq_len % tile_tokens == 0)) {
        dim3 grid((seq_len + 127) / 128, heads);
        dit_uint4_prefetch_kernel<32, 16><<<grid, 256, 0, stream>>>(
            seq_len, heads, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out);
    } else {
        dim3 grid(seq_len, heads);
        dit_fb6_kernel<<<grid, 128, 0, stream>>>(
            seq_len, heads, D, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out);
    }
}
