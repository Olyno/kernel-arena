// SM121 Challenger v4 (`zen_attn_mma_fa2_br128`) for vision_media/dit_video_attn:
// Doubles Q-tile height to BR=128 (8 warps / 256 threads per CTA) sharing cp.async
// double-buffered KV tiles and SMEM dequant work across 2x as many Q rows, using
// mma.sync.aligned.m16n8k16 FP16->FP32 Tensor Cores, pre-scaled Q, and exp2f.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float zen_dequant_kv(int8_t val, uint8_t is_int8, float scale) {
    if (is_int8 != 0u) {
        return static_cast<float>(val) * scale;
    }
    return static_cast<float>(static_cast<int>(val) / 16) * (16.0f * scale);
}

__device__ __forceinline__ int div16_trunc(int v) {
    return (v + ((v >> 31) & 15)) >> 4;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ uint32_t pack_f2_h2(float x, float y) {
    __half2 h2 = __float22half2_rn(make_float2(x, y));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* glob_ptr) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

template <int D_CONST, int BC_CONST>
__global__ void __launch_bounds__(256, 2) zen_attn_mma_fa2_v4_kernel(
    int seq_len,
    int heads,
    int tile_tokens,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec,
    float* __restrict__ out
) {
    static constexpr int BR = 128;
    static constexpr int D_STRIDE = D_CONST + 8;
    static constexpr int BC_STRIDE = BC_CONST + 8;
    static constexpr int N_KTILES = D_CONST / 16;
    static constexpr int N_BTILES = BC_CONST / 8;
    static constexpr int N_OTILES = D_CONST / 8;
    static constexpr int N_VTILES = BC_CONST / 16;

    __shared__ __half sK[BC_CONST][D_STRIDE];
    __shared__ __half sVT[D_CONST][BC_STRIDE];
    __shared__ __align__(16) int8_t rawK[2][BC_CONST * D_CONST];
    __shared__ __align__(16) int8_t rawV[2][BC_CONST * D_CONST];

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
    uint32_t q_reg[N_KTILES][4];
    const size_t q_off0 = (row0 < seq_len) ? (static_cast<size_t>(row0) * heads + h) * D_CONST : 0;
    const size_t q_off1 = (row1 < seq_len) ? (static_cast<size_t>(row1) * heads + h) * D_CONST : 0;
#pragma unroll
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int dk = kt * 16 + kpair;
        if (row0 < seq_len) {
            const float2 q0a = *reinterpret_cast<const float2*>(q + q_off0 + dk);
            const float2 q0b = *reinterpret_cast<const float2*>(q + q_off0 + dk + 8);
            q_reg[kt][0] = pack_f2_h2(q0a.x * q_scale, q0a.y * q_scale);
            q_reg[kt][2] = pack_f2_h2(q0b.x * q_scale, q0b.y * q_scale);
        } else {
            q_reg[kt][0] = 0u;
            q_reg[kt][2] = 0u;
        }
        if (row1 < seq_len) {
            const float2 q1a = *reinterpret_cast<const float2*>(q + q_off1 + dk);
            const float2 q1b = *reinterpret_cast<const float2*>(q + q_off1 + dk + 8);
            q_reg[kt][1] = pack_f2_h2(q1a.x * q_scale, q1a.y * q_scale);
            q_reg[kt][3] = pack_f2_h2(q1b.x * q_scale, q1b.y * q_scale);
        } else {
            q_reg[kt][1] = 0u;
            q_reg[kt][3] = 0u;
        }
    }

    float o_acc[N_OTILES][4];
#pragma unroll
    for (int n = 0; n < N_OTILES; ++n) {
        o_acc[n][0] = 0.0f;
        o_acc[n][1] = 0.0f;
        o_acc[n][2] = 0.0f;
        o_acc[n][3] = 0.0f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    const int n_tiles = seq_len / tile_tokens;
    const int kv_quads = (BC_CONST * D_CONST) >> 2;
    const int kv_chunks16 = (BC_CONST * D_CONST) >> 4;

    auto issue_tile_async = [&](int tile_id, int buf_id) {
        if (tile_id >= n_tiles) return;
        for (int c16 = tid; c16 < kv_chunks16; c16 += 256) {
            const int dt = c16 / (D_CONST >> 4);
            const int d16 = (c16 % (D_CONST >> 4)) * 16;
            const int tk = tile_id * tile_tokens + dt;
            const size_t kv_off = (static_cast<size_t>(tk) * heads + h) * D_CONST + d16;
            const int s_off = dt * D_CONST + d16;
            cp_async16(&rawK[buf_id][s_off], k_q + kv_off);
            cp_async16(&rawV[buf_id][s_off], v_q + kv_off);
        }
        cp_async_commit();
    };

    if (n_tiles > 0) {
        issue_tile_async(0, 0);
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        if (tile + 1 < n_tiles) {
            issue_tile_async(tile + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const size_t tile_idx = static_cast<size_t>(tile) * heads + h;
        const uint8_t is_int8 = __ldg(tile_prec + tile_idx);
        const float ks = __ldg(k_scale + tile_idx);
        const float vs = __ldg(v_scale + tile_idx);
        const float ks_eff = (is_int8 != 0u) ? ks : (16.0f * ks);
        const float vs_eff = (is_int8 != 0u) ? vs : (16.0f * vs);

#pragma unroll
        for (int idx4 = tid; idx4 < kv_quads; idx4 += 256) {
            const int dt = idx4 / (D_CONST >> 2);
            const int d4 = (idx4 % (D_CONST >> 2)) * 4;
            const int s_idx4 = dt * (D_CONST >> 2) + (d4 >> 2);
            const char4 kc = reinterpret_cast<const char4*>(rawK[cur])[s_idx4];
            const char4 vc = reinterpret_cast<const char4*>(rawV[cur])[s_idx4];

            if (is_int8 != 0u) {
                *reinterpret_cast<__half2*>(&sK[dt][d4 + 0]) = __float22half2_rn(
                    make_float2(static_cast<float>(kc.x) * ks_eff, static_cast<float>(kc.y) * ks_eff));
                *reinterpret_cast<__half2*>(&sK[dt][d4 + 2]) = __float22half2_rn(
                    make_float2(static_cast<float>(kc.z) * ks_eff, static_cast<float>(kc.w) * ks_eff));
                sVT[d4 + 0][dt] = __float2half_rn(static_cast<float>(vc.x) * vs_eff);
                sVT[d4 + 1][dt] = __float2half_rn(static_cast<float>(vc.y) * vs_eff);
                sVT[d4 + 2][dt] = __float2half_rn(static_cast<float>(vc.z) * vs_eff);
                sVT[d4 + 3][dt] = __float2half_rn(static_cast<float>(vc.w) * vs_eff);
            } else {
                *reinterpret_cast<__half2*>(&sK[dt][d4 + 0]) = __float22half2_rn(
                    make_float2(static_cast<float>(div16_trunc(kc.x)) * ks_eff, static_cast<float>(div16_trunc(kc.y)) * ks_eff));
                *reinterpret_cast<__half2*>(&sK[dt][d4 + 2]) = __float22half2_rn(
                    make_float2(static_cast<float>(div16_trunc(kc.z)) * ks_eff, static_cast<float>(div16_trunc(kc.w)) * ks_eff));
                sVT[d4 + 0][dt] = __float2half_rn(static_cast<float>(div16_trunc(vc.x)) * vs_eff);
                sVT[d4 + 1][dt] = __float2half_rn(static_cast<float>(div16_trunc(vc.y)) * vs_eff);
                sVT[d4 + 2][dt] = __float2half_rn(static_cast<float>(div16_trunc(vc.z)) * vs_eff);
                sVT[d4 + 3][dt] = __float2half_rn(static_cast<float>(div16_trunc(vc.w)) * vs_eff);
            }
        }
        __syncthreads();

        float s_acc[N_BTILES][4];
#pragma unroll
        for (int bn = 0; bn < N_BTILES; ++bn) {
            s_acc[bn][0] = 0.0f;
            s_acc[bn][1] = 0.0f;
            s_acc[bn][2] = 0.0f;
            s_acc[bn][3] = 0.0f;
        }

#pragma unroll
        for (int kt = 0; kt < N_KTILES; ++kt) {
            const int d_k = kt * 16 + kpair;
#pragma unroll
            for (int bn = 0; bn < N_BTILES; ++bn) {
                const int kv_row = bn * 8 + group;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sK[kv_row][d_k]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sK[kv_row][d_k + 8]);
                mma_m16n8k16_f16_f32(s_acc[bn], q_reg[kt], b, s_acc[bn]);
            }
        }

        float tile_m0 = -1e30f;
        float tile_m1 = -1e30f;
#pragma unroll
        for (int bn = 0; bn < N_BTILES; ++bn) {
            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[bn][0], s_acc[bn][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[bn][2], s_acc[bn][3]));
        }
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

        const float m0_new = fmaxf(m0, tile_m0);
        const float m1_new = fmaxf(m1, tile_m1);
        const float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

        float row_l0 = 0.0f;
        float row_l1 = 0.0f;
#pragma unroll
        for (int bn = 0; bn < N_BTILES; ++bn) {
            s_acc[bn][0] = exp2f(s_acc[bn][0] - m0_new);
            s_acc[bn][1] = exp2f(s_acc[bn][1] - m0_new);
            s_acc[bn][2] = exp2f(s_acc[bn][2] - m1_new);
            s_acc[bn][3] = exp2f(s_acc[bn][3] - m1_new);
            row_l0 += s_acc[bn][0] + s_acc[bn][1];
            row_l1 += s_acc[bn][2] + s_acc[bn][3];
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
            o_acc[on][0] *= alpha0;
            o_acc[on][1] *= alpha0;
            o_acc[on][2] *= alpha1;
            o_acc[on][3] *= alpha1;
        }

#pragma unroll
        for (int vt = 0; vt < N_VTILES; ++vt) {
            const int bn0 = vt * 2;
            const int bn1 = vt * 2 + 1;
            uint32_t pa[4];
            pa[0] = pack_f2_h2(s_acc[bn0][0], s_acc[bn0][1]);
            pa[1] = pack_f2_h2(s_acc[bn0][2], s_acc[bn0][3]);
            pa[2] = pack_f2_h2(s_acc[bn1][0], s_acc[bn1][1]);
            pa[3] = pack_f2_h2(s_acc[bn1][2], s_acc[bn1][3]);

            const int kv_k = vt * 16 + kpair;
#pragma unroll
            for (int on = 0; on < N_OTILES; ++on) {
                const int d_col = on * 8 + group;
                uint32_t vb[2];
                vb[0] = *reinterpret_cast<const uint32_t*>(&sVT[d_col][kv_k]);
                vb[1] = *reinterpret_cast<const uint32_t*>(&sVT[d_col][kv_k + 8]);
                mma_m16n8k16_f16_f32(o_acc[on], pa, vb, o_acc[on]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? __fdividef(1.0f, l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __fdividef(1.0f, l1) : 0.0f;
    if (row0 < seq_len) {
        const size_t out0 = (static_cast<size_t>(row0) * heads + h) * D_CONST;
#pragma unroll
        for (int on = 0; on < N_OTILES; ++on) {
            const int d = on * 8 + kpair;
            out[out0 + d + 0] = o_acc[on][0] * inv0;
            out[out0 + d + 1] = o_acc[on][1] * inv0;
        }
    }
    if (row1 < seq_len) {
        const size_t out1 = (static_cast<size_t>(row1) * heads + h) * D_CONST;
#pragma unroll
        for (int on = 0; on < N_OTILES; ++on) {
            const int d = on * 8 + kpair;
            out[out1 + d + 0] = o_acc[on][2] * inv1;
            out[out1 + d + 1] = o_acc[on][3] * inv1;
        }
    }
}

__global__ void __launch_bounds__(128, 2) zen_attn_generic_kernel(
    int seq_len, int heads, int D, int tile_tokens,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec,
    float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (tq >= seq_len || h >= heads) return;

    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int n_tiles = seq_len / tile_tokens;
    const size_t q_off = (static_cast<size_t>(tq) * heads + h) * D;

    __shared__ float sh_dot[128];
    for (int d = tid; d < D; d += 128) out[q_off + d] = 0.0f;
    __syncthreads();

    float m_i = -1e30f;
    float l_i = 0.0f;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const size_t tile_idx = static_cast<size_t>(tile) * heads + h;
        const uint8_t is_int8 = tile_prec[tile_idx];
        const float ks = k_scale[tile_idx];
        const float vs = v_scale[tile_idx];
        for (int dt = 0; dt < tile_tokens; ++dt) {
            const int tk = tile * tile_tokens + dt;
            const size_t kv_off = (static_cast<size_t>(tk) * heads + h) * D;
            float part = 0.0f;
            for (int d = tid; d < D; d += 128) {
                part = fmaf(q[q_off + d], zen_dequant_kv(k_q[kv_off + d], is_int8, ks), part);
            }
            sh_dot[tid] = part;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s) sh_dot[tid] += sh_dot[tid + s];
                __syncthreads();
            }
            const float sc = sh_dot[0] * inv_sqrt_d;
            const float m_new = fmaxf(m_i, sc);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            for (int d = tid; d < D; d += 128) {
                out[q_off + d] = fmaf(out[q_off + d], alpha, p * zen_dequant_kv(v_q[kv_off + d], is_int8, vs));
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
    if (D == 128 && tile_tokens == 32 && (seq_len % tile_tokens == 0)) {
        dim3 block(256);
        dim3 grid((seq_len + 127) / 128, heads);
        zen_attn_mma_fa2_v4_kernel<128, 32><<<grid, block, 0, stream>>>(
            seq_len, heads, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out
        );
    } else if (D == 32 && tile_tokens == 16 && (seq_len % tile_tokens == 0)) {
        dim3 block(256);
        dim3 grid((seq_len + 127) / 128, heads);
        zen_attn_mma_fa2_v4_kernel<32, 16><<<grid, block, 0, stream>>>(
            seq_len, heads, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out
        );
    } else {
        dim3 block(128);
        dim3 grid(seq_len, heads);
        zen_attn_generic_kernel<<<grid, block, 0, stream>>>(
            seq_len, heads, D, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out
        );
    }
}
