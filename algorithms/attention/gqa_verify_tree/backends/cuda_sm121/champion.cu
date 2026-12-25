// SPDX-License-Identifier: Apache-2.0
// Adapted from the gqa16_decode tree-verify remap design by Layr Labs.
// SM121a champion: geometry-parameterized GQA tree-verify attention (M=1..32).
// Double-buffered cp.async.cg KV staging shared across grouped Q-heads in registers,
// 5-bit packed ancestor remap table (depth 1..6, up to 32 physical slots), exact
// FA2-style online softmax. Zero PTX spills, zero odd-UR descriptors.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "gqa_verify_tree_helpers.cuh"

namespace {

template <int HEAD_DIM, int Q_PER_WARP>
__global__ void __launch_bounds__(kGvtThreads) gvt_vec_kernel(
    int q_tokens, int Q_heads, int KV_heads,
    int prefix_len, int window_left, float scale,
    const float* __restrict__ q,
    const float* __restrict__ k_prefix,
    const float* __restrict__ v_prefix,
    const float* __restrict__ k_draft,
    const float* __restrict__ v_draft,
    const int32_t* __restrict__ tree_remap,
    float* __restrict__ out
) {
    constexpr int kVec = HEAD_DIM / 128; // float4 vectors per lane (32 lanes * 4 * kVec == HEAD_DIM)
    static_assert(kVec >= 1 && kVec * 128 == HEAD_DIM, "HEAD_DIM must be 128 * kVec");

    __shared__ __align__(16) float sK[2][kGvtTileK][HEAD_DIM];
    __shared__ __align__(16) float sV[2][kGvtTileK][HEAD_DIM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qt = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int gqa = Q_heads / KV_heads;
    const int q_group_base = warp * Q_PER_WARP;
    const int qh_base = kvh * gqa + q_group_base;

    int use_tree = 0, seq_sub = 0, base_sub = 0, pos_q = 0, prefix_start = 0;
    uint32_t remap_packed = 0u;
    gvt_decode_tree_row(qt, prefix_len, window_left, tree_remap,
                        use_tree, seq_sub, base_sub, remap_packed, pos_q, prefix_start);

    float4 q_reg[Q_PER_WARP][kVec];
    float4 o_reg[Q_PER_WARP][kVec];
    float m_reg[Q_PER_WARP];
    float l_reg[Q_PER_WARP];
    bool h_valid[Q_PER_WARP];

#pragma unroll
    for (int h = 0; h < Q_PER_WARP; ++h) {
        const int g_off = q_group_base + h;
        h_valid[h] = (g_off < gqa);
        m_reg[h] = -1e30f;
        l_reg[h] = 0.0f;
        const float* qp = q + (static_cast<size_t>(qt) * Q_heads + (qh_base + h)) * HEAD_DIM;
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            o_reg[h][v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (h_valid[h]) {
                q_reg[h][v] = __ldg(reinterpret_cast<const float4*>(qp) + v * 32 + lane);
            } else {
                q_reg[h][v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    const size_t kv_tok_stride = static_cast<size_t>(KV_heads) * HEAD_DIM;
    const int total_prefix = prefix_len - prefix_start;
    const int n_tiles = (total_prefix + kGvtTileK - 1) / kGvtTileK;
    constexpr int kTotalF4 = kGvtTileK * (HEAD_DIM / 4);

    auto load_tile = [&](int buf, int tile_idx) {
        const int pk_base = prefix_start + tile_idx * kGvtTileK;
#pragma unroll
        for (int idx = tid; idx < kTotalF4; idx += kGvtThreads) {
            const int tk = idx / (HEAD_DIM / 4);
            const int c4 = (idx % (HEAD_DIM / 4)) << 2;
            const int pk = pk_base + tk;
            if (pk < prefix_len) {
                const size_t off = static_cast<size_t>(pk) * kv_tok_stride + static_cast<size_t>(kvh) * HEAD_DIM + c4;
                gvt_cp16(&sK[buf][tk][c4], k_prefix + off);
                gvt_cp16(&sV[buf][tk][c4], v_prefix + off);
            } else {
                *reinterpret_cast<float4*>(&sK[buf][tk][c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&sV[buf][tk][c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        gvt_cp_commit();
    };

    auto attend_f4 = [&](const float4* kv_in, const float4* vv_in) {
#pragma unroll
        for (int h = 0; h < Q_PER_WARP; ++h) {
            if (!h_valid[h]) continue;
            float dot = 0.0f;
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                dot = fmaf(q_reg[h][v].x, kv_in[v].x, dot);
                dot = fmaf(q_reg[h][v].y, kv_in[v].y, dot);
                dot = fmaf(q_reg[h][v].z, kv_in[v].z, dot);
                dot = fmaf(q_reg[h][v].w, kv_in[v].w, dot);
            }
            const float sc = gvt_warp_sum_f32(dot) * scale;
            const float m_new = fmaxf(sc, m_reg[h]);
            const float alpha = (l_reg[h] > 0.0f) ? expf(m_reg[h] - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l_reg[h] = l_reg[h] * alpha + p;
            m_reg[h] = m_new;
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                o_reg[h][v].x = fmaf(p, vv_in[v].x, o_reg[h][v].x * alpha);
                o_reg[h][v].y = fmaf(p, vv_in[v].y, o_reg[h][v].y * alpha);
                o_reg[h][v].z = fmaf(p, vv_in[v].z, o_reg[h][v].z * alpha);
                o_reg[h][v].w = fmaf(p, vv_in[v].w, o_reg[h][v].w * alpha);
            }
        }
    };

    if (n_tiles > 0) load_tile(0, 0);
    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        if (t + 1 < n_tiles) {
            load_tile(cur ^ 1, t + 1);
            gvt_cp_wait<1>();
        } else {
            gvt_cp_wait<0>();
        }
        __syncthreads();

        const int valid_k = (prefix_len - (prefix_start + t * kGvtTileK) < kGvtTileK)
            ? (prefix_len - (prefix_start + t * kGvtTileK)) : kGvtTileK;
        for (int tk = 0; tk < valid_k; ++tk) {
            float4 kv_in[kVec], vv_in[kVec];
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                kv_in[v] = *reinterpret_cast<const float4*>(&sK[cur][tk][(v * 32 + lane) * 4]);
                vv_in[v] = *reinterpret_cast<const float4*>(&sV[cur][tk][(v * 32 + lane) * 4]);
            }
            attend_f4(kv_in, vv_in);
        }
        __syncthreads();
    }

    const int n_draft = use_tree ? seq_sub : (qt + 1);
    for (int j = 0; j < n_draft; ++j) {
        const int pos_k = prefix_len + j;
        if (window_left >= 0 && pos_k < pos_q - window_left) continue;
        const int slot = gvt_draft_slot(j, use_tree, base_sub, remap_packed, q_tokens);
        if (slot < 0) continue;
        const size_t off = static_cast<size_t>(slot) * kv_tok_stride + static_cast<size_t>(kvh) * HEAD_DIM;
        float4 kv_in[kVec], vv_in[kVec];
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            kv_in[v] = __ldg(reinterpret_cast<const float4*>(k_draft + off) + v * 32 + lane);
            vv_in[v] = __ldg(reinterpret_cast<const float4*>(v_draft + off) + v * 32 + lane);
        }
        attend_f4(kv_in, vv_in);
    }

#pragma unroll
    for (int h = 0; h < Q_PER_WARP; ++h) {
        if (!h_valid[h]) continue;
        const float inv_l = (l_reg[h] > 0.0f) ? (1.0f / l_reg[h]) : 0.0f;
        float4* op = reinterpret_cast<float4*>(
            out + (static_cast<size_t>(qt) * Q_heads + (qh_base + h)) * HEAD_DIM);
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            op[v * 32 + lane] = make_float4(
                o_reg[h][v].x * inv_l, o_reg[h][v].y * inv_l,
                o_reg[h][v].z * inv_l, o_reg[h][v].w * inv_l);
        }
    }
}

}  // namespace

extern "C" void gqa_verify_tree_cuda_launch(
    int q_tokens, int Q_heads, int KV_heads, int D,
    int prefix_len, int window_left,
    const float* q, const float* k_prefix, const float* v_prefix,
    const float* k_draft, const float* v_draft,
    const int32_t* tree_remap, float* out,
    cudaStream_t stream
) {
    if (q_tokens <= 0 || q_tokens > kGvtMaxQ || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;
    if ((Q_heads % KV_heads) != 0 || prefix_len < 0) return;
    if (!q || !k_draft || !v_draft || !out) return;
    if (prefix_len > 0 && (!k_prefix || !v_prefix)) return;

    const float scale = 1.0f / sqrtf(static_cast<float>(D));
    const int gqa = Q_heads / KV_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_draft | (uintptr_t)v_draft | (uintptr_t)out) & 15u) == 0u)
        && (prefix_len == 0 || ((((uintptr_t)k_prefix | (uintptr_t)v_prefix) & 15u) == 0u));

    if (aligned16 && D == 128 && gqa <= 16) {
        dim3 grid(static_cast<unsigned>(q_tokens), static_cast<unsigned>(KV_heads));
        if (gqa <= 4) {
            gvt_vec_kernel<128, 1><<<grid, kGvtThreads, 0, stream>>>(
                q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out);
        } else if (gqa <= 8) {
            gvt_vec_kernel<128, 2><<<grid, kGvtThreads, 0, stream>>>(
                q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out);
        } else {
            gvt_vec_kernel<128, 4><<<grid, kGvtThreads, 0, stream>>>(
                q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out);
        }
        return;
    }

    dim3 grid(static_cast<unsigned>((Q_heads + kGvtWarps - 1) / kGvtWarps), static_cast<unsigned>(q_tokens));
    gvt_generic_kernel<<<grid, kGvtThreads, 0, stream>>>(
        q_tokens, Q_heads, KV_heads, D, prefix_len, window_left, scale,
        q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out);
}
