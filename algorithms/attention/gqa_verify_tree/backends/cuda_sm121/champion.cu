// SPDX-License-Identifier: Apache-2.0
// Adapted from the gqa16_decode tree-verify remap design by Layr Labs.
// SM121a champion: geometry-parameterized GQA tree-verify attention (M=1..32).
// Double-buffered cp.async.cg KV staging shared across grouped Q-heads in registers,
// vectorized D=64/128/256 fast paths, 5-bit packed ancestor remap + arbitrary-depth
// parent-index mode, and exact FA2-style online softmax. Zero PTX spills, zero odd-UR.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "gqa_verify_tree_helpers.cuh"

namespace {

template <int HEAD_DIM, int Q_PER_WARP, int TILE_K, int VEC_W>
__global__ void __launch_bounds__(kGvtThreads) gvt_vec_kernel(
    const int q_tokens,
    const int Q_heads,
    const int KV_heads,
    const int prefix_len,
    const int window_left,
    const float scale,
    const float* __restrict__ q,
    const float* __restrict__ k_prefix,
    const float* __restrict__ v_prefix,
    const float* __restrict__ k_draft,
    const float* __restrict__ v_draft,
    const int32_t* __restrict__ tree_remap,
    float* __restrict__ out
) {
    using Traits = GvtVecTraits<VEC_W>;
    using Vec = typename Traits::Vec;

    constexpr int kVec = HEAD_DIM / (32 * VEC_W);
    constexpr int kF4PerRow = HEAD_DIM / 4;
    constexpr int kTotalF4 = TILE_K * kF4PerRow;
    static_assert(kVec >= 1 && kVec * 32 * VEC_W == HEAD_DIM, "HEAD_DIM must match lane vector width");
    static_assert(kF4PerRow * 4 == HEAD_DIM, "HEAD_DIM must be a multiple of 4 for cp.async.cg");

    __shared__ __align__(16) float sK[2][TILE_K][HEAD_DIM];
    __shared__ __align__(16) float sV[2][TILE_K][HEAD_DIM];
    __shared__ int shared_slots[kGvtMaxQ];
    __shared__ int shared_seq_sub;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qt = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int gqa_ratio = Q_heads / KV_heads;
    const int q_group_base = warp * Q_PER_WARP;
    const int qh_base = kvh * gqa_ratio + q_group_base;

    int tree_mode = 0;
    int seq_sub = 0;
    int base_sub = 0;
    int pos_q = 0;
    int prefix_start = 0;
    uint32_t remap_packed = 0u;
    gvt_decode_tree_row(
        qt, prefix_len, window_left, tree_remap,
        tree_mode, seq_sub, base_sub, remap_packed, pos_q, prefix_start
    );

    if (tree_mode == 2) {
        if (tid == 0) {
            shared_seq_sub = gvt_decode_parent_chain(qt, q_tokens, tree_remap, shared_slots);
        }

        __syncthreads();
        seq_sub = shared_seq_sub;
        pos_q = prefix_len + (seq_sub > 0 ? seq_sub - 1 : 0);
        prefix_start = gvt_prefix_start(pos_q, prefix_len, window_left);
    }

    Vec q_reg[Q_PER_WARP][kVec];
    Vec o_reg[Q_PER_WARP][kVec];
    float m_reg[Q_PER_WARP];
    float l_reg[Q_PER_WARP];
    bool h_valid[Q_PER_WARP];

#pragma unroll
    for (int head_idx = 0; head_idx < Q_PER_WARP; ++head_idx) {
        const int g_off = q_group_base + head_idx;
        h_valid[head_idx] = (g_off < gqa_ratio);
        m_reg[head_idx] = -1e30f;
        l_reg[head_idx] = 0.0f;

        const float* const query_ptr = q + (static_cast<size_t>(qt) * static_cast<size_t>(Q_heads) + static_cast<size_t>(qh_base + head_idx)) * static_cast<size_t>(HEAD_DIM);

#pragma unroll
        for (int vec_idx = 0; vec_idx < kVec; ++vec_idx) {
            o_reg[head_idx][vec_idx] = Traits::zero();
            q_reg[head_idx][vec_idx] = h_valid[head_idx]
                ? __ldg(reinterpret_cast<const Vec*>(query_ptr) + vec_idx * 32 + lane)
                : Traits::zero();
        }
    }

    const size_t kv_tok_stride = static_cast<size_t>(KV_heads) * static_cast<size_t>(HEAD_DIM);
    const int total_prefix = prefix_len - prefix_start;
    const int num_tiles = (total_prefix + TILE_K - 1) / TILE_K;

    auto load_tile = [&](const int buf, const int tile_idx) {
        const int pk_base = prefix_start + tile_idx * TILE_K;

#pragma unroll
        for (int idx = tid; idx < kTotalF4; idx += kGvtThreads) {
            const int tk = idx / kF4PerRow;
            const int col = (idx % kF4PerRow) << 2;
            const int pk = pk_base + tk;

            if (pk < prefix_len) {
                const size_t off = static_cast<size_t>(pk) * kv_tok_stride + static_cast<size_t>(kvh) * static_cast<size_t>(HEAD_DIM) + static_cast<size_t>(col);
                gvt_cp16(&sK[buf][tk][col], k_prefix + off);
                gvt_cp16(&sV[buf][tk][col], v_prefix + off);
            } else {
                *reinterpret_cast<float4*>(&sK[buf][tk][col]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&sV[buf][tk][col]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        gvt_cp_commit();
    };

    auto attend_vec = [&](const Vec* const key_in, const Vec* const val_in) {
#pragma unroll
        for (int head_idx = 0; head_idx < Q_PER_WARP; ++head_idx) {
            if (!h_valid[head_idx]) continue;

            float dot = 0.0f;

#pragma unroll
            for (int vec_idx = 0; vec_idx < kVec; ++vec_idx) {
                dot = Traits::dot(q_reg[head_idx][vec_idx], key_in[vec_idx], dot);
            }

            const float score = gvt_warp_sum_f32(dot) * scale;
            const float max_new = fmaxf(score, m_reg[head_idx]);
            const float alpha = (l_reg[head_idx] > 0.0f) ? expf(m_reg[head_idx] - max_new) : 0.0f;
            const float prob = expf(score - max_new);
            l_reg[head_idx] = l_reg[head_idx] * alpha + prob;
            m_reg[head_idx] = max_new;

#pragma unroll
            for (int vec_idx = 0; vec_idx < kVec; ++vec_idx) {
                Traits::accum(o_reg[head_idx][vec_idx], val_in[vec_idx], prob, alpha);
            }
        }
    };

    if (num_tiles > 0) load_tile(0, 0);

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        const int cur = tile_idx & 1;

        if (tile_idx + 1 < num_tiles) {
            load_tile(cur ^ 1, tile_idx + 1);
            gvt_cp_wait<1>();
        } else {
            gvt_cp_wait<0>();
        }

        __syncthreads();

        const int rem_k = prefix_len - (prefix_start + tile_idx * TILE_K);
        const int valid_k = (rem_k < TILE_K) ? rem_k : TILE_K;

        for (int tk = 0; tk < valid_k; ++tk) {
            Vec key_in[kVec];
            Vec val_in[kVec];

#pragma unroll
            for (int vec_idx = 0; vec_idx < kVec; ++vec_idx) {
                const int col = (vec_idx * 32 + lane) * VEC_W;
                key_in[vec_idx] = *reinterpret_cast<const Vec*>(&sK[cur][tk][col]);
                val_in[vec_idx] = *reinterpret_cast<const Vec*>(&sV[cur][tk][col]);
            }

            attend_vec(key_in, val_in);
        }

        __syncthreads();
    }

    for (int step_idx = 0; step_idx < seq_sub; ++step_idx) {
        const int pos_k = prefix_len + step_idx;
        if (window_left >= 0 && pos_k < pos_q - window_left) continue;
        const int slot = gvt_draft_slot(step_idx, tree_mode, base_sub, remap_packed, shared_slots, q_tokens);
        if (slot < 0) continue;

        const size_t off = static_cast<size_t>(slot) * kv_tok_stride + static_cast<size_t>(kvh) * static_cast<size_t>(HEAD_DIM);
        Vec key_in[kVec];
        Vec val_in[kVec];

#pragma unroll
        for (int vec_idx = 0; vec_idx < kVec; ++vec_idx) {
            key_in[vec_idx] = __ldg(reinterpret_cast<const Vec*>(k_draft + off) + vec_idx * 32 + lane);
            val_in[vec_idx] = __ldg(reinterpret_cast<const Vec*>(v_draft + off) + vec_idx * 32 + lane);
        }

        attend_vec(key_in, val_in);
    }

#pragma unroll
    for (int head_idx = 0; head_idx < Q_PER_WARP; ++head_idx) {
        if (!h_valid[head_idx]) continue;

        const float inv_l = (l_reg[head_idx] > 0.0f) ? (1.0f / l_reg[head_idx]) : 0.0f;
        Vec* const out_vec_ptr = reinterpret_cast<Vec*>(
            out + (static_cast<size_t>(qt) * static_cast<size_t>(Q_heads) + static_cast<size_t>(qh_base + head_idx)) * static_cast<size_t>(HEAD_DIM)
        );

#pragma unroll
        for (int vec_idx = 0; vec_idx < kVec; ++vec_idx) {
            out_vec_ptr[vec_idx * 32 + lane] = Traits::scale(o_reg[head_idx][vec_idx], inv_l);
        }
    }
}

template <int HEAD_DIM, int TILE_K, int VEC_W>
void gvt_launch_vec_for_gqa(
    const dim3 grid,
    const int gqa_ratio,
    const int q_tokens,
    const int Q_heads,
    const int KV_heads,
    const int prefix_len,
    const int window_left,
    const float scale,
    const float* const q,
    const float* const k_prefix,
    const float* const v_prefix,
    const float* const k_draft,
    const float* const v_draft,
    const int32_t* const tree_remap,
    float* const out,
    cudaStream_t stream
) {
    if (gqa_ratio <= 4) {
        gvt_vec_kernel<HEAD_DIM, 1, TILE_K, VEC_W><<<grid, kGvtThreads, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
            q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out
        );
    } else if (gqa_ratio <= 8) {
        gvt_vec_kernel<HEAD_DIM, 2, TILE_K, VEC_W><<<grid, kGvtThreads, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
            q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out
        );
    } else {
        gvt_vec_kernel<HEAD_DIM, 4, TILE_K, VEC_W><<<grid, kGvtThreads, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
            q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out
        );
    }
}

}  // namespace

extern "C" void gqa_verify_tree_cuda_launch(
    int q_tokens,
    int Q_heads,
    int KV_heads,
    int D,
    int prefix_len,
    int window_left,
    const float* q,
    const float* k_prefix,
    const float* v_prefix,
    const float* k_draft,
    const float* v_draft,
    const int32_t* tree_remap,
    float* out,
    cudaStream_t stream
) {
    if (
        q_tokens <= 0
        || q_tokens > kGvtMaxQ
        || Q_heads <= 0
        || KV_heads <= 0
        || D <= 0
    ) {
        return;
    }

    if ((Q_heads % KV_heads) != 0 || prefix_len < 0) return;

    if (
        q == nullptr
        || k_draft == nullptr
        || v_draft == nullptr
        || out == nullptr
    ) {
        return;
    }

    if (prefix_len > 0 && (k_prefix == nullptr || v_prefix == nullptr)) return;

    const float scale = 1.0f / sqrtf(static_cast<float>(D));
    const int gqa_ratio = Q_heads / KV_heads;
    const uintptr_t base_mask =
        reinterpret_cast<uintptr_t>(q)
        | reinterpret_cast<uintptr_t>(k_draft)
        | reinterpret_cast<uintptr_t>(v_draft)
        | reinterpret_cast<uintptr_t>(out);
    const uintptr_t prefix_mask = (prefix_len == 0)
        ? 0u
        : (reinterpret_cast<uintptr_t>(k_prefix) | reinterpret_cast<uintptr_t>(v_prefix));
    const bool aligned16 = ((base_mask | prefix_mask) & 15u) == 0u;

    if (aligned16 && gqa_ratio <= 16) {
        const dim3 grid(static_cast<unsigned>(q_tokens), static_cast<unsigned>(KV_heads));

        if (D == 64) {
            gvt_launch_vec_for_gqa<64, 16, 2>(
                grid, gqa_ratio, q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out, stream
            );
            return;
        }

        if (D == 128) {
            gvt_launch_vec_for_gqa<128, 16, 4>(
                grid, gqa_ratio, q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out, stream
            );
            return;
        }

        if (D == 256) {
            gvt_launch_vec_for_gqa<256, 8, 4>(
                grid, gqa_ratio, q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out, stream
            );
            return;
        }
    }

    const dim3 grid(static_cast<unsigned>((Q_heads + kGvtWarps - 1) / kGvtWarps), static_cast<unsigned>(q_tokens));
    gvt_generic_kernel<<<grid, kGvtThreads, 0, stream>>>(
        q_tokens, Q_heads, KV_heads, D, prefix_len, window_left, scale,
        q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out
    );
}
