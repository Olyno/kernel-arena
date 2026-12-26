// SPDX-License-Identifier: Apache-2.0
// Adapted from the gqa16_decode tree-verify remap design by Layr Labs.
// SM121a champion: geometry-parameterized GQA tree-verify attention (M=1..32).
// Primary path uses 4-warp K-split query-tiled attention (gvt_ksplit_qtile_kernel)
// sharing prefix KV loads across QT_TILE query tokens per CTA with only 2 barriers,
// vectorized D=64/128/256 fast paths, 5-bit packed remap (-1) and arbitrary-depth
// parent-index (-2) modes. Zero PTX spills, zero odd-UR descriptors.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "gqa_verify_tree_helpers.cuh"
#include "gqa_verify_tree_qtile.cuh"

namespace {

template <int HEAD_DIM, int VEC_W>
void gvt_launch_qtile_for_dim(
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
    // Select largest QT_TILE in {4, 2, 1} keeping SM121a saturated (>= 64 CTAs for D=128).
    // Cap D=256 at QT_TILE=2 to keep register pressure well inside zero-spill bounds.
    constexpr int kMaxQt = (HEAD_DIM <= 128) ? 4 : 2;
    constexpr int kMinCtasQt4 = (HEAD_DIM == 128) ? 64 : 96;
    const int ctas_qt4 = ((q_tokens + 3) / 4) * Q_heads;
    const int ctas_qt2 = ((q_tokens + 1) / 2) * Q_heads;

    if (kMaxQt >= 4 && q_tokens >= 16 && ctas_qt4 >= kMinCtasQt4) {
        const dim3 grid(static_cast<unsigned>((q_tokens + 3) / 4), static_cast<unsigned>(Q_heads));
        gvt_ksplit_qtile_kernel<HEAD_DIM, 4, VEC_W><<<grid, kGvtThreads, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
            q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out
        );
    } else if (q_tokens >= 4 && ctas_qt2 >= 64) {
        const dim3 grid(static_cast<unsigned>((q_tokens + 1) / 2), static_cast<unsigned>(Q_heads));
        gvt_ksplit_qtile_kernel<HEAD_DIM, 2, VEC_W><<<grid, kGvtThreads, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
            q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out
        );
    } else {
        const dim3 grid(static_cast<unsigned>(q_tokens), static_cast<unsigned>(Q_heads));
        gvt_ksplit_qtile_kernel<HEAD_DIM, 1, VEC_W><<<grid, kGvtThreads, 0, stream>>>(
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
    const uintptr_t base_mask =
        reinterpret_cast<uintptr_t>(q)
        | reinterpret_cast<uintptr_t>(k_draft)
        | reinterpret_cast<uintptr_t>(v_draft)
        | reinterpret_cast<uintptr_t>(out);
    const uintptr_t prefix_mask = (prefix_len == 0)
        ? 0u
        : (reinterpret_cast<uintptr_t>(k_prefix) | reinterpret_cast<uintptr_t>(v_prefix));
    const bool aligned16 = ((base_mask | prefix_mask) & 15u) == 0u;

    if (aligned16) {
        if (D == 64) {
            gvt_launch_qtile_for_dim<64, 2>(
                q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out, stream
            );
            return;
        }

        if (D == 128) {
            gvt_launch_qtile_for_dim<128, 4>(
                q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
                q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out, stream
            );
            return;
        }

        if (D == 256) {
            gvt_launch_qtile_for_dim<256, 4>(
                q_tokens, Q_heads, KV_heads, prefix_len, window_left, scale,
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
