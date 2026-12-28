// Host launchers and split-KV reduction for SM121a BF16/FP16 KV tree-verify GQA.

#include "gvt_bf16_kv.h"

#include "../../../../../algorithms/attention/gqa_verify_tree/backends/cuda_sm121/gqa_verify_tree_qtile.cuh"
#include "gvt_tc_kv16.cuh"

namespace {

static bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__global__ void __launch_bounds__(32)
gvt_tc16_split_reduce_k(
    const int q_tokens,
    const int q_heads,
    const int head_dim,
    const int split_kv,
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    const float* __restrict__ po,
    float* __restrict__ out
) {
    const int qt = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t row_stride = static_cast<size_t>(q_tokens) * static_cast<size_t>(q_heads);
    const size_t base = static_cast<size_t>(qt) * static_cast<size_t>(q_heads) + qh;

    float max_all = -1e30f;
    for (int kz = 0; kz < split_kv; ++kz) {
        const size_t slot = static_cast<size_t>(kz) * row_stride + base;
        if (pl[slot] > 0.0f) max_all = fmaxf(max_all, pm[slot]);
    }

    float sum_all = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int kz = 0; kz < split_kv; ++kz) {
        const size_t slot = static_cast<size_t>(kz) * row_stride + base;
        const float lw = pl[slot];
        if (lw <= 0.0f) continue;
        const float fac = gvt_tc16::fast_exp2(pm[slot] - max_all);
        sum_all = fmaf(lw, fac, sum_all);
        const float4 part = reinterpret_cast<const float4*>(po + slot * head_dim)[lane];
        acc.x = fmaf(fac, part.x, acc.x);
        acc.y = fmaf(fac, part.y, acc.y);
        acc.z = fmaf(fac, part.z, acc.z);
        acc.w = fmaf(fac, part.w, acc.w);
    }

    const float inv = (sum_all > 0.0f) ? (1.0f / sum_all) : 0.0f;
    reinterpret_cast<float4*>(out + base * head_dim)[lane] = make_float4(
        acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv
    );
}

static void pick_tile_dims(const int gqa_ratio, int& gqa_blk, int& qt_blk) {
    if (gqa_ratio >= 16) {
        gqa_blk = 16;
        qt_blk = 1;
    } else if (gqa_ratio >= 8) {
        gqa_blk = 8;
        qt_blk = 2;
    } else if (gqa_ratio >= 4) {
        gqa_blk = 4;
        qt_blk = 4;
    } else if (gqa_ratio >= 2) {
        gqa_blk = 2;
        qt_blk = 8;
    } else {
        gqa_blk = 1;
        qt_blk = 16;
    }
}

template <typename KvT, int RING_MODE>
static int dispatch_kv16_ring(
    const int q_tokens,
    const int q_heads,
    const int kv_heads,
    const int prefix_len,
    const int32_t* pos_d,
    const int ring_cap,
    const int window_left,
    const int split_kv,
    const float* q,
    const KvT* k_prefix,
    const KvT* v_prefix,
    const KvT* k_draft,
    const KvT* v_draft,
    const int32_t* tree_remap,
    float* pm,
    float* pl,
    float* po,
    float* out,
    cudaStream_t stream
) {
    const int gqa_ratio = q_heads / kv_heads;
    int gqa_blk = 16;
    int qt_blk = 1;
    pick_tile_dims(gqa_ratio, gqa_blk, qt_blk);

    const int gqa_groups = (gqa_ratio + gqa_blk - 1) / gqa_blk;
    const int qt_groups = (q_tokens + qt_blk - 1) / qt_blk;
    const float scale_log2e = (1.0f / sqrtf(128.0f)) * gvt_tc16::kLog2e;
    const dim3 grid(static_cast<unsigned>(qt_groups * gqa_groups), static_cast<unsigned>(kv_heads), static_cast<unsigned>(split_kv));

    if (split_kv == 1) {
        gvt_tc16::gvt_tc_kv16_kernel<KvT, 128, false, RING_MODE><<<grid, 128, 0, stream>>>(
            q_tokens, q_heads, kv_heads, prefix_len, pos_d, ring_cap, window_left, gqa_blk, qt_blk, 1,
            scale_log2e, q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, nullptr, nullptr, nullptr, out
        );
        return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
    }

    if (!pm || !pl || !po || !is_aligned16(po)) return 2;
    gvt_tc16::gvt_tc_kv16_kernel<KvT, 128, true, RING_MODE><<<grid, 128, 0, stream>>>(
        q_tokens, q_heads, kv_heads, prefix_len, pos_d, ring_cap, window_left, gqa_blk, qt_blk, split_kv,
        scale_log2e, q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, pm, pl, po, nullptr
    );
    if (cudaGetLastError() != cudaSuccess) return 1;

    gvt_tc16_split_reduce_k<<<dim3(static_cast<unsigned>(q_tokens), static_cast<unsigned>(q_heads)), 32, 0, stream>>>(
        q_tokens, q_heads, 128, split_kv, pm, pl, po, out
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

template <typename KvT>
static int dispatch_kv16(
    const int q_tokens, const int q_heads, const int kv_heads, const int prefix_len,
    const int32_t* pos_d, const int ring_cap, const int window_left, const int split_kv,
    const float* q, const KvT* k_prefix, const KvT* v_prefix, const KvT* k_draft,
    const KvT* v_draft, const int32_t* tree_remap, float* pm, float* pl, float* po,
    float* out, cudaStream_t stream
) {
    if (ring_cap <= 0) {
        return dispatch_kv16_ring<KvT, 0>(q_tokens, q_heads, kv_heads, prefix_len, pos_d, 0, window_left, split_kv, q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, pm, pl, po, out, stream);
    }
    if ((ring_cap & (ring_cap - 1)) == 0) {
        return dispatch_kv16_ring<KvT, 1>(q_tokens, q_heads, kv_heads, prefix_len, pos_d, ring_cap, window_left, split_kv, q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, pm, pl, po, out, stream);
    }
    return dispatch_kv16_ring<KvT, 2>(q_tokens, q_heads, kv_heads, prefix_len, pos_d, ring_cap, window_left, split_kv, q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, pm, pl, po, out, stream);
}

}  // namespace

extern "C" int gvt_kv16_select_split_kv(
    const int q_tokens,
    const int q_heads,
    const int kv_heads,
    const int prefix_len,
    const int sm_count
) {
    if (q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || sm_count <= 0) return 1;

    int gqa_blk = 16;
    int qt_blk = 1;
    pick_tile_dims(q_heads / kv_heads, gqa_blk, qt_blk);
    const int base_ctas = ((q_tokens + qt_blk - 1) / qt_blk) * ((q_heads / kv_heads + gqa_blk - 1) / gqa_blk) * kv_heads;
    if (prefix_len >= 4096 && base_ctas < sm_count * 4) return 4;
    if (prefix_len >= 2048 && base_ctas < sm_count * 2) return 2;
    return 1;
}

extern "C" int gvt_kv16_tree_verify_ring_launch(
    const int kv_dtype,
    const int q_tokens,
    const int q_heads,
    const int kv_heads,
    const int head_dim,
    const int prefix_len,
    const int32_t* pos_d,
    const int ring_cap,
    const int window_left,
    const int split_kv,
    const float* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_draft,
    const void* v_draft,
    const int32_t* tree_remap,
    float* pm,
    float* pl,
    float* po,
    float* out,
    cudaStream_t stream
) {
    if (q_tokens <= 0 || q_tokens > kGvtMaxQ || q_heads <= 0 || kv_heads <= 0 || head_dim != 128) return 2;
    if ((q_heads % kv_heads) != 0 || prefix_len < 0 || ring_cap < 0 || split_kv <= 0) return 2;
    if (!q || !k_draft || !v_draft || !out) return 2;
    if ((prefix_len > 0 || pos_d != nullptr) && (!k_prefix || !v_prefix)) return 2;
    if (!is_aligned16(q) || !is_aligned16(k_draft) || !is_aligned16(v_draft) || !is_aligned16(out)) return 2;
    if ((prefix_len > 0 || pos_d != nullptr) && (!is_aligned16(k_prefix) || !is_aligned16(v_prefix))) return 2;

    if (kv_dtype == 0) {
        return dispatch_kv16<__nv_bfloat16>(
            q_tokens, q_heads, kv_heads, prefix_len, pos_d, ring_cap, window_left, split_kv, q,
            reinterpret_cast<const __nv_bfloat16*>(k_prefix),
            reinterpret_cast<const __nv_bfloat16*>(v_prefix),
            reinterpret_cast<const __nv_bfloat16*>(k_draft),
            reinterpret_cast<const __nv_bfloat16*>(v_draft),
            tree_remap, pm, pl, po, out, stream
        );
    }
    if (kv_dtype == 1) {
        return dispatch_kv16<__half>(
            q_tokens, q_heads, kv_heads, prefix_len, pos_d, ring_cap, window_left, split_kv, q,
            reinterpret_cast<const __half*>(k_prefix),
            reinterpret_cast<const __half*>(v_prefix),
            reinterpret_cast<const __half*>(k_draft),
            reinterpret_cast<const __half*>(v_draft),
            tree_remap, pm, pl, po, out, stream
        );
    }
    return 2;
}

extern "C" int gvt_kv16_tree_verify_launch(
    const int kv_dtype,
    const int q_tokens,
    const int q_heads,
    const int kv_heads,
    const int head_dim,
    const int prefix_len,
    const int window_left,
    const int split_kv,
    const float* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_draft,
    const void* v_draft,
    const int32_t* tree_remap,
    float* pm,
    float* pl,
    float* po,
    float* out,
    cudaStream_t stream
) {
    return gvt_kv16_tree_verify_ring_launch(
        kv_dtype, q_tokens, q_heads, kv_heads, head_dim, prefix_len, nullptr, 0,
        window_left, split_kv, q, k_prefix, v_prefix, k_draft, v_draft, tree_remap,
        pm, pl, po, out, stream
    );
}

extern "C" int gvt_fp32_baseline_launch(
    const int q_tokens,
    const int q_heads,
    const int kv_heads,
    const int head_dim,
    const int prefix_len,
    const int window_left,
    const float* q,
    const float* k_prefix,
    const float* v_prefix,
    const float* k_draft,
    const float* v_draft,
    const int32_t* tree_remap,
    float* out,
    cudaStream_t stream
) {
    if (q_tokens <= 0 || q_tokens > kGvtMaxQ || q_heads <= 0 || kv_heads <= 0 || head_dim != 128) return 2;
    if (!q || !k_draft || !v_draft || !out || (prefix_len > 0 && (!k_prefix || !v_prefix))) return 2;

    const float scale = 1.0f / sqrtf(128.0f);
    const dim3 grid(static_cast<unsigned>((q_tokens + 3) / 4), static_cast<unsigned>(q_heads));
    gvt_ksplit_qtile_kernel<128, 4, 4><<<grid, kGvtThreads, 0, stream>>>(
        q_tokens, q_heads, kv_heads, prefix_len, window_left, scale, q, k_prefix, v_prefix, k_draft, v_draft, tree_remap, out
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
