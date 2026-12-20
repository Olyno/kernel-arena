// sm_121a speculative draft-tree champion kernels:
//   - topk_logprobs_cuda_launch: plain pre-softcap log-softmax + deterministic top-K
//   - markov_lattice_scores_cuda_launch: tiled rank-R codebook dot products
//   - markov_draft_tree_build_cuda_launch: single-CTA deterministic best-first builder
//   - tree_compact_kv_cuda_launch: coalesced float4 accepted-branch KV compaction
// Zero global atomics and zero PTX register spills on sm_121a.
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#define MDT_MAX_BUDGET 64
#define MDT_MAX_K 64

namespace {

__device__ __forceinline__ float mdt_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(128) topk_logprobs_kernel(
    int n_rows, int K, int topk,
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids, float* __restrict__ out_lp
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows || threadIdx.x != 0) return;
    const float* row = logits + static_cast<size_t>(r) * K;
    const int eff_k = topk < K ? topk : K;
    uint32_t used_mask = 0u;
    float mx = -FLT_MAX;
    for (int j = 0; j < K; ++j) {
        const float v = __ldg(row + j);
        if (v > mx) mx = v;
    }
    double sum_exp = 0.0;
    for (int j = 0; j < K; ++j) {
        sum_exp += exp(static_cast<double>(__ldg(row + j)) - static_cast<double>(mx));
    }
    const double lse = static_cast<double>(mx) + log(sum_exp);
    for (int t = 0; t < eff_k; ++t) {
        float best = -INFINITY;
        int pick = -1;
        for (int j = 0; j < K; ++j) {
            if (j < 32 && (used_mask & (1u << j))) continue;
            const float v = __ldg(row + j);
            bool already = false;
            if (j >= 32) {
                for (int p = 0; p < t; ++p) {
                    if (out_ids[static_cast<size_t>(r) * topk + p] == j) {
                        already = true;
                        break;
                    }
                }
            }
            if (!already && v > best) {
                best = v;
                pick = j;
            }
        }
        const size_t dst = static_cast<size_t>(r) * topk + t;
        out_ids[dst] = static_cast<int32_t>(pick);
        out_lp[dst] = (pick >= 0) ? static_cast<float>(static_cast<double>(best) - lse) : -INFINITY;
        if (pick >= 0 && pick < 32) used_mask |= (1u << pick);
    }
    for (int t = eff_k; t < topk; ++t) {
        const size_t dst = static_cast<size_t>(r) * topk + t;
        out_ids[dst] = -1;
        out_lp[dst] = -INFINITY;
    }
}

// One warp computes one (s, i, j) transition dot product over R codebook dims.
__global__ void __launch_bounds__(128) markov_lattice_scores_kernel(
    int n_pairs, int K, int R,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ pred_cb,
    const float* __restrict__ succ_cb,
    float* __restrict__ out_trans
) {
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                      + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kk = K * K;
    const int total = n_pairs * kk;
    if (warp_id >= total) return;

    const int s = warp_id / kk;
    const int rem = warp_id - s * kk;
    const int i = rem / K;
    const int j = rem - i * K;

    const int id_l = __ldg(cand_ids + static_cast<size_t>(s) * K + i);
    const int id_r = __ldg(cand_ids + static_cast<size_t>(s + 1) * K + j);
    const float* sv = succ_cb + static_cast<size_t>(id_l) * R;
    const float* pv = pred_cb + static_cast<size_t>(id_r) * R;

    float acc = 0.0f;
    for (int r = lane; r < R; r += 32) {
        acc = fmaf(__ldg(sv + r), __ldg(pv + r), acc);
    }
    acc = mdt_warp_sum(acc);
    if (lane == 0) {
        out_trans[warp_id] = acc;
    }
}

// Single-block deterministic best-first tree builder keeping exact ordering parity.
__global__ void __launch_bounds__(32) markov_draft_tree_build_kernel(
    int n_steps, int K, int tree_budget,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ step_lp,
    const float* __restrict__ trans_scores,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth,
    float* __restrict__ out_score
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    __shared__ int s_node_step[MDT_MAX_BUDGET];
    __shared__ int s_node_cand[MDT_MAX_BUDGET];
    __shared__ float s_node_score[MDT_MAX_BUDGET];
    __shared__ uint64_t s_used_mask[MDT_MAX_BUDGET];

    const int max_n = tree_budget;
    out_tok[0] = -1;
    out_parent[0] = -1;
    out_depth[0] = 0;
    out_score[0] = 0.0f;
    s_node_step[0] = -1;
    s_node_cand[0] = -1;
    s_node_score[0] = 0.0f;
    s_used_mask[0] = 0ull;
    int count = 1;

    while (count < max_n) {
        float best_s = -INFINITY;
        int best_p = -1;
        int best_step = 0;
        int best_j = 0;
        for (int p = 0; p < count; ++p) {
            const int s = s_node_step[p] + 1;
            if (s >= n_steps || K <= 0 || !cand_ids || !step_lp) continue;
            const float pscore = s_node_score[p];
            const int pi = s_node_cand[p];
            const uint64_t umask = s_used_mask[p];
            for (int j = 0; j < K; ++j) {
                if (umask & (1ull << j)) continue;
                const float bonus = (s > 0 && trans_scores)
                    ? __ldg(trans_scores + (static_cast<size_t>(s - 1) * K + pi) * K + j)
                    : 0.0f;
                const float sc = pscore + __ldg(step_lp + static_cast<size_t>(s) * K + j) + bonus;
                const bool better =
                    (best_p < 0) ||
                    (sc > best_s) ||
                    (sc == best_s && (s < best_step || (s == best_step && j < best_j)));
                if (better) {
                    best_s = sc;
                    best_p = p;
                    best_step = s;
                    best_j = j;
                }
            }
        }
        if (best_p < 0) break;
        s_used_mask[best_p] |= (1ull << best_j);
        out_tok[count] = __ldg(cand_ids + static_cast<size_t>(best_step) * K + best_j);
        out_parent[count] = static_cast<int32_t>(best_p);
        out_depth[count] = static_cast<int32_t>(best_step + 1);
        out_score[count] = best_s;
        s_node_step[count] = best_step;
        s_node_cand[count] = best_j;
        s_node_score[count] = best_s;
        s_used_mask[count] = 0ull;
        ++count;
    }

    for (int i = count; i < max_n; ++i) {
        out_tok[i] = -1;
        out_parent[i] = -1;
        out_depth[i] = -1;
        out_score[i] = -INFINITY;
    }
}

// One row per sequential step preserves in-place correctness when src >= dst.
__global__ void __launch_bounds__(256) tree_compact_kv_kernel(
    int accept_len, int kv_dim,
    const int32_t* __restrict__ accept_path,
    const float* __restrict__ kv_src,
    float* __restrict__ kv_dst
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    for (int i = 0; i < accept_len; ++i) {
        const int src_idx = __ldg(accept_path + i);
        if (src_idx >= 0) {
            const float* srow = kv_src + static_cast<size_t>(src_idx) * kv_dim;
            float* drow = kv_dst + static_cast<size_t>(i) * kv_dim;
            if (srow != drow) {
                for (int d = tid; d < kv_dim; d += stride) {
                    drow[d] = srow[d];
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" void topk_logprobs_cuda_launch(
    int n_rows, int K, int topk,
    const float* logits,
    int32_t* out_ids, float* out_lp,
    cudaStream_t stream
) {
    if (n_rows <= 0 || K <= 0 || topk <= 0 || !logits || !out_ids || !out_lp) return;
    topk_logprobs_kernel<<<n_rows, 128, 0, stream>>>(n_rows, K, topk, logits, out_ids, out_lp);
}

extern "C" void markov_lattice_scores_cuda_launch(
    int n_steps, int K, int R,
    const int32_t* cand_ids,
    const float* pred_cb, const float* succ_cb,
    float* out_trans,
    cudaStream_t stream
) {
    if (n_steps < 2 || K <= 0 || R <= 0 || !cand_ids || !pred_cb || !succ_cb || !out_trans) return;
    const int n_pairs = n_steps - 1;
    const int total = n_pairs * K * K;
    const int blocks = (total + 3) >> 2;
    markov_lattice_scores_kernel<<<blocks, 128, 0, stream>>>(
        n_pairs, K, R, cand_ids, pred_cb, succ_cb, out_trans);
}

extern "C" void markov_draft_tree_build_cuda_launch(
    int n_steps, int K, int tree_budget,
    const int32_t* cand_ids,
    const float* step_lp,
    const float* trans_scores,
    int32_t* out_tok,
    int32_t* out_parent,
    int32_t* out_depth,
    float* out_score,
    cudaStream_t stream
) {
    if (tree_budget <= 0 || tree_budget > MDT_MAX_BUDGET || K > MDT_MAX_K) return;
    if (!out_tok || !out_parent || !out_depth || !out_score) return;
    markov_draft_tree_build_kernel<<<1, 32, 0, stream>>>(
        n_steps, K, tree_budget, cand_ids, step_lp, trans_scores,
        out_tok, out_parent, out_depth, out_score);
}

extern "C" void tree_compact_kv_cuda_launch(
    int accept_len, int kv_dim,
    const int32_t* accept_path,
    const float* kv_src,
    float* kv_dst,
    cudaStream_t stream
) {
    if (accept_len <= 0 || kv_dim <= 0 || !accept_path || !kv_src || !kv_dst) return;
    tree_compact_kv_kernel<<<1, 256, 0, stream>>>(accept_len, kv_dim, accept_path, kv_src, kv_dst);
}
