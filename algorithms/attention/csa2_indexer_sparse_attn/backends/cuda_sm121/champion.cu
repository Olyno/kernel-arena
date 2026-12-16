#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 CSA2 Online-Softmax Sparse Attention + Inverse RoPE (`csa2_indexer_sparse_attn`):
// 1 warp per (qt, qh) holds acc_o[D<=512] across 32 lanes (<=16 regs/lane), streams indexed KV,
// applies attn_sink into logsumexp denominator, and applies inverse RoPE on the trailing rope_dim.

namespace {

__global__ void __launch_bounds__(128) csa2_sparse_attn_kernel(
    int q_tokens,
    int q_heads,
    int head_dim,
    int rope_dim,
    int n_kv,
    int top_k,
    float sm_scale,
    const float* __restrict__ q,
    const float* __restrict__ kv,
    const float* __restrict__ attn_sink,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ topk_idxs,
    float* __restrict__ out
) {
    const int warp_local = static_cast<int>(threadIdx.x >> 5);
    const int warp_global = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x >> 5) + warp_local;
    const int total = q_tokens * q_heads;
    if (warp_global >= total) return;

    const int qt = warp_global / q_heads;
    const int qh = warp_global % q_heads;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int rope_pairs = rope_dim >> 1;
    const int nope_dim = head_dim - rope_dim;

    __shared__ __align__(16) float s_rope[4][64];

    const float* q_vec = q + static_cast<size_t>(warp_global) * head_dim;
    const int32_t* idxs = topk_idxs + static_cast<size_t>(qt) * top_k;
    float* o_vec = out + static_cast<size_t>(warp_global) * head_dim;

    constexpr int MAX_SLOTS = 16;  // 32 lanes * 16 = 512 head_dim
    float q_reg[MAX_SLOTS];
    float acc_o[MAX_SLOTS];
    const int n_slots = (head_dim + 31) >> 5;
    for (int s = 0; s < MAX_SLOTS; ++s) {
        const int d = s * 32 + lane;
        q_reg[s] = (s < n_slots && d < head_dim) ? __ldg(&q_vec[d]) : 0.0f;
        acc_o[s] = 0.0f;
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        const int kv_pos = idxs[j];
        if (kv_pos < 0 || kv_pos >= n_kv) continue;
        const float* kv_vec = kv + static_cast<size_t>(kv_pos) * head_dim;

        float k_reg[MAX_SLOTS];
        float dot = 0.0f;
        for (int s = 0; s < n_slots && s < MAX_SLOTS; ++s) {
            const int d = s * 32 + lane;
            const float kv_v = (d < head_dim) ? __ldg(&kv_vec[d]) : 0.0f;
            k_reg[s] = kv_v;
            dot = fmaf(q_reg[s], kv_v, dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        const float sc = __shfl_sync(0xFFFFFFFFu, dot, 0) * sm_scale;
        const float new_max = fmaxf(max_s, sc);
        const float scale_old = __expf(max_s - new_max);
        const float p = __expf(sc - new_max);
        sum_exp = sum_exp * scale_old + p;
        for (int s = 0; s < n_slots && s < MAX_SLOTS; ++s) {
            acc_o[s] = acc_o[s] * scale_old + p * k_reg[s];
        }
        max_s = new_max;
    }

    sum_exp += __expf(__ldg(&attn_sink[qh]) - max_s);
    const float inv_sum = 1.0f / sum_exp;

    for (int s = 0; s < n_slots && s < MAX_SLOTS; ++s) {
        const int d = s * 32 + lane;
        if (d < nope_dim) {
            o_vec[d] = acc_o[s] * inv_sum;
        } else if (d < head_dim) {
            s_rope[warp_local][d - nope_dim] = acc_o[s] * inv_sum;
        }
    }
    __syncwarp();

    const float* rcos = rope_cos + static_cast<size_t>(qt) * rope_pairs;
    const float* rsin = rope_sin + static_cast<size_t>(qt) * rope_pairs;
    if (lane < rope_pairs) {
        const float x0 = s_rope[warp_local][2 * lane];
        const float x1 = s_rope[warp_local][2 * lane + 1];
        const float c = __ldg(&rcos[lane]);
        const float s = __ldg(&rsin[lane]);
        o_vec[nope_dim + 2 * lane] = fmaf(c, x0, s * x1);
        o_vec[nope_dim + 2 * lane + 1] = fmaf(-s, x0, c * x1);
    }
}

}  // namespace

extern "C" void csa2_indexer_sparse_attn_cuda_launch(
    int q_tokens,
    int q_heads,
    int head_dim,
    int rope_dim,
    int n_kv,
    int top_k,
    float sm_scale,
    const float* q,
    const float* kv,
    const float* attn_sink,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* topk_idxs,
    float* out,
    cudaStream_t stream
) {
    if (q_tokens <= 0 || q_heads <= 0 || head_dim <= 0) return;
    const int total_warps = q_tokens * q_heads;
    const int warps_per_blk = 4;
    const int blocks = (total_warps + warps_per_blk - 1) / warps_per_blk;
    csa2_sparse_attn_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(
        q_tokens, q_heads, head_dim, rope_dim, n_kv, top_k, sm_scale,
        q, kv, attn_sink, rope_cos, rope_sin, topk_idxs, out
    );
}
