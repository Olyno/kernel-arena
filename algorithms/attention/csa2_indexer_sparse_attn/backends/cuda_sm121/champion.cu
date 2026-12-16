#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 GQA-Tiled SMEM-Shared CSA2 Online-Softmax Sparse Attention Challenger:
// - Groups 8 Q heads sharing the exact same single MLA latent KV vector per CTA.
// - Collaboratively loads KV into `__shared__ float s_kv[512]` via float4 once per KV entry,
//   eliminating 8x duplicate KV DRAM/L2 reads across Q heads while preserving exact online softmax + RoPE.

namespace {

template <int HEAD_TILE>
__global__ void __launch_bounds__(HEAD_TILE * 32) csa2_sparse_attn_smem_kernel(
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
    const int qt = static_cast<int>(blockIdx.y);
    const int qh_base = static_cast<int>(blockIdx.x) * HEAD_TILE;
    const int tx = static_cast<int>(threadIdx.x);
    const int wid = tx >> 5;
    const int lane = tx & 31;
    const int qh = qh_base + wid;
    const bool active_head = (qt < q_tokens && qh < q_heads);

    const int rope_pairs = rope_dim >> 1;
    const int nope_dim = head_dim - rope_dim;

    __shared__ __align__(16) float s_kv[512];
    __shared__ __align__(16) float s_rope[HEAD_TILE][64];

    constexpr int MAX_SLOTS = 16;  // 32 lanes * 16 = 512 head_dim
    float q_reg[MAX_SLOTS];
    float acc_o[MAX_SLOTS];
    const int n_slots = (head_dim + 31) >> 5;
    if (active_head) {
        const float* q_vec = q + static_cast<size_t>(qt * q_heads + qh) * head_dim;
#pragma unroll
        for (int s = 0; s < MAX_SLOTS; ++s) {
            const int d = s * 32 + lane;
            q_reg[s] = (s < n_slots && d < head_dim) ? __ldg(&q_vec[d]) : 0.0f;
            acc_o[s] = 0.0f;
        }
    }

    const int32_t* idxs = topk_idxs + static_cast<size_t>(qt) * top_k;
    const int n_vec4 = head_dim >> 2;
    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int j = 0; j < top_k; ++j) {
        const int kv_pos = __ldg(&idxs[j]);
        if (kv_pos < 0 || kv_pos >= n_kv) continue;
        const float* kv_vec = kv + static_cast<size_t>(kv_pos) * head_dim;
        for (int v = tx; v < n_vec4; v += HEAD_TILE * 32) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(kv_vec) + v);
            reinterpret_cast<float4*>(s_kv)[v] = f4;
        }
        if ((n_vec4 << 2) + tx < head_dim) {
            s_kv[(n_vec4 << 2) + tx] = __ldg(&kv_vec[(n_vec4 << 2) + tx]);
        }
        __syncthreads();

        if (active_head) {
            float dot = 0.0f;
#pragma unroll
            for (int s = 0; s < MAX_SLOTS; ++s) {
                const int d = s * 32 + lane;
                if (s < n_slots && d < head_dim) {
                    dot = fmaf(q_reg[s], s_kv[d], dot);
                }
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
#pragma unroll
            for (int s = 0; s < MAX_SLOTS; ++s) {
                const int d = s * 32 + lane;
                if (s < n_slots && d < head_dim) {
                    acc_o[s] = fmaf(p, s_kv[d], acc_o[s] * scale_old);
                }
            }
            max_s = new_max;
        }
        __syncthreads();
    }

    if (!active_head) return;

    sum_exp += __expf(__ldg(&attn_sink[qh]) - max_s);
    const float inv_sum = 1.0f / sum_exp;
    float* o_vec = out + static_cast<size_t>(qt * q_heads + qh) * head_dim;

#pragma unroll
    for (int s = 0; s < MAX_SLOTS; ++s) {
        const int d = s * 32 + lane;
        if (s < n_slots && d < head_dim) {
            const float ov = acc_o[s] * inv_sum;
            if (d < nope_dim) o_vec[d] = ov;
            else s_rope[wid][d - nope_dim] = ov;
        }
    }
    __syncwarp();

    const float* rcos = rope_cos + static_cast<size_t>(qt) * rope_pairs;
    const float* rsin = rope_sin + static_cast<size_t>(qt) * rope_pairs;
    if (lane < rope_pairs) {
        const float x0 = s_rope[wid][2 * lane];
        const float x1 = s_rope[wid][2 * lane + 1];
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
    constexpr int HEAD_TILE = 8;
    dim3 grid(
        static_cast<unsigned>((q_heads + HEAD_TILE - 1) / HEAD_TILE),
        static_cast<unsigned>(q_tokens)
    );
    csa2_sparse_attn_smem_kernel<HEAD_TILE><<<grid, HEAD_TILE * 32, 0, stream>>>(
        q_tokens, q_heads, head_dim, rope_dim, n_kv, top_k, sm_scale,
        q, kv, attn_sink, rope_cos, rope_sin, topk_idxs, out
    );
}
