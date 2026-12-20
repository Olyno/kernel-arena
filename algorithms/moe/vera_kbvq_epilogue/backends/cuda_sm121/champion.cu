#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Fused VeRA + KBVQ-Corrected MoE Output Epilogue (`vera_kbvq_epilogue`):
// - Kernel A (one block per token): butterfly Givens pre-rotation of the activation in
//   dynamic shared memory (O(n log n) stages of strictly orthogonal pair rotations
//   (c*a - s*b, s*a + c*b)), then the shared-V projection p[t, j] and the per-expert
//   VeRA folding q[t, j] = sum_slot d[e_slot, j] * p[t, j]. One thread owns each rank
//   column and accumulates k in ascending order: bit-stable, no cross-thread tree.
// - Kernel B (one thread per output channel row): fuses the shared-u low-rank term
//   sum_j u[row, j] * q[t, j], the KBVQ additive bias correction summed over the routed
//   experts, the FP4-grid diagonal gain mean, and the sparse COO outlier residual
//   (broadcast __ldg triplet scan, ascending m, first-match membership).
// - Zero atomics anywhere: every output row has a unique owner, so dispatch replay is
//   bitwise self-deterministic. Activations stage through device globals sized by fixed
//   caps, mirroring the two-stage staging convention of the routed MoE champions.

namespace {

static constexpr int kMaxStageTokens = 64;
static constexpr int kMaxStageHidden = 4096;
static constexpr int kMaxStageRank = 64;
__device__ float g_vera_stage_xr[kMaxStageTokens * kMaxStageHidden];
__device__ float g_vera_stage_q[kMaxStageTokens * kMaxStageRank];

__global__ void __launch_bounds__(256) vera_rotate_proj_kernel(
    int hidden,
    int top_k,
    int rank,
    int rotate,
    int rot_stages,
    const float* __restrict__ x,
    const float* __restrict__ v,
    const float* __restrict__ d,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ thetas,
    float* __restrict__ stage_xr,
    float* __restrict__ stage_q
) {
    extern __shared__ float xs[];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t tok_base = static_cast<size_t>(tok) * kMaxStageHidden;

    for (int k = tid; k < hidden; k += 256) {
        const float xv = __ldg(&x[static_cast<size_t>(tok) * hidden + k]);
        xs[k] = xv;
    }
    __syncthreads();

    if (rotate) {
        const int half = hidden / 2;
        for (int s = 0; s < rot_stages; ++s) {
            const int step = hidden >> (s + 1);
            if (step <= 0) break;
            const float* th = thetas + static_cast<size_t>(s) * half;
            for (int p = tid; p < half; p += 256) {
                const int i = (p / step) * (2 * step) + (p % step);
                const int j = i + step;
                const float c = cosf(__ldg(&th[p]));
                const float sn = sinf(__ldg(&th[p]));
                const float a = xs[i];
                const float b = xs[j];
                xs[i] = c * a - sn * b;
                xs[j] = sn * a + c * b;
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < hidden; k += 256) {
        stage_xr[tok_base + k] = xs[k];
    }

    if (tid < rank) {
        const int32_t* ids = expert_ids + static_cast<size_t>(tok) * top_k;
        float p = 0.0f;
        for (int k = 0; k < hidden; ++k) {
            p = __fmaf_rn(__ldg(&v[static_cast<size_t>(k) * rank + tid]), xs[k], p);
        }
        float q = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int e = ids[slot];
            q = __fmaf_rn(__ldg(&d[static_cast<size_t>(e) * rank + tid]), p, q);
        }
        stage_q[static_cast<size_t>(tok) * kMaxStageRank + tid] = q;
    }
}

__global__ void __launch_bounds__(256) vera_epilogue_kernel(
    int hidden,
    int inter,
    int top_k,
    int rank,
    int nnz,
    const float* __restrict__ y,
    const float* __restrict__ u,
    const float* __restrict__ bias,
    const float* __restrict__ gain,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ ot_expert,
    const int32_t* __restrict__ ot_row,
    const int32_t* __restrict__ ot_col,
    const float* __restrict__ ot_val,
    const float* __restrict__ stage_xr,
    const float* __restrict__ stage_q,
    float* __restrict__ out
) {
    const int tok = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= inter) return;

    const int32_t* ids = expert_ids + static_cast<size_t>(tok) * top_k;
    const float inv_k = 1.0f / static_cast<float>(top_k);

    float acc = __ldg(&y[static_cast<size_t>(tok) * inter + r]);
    if (rank > 0) {
        for (int j = 0; j < rank; ++j) {
            acc = __fmaf_rn(
                __ldg(&u[static_cast<size_t>(r) * rank + j]),
                __ldg(&stage_q[static_cast<size_t>(tok) * kMaxStageRank + j]),
                acc
            );
        }
    }
    float gsum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int e = ids[slot];
        acc += __ldg(&bias[static_cast<size_t>(e) * inter + r]);
        gsum += __ldg(&gain[static_cast<size_t>(e) * inter + r]);
    }

    float res = 0.0f;
    const size_t xr_base = static_cast<size_t>(tok) * kMaxStageHidden;
    for (int m = 0; m < nnz; ++m) {
        if (__ldg(&ot_row[m]) != r) continue;
        const int e = __ldg(&ot_expert[m]);
        for (int slot = 0; slot < top_k; ++slot) {
            if (e == ids[slot]) {
                const float xv = __ldg(&stage_xr[xr_base + __ldg(&ot_col[m])]);
                res = __fmaf_rn(__ldg(&ot_val[m]), xv, res);
                break;
            }
        }
    }
    out[static_cast<size_t>(tok) * inter + r] = acc * (gsum * inv_k) + res;
}

}  // namespace

extern "C" void vera_kbvq_epilogue_cuda_launch(
    int num_tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    int rank,
    int nnz,
    int rotate,
    int rot_stages,
    const float* y,
    const float* x,
    const float* u,
    const float* v,
    const float* d,
    const float* bias,
    const float* gain,
    const int32_t* expert_ids,
    const int32_t* ot_expert,
    const int32_t* ot_row,
    const int32_t* ot_col,
    const float* ot_val,
    const float* thetas,
    float* out,
    cudaStream_t stream
) {
    (void)n_experts;
    if (num_tokens <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0) return;
    if (num_tokens > kMaxStageTokens || hidden > kMaxStageHidden || rank > kMaxStageRank) return;
    if (rotate && ((hidden & (hidden - 1)) != 0 || rot_stages < 0)) return;

    float* d_stage_xr = nullptr;
    float* d_stage_q = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_stage_xr), g_vera_stage_xr);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&d_stage_q), g_vera_stage_q);

    const unsigned smem = static_cast<unsigned>(hidden) * 4u;
    const dim3 grid_a(static_cast<unsigned>(num_tokens));
    vera_rotate_proj_kernel<<<grid_a, 256, smem, stream>>>(
        hidden, top_k, rank, rotate, rot_stages,
        x, v, d, expert_ids, thetas, d_stage_xr, d_stage_q
    );
    const dim3 grid_b(
        static_cast<unsigned>((inter + 255) / 256), static_cast<unsigned>(num_tokens)
    );
    vera_epilogue_kernel<<<grid_b, 256, 0, stream>>>(
        hidden, inter, top_k, rank, nnz,
        y, u, bias, gain, expert_ids,
        ot_expert, ot_row, ot_col, ot_val,
        d_stage_xr, d_stage_q, out
    );
}
