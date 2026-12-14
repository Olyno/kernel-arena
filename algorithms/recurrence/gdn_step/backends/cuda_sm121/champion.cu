// SM121 Challenger (`gdn_step_coalesced`) for recurrence/gdn_step:
// Algebraically factors out the second pass over S:
//   pred[j] = a * sum_i S[i,j]*k[i],  d[j] = b*(v[j] - pred[j])
//   out[j]  = a * sum_i S[i,j]*q[i] + d[j] * sum_i k[i]*q[i]
// Warp lanes map strictly to contiguous columns j (100% coalesced 128B global loads of S)
// while warps within a CTA cooperate across rows i and reduce via SMEM. Zero spills.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

template <int MAX_D>
__global__ void __launch_bounds__(256, 2) gdn_step_coalesced_kernel(
    int B, int H, int D,
    const float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    const int h = static_cast<int>(blockIdx.y);
    const int j_base = static_cast<int>(blockIdx.x) * 32;
    const int tx = static_cast<int>(threadIdx.x);  // 0..31 -> column j
    const int ty = static_cast<int>(threadIdx.y);  // 0..7  -> row slice i
    const int tid = ty * 32 + tx;
    const int j = j_base + tx;
    if (h >= B * H) return;

    __shared__ float sk[MAX_D];
    __shared__ float sq[MAX_D];
    __shared__ float red_sk[8][32];
    __shared__ float red_sq[8][32];
    __shared__ float s_kq;

    const float* q_ptr = q + static_cast<size_t>(h) * D;
    const float* k_ptr = k + static_cast<size_t>(h) * D;
    for (int i = tid; i < D; i += 256) {
        sk[i] = __ldg(k_ptr + i);
        sq[i] = __ldg(q_ptr + i);
    }
    __syncthreads();

    if (ty == 0) {
        float kq = 0.0f;
        for (int i = tx; i < D; i += 32) kq = fmaf(sk[i], sq[i], kq);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, off);
        if (tx == 0) s_kq = kq;
    }

    float sum_sk = 0.0f;
    float sum_sq = 0.0f;
    if (j < D) {
        const float* s_col = state + static_cast<size_t>(h) * D * D + j;
        for (int i = ty; i < D; i += 8) {
            const float sv = __ldg(s_col + static_cast<size_t>(i) * D);
            sum_sk = fmaf(sv, sk[i], sum_sk);
            sum_sq = fmaf(sv, sq[i], sum_sq);
        }
    }
    red_sk[ty][tx] = sum_sk;
    red_sq[ty][tx] = sum_sq;
    __syncthreads();

    if (ty == 0 && j < D) {
        float tot_sk = 0.0f, tot_sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_sk += red_sk[w][tx];
            tot_sq += red_sq[w][tx];
        }
        const float a = __ldg(&alpha[h]);
        const float b = __ldg(&beta[h]);
        const float vj = __ldg(&v[static_cast<size_t>(h) * D + j]);
        const float pred = a * tot_sk;
        const float d = b * (vj - pred);
        out[static_cast<size_t>(h) * D + j] = fmaf(a, tot_sq, d * s_kq);
    }
}

__global__ void __launch_bounds__(128) gdn_step_fb_kernel(
    int B, int H, int D,
    const float* __restrict__ state, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    float* __restrict__ out
) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= B * H) return;
    const int j = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (j >= D) return;
    const float* s_ptr = state + static_cast<size_t>(h) * D * D;
    const float* q_ptr = q + static_cast<size_t>(h) * D;
    const float* k_ptr = k + static_cast<size_t>(h) * D;
    const float a = alpha[h], b = beta[h];
    float pred = 0.0f, sq_sum = 0.0f, kq_sum = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float sv = a * s_ptr[static_cast<size_t>(i) * D + j];
        const float kv = k_ptr[i], qv = q_ptr[i];
        pred = fmaf(sv, kv, pred);
        sq_sum = fmaf(sv, qv, sq_sum);
        kq_sum = fmaf(kv, qv, kq_sum);
    }
    for (int off = 16; off > 0; off >>= 1) {
        pred += __shfl_xor_sync(0xffffffffu, pred, off);
        sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
        kq_sum += __shfl_xor_sync(0xffffffffu, kq_sum, off);
    }
    if (lane == 0) out[static_cast<size_t>(h) * D + j] = sq_sum + b * (v[static_cast<size_t>(h) * D + j] - pred) * kq_sum;
}

}  // namespace

extern "C" void gdn_step_cuda_launch(
    int B, int H, int D,
    const float* state, const float* q, const float* k, const float* v,
    const float* alpha, const float* beta, float* out, cudaStream_t stream
) {
    if (D <= 256) {
        dim3 block(32, 8);
        dim3 grid((D + 31) / 32, B * H);
        gdn_step_coalesced_kernel<256><<<grid, block, 0, stream>>>(
            B, H, D, state, q, k, v, alpha, beta, out);
    } else {
        dim3 block(32, 4);
        dim3 grid(B * H, (D + 3) / 4);
        gdn_step_fb_kernel<<<grid, block, 0, stream>>>(
            B, H, D, state, q, k, v, alpha, beta, out);
    }
}
