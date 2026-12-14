// SM121 Challenger (`gdn_step_1wave_vec4`) for recurrence/gdn_step:
// 128-bit float4 coalesced loads of S across 64 columns/CTA (grid = (D/64, B*H) = 32 CTAs = 1 wave)
// + warp-paired vertical reduction (16 rows -> 8 SMEM slots) + float4 out stores. Zero spills.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

template <int MAX_D>
__global__ void __launch_bounds__(256, 2) gdn_step_1wave_vec4_kernel(
    int B, int H, int D,
    const float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    // 256 threads: tx in 0..15 (float4 cols = 64 floats/CTA), ty in 0..15 (row slice i)
    const int h = static_cast<int>(blockIdx.y);
    const int c4_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    if (h >= B * H) return;

    const int tx = tid & 15;   // column vec4 index within CTA (0..15)
    const int ty = tid >> 4;   // row slice (0..15)
    const int warp = tid >> 5; // 0..7 (pairs ty = 2*warp, 2*warp+1)
    const int half = ty & 1;   // 0 or 1 within warp
    const int c4 = c4_base + tx;
    const int d4 = D >> 2;

    __shared__ float sk[MAX_D];
    __shared__ float sq[MAX_D];
    __shared__ float4 red_sk[8][16];
    __shared__ float4 red_sq[8][16];
    __shared__ float s_kq;

    const float4* q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(h) * D);
    const float4* k4 = reinterpret_cast<const float4*>(k + static_cast<size_t>(h) * D);
    float4* sk4 = reinterpret_cast<float4*>(sk);
    float4* sq4 = reinterpret_cast<float4*>(sq);
    for (int i = tid; i < d4; i += 256) {
        sk4[i] = __ldg(k4 + i);
        sq4[i] = __ldg(q4 + i);
    }
    __syncthreads();

    if (warp == 0) {
        const int lane = tid & 31;
        float kq = 0.0f;
        for (int i = lane; i < D; i += 32) kq = fmaf(sk[i], sq[i], kq);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, off);
        if (lane == 0) s_kq = kq;
    }

    float4 sum_sk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum_sq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (c4 < d4) {
        const float4* s_col4 = reinterpret_cast<const float4*>(state + static_cast<size_t>(h) * D * D) + c4;
        for (int i = ty; i < D; i += 16) {
            const float4 sv = __ldg(s_col4 + static_cast<size_t>(i) * d4);
            const float ki = sk[i];
            const float qi = sq[i];
            sum_sk.x = fmaf(sv.x, ki, sum_sk.x);
            sum_sk.y = fmaf(sv.y, ki, sum_sk.y);
            sum_sk.z = fmaf(sv.z, ki, sum_sk.z);
            sum_sk.w = fmaf(sv.w, ki, sum_sk.w);
            sum_sq.x = fmaf(sv.x, qi, sum_sq.x);
            sum_sq.y = fmaf(sv.y, qi, sum_sq.y);
            sum_sq.z = fmaf(sv.z, qi, sum_sq.z);
            sum_sq.w = fmaf(sv.w, qi, sum_sq.w);
        }
    }

    // Reduce paired ty within warp via shuffle (16 rows -> 8 SMEM entries)
    sum_sk.x += __shfl_down_sync(0xffffffffu, sum_sk.x, 16);
    sum_sk.y += __shfl_down_sync(0xffffffffu, sum_sk.y, 16);
    sum_sk.z += __shfl_down_sync(0xffffffffu, sum_sk.z, 16);
    sum_sk.w += __shfl_down_sync(0xffffffffu, sum_sk.w, 16);
    sum_sq.x += __shfl_down_sync(0xffffffffu, sum_sq.x, 16);
    sum_sq.y += __shfl_down_sync(0xffffffffu, sum_sq.y, 16);
    sum_sq.z += __shfl_down_sync(0xffffffffu, sum_sq.z, 16);
    sum_sq.w += __shfl_down_sync(0xffffffffu, sum_sq.w, 16);

    if (half == 0) {
        red_sk[warp][tx] = sum_sk;
        red_sq[warp][tx] = sum_sq;
    }
    __syncthreads();

    if (ty == 0 && c4 < d4) {
        float4 tot_sk = red_sk[0][tx];
        float4 tot_sq = red_sq[0][tx];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float4 ak = red_sk[w][tx];
            const float4 aq = red_sq[w][tx];
            tot_sk.x += ak.x; tot_sk.y += ak.y; tot_sk.z += ak.z; tot_sk.w += ak.w;
            tot_sq.x += aq.x; tot_sq.y += aq.y; tot_sq.z += aq.z; tot_sq.w += aq.w;
        }
        const float a = __ldg(&alpha[h]);
        const float b = __ldg(&beta[h]);
        const float kq = s_kq;
        const float4 vj = __ldg(reinterpret_cast<const float4*>(v + static_cast<size_t>(h) * D) + c4);
        const float d0 = b * (vj.x - a * tot_sk.x);
        const float d1 = b * (vj.y - a * tot_sk.y);
        const float d2 = b * (vj.z - a * tot_sk.z);
        const float d3 = b * (vj.w - a * tot_sk.w);
        reinterpret_cast<float4*>(out + static_cast<size_t>(h) * D)[c4] = make_float4(
            fmaf(a, tot_sq.x, d0 * kq),
            fmaf(a, tot_sq.y, d1 * kq),
            fmaf(a, tot_sq.z, d2 * kq),
            fmaf(a, tot_sq.w, d3 * kq));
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
        const float sij = s_ptr[static_cast<size_t>(i) * D + j];
        const float qi = q_ptr[i], ki = k_ptr[i];
        pred += sij * ki; sq_sum += sij * qi; kq_sum += ki * qi;
    }
    for (int off = 16; off > 0; off >>= 1) {
        pred += __shfl_xor_sync(0xffffffffu, pred, off);
        sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
        kq_sum += __shfl_xor_sync(0xffffffffu, kq_sum, off);
    }
    if (lane == 0) {
        const float d = b * (v[static_cast<size_t>(h) * D + j] - a * pred);
        out[static_cast<size_t>(h) * D + j] = a * sq_sum + d * kq_sum;
    }
}

}  // namespace

extern "C" void gdn_step_cuda_launch(
    int B, int H, int D,
    const float* state, const float* q, const float* k, const float* v,
    const float* alpha, const float* beta, float* out, cudaStream_t stream
) {
    const int bh = B * H;
    const bool vec4_ok =
        (D & 3) == 0 && D <= 256 &&
        ((((uintptr_t)state | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)out) & 15u) == 0u);
    if (vec4_ok) {
        const int d4 = D >> 2;
        dim3 grid(static_cast<unsigned>((d4 + 15) / 16), static_cast<unsigned>(bh));
        gdn_step_1wave_vec4_kernel<256><<<grid, 256, 0, stream>>>(B, H, D, state, q, k, v, alpha, beta, out);
    } else {
        dim3 block(32, 4);
        dim3 grid(static_cast<unsigned>(bh), static_cast<unsigned>((D + 3) / 4));
        gdn_step_fb_kernel<<<grid, block, 0, stream>>>(B, H, D, state, q, k, v, alpha, beta, out);
    }
}
