// sm_121a certified exact NVFP4 LM head and 2D-split mul+tanh softcap epilogue.
// Zero global atomics and zero PTX register spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define CLM_MAX_TOPK 64

namespace {

__device__ __forceinline__ float clm_e2m1_reg(uint8_t nib)
{
    const uint32_t q = (uint32_t)nib & 0x07u;
    const uint32_t mag = (q <= 1u)
        ? q * 0x3F000000u
        : (((q >> 1) + 126u) << 23) | ((q & 1u) << 22);
    const uint32_t bits = ((uint32_t)nib & 0x08u) ? (mag | 0x80000000u) : mag;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float clm_e4m3_reg(uint8_t c)
{
    const uint32_t e = ((uint32_t)c >> 3) & 0x0Fu;
    const uint32_t m = (uint32_t)c & 0x07u;
    const uint32_t sgn = ((uint32_t)c & 0x80u) << 24;
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u | sgn);
    if (e == 0u) {
        const float v = (float)m * 0x1p-9f;
        return sgn ? -v : v;
    }
    return __uint_as_float(((e + 120u) << 23) | (m << 20) | sgn);
}

__device__ __forceinline__ float clm_warp_sum(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float clm_softcap_dev(float z, float softcap)
{
    return (softcap > 0.0f) ? (softcap * tanhf(z / softcap)) : z;
}

// One CTA per batch row b: computes ||x[b]||_2, screens rows against the current
// certified top-K threshold, and executes warp-per-row NVFP4 dots only for
// unpruned survivors. Strict (val desc, v asc) order guarantees exact parity.
__global__ void __launch_bounds__(128) cert_nvfp4_lmhead_kernel(
    int V, int K, int group_size, int topk,
    float scale2, float softcap,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const float* __restrict__ row_l2_bound,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    __shared__ int32_t s_ids[CLM_MAX_TOPK];
    __shared__ float s_vals[CLM_MAX_TOPK];
    __shared__ float s_xnorm;
    __shared__ float s_wred[4];

    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* xb = x + static_cast<size_t>(b) * K;
    const int half_k = K >> 1;
    const int groups = K / group_size;

    if (tid < topk) {
        s_ids[tid] = -1;
        s_vals[tid] = -INFINITY;
    }

    float lsq = 0.0f;
    for (int d = tid; d < K; d += 128) {
        const float xv = __ldg(xb + d);
        lsq = fmaf(xv, xv, lsq);
    }
    lsq = clm_warp_sum(lsq);
    if (lane == 0) s_wred[wid] = lsq;
    __syncthreads();
    if (tid == 0) {
        s_xnorm = sqrtf(s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3]);
    }
    __syncthreads();

    const float x_norm = s_xnorm;
    for (int v0 = 0; v0 < V; v0 += 4) {
        const int v = v0 + wid;
        float val = -INFINITY;
        bool valid = (v < V);
        if (valid && row_l2_bound && s_ids[topk - 1] >= 0) {
            const float ub = clm_softcap_dev(x_norm * __ldg(row_l2_bound + v), softcap);
            if (ub < s_vals[topk - 1]) {
                valid = false;
            }
        }
        if (valid) {
            const uint8_t* wr = w_packed + static_cast<size_t>(v) * half_k;
            const uint8_t* sr = w_scales + static_cast<size_t>(v) * groups;
            float acc = 0.0f;
            for (int p = lane; p < half_k; p += 32) {
                const int c0 = p << 1;
                const float sc = clm_e4m3_reg(__ldg(sr + c0 / group_size)) * scale2;
                const uint8_t bw = __ldg(wr + p);
                const float w0 = sc * clm_e2m1_reg(static_cast<uint8_t>(bw & 0x0Fu));
                const float w1 = sc * clm_e2m1_reg(static_cast<uint8_t>(bw >> 4));
                acc = fmaf(w0, __ldg(xb + c0), acc);
                acc = fmaf(w1, __ldg(xb + c0 + 1), acc);
            }
            acc = clm_warp_sum(acc);
            if (lane == 0) {
                val = clm_softcap_dev(acc, softcap);
            }
        }
        __shared__ float s_cand[4];
        __shared__ uint8_t s_ok[4];
        if (lane == 0) {
            s_cand[wid] = val;
            s_ok[wid] = valid ? 1u : 0u;
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < 4; ++w) {
                if (!s_ok[w]) continue;
                const int cv = v0 + w;
                const float cval = s_cand[w];
                int pos = -1;
                for (int i = 0; i < topk; ++i) {
                    if (s_ids[i] < 0 || cval > s_vals[i]
                        || (cval == s_vals[i] && cv < s_ids[i])) {
                        pos = i;
                        break;
                    }
                }
                if (pos >= 0) {
                    for (int i = topk - 1; i > pos; --i) {
                        s_ids[i] = s_ids[i - 1];
                        s_vals[i] = s_vals[i - 1];
                    }
                    s_ids[pos] = cv;
                    s_vals[pos] = cval;
                }
            }
        }
        __syncthreads();
    }

    if (tid < topk) {
        out_ids[static_cast<size_t>(b) * topk + tid] = s_ids[tid];
        out_vals[static_cast<size_t>(b) * topk + tid] = s_vals[tid];
    }
}

// 2D-split grid (blocks_per_row, n_tokens) mul+tanh softcap epilogue.
__global__ void __launch_bounds__(256) softcap_mul_tanh_kernel(
    int n_cols, float mul_scale, float softcap, float inv_cap, float* __restrict__ logits
) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= n_cols) return;
    float* ptr = logits + static_cast<size_t>(t) * n_cols + c;
    const float v = (*ptr) * mul_scale;
    *ptr = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : v;
}

}  // namespace

extern "C" void cert_nvfp4_lmhead_cuda_launch(
    int B, int V, int K, int group_size, int topk,
    float scale2, float softcap,
    const float* x,
    const uint8_t* w_packed, const uint8_t* w_scales,
    const float* row_l2_bound,
    int32_t* out_ids, float* out_vals,
    cudaStream_t stream
) {
    if (B <= 0 || V <= 0 || K <= 0 || group_size <= 0 || (K % group_size) != 0) return;
    if (topk <= 0 || topk > CLM_MAX_TOPK || !x || !w_packed || !w_scales) return;
    if (!out_ids || !out_vals) return;
    cert_nvfp4_lmhead_kernel<<<B, 128, 0, stream>>>(
        V, K, group_size, topk, scale2, softcap,
        x, w_packed, w_scales, row_l2_bound, out_ids, out_vals);
}

extern "C" void softcap_mul_tanh_cuda_launch(
    int n_tokens, int n_cols,
    float mul_scale, float softcap,
    float* logits,
    cudaStream_t stream
) {
    if (n_tokens <= 0 || n_cols <= 0 || !logits) return;
    const dim3 grid(static_cast<unsigned>((n_cols + 255) / 256), static_cast<unsigned>(n_tokens));
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    softcap_mul_tanh_kernel<<<grid, 256, 0, stream>>>(n_cols, mul_scale, softcap, inv_cap, logits);
}
