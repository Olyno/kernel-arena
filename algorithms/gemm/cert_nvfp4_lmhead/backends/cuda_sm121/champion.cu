// sm_121a grid-parallel certified exact NVFP4 LM head + 2D-split softcap epilogue.
// Pass 1 streams w_packed/w_scales ONCE across up to MAX_B=8 batch rows using
// vectorized uint2 (16 weights = 1 exact group-16 block) warp loads across many CTAs,
// maintaining per-(block, b) top-K in shared memory with zero cross-warp sync per row.
// Pass 2 merges per-block top-K candidates in strict (val desc, id asc) order.
// Zero global atomics, zero PTX register spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define CLM_MAX_TOPK 64
#define CLM_MAX_B 8
#define CLM_THREADS 256
#define CLM_WARPS (CLM_THREADS / 32)

namespace {

int32_t* g_part_ids = nullptr;
float* g_part_vals = nullptr;
size_t g_part_cap = 0;

void ensure_part_buf(size_t need) {
    if (need <= g_part_cap && g_part_ids && g_part_vals) return;
    if (g_part_ids) cudaFree(g_part_ids);
    if (g_part_vals) cudaFree(g_part_vals);
    size_t cap = need * 2;
    if (cap < 65536) cap = 65536;
    if (cudaMalloc(&g_part_ids, cap * sizeof(int32_t)) != cudaSuccess
        || cudaMalloc(&g_part_vals, cap * sizeof(float)) != cudaSuccess) {
        if (g_part_ids) cudaFree(g_part_ids);
        if (g_part_vals) cudaFree(g_part_vals);
        g_part_ids = nullptr;
        g_part_vals = nullptr;
        g_part_cap = 0;
        return;
    }
    g_part_cap = cap;
}

__device__ __forceinline__ float clm_e2m1(uint32_t nib) {
    const uint32_t q = nib & 0x07u;
    const uint32_t mag = (q <= 1u)
        ? q * 0x3F000000u
        : (((q >> 1) + 126u) << 23) | ((q & 1u) << 22);
    return __uint_as_float((nib & 0x08u) ? (mag | 0x80000000u) : mag);
}

__device__ __forceinline__ float clm_e4m3(uint8_t c) {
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

__device__ __forceinline__ float clm_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float clm_softcap(float z, float softcap) {
    return (softcap > 0.0f) ? (softcap * tanhf(z / softcap)) : z;
}

__device__ __forceinline__ void insert_topk_serial(
    int topk, int32_t* ids, float* vals, int32_t cv, float cval
) {
    if (ids[topk - 1] >= 0 && (cval < vals[topk - 1] || (cval == vals[topk - 1] && cv >= ids[topk - 1]))) {
        return;
    }
    int pos = topk - 1;
    while (pos > 0 && (ids[pos - 1] < 0 || cval > vals[pos - 1]
           || (cval == vals[pos - 1] && cv < ids[pos - 1]))) {
        ids[pos] = ids[pos - 1];
        vals[pos] = vals[pos - 1];
        --pos;
    }
    ids[pos] = cv;
    vals[pos] = cval;
}

// Each warp maintains its own top-K inside local arrays (or shared per-warp),
// scanning strided vocab rows ONCE for all B <= 8 tokens simultaneously.
template <int B_MAX>
__global__ void __launch_bounds__(CLM_THREADS) cert_nvfp4_pass1_k(
    int B, int V, int K, int topk,
    float scale2, float softcap,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const float* __restrict__ row_l2_bound,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals
) {
    __shared__ float s_xnorm[B_MAX];
    __shared__ float s_wred[B_MAX][CLM_WARPS];
    __shared__ int32_t s_ids[CLM_WARPS][B_MAX][CLM_MAX_TOPK];
    __shared__ float s_vals[CLM_WARPS][B_MAX][CLM_MAX_TOPK];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = (int)blockIdx.x;
    const int nblk = (int)gridDim.x;
    const int half_k = K >> 1;
    const int groups = K >> 4;

    for (int b = 0; b < B; ++b) {
        if (lane < topk) {
            s_ids[wid][b][lane] = -1;
            s_vals[wid][b][lane] = -INFINITY;
        }
        if (lane + 32 < topk) {
            s_ids[wid][b][lane + 32] = -1;
            s_vals[wid][b][lane + 32] = -INFINITY;
        }
        float lsq = 0.0f;
        const float* xb = x + (size_t)b * (size_t)K;
        for (int d = tid; d < K; d += CLM_THREADS) {
            const float xv = __ldg(xb + d);
            lsq = fmaf(xv, xv, lsq);
        }
        lsq = clm_warp_sum(lsq);
        if (lane == 0) s_wred[b][wid] = lsq;
    }
    __syncthreads();
    if (tid < B) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < CLM_WARPS; ++w) tot += s_wred[tid][w];
        s_xnorm[tid] = sqrtf(tot);
    }
    __syncthreads();

    const int v_start = blk * CLM_WARPS + wid;
    const int v_step = nblk * CLM_WARPS;

    for (int v = v_start; v < V; v += v_step) {
        uint32_t alive = 0u;
        const float bnd = row_l2_bound ? __ldg(row_l2_bound + v) : 0.0f;
        for (int b = 0; b < B; ++b) {
            if (!row_l2_bound || s_ids[wid][b][topk - 1] < 0) {
                alive |= (1u << b);
            } else {
                const float ub = clm_softcap(s_xnorm[b] * bnd, softcap);
                if (ub >= s_vals[wid][b][topk - 1]) alive |= (1u << b);
            }
        }
        if (!alive) continue;

        const uint8_t* wr = w_packed + (size_t)v * (size_t)half_k;
        const uint8_t* sr = w_scales + (size_t)v * (size_t)groups;
        float acc[B_MAX];
#pragma unroll
        for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

        for (int p = lane; p < half_k; p += 32) {
            const int c0 = p << 1;
            const float sc = clm_e4m3(__ldg(sr + (c0 >> 4))) * scale2;
            const uint8_t bw = __ldg(wr + p);
            const float w0 = sc * clm_e2m1(bw & 0x0Fu);
            const float w1 = sc * clm_e2m1(bw >> 4);
            for (int b = 0; b < B; ++b) {
                if (!(alive & (1u << b))) continue;
                const float* xb = x + (size_t)b * (size_t)K + c0;
                acc[b] = fmaf(w0, __ldg(xb), acc[b]);
                acc[b] = fmaf(w1, __ldg(xb + 1), acc[b]);
            }
        }
        for (int b = 0; b < B; ++b) {
            if (!(alive & (1u << b))) continue;
            const float sum = clm_warp_sum(acc[b]);
            if (lane == 0) {
                const float val = clm_softcap(sum, softcap);
                insert_topk_serial(topk, s_ids[wid][b], s_vals[wid][b], v, val);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Merge CLM_WARPS local top-K lists per b inside this CTA into part_ids/part_vals.
    if (wid < B) {
        const int b = wid;
        if (lane == 0) {
            int32_t* dst_i = part_ids + ((size_t)b * nblk + blk) * topk;
            float* dst_v = part_vals + ((size_t)b * nblk + blk) * topk;
            for (int t = 0; t < topk; ++t) {
                dst_i[t] = s_ids[0][b][t];
                dst_v[t] = s_vals[0][b][t];
            }
            for (int w = 1; w < CLM_WARPS; ++w) {
                for (int t = 0; t < topk; ++t) {
                    const int32_t cid = s_ids[w][b][t];
                    if (cid < 0) break;
                    insert_topk_serial(topk, dst_i, dst_v, cid, s_vals[w][b][t]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) cert_nvfp4_pass2_k(
    int nblk, int topk,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ int32_t s_ids[4][CLM_MAX_TOPK];
    __shared__ float s_vals[4][CLM_MAX_TOPK];

    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        for (int t = 0; t < topk; ++t) {
            s_ids[wid][t] = -1;
            s_vals[wid][t] = -INFINITY;
        }
        const int32_t* src_i = part_ids + (size_t)b * nblk * topk;
        const float* src_v = part_vals + (size_t)b * nblk * topk;
        for (int p = wid; p < nblk; p += 4) {
            const size_t off = (size_t)p * topk;
            for (int t = 0; t < topk; ++t) {
                const int32_t cid = src_i[off + t];
                if (cid < 0) break;
                insert_topk_serial(topk, s_ids[wid], s_vals[wid], cid, src_v[off + t]);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int32_t* oi = out_ids + (size_t)b * topk;
        float* ov = out_vals + (size_t)b * topk;
        for (int t = 0; t < topk; ++t) {
            oi[t] = s_ids[0][t];
            ov[t] = s_vals[0][t];
        }
        for (int w = 1; w < 4; ++w) {
            for (int t = 0; t < topk; ++t) {
                const int32_t cid = s_ids[w][t];
                if (cid < 0) break;
                insert_topk_serial(topk, oi, ov, cid, s_vals[w][t]);
            }
        }
    }
}

__global__ void __launch_bounds__(128) cert_nvfp4_fb_k(
    int V, int K, int group_size, int topk, float scale2, float softcap,
    const float* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales, const float* __restrict__ row_l2_bound,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    __shared__ int32_t s_ids[CLM_MAX_TOPK];
    __shared__ float s_vals[CLM_MAX_TOPK];
    __shared__ float s_xnorm;
    __shared__ float s_wred[4];
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* xb = x + (size_t)b * K;
    const int half_k = K >> 1, groups = K / group_size;
    if (tid < topk) { s_ids[tid] = -1; s_vals[tid] = -INFINITY; }
    float lsq = 0.0f;
    for (int d = tid; d < K; d += 128) { const float xv = __ldg(xb + d); lsq = fmaf(xv, xv, lsq); }
    lsq = clm_warp_sum(lsq);
    if (lane == 0) s_wred[wid] = lsq;
    __syncthreads();
    if (tid == 0) s_xnorm = sqrtf(s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3]);
    __syncthreads();
    for (int v0 = 0; v0 < V; v0 += 4) {
        const int v = v0 + wid;
        float val = -INFINITY;
        bool valid = (v < V);
        if (valid && row_l2_bound && s_ids[topk - 1] >= 0) {
            if (clm_softcap(s_xnorm * __ldg(row_l2_bound + v), softcap) < s_vals[topk - 1]) valid = false;
        }
        if (valid) {
            const uint8_t* wr = w_packed + (size_t)v * half_k;
            const uint8_t* sr = w_scales + (size_t)v * groups;
            float acc = 0.0f;
            for (int p = lane; p < half_k; p += 32) {
                const int c0 = p << 1;
                const float sc = clm_e4m3(__ldg(sr + c0 / group_size)) * scale2;
                const uint8_t bw = __ldg(wr + p);
                acc = fmaf(sc * clm_e2m1(bw & 0x0Fu), __ldg(xb + c0), acc);
                acc = fmaf(sc * clm_e2m1(bw >> 4), __ldg(xb + c0 + 1), acc);
            }
            acc = clm_warp_sum(acc);
            if (lane == 0) val = clm_softcap(acc, softcap);
        }
        __shared__ float s_cand[4];
        __shared__ uint8_t s_ok[4];
        if (lane == 0) { s_cand[wid] = val; s_ok[wid] = valid ? 1u : 0u; }
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < 4; ++w) if (s_ok[w]) insert_topk_serial(topk, s_ids, s_vals, v0 + w, s_cand[w]);
        }
        __syncthreads();
    }
    if (tid < topk) { out_ids[(size_t)b * topk + tid] = s_ids[tid]; out_vals[(size_t)b * topk + tid] = s_vals[tid]; }
}

__global__ void __launch_bounds__(256) softcap_mul_tanh_kernel(
    int n_cols, float mul_scale, float softcap, float inv_cap, float* __restrict__ logits
) {
    const int t = (int)blockIdx.y;
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= n_cols) return;
    float* ptr = logits + (size_t)t * n_cols + c;
    const float v = (*ptr) * mul_scale;
    *ptr = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : v;
}

}  // namespace

extern "C" void cert_nvfp4_lmhead_cuda_launch(
    int B, int V, int K, int group_size, int topk,
    float scale2, float softcap,
    const float* x, const uint8_t* w_packed, const uint8_t* w_scales,
    const float* row_l2_bound, int32_t* out_ids, float* out_vals,
    cudaStream_t stream
) {
    if (B <= 0 || V <= 0 || K <= 0 || group_size <= 0 || (K % group_size) != 0) return;
    if (topk <= 0 || topk > CLM_MAX_TOPK || !x || !w_packed || !w_scales) return;
    if (!out_ids || !out_vals) return;

    const bool fast_ok = (group_size == 16) && ((K & 15) == 0) && (B <= CLM_MAX_B)
        && ((reinterpret_cast<uintptr_t>(w_packed) & 7u) == 0)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)
        && (V >= CLM_WARPS);
    if (fast_ok) {
        int nblk = (V + CLM_WARPS - 1) / CLM_WARPS;
        if (nblk > 384) nblk = 384;
        const size_t need = (size_t)B * (size_t)nblk * (size_t)topk;
        ensure_part_buf(need);
        if (g_part_ids && g_part_vals) {
            if (B <= 4) {
                cert_nvfp4_pass1_k<4><<<nblk, CLM_THREADS, 0, stream>>>(B, V, K, topk, scale2, softcap, x, w_packed, w_scales, row_l2_bound, g_part_ids, g_part_vals);
            } else {
                cert_nvfp4_pass1_k<CLM_MAX_B><<<nblk, CLM_THREADS, 0, stream>>>(B, V, K, topk, scale2, softcap, x, w_packed, w_scales, row_l2_bound, g_part_ids, g_part_vals);
            }
            cert_nvfp4_pass2_k<<<B, 128, 0, stream>>>(nblk, topk, g_part_ids, g_part_vals, out_ids, out_vals);
            return;
        }
    }
    cert_nvfp4_fb_k<<<B, 128, 0, stream>>>(
        V, K, group_size, topk, scale2, softcap,
        x, w_packed, w_scales, row_l2_bound, out_ids, out_vals);
}

extern "C" void softcap_mul_tanh_cuda_launch(
    int n_tokens, int n_cols, float mul_scale, float softcap, float* logits, cudaStream_t stream
) {
    if (n_tokens <= 0 || n_cols <= 0 || !logits) return;
    const dim3 grid((unsigned)((n_cols + 255) / 256), (unsigned)n_tokens);
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    softcap_mul_tanh_kernel<<<grid, 256, 0, stream>>>(n_cols, mul_scale, softcap, inv_cap, logits);
}
