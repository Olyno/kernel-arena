// Compressed latent page-KV decode and certified page selector (sm_121a).
// Matches algorithms/attention/loom_aqua_kv/backends/cpu/champion.c exactly:
// - loom_aqua_kv_decode_cuda_launch: one warp per (b, h) head; online causal softmax
//   over selected pages only with group-16 asymmetric 4-bit K/V dequantization and
//   optional per-(page, kv_head) latent residual broadcast.
// - loom_aqua_kv_page_select_cuda_launch: deterministic Cauchy-Schwarz upper-bound
//   scoring and strict (score desc, page asc) top-K selection with -1 padding.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define LQKV_GROUP 16

namespace {

__device__ __forceinline__ int loom_kv_head_dev(int h, int H_q, int H_kv) {
    return (int)(((long long)h * (long long)H_kv) / (long long)H_q);
}

__device__ __forceinline__ float loom_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float loom_nibble_f32(const uint8_t* row, int d) {
    const unsigned byte = static_cast<unsigned>(__ldg(row + (d >> 1)));
    const unsigned nib = (d & 1) ? (byte >> 4) : (byte & 15u);
    return static_cast<float>(nib);
}

// Fast path: D <= 128 -> at most 4 elements per lane (32 lanes/warp).
// Generic fallback handles arbitrary D with local dynamic stride (max D <= 512 in registers).
template <int MAX_ELEMS_PER_LANE>
__global__ void __launch_bounds__(128) loom_aqua_kv_decode_kernel(
    int B, int H_q, int H_kv, int D, int P, int page_size, int K_sel,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_nib, const float* __restrict__ k_scale, const float* __restrict__ k_zp,
    const uint8_t* __restrict__ v_nib, const float* __restrict__ v_scale, const float* __restrict__ v_zp,
    const float* __restrict__ page_residual,
    const int32_t* __restrict__ selected_pages,
    float* __restrict__ out
) {
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                      + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_heads = B * H_q;
    if (warp_id >= total_heads) return;

    const int b = warp_id / H_q;
    const int h = warp_id - b * H_q;
    const int kvh = loom_kv_head_dev(h, H_q, H_kv);
    const int ngrp = D / LQKV_GROUP;
    const int half = D >> 1;

    const size_t hrow = (static_cast<size_t>(b) * H_q + h) * D;
    const float* qv = q + hrow;
    float* ov = out + hrow;
    const int32_t* sel = selected_pages + static_cast<size_t>(b) * K_sel;

    float q_reg[MAX_ELEMS_PER_LANE];
    float acc[MAX_ELEMS_PER_LANE];
#pragma unroll
    for (int e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
        const int d = lane + e * 32;
        q_reg[e] = (d < D) ? __ldg(qv + d) : 0.0f;
        acc[e] = 0.0f;
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int k = 0; k < K_sel; ++k) {
        const int page = __ldg(sel + k);
        if (page < 0 || page >= P) continue;
        const size_t prow = (static_cast<size_t>(page) * H_kv + kvh) * page_size;
        const float* res = page_residual
            ? page_residual + (static_cast<size_t>(page) * H_kv + kvh) * D
            : nullptr;

        for (int t = 0; t < page_size; ++t) {
            const size_t row = prow + t;
            const uint8_t* kr = k_nib + row * half;
            const float* ksr = k_scale + row * ngrp;
            const float* kzr = k_zp + row * ngrp;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
                const int d = lane + e * 32;
                if (d < D) {
                    const int g = d / LQKV_GROUP;
                    float kval = (loom_nibble_f32(kr, d) - __ldg(kzr + g)) * __ldg(ksr + g);
                    if (res) kval += __ldg(res + d);
                    dot = fmaf(q_reg[e], kval, dot);
                }
            }
            dot = loom_warp_sum(dot);
            if (dot > max_s) {
                const float rescale = expf(max_s - dot);
                sum_exp *= rescale;
#pragma unroll
                for (int e = 0; e < MAX_ELEMS_PER_LANE; ++e) acc[e] *= rescale;
                max_s = dot;
            }
            const float p = expf(dot - max_s);
            sum_exp += p;

            const uint8_t* vr = v_nib + row * half;
            const float* vsr = v_scale + row * ngrp;
            const float* vzr = v_zp + row * ngrp;
#pragma unroll
            for (int e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
                const int d = lane + e * 32;
                if (d < D) {
                    const int g = d / LQKV_GROUP;
                    float vval = (loom_nibble_f32(vr, d) - __ldg(vzr + g)) * __ldg(vsr + g);
                    if (res) vval += __ldg(res + d);
                    acc[e] = fmaf(p, vval, acc[e]);
                }
            }
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
#pragma unroll
    for (int e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
        const int d = lane + e * 32;
        if (d < D) ov[d] = acc[e] * inv_sum;
    }
}

__global__ void __launch_bounds__(128) loom_aqua_kv_decode_generic_kernel(
    int B, int H_q, int H_kv, int D, int P, int page_size, int K_sel,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_nib, const float* __restrict__ k_scale, const float* __restrict__ k_zp,
    const uint8_t* __restrict__ v_nib, const float* __restrict__ v_scale, const float* __restrict__ v_zp,
    const float* __restrict__ page_residual,
    const int32_t* __restrict__ selected_pages,
    float* __restrict__ out
) {
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                      + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_id >= B * H_q) return;

    const int b = warp_id / H_q;
    const int h = warp_id - b * H_q;
    const int kvh = loom_kv_head_dev(h, H_q, H_kv);
    const int ngrp = D / LQKV_GROUP;
    const int half = D >> 1;

    const size_t hrow = (static_cast<size_t>(b) * H_q + h) * D;
    const float* qv = q + hrow;
    float* ov = out + hrow;
    const int32_t* sel = selected_pages + static_cast<size_t>(b) * K_sel;

    for (int d = lane; d < D; d += 32) ov[d] = 0.0f;
    float max_s = -1e30f;
    float sum_exp = 0.0f;

    for (int k = 0; k < K_sel; ++k) {
        const int page = __ldg(sel + k);
        if (page < 0 || page >= P) continue;
        const size_t prow = (static_cast<size_t>(page) * H_kv + kvh) * page_size;
        const float* res = page_residual
            ? page_residual + (static_cast<size_t>(page) * H_kv + kvh) * D
            : nullptr;
        for (int t = 0; t < page_size; ++t) {
            const size_t row = prow + t;
            const uint8_t* kr = k_nib + row * half;
            const float* ksr = k_scale + row * ngrp;
            const float* kzr = k_zp + row * ngrp;
            float dot = 0.0f;
            for (int d = lane; d < D; d += 32) {
                const int g = d / LQKV_GROUP;
                float kval = (loom_nibble_f32(kr, d) - __ldg(kzr + g)) * __ldg(ksr + g);
                if (res) kval += __ldg(res + d);
                dot = fmaf(__ldg(qv + d), kval, dot);
            }
            dot = loom_warp_sum(dot);
            float rescale = 1.0f;
            if (dot > max_s) {
                rescale = expf(max_s - dot);
                sum_exp *= rescale;
                max_s = dot;
            }
            const float p = expf(dot - max_s);
            sum_exp += p;
            const uint8_t* vr = v_nib + row * half;
            const float* vsr = v_scale + row * ngrp;
            const float* vzr = v_zp + row * ngrp;
            for (int d = lane; d < D; d += 32) {
                const int g = d / LQKV_GROUP;
                float vval = (loom_nibble_f32(vr, d) - __ldg(vzr + g)) * __ldg(vsr + g);
                if (res) vval += __ldg(res + d);
                ov[d] = fmaf(p, vval, ov[d] * rescale);
            }
        }
    }
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int d = lane; d < D; d += 32) ov[d] *= inv_sum;
}

// One block per batch item b: computes page scores in dynamic shared memory
// (P floats), then performs deterministic strict (score desc, page asc) top-K.
__global__ void __launch_bounds__(128) loom_aqua_kv_page_select_kernel(
    int H_q, int H_kv, int D, int P, int K_sel,
    const float* __restrict__ q,
    const float* __restrict__ page_mean,
    const float* __restrict__ page_radius,
    int32_t* __restrict__ selected_pages
) {
    extern __shared__ float smem[];
    float* s_score = smem;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    const float* qb = q + static_cast<size_t>(b) * H_q * D;

    for (int p = warp_id; p < P; p += n_warps) {
        float best = -INFINITY;
        for (int g = 0; g < H_kv; ++g) {
            const float* mv = page_mean + (static_cast<size_t>(p) * H_kv + g) * D;
            float gdot = 0.0f;
            float gsq = 0.0f;
            int members = 0;
            for (int h = 0; h < H_q; ++h) {
                if (loom_kv_head_dev(h, H_q, H_kv) != g) continue;
                ++members;
                const float* qv = qb + static_cast<size_t>(h) * D;
                float ldot = 0.0f;
                float lsq = 0.0f;
                for (int d = lane; d < D; d += 32) {
                    const float qx = __ldg(qv + d);
                    ldot = fmaf(qx, __ldg(mv + d), ldot);
                    lsq = fmaf(qx, qx, lsq);
                }
                gdot += loom_warp_sum(ldot);
                gsq += loom_warp_sum(lsq);
            }
            if (!members) continue;
            const float cand = gdot + sqrtf(gsq) * __ldg(page_radius + static_cast<size_t>(p) * H_kv + g);
            if (cand > best) best = cand;
        }
        if (lane == 0) s_score[p] = best;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* dst = selected_pages + static_cast<size_t>(b) * K_sel;
        for (int k = 0; k < K_sel; ++k) {
            float best = -INFINITY;
            int pick = -1;
            for (int p = 0; p < P; ++p) {
                if (s_score[p] > best) {
                    best = s_score[p];
                    pick = p;
                }
            }
            dst[k] = static_cast<int32_t>(pick);
            if (pick >= 0) s_score[pick] = -INFINITY;
        }
    }
}

}  // namespace

extern "C" void loom_aqua_kv_decode_cuda_launch(
    int B, int H_q, int H_kv, int D, int P, int page_size, int K_sel,
    const float* q,
    const uint8_t* k_nib, const float* k_scale, const float* k_zp,
    const uint8_t* v_nib, const float* v_scale, const float* v_zp,
    const float* page_residual,
    const int32_t* selected_pages,
    float* out,
    cudaStream_t stream
) {
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0 || page_size < 0 || K_sel < 0) return;
    const int total_heads = B * H_q;
    const int warps_per_block = 4;
    const int blocks = (total_heads + warps_per_block - 1) / warps_per_block;
    if (D <= 128) {
        loom_aqua_kv_decode_kernel<4><<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, K_sel, q,
            k_nib, k_scale, k_zp, v_nib, v_scale, v_zp,
            page_residual, selected_pages, out);
    } else if (D <= 256) {
        loom_aqua_kv_decode_kernel<8><<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, K_sel, q,
            k_nib, k_scale, k_zp, v_nib, v_scale, v_zp,
            page_residual, selected_pages, out);
    } else {
        loom_aqua_kv_decode_generic_kernel<<<blocks, 128, 0, stream>>>(
            B, H_q, H_kv, D, P, page_size, K_sel, q,
            k_nib, k_scale, k_zp, v_nib, v_scale, v_zp,
            page_residual, selected_pages, out);
    }
}

extern "C" void loom_aqua_kv_page_select_cuda_launch(
    int B, int H_q, int H_kv, int D, int P, int K_sel,
    const float* q, const float* page_mean, const float* page_radius,
    int32_t* selected_pages,
    cudaStream_t stream
) {
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0 || K_sel <= 0) return;
    const size_t smem = static_cast<size_t>(P > 0 ? P : 1) * sizeof(float);
    if (smem > 48u * 1024u) return;
    loom_aqua_kv_page_select_kernel<<<B, 128, smem, stream>>>(
        H_q, H_kv, D, P, K_sel, q, page_mean, page_radius, selected_pages);
}
