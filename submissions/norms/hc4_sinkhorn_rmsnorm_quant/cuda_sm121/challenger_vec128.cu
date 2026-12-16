#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Vectorized Multi-CTA Weight-Sharing HC-4 Sinkhorn-20 + RMSNorm Challenger:
// - Splits hc_fn [mix_hc, hc*dim] projection across mix_hc warps sharing each float4 weight load
//   across up to 8 rows in registers (4x-6x less DRAM traffic vs single-CTA per row).
// - Uses float4 vectorized memory loads/stores throughout with zero PTX spills.

namespace {

static constexpr int kHcMaxShareRows = 8;

__global__ void __launch_bounds__(256) hc4_collapse_stats_f4_kernel(
    int hc,
    int dim,
    float norm_eps,
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    const float* __restrict__ pre_mix,
    float* __restrict__ out
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x);
    const int wid = tx >> 5;
    const int lane = tx & 31;
    const int mix_hc = (2 + hc) * hc;
    const int out_stride = dim + mix_hc;

    const float* x_r = x + static_cast<size_t>(row) * hc * dim;
    const float* pm = pre_mix + static_cast<size_t>(row) * hc;
    float* o_r = out + static_cast<size_t>(row) * out_stride;

    __shared__ __align__(16) float s_red2[8];
    __shared__ __align__(16) float s_pm[16];
    if (tx < hc) s_pm[tx] = __ldg(&pm[tx]);
    __syncthreads();

    float sq_col = 0.0f;
    const int dim4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_r);
    float4* o4 = reinterpret_cast<float4*>(o_r);

    for (int d4 = tx; d4 < dim4; d4 += blockDim.x) {
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (int h = 0; h < hc; ++h) {
            const float4 xv = __ldg(&x4[static_cast<size_t>(h) * dim4 + d4]);
            const float p = s_pm[h];
            c0 = fmaf(p, xv.x, c0);
            c1 = fmaf(p, xv.y, c1);
            c2 = fmaf(p, xv.z, c2);
            c3 = fmaf(p, xv.w, c3);
        }
        o4[d4] = make_float4(c0, c1, c2, c3);
        sq_col = fmaf(c0, c0, sq_col);
        sq_col = fmaf(c1, c1, sq_col);
        sq_col = fmaf(c2, c2, sq_col);
        sq_col = fmaf(c3, c3, sq_col);
    }
    for (int d = (dim4 << 2) + tx; d < dim; d += blockDim.x) {
        float col = 0.0f;
        for (int h = 0; h < hc; ++h) {
            col = fmaf(s_pm[h], __ldg(&x_r[static_cast<size_t>(h) * dim + d]), col);
        }
        o_r[d] = col;
        sq_col = fmaf(col, col, sq_col);
    }

    for (int off = 16; off > 0; off >>= 1) sq_col += __shfl_down_sync(0xFFFFFFFFu, sq_col, off);
    if (lane == 0) s_red2[wid] = sq_col;
    __syncthreads();
    if (wid == 0) {
        float vc = (lane < 8) ? s_red2[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) vc += __shfl_down_sync(0xFFFFFFFFu, vc, off);
        if (lane == 0) s_red2[0] = rsqrtf(vc / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();

    const float inv_rms = s_red2[0];
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    for (int d4 = tx; d4 < dim4; d4 += blockDim.x) {
        const float4 ov = o4[d4];
        const float4 wv = __ldg(&nw4[d4]);
        o4[d4] = make_float4(
            ov.x * inv_rms * wv.x,
            ov.y * inv_rms * wv.y,
            ov.z * inv_rms * wv.z,
            ov.w * inv_rms * wv.w
        );
    }
    for (int d = (dim4 << 2) + tx; d < dim; d += blockDim.x) {
        o_r[d] = o_r[d] * inv_rms * __ldg(&norm_w[d]);
    }
}

template <int SHARE_M>
__global__ void __launch_bounds__(256) hc4_mix_proj_f4_kernel(
    int row_base,
    int n_rows,
    int hc_dim,
    int mix_hc,
    int out_stride,
    int dim,
    const float* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ out
) {
    const int m = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (m >= mix_hc) return;

    const float* w_m = hc_fn + static_cast<size_t>(m) * hc_dim;
    const int hc4 = hc_dim >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_m);

    float acc[SHARE_M];
#pragma unroll
    for (int t = 0; t < SHARE_M; ++t) acc[t] = 0.0f;

    for (int i4 = lane; i4 < hc4; i4 += 32) {
        const float4 wv = __ldcs(&w4[i4]);
#pragma unroll
        for (int t = 0; t < SHARE_M; ++t) {
            if (t < n_rows) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(row_base + t) * hc_dim) + i4);
                acc[t] = fmaf(wv.x, xv.x, acc[t]);
                acc[t] = fmaf(wv.y, xv.y, acc[t]);
                acc[t] = fmaf(wv.z, xv.z, acc[t]);
                acc[t] = fmaf(wv.w, xv.w, acc[t]);
            }
        }
    }
    for (int i = (hc4 << 2) + lane; i < hc_dim; i += 32) {
        const float wv = __ldcs(&w_m[i]);
#pragma unroll
        for (int t = 0; t < SHARE_M; ++t) {
            if (t < n_rows) {
                acc[t] = fmaf(wv, __ldg(&x[static_cast<size_t>(row_base + t) * hc_dim + i]), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < SHARE_M; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0 && t < n_rows) {
            float* o_r = out + static_cast<size_t>(row_base + t) * out_stride;
            o_r[dim + m] = v;
        }
    }
}

__global__ void __launch_bounds__(32) hc4_sinkhorn_finish_kernel(
    int hc,
    int dim,
    int hc_dim,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    const float* __restrict__ x,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out
) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int mix_hc = (2 + hc) * hc;
    const int out_stride = dim + mix_hc;
    const float* x_r = x + static_cast<size_t>(row) * hc * dim;
    float* o_mix = out + static_cast<size_t>(row) * out_stride + dim;

    // Recompute exact rsqrt_hc cheaply or better: pass mixes scaled cleanly in one warp?
    const float4* x4 = reinterpret_cast<const float4*>(x_r);
    const int hc4 = hc_dim >> 2;
    float sq_hc = 0.0f;
    for (int i4 = lane; i4 < hc4; i4 += 32) {
        const float4 xv = __ldg(&x4[i4]);
        sq_hc = fmaf(xv.x, xv.x, sq_hc);
        sq_hc = fmaf(xv.y, xv.y, sq_hc);
        sq_hc = fmaf(xv.z, xv.z, sq_hc);
        sq_hc = fmaf(xv.w, xv.w, sq_hc);
    }
    for (int i = (hc4 << 2) + lane; i < hc_dim; i += 32) {
        const float v = __ldg(&x_r[i]);
        sq_hc = fmaf(v, v, sq_hc);
    }
    for (int off = 16; off > 0; off >>= 1) sq_hc += __shfl_down_sync(0xFFFFFFFFu, sq_hc, off);

    if (lane == 0) {
        const float rsqrt_hc = rsqrtf(sq_hc / static_cast<float>(hc_dim) + norm_eps);
        __shared__ __align__(16) float mixes[64];
        for (int m = 0; m < mix_hc; ++m) mixes[m] = o_mix[m] * rsqrt_hc;
        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];
        for (int j = 0; j < hc; ++j) {
            o_mix[j] = 1.0f / (1.0f + __expf(-(mixes[j] * s0 + hc_base[j]))) + hc_eps;
            o_mix[hc + j] = 2.0f / (1.0f + __expf(-(mixes[hc + j] * s1 + hc_base[hc + j])));
        }
        __shared__ __align__(16) float comb[16];
        for (int j = 0; j < hc; ++j) {
            float rmax = -1e38f;
            for (int k = 0; k < hc; ++k) {
                const float v = mixes[2 * hc + j * hc + k] * s2 + hc_base[2 * hc + j * hc + k];
                comb[j * hc + k] = v;
                rmax = fmaxf(rmax, v);
            }
            float rsum = 0.0f;
            for (int k = 0; k < hc; ++k) {
                const float ev = __expf(comb[j * hc + k] - rmax);
                comb[j * hc + k] = ev;
                rsum += ev;
            }
            for (int k = 0; k < hc; ++k) comb[j * hc + k] = comb[j * hc + k] / rsum + hc_eps;
        }
        for (int it = 0; it < sinkhorn_iters; ++it) {
            if (it > 0) {
                for (int j = 0; j < hc; ++j) {
                    float rsum = 0.0f;
                    for (int k = 0; k < hc; ++k) rsum += comb[j * hc + k];
                    const float inv = 1.0f / (rsum + hc_eps);
                    for (int k = 0; k < hc; ++k) comb[j * hc + k] *= inv;
                }
            }
            for (int k = 0; k < hc; ++k) {
                float csum = 0.0f;
                for (int j = 0; j < hc; ++j) csum += comb[j * hc + k];
                const float inv = 1.0f / (csum + hc_eps);
                for (int j = 0; j < hc; ++j) comb[j * hc + k] *= inv;
            }
        }
        for (int j = 0; j < hc * hc; ++j) o_mix[2 * hc + j] = comb[j];
    }
}

}  // namespace

extern "C" void hc4_sinkhorn_rmsnorm_quant_cuda_launch(
    int rows,
    int hc,
    int dim,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    const float* x,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    const float* norm_w,
    const float* pre_mix,
    float* out,
    cudaStream_t stream
) {
    if (rows <= 0 || hc <= 0 || dim <= 0) return;
    const int hc_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;
    const int out_stride = dim + mix_hc;
    hc4_collapse_stats_f4_kernel<<<rows, 256, 0, stream>>>(hc, dim, norm_eps, x, norm_w, pre_mix, out);
    const int m_blocks = (mix_hc + 7) / 8;
    for (int rb = 0; rb < rows; rb += kHcMaxShareRows) {
        const int nr = (rows - rb < kHcMaxShareRows) ? (rows - rb) : kHcMaxShareRows;
        hc4_mix_proj_f4_kernel<kHcMaxShareRows><<<m_blocks, 256, 0, stream>>>(
            rb, nr, hc_dim, mix_hc, out_stride, dim, x, hc_fn, out
        );
    }
    hc4_sinkhorn_finish_kernel<<<rows, 32, 0, stream>>>(
        hc, dim, hc_dim, sinkhorn_iters, norm_eps, hc_eps, x, hc_scale, hc_base, out
    );
}
