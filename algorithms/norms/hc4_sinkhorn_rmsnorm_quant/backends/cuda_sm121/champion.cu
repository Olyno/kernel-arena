#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 HC-4 Sinkhorn-20 + RMSNorm Kernel (`hc4_sinkhorn_rmsnorm_quant`):
// 1 CTA per row collapses hc=4 residual streams with pre_mix -> RMSNorm(eps=1e-20)
// and concurrently projects + Sinkhorn-20-normalizes the (2+hc)*hc HC mixes.

namespace {

__global__ void __launch_bounds__(256) hc4_sinkhorn_rmsnorm_kernel(
    int hc,
    int dim,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    const float* __restrict__ x,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ norm_w,
    const float* __restrict__ pre_mix,
    float* __restrict__ out
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x);
    const int wid = tx >> 5;
    const int lane = tx & 31;
    const int hc_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;
    const int out_stride = dim + mix_hc;

    const float* x_r = x + static_cast<size_t>(row) * hc_dim;
    const float* pm = pre_mix + static_cast<size_t>(row) * hc;
    float* o_r = out + static_cast<size_t>(row) * out_stride;

    __shared__ __align__(16) float s_red[8];
    __shared__ __align__(16) float s_red2[8];
    __shared__ __align__(16) float s_mixes[64];
    __shared__ __align__(16) float s_pm[8];
    if (tx < hc) s_pm[tx] = pm[tx];
    __syncthreads();

    // 1. Reduce sum-of-squares for flattened x_r[hc_dim] and compute collapsed RMS simultaneously
    float sq_hc = 0.0f;
    for (int i = tx; i < hc_dim; i += blockDim.x) {
        const float v = __ldg(&x_r[i]);
        sq_hc = fmaf(v, v, sq_hc);
    }
    float sq_col = 0.0f;
    for (int d = tx; d < dim; d += blockDim.x) {
        float col = 0.0f;
        for (int h = 0; h < hc; ++h) {
            col = fmaf(s_pm[h], __ldg(&x_r[static_cast<size_t>(h) * dim + d]), col);
        }
        o_r[d] = col;
        sq_col = fmaf(col, col, sq_col);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq_hc += __shfl_down_sync(0xFFFFFFFFu, sq_hc, off);
        sq_col += __shfl_down_sync(0xFFFFFFFFu, sq_col, off);
    }
    if (lane == 0) {
        s_red[wid] = sq_hc;
        s_red2[wid] = sq_col;
    }
    __syncthreads();
    if (wid == 0) {
        float vh = (lane < 8) ? s_red[lane] : 0.0f;
        float vc = (lane < 8) ? s_red2[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            vh += __shfl_down_sync(0xFFFFFFFFu, vh, off);
            vc += __shfl_down_sync(0xFFFFFFFFu, vc, off);
        }
        if (lane == 0) {
            s_red[0] = rsqrtf(vh / static_cast<float>(hc_dim) + norm_eps);
            s_red2[0] = rsqrtf(vc / static_cast<float>(dim) + norm_eps);
        }
    }
    __syncthreads();

    const float rsqrt_hc = s_red[0];
    const float inv_rms = s_red2[0];

    // 2. Apply RMSNorm(1e-20) to collapsed vector
    for (int d = tx; d < dim; d += blockDim.x) {
        o_r[d] = o_r[d] * inv_rms * __ldg(&norm_w[d]);
    }

    // 3. Project mixes across block warps (24 mix outputs for hc=4 -> 8 warps loop cleanly)
    for (int m = wid; m < mix_hc; m += 8) {
        const float* w_m = hc_fn + static_cast<size_t>(m) * hc_dim;
        float acc = 0.0f;
        for (int i = lane; i < hc_dim; i += 32) {
            acc = fmaf(__ldg(&x_r[i]), __ldg(&w_m[i]), acc);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) s_mixes[m] = acc * rsqrt_hc;
    }
    __syncthreads();

    // 4. Thread 0 runs exact Sinkhorn-20 on hc x hc matrix (hc=4 -> 16 elements in registers)
    if (tx == 0) {
        float* o_mix = o_r + dim;
        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];
        for (int j = 0; j < hc; ++j) {
            o_mix[j] = 1.0f / (1.0f + __expf(-(s_mixes[j] * s0 + hc_base[j]))) + hc_eps;
            o_mix[hc + j] = 2.0f / (1.0f + __expf(-(s_mixes[hc + j] * s1 + hc_base[hc + j])));
        }
        float comb[16];
        for (int j = 0; j < hc; ++j) {
            float rmax = -1e38f;
            for (int k = 0; k < hc; ++k) {
                const float v = s_mixes[2 * hc + j * hc + k] * s2 + hc_base[2 * hc + j * hc + k];
                comb[j * hc + k] = v;
                rmax = fmaxf(rmax, v);
            }
            float rsum = 0.0f;
            for (int k = 0; k < hc; ++k) {
                const float ev = __expf(comb[j * hc + k] - rmax);
                comb[j * hc + k] = ev;
                rsum += ev;
            }
            for (int k = 0; k < hc; ++k) {
                comb[j * hc + k] = comb[j * hc + k] / rsum + hc_eps;
            }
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
        for (int j = 0; j < hc * hc; ++j) {
            o_mix[2 * hc + j] = comb[j];
        }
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
    hc4_sinkhorn_rmsnorm_kernel<<<rows, 256, 0, stream>>>(
        hc, dim, sinkhorn_iters, norm_eps, hc_eps,
        x, hc_fn, hc_scale, hc_base, norm_w, pre_mix, out
    );
}
