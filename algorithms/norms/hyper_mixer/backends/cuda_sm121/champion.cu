#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ float g_hm_acc[8][32][32];
__device__ float g_hm_ss[8][32];
__device__ int g_hm_done = 0;

float* g_hm_normed_fb = nullptr;
size_t g_hm_normed_fb_cap = 0;

bool ensure_normed_fb(size_t elems) {
    if (elems <= g_hm_normed_fb_cap && g_hm_normed_fb != nullptr) return true;
    if (g_hm_normed_fb) cudaFree(g_hm_normed_fb);
    g_hm_normed_fb = nullptr;
    g_hm_normed_fb_cap = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_hm_normed_fb), elems * sizeof(float)) != cudaSuccess) return false;
    g_hm_normed_fb_cap = elems;
    return true;
}

template <int SK_MAX>
__global__ void __launch_bounds__(256, 3) hyper_mixer_fp32_fused_atomic_kernel(
    int rows, int hc, int hidden_size, int low_rank, int sk_per_s,
    float eps, float silu_scale,
    const float* __restrict__ hidden,
    const float* __restrict__ norm_w,
    const float* __restrict__ down_w,
    float* __restrict__ out
) {
    const int cta = static_cast<int>(blockIdx.x);
    const int total_ctas = static_cast<int>(gridDim.x);
    const int s = cta / sk_per_s;
    const int sk_idx = cta - s * sk_per_s;
    const int tx = static_cast<int>(threadIdx.x);

    const int cols = hc * hidden_size;
    const int tiles_per_s = hidden_size >> 4;
    const int t_start = (tiles_per_s * sk_idx) / sk_per_s;
    const int t_end = (tiles_per_s * (sk_idx + 1)) / sk_per_s;
    const int n_tiles = t_end - t_start;

    __shared__ __align__(16) float sA[2][16][36];
    __shared__ __align__(16) float sB[2][16][36];
    __shared__ float sh_rinv[8][32];
    __shared__ int sh_is_last;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    float ss_acc = 0.0f;

    const float* __restrict__ norm_w_s = norm_w + static_cast<size_t>(s) * hidden_size;
    const int ty = tx >> 4;
    const int nx = tx & 15;

    const bool is_a_loader = (tx < 128);
    const int lidx = tx & 127;
    const int lr = lidx >> 2;
    const int lc4 = (lidx & 3) << 2;
    const size_t h_ptr_off = (static_cast<size_t>(lr) * hc + s) * hidden_size + lc4;
    const size_t w_ptr_off = static_cast<size_t>(lr) * cols + static_cast<size_t>(s) * hidden_size + lc4;

    auto load_gmem = [&](int t) -> float4 {
        const int col_in_s = t << 4;
        if (is_a_loader) {
            if (lr < rows) {
                const float4 hv = __ldg(reinterpret_cast<const float4*>(hidden + h_ptr_off + col_in_s));
                ss_acc = fmaf(hv.x, hv.x, ss_acc);
                ss_acc = fmaf(hv.y, hv.y, ss_acc);
                ss_acc = fmaf(hv.z, hv.z, ss_acc);
                ss_acc = fmaf(hv.w, hv.w, ss_acc);
                const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w_s + lc4 + col_in_s));
                return make_float4(hv.x * (1.0f + nw.x), hv.y * (1.0f + nw.y), hv.z * (1.0f + nw.z), hv.w * (1.0f + nw.w));
            }
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return (lr < low_rank)
            ? __ldg(reinterpret_cast<const float4*>(down_w + w_ptr_off + col_in_s))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };

    auto store_smem = [&](int buf, const float4& v) {
        if (is_a_loader) {
            sA[buf][lc4 + 0][lr] = v.x;
            sA[buf][lc4 + 1][lr] = v.y;
            sA[buf][lc4 + 2][lr] = v.z;
            sA[buf][lc4 + 3][lr] = v.w;
        } else {
            sB[buf][lc4 + 0][lr] = v.x;
            sB[buf][lc4 + 1][lr] = v.y;
            sB[buf][lc4 + 2][lr] = v.z;
            sB[buf][lc4 + 3][lr] = v.w;
        }
    };

    float4 next_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (n_tiles > 0) {
        store_smem(0, load_gmem(t_start));
        __syncthreads();
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int cur = it & 1;
        const bool has_next = (it + 1 < n_tiles);
        if (has_next) next_v = load_gmem(t_start + it + 1);

#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float2 a2 = *reinterpret_cast<const float2*>(&sA[cur][k][ty * 2]);
            const float2 b2 = *reinterpret_cast<const float2*>(&sB[cur][k][nx * 2]);
            c00 = fmaf(a2.x, b2.x, c00);
            c01 = fmaf(a2.x, b2.y, c01);
            c10 = fmaf(a2.y, b2.x, c10);
            c11 = fmaf(a2.y, b2.y, c11);
        }

        if (has_next) {
            store_smem(cur ^ 1, next_v);
            __syncthreads();
        }
    }

    if (is_a_loader) {
        float sv = ss_acc;
        sv += __shfl_xor_sync(0xffffffffu, sv, 1);
        sv += __shfl_xor_sync(0xffffffffu, sv, 2);
        if ((lidx & 3) == 0 && lr < rows) {
            atomicAdd(&g_hm_ss[s][lr], sv);
        }
    }

    const int r0 = ty * 2;
    const int n0 = nx * 2;
    if (r0 < rows && n0 < low_rank) {
        atomicAdd(&g_hm_acc[s][r0][n0], c00);
        if (n0 + 1 < low_rank) atomicAdd(&g_hm_acc[s][r0][n0 + 1], c01);
        if (r0 + 1 < rows) {
            atomicAdd(&g_hm_acc[s][r0 + 1][n0], c10);
            if (n0 + 1 < low_rank) atomicAdd(&g_hm_acc[s][r0 + 1][n0 + 1], c11);
        }
    }

    __syncthreads();
    __threadfence();
    if (tx == 0) {
        const int done = atomicAdd(&g_hm_done, 1) + 1;
        sh_is_last = (done == total_ctas) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tx == 0) g_hm_done = 0;
    const int n_ss = hc * rows;
    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    for (int idx = tx; idx < n_ss; idx += 256) {
        const int si = idx / rows;
        const int r = idx - si * rows;
        const float ss = g_hm_ss[si][r];
        g_hm_ss[si][r] = 0.0f;
        sh_rinv[si][r] = rsqrtf(ss * inv_h + eps);
    }
    __syncthreads();

    const int n_out = rows * low_rank;
    for (int idx = tx; idx < n_out; idx += 256) {
        const int r = idx / low_rank;
        const int o = idx - r * low_rank;
        float acc = 0.0f;
        for (int si = 0; si < hc; ++si) {
            const float val = g_hm_acc[si][r][o];
            g_hm_acc[si][r][o] = 0.0f;
            acc = fmaf(val, sh_rinv[si][r], acc);
        }
        const float v = acc * silu_scale;
        out[idx] = v / (1.0f + __expf(-v));
    }
}

__global__ void __launch_bounds__(256, 2) hyper_mixer_norm_stage_fb(
    int rows, int hc, int hidden_size, float eps,
    const float* __restrict__ hidden, const float* __restrict__ norm_w, float* __restrict__ normed
) {
    __shared__ float s_warp[8];
    const int row = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.x);
    if (row >= rows || s >= hc) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const size_t soff = static_cast<size_t>(s) * hidden_size;
    const size_t row_off = (static_cast<size_t>(row) * hc + s) * hidden_size;
    const float* hr = hidden + row_off;
    const float* wr = norm_w + soff;
    float* yr = normed + row_off;
    float ss = 0.0f;
    for (int c = tid; c < hidden_size; c += 256) {
        const float v = hr[c];
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        s_warp[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float rinv = s_warp[0];
    for (int c = tid; c < hidden_size; c += 256) yr[c] = hr[c] * rinv * (1.0f + wr[c]);
}

__global__ void __launch_bounds__(256, 2) hyper_mixer_down_silu_fb(
    int rows, int cols, int low_rank, float silu_scale,
    const float* __restrict__ normed, const float* __restrict__ down_w, float* __restrict__ out
) {
    const int row = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows || o >= low_rank) return;
    float acc = 0.0f;
    for (int k = lane; k < cols; k += 32) {
        acc = fmaf(normed[static_cast<size_t>(row) * cols + k], down_w[static_cast<size_t>(o) * cols + k], acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const float v = acc * silu_scale;
        out[static_cast<size_t>(row) * low_rank + o] = v / (1.0f + __expf(-v));
    }
}

#include "hyper_inject_residual_norm.cuh"

}  // namespace

extern "C" void hyper_mixer_cuda_launch(
    int rows, int hc, int hidden_size, int low_rank, float eps,
    const float* hidden, const float* norm_w, const float* down_w, float* out, cudaStream_t stream
) {
    if (rows <= 0 || hc <= 0 || hidden_size <= 0 || low_rank <= 0) return;

    const bool fp32_ok =
        rows <= 32 && low_rank <= 32 && hc <= 8 && (hidden_size & 15) == 0 &&
        ((((uintptr_t)hidden | (uintptr_t)norm_w | (uintptr_t)down_w) & 15u) == 0u);

    if (fp32_ok) {
        const int tiles_per_s = hidden_size >> 4;
        const int sk_per_s = (tiles_per_s >= 24) ? 24 : ((tiles_per_s > 0) ? tiles_per_s : 1);
        const int total_ctas = hc * sk_per_s;
        hyper_mixer_fp32_fused_atomic_kernel<24><<<total_ctas, 256, 0, stream>>>(
            rows, hc, hidden_size, low_rank, sk_per_s, eps, 1.0f / static_cast<float>(hc),
            hidden, norm_w, down_w, out);
        return;
    }

    const size_t elems = static_cast<size_t>(rows) * hc * hidden_size;
    if (!ensure_normed_fb(elems)) return;
    hyper_mixer_norm_stage_fb<<<dim3(hc, rows), 256, 0, stream>>>(
        rows, hc, hidden_size, eps, hidden, norm_w, g_hm_normed_fb);
    hyper_mixer_down_silu_fb<<<dim3((low_rank + 7) / 8, rows), 256, 0, stream>>>(
        rows, hc * hidden_size, low_rank, 1.0f / static_cast<float>(hc),
        g_hm_normed_fb, down_w, out);
}

extern "C" void hyper_inject_residual_norm_cuda_launch(
    int rows, int hc, int H, float eps, int unit_offset, int apply_sigmoid,
    const float* hidden, const float* block_out, const float* inject_w,
    const float* mix_w, const float* norm_w, float* hidden_out, float* norm_out,
    cudaStream_t stream
) {
    if (rows <= 0 || hc <= 0 || H <= 0) return;

    const uintptr_t align_bits =
        (uintptr_t)hidden | (uintptr_t)block_out | (uintptr_t)hidden_out | (uintptr_t)norm_out |
        (norm_w ? (uintptr_t)norm_w : 0u);
    if ((align_bits & 15u) == 0u && (H & 3) == 0 && hc <= 8 && H <= 8192) {
        const int n4 = H >> 2;
        int threads = n4 >= 256 ? 256 : ((n4 + 31) & ~31);
        if (threads < 32) threads = 32;
        hyper_inject_residual_norm_f4_kernel<<<rows, threads, H * 4, stream>>>(
            rows, hc, H, unit_offset, apply_sigmoid, eps,
            hidden, block_out, inject_w, mix_w, norm_w, hidden_out, norm_out);
        return;
    }

    int threads = H >= 256 ? 256 : ((H + 31) & ~31);
    if (threads < 32) threads = 32;
    hyper_inject_residual_norm_gen_kernel<<<rows, threads, 0, stream>>>(
        rows, hc, H, unit_offset, apply_sigmoid, eps,
        hidden, block_out, inject_w, mix_w, norm_w, hidden_out, norm_out);
}
