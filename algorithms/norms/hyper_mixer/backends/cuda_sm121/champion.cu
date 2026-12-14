// SM121 Hyper-Mixer Challenger (`hyper_fp32_2k_db`):
// Double-buffered SMEM + sk_per_s=32 (128 CTAs = all fit in 1 single wave @ 4 CTAs/SM max capacity,
// exact power-of-two 4 tiles/CTA with zero integer divisions) overlapping next __ldg load
// with pure-FP32 2x2 micro-tile compute (1 barrier/tile) + parallel 32-CTA coalesced reduction.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

float* g_hm_part = nullptr;
size_t g_hm_part_cap = 0;
float* g_hm_ss = nullptr;
size_t g_hm_ss_cap = 0;

float* g_hm_normed_fb = nullptr;
size_t g_hm_normed_fb_cap = 0;

bool ensure_fp32_buffers(int total_ctas) {
    const size_t part_elems = static_cast<size_t>(total_ctas) * 1024u;
    if (part_elems > g_hm_part_cap || g_hm_part == nullptr) {
        if (g_hm_part) cudaFree(g_hm_part);
        g_hm_part = nullptr;
        g_hm_part_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_hm_part), part_elems * sizeof(float)) != cudaSuccess) return false;
        g_hm_part_cap = part_elems;
    }
    const size_t ss_elems = static_cast<size_t>(total_ctas) * 32u;
    if (ss_elems > g_hm_ss_cap || g_hm_ss == nullptr) {
        if (g_hm_ss) cudaFree(g_hm_ss);
        g_hm_ss = nullptr;
        g_hm_ss_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_hm_ss), ss_elems * sizeof(float)) != cudaSuccess) return false;
        g_hm_ss_cap = ss_elems;
    }
    return true;
}

bool ensure_normed_fb(size_t elems) {
    if (elems <= g_hm_normed_fb_cap && g_hm_normed_fb != nullptr) return true;
    if (g_hm_normed_fb) cudaFree(g_hm_normed_fb);
    g_hm_normed_fb = nullptr;
    g_hm_normed_fb_cap = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_hm_normed_fb), elems * sizeof(float)) != cudaSuccess) return false;
    g_hm_normed_fb_cap = elems;
    return true;
}

__global__ void __launch_bounds__(256, 3) hyper_mixer_fp32_split_db_kernel(
    int rows, int hc, int hidden_size, int low_rank, int sk_per_s,
    const float* __restrict__ hidden,
    const float* __restrict__ norm_w,
    const float* __restrict__ down_w,
    float* __restrict__ part_buf,
    float* __restrict__ ss_buf
) {
    const int cta = static_cast<int>(blockIdx.x);
    const int s = cta / sk_per_s;
    const int sk_idx = cta - s * sk_per_s;
    const int tx = static_cast<int>(threadIdx.x);

    const int cols = hc * hidden_size;
    const int tiles_per_s = hidden_size >> 4;  // BK = 16
    const int t_start = (tiles_per_s * sk_idx) / sk_per_s;
    const int t_end = (tiles_per_s * (sk_idx + 1)) / sk_per_s;
    const int n_tiles = t_end - t_start;

    // 18432 B SMEM -> fits 4-5 CTAs/SM on SM121.
    __shared__ __align__(16) float sA[2][16][36];
    __shared__ __align__(16) float sB[2][16][36];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    float ss_acc = 0.0f;

    const float* __restrict__ norm_w_s = norm_w + static_cast<size_t>(s) * hidden_size;
    const int ty = tx >> 4;   // 0..15 -> M rows (2*ty, 2*ty+1)
    const int nx = tx & 15;   // 0..15 -> N cols (2*nx, 2*nx+1)

    const bool is_a_loader = (tx < 128);
    const int lidx = tx & 127;
    const int lr = lidx >> 2;         // 0..31
    const int lc4 = (lidx & 3) << 2;  // 0, 4, 8, 12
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
            ss_buf[static_cast<size_t>(cta) * 32u + lr] = sv;
        }
    }

    float* my_part = part_buf + static_cast<size_t>(cta) * 1024u;
    *reinterpret_cast<float2*>(&my_part[(ty * 2) * 32 + nx * 2]) = make_float2(c00, c01);
    *reinterpret_cast<float2*>(&my_part[(ty * 2 + 1) * 32 + nx * 2]) = make_float2(c10, c11);
}

__global__ void __launch_bounds__(256) hyper_mixer_fp32_reduce_kernel(
    int hc, int hidden_size, int low_rank, int sk_per_s, float eps, float silu_scale,
    const float* __restrict__ part_buf,
    const float* __restrict__ ss_buf,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;

    __shared__ float sh_rinv[8];
    __shared__ float sh_col[8][32];

    if (warp < hc) {
        float tot = 0.0f;
        const int base_cta = warp * sk_per_s;
        for (int k = lane; k < sk_per_s; k += 32) {
            tot += ss_buf[static_cast<size_t>(base_cta + k) * 32u + r];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) {
            sh_rinv[warp] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    float acc = 0.0f;
    if (lane < low_rank) {
        for (int si = 0; si < hc; ++si) {
            float sub_acc = 0.0f;
            const int base_cta = si * sk_per_s;
            for (int k = warp; k < sk_per_s; k += 8) {
                sub_acc += part_buf[static_cast<size_t>(base_cta + k) * 1024u + r * 32 + lane];
            }
            acc = fmaf(sub_acc, sh_rinv[si], acc);
        }
    }
    sh_col[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && lane < low_rank) {
        float sum = sh_col[0][lane] + sh_col[1][lane] + sh_col[2][lane] + sh_col[3][lane]
                  + sh_col[4][lane] + sh_col[5][lane] + sh_col[6][lane] + sh_col[7][lane];
        const float v = sum * silu_scale;
        out[static_cast<size_t>(r) * low_rank + lane] = v / (1.0f + __expf(-v));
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
        if (ensure_fp32_buffers(total_ctas)) {
            hyper_mixer_fp32_split_db_kernel<<<total_ctas, 256, 0, stream>>>(
                rows, hc, hidden_size, low_rank, sk_per_s, hidden, norm_w, down_w, g_hm_part, g_hm_ss);
            hyper_mixer_fp32_reduce_kernel<<<rows, 256, 0, stream>>>(
                hc, hidden_size, low_rank, sk_per_s, eps, 1.0f / static_cast<float>(hc),
                g_hm_part, g_hm_ss, out);
            return;
        }
    }

    const size_t elems = static_cast<size_t>(rows) * hc * hidden_size;
    if (!ensure_normed_fb(elems)) return;
    hyper_mixer_norm_stage_fb<<<dim3(hc, rows), 256, 0, stream>>>(
        rows, hc, hidden_size, eps, hidden, norm_w, g_hm_normed_fb);
    hyper_mixer_down_silu_fb<<<dim3((low_rank + 7) / 8, rows), 256, 0, stream>>>(
        rows, hc * hidden_size, low_rank, 1.0f / static_cast<float>(hc),
        g_hm_normed_fb, down_w, out);
}
