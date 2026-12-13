#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Hyper-Mixer Challenger (`hyper_decoupled_ax_reuse`):
// Normalizes each stream cooperatively into a cached activation buffer (single pass over
// hidden + norm_w via float4 vectorized loads), then executes decoupled coalesced float4
// tiled reduction over all low_rank rows without re-reading or re-normalizing input streams.

namespace {

__global__ void __launch_bounds__(256, 2) hyper_mixer_norm_stage_kernel(
    int rows, int hc, int hidden_size, float eps,
    const float* __restrict__ hidden,
    const float* __restrict__ norm_w,
    float* __restrict__ normed
) {
    __shared__ float s_warp[8];
    const int row = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.x);
    if (row >= rows || s >= hc) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t soff = static_cast<size_t>(s) * hidden_size;
    const size_t row_off = (static_cast<size_t>(row) * hc + s) * hidden_size;
    const float* hr = hidden + row_off;
    const float* wr = norm_w + soff;
    float* yr = normed + row_off;

    float ss = 0.0f;
    if ((hidden_size & 3) == 0 && ((((uintptr_t)hr | (uintptr_t)wr | (uintptr_t)yr) & 15u) == 0u)) {
        const int n4 = hidden_size >> 2;
        const float4* hr4 = reinterpret_cast<const float4*>(hr);
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        float4* yr4 = reinterpret_cast<float4*>(yr);
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = hr4[i];
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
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
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = hr4[i];
            const float4 g = wr4[i];
            yr4[i] = make_float4(
                v.x * rinv * (1.0f + g.x),
                v.y * rinv * (1.0f + g.y),
                v.z * rinv * (1.0f + g.z),
                v.w * rinv * (1.0f + g.w));
        }
        return;
    }

    for (int c = tid; c < hidden_size; c += blockDim.x) {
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
    for (int c = tid; c < hidden_size; c += blockDim.x) {
        yr[c] = hr[c] * rinv * (1.0f + wr[c]);
    }
}

__global__ void __launch_bounds__(256, 2) hyper_mixer_down_silu_kernel(
    int rows, int cols, int low_rank, float silu_scale,
    const float* __restrict__ normed,
    const float* __restrict__ down_w,
    float* __restrict__ out
) {
    // 8 warps per block, 1 warp computes 1 output channel across K with SMEM activation reuse
    // across 8 outputs per block while K chunks stay resident in L1/SMEM.
    const int row = static_cast<int>(blockIdx.y);
    const int o_base = static_cast<int>(blockIdx.x) * 8;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int o = o_base + warp;
    if (row >= rows) return;

    constexpr int CHUNK_F = 1024;
    __shared__ __align__(16) float s_ax[CHUNK_F];

    const float* x_row = normed + static_cast<size_t>(row) * cols;
    const bool valid_o = (o < low_rank);
    const float* w_row = valid_o ? (down_w + static_cast<size_t>(o) * cols) : nullptr;
    const bool aligned4 = ((cols & 3) == 0) && ((((uintptr_t)x_row | (uintptr_t)w_row) & 15u) == 0u);

    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += CHUNK_F) {
        const int ck = ((k0 + CHUNK_F) <= cols) ? CHUNK_F : (cols - k0);
        if ((ck & 3) == 0 && ((((uintptr_t)(x_row + k0)) & 15u) == 0u)) {
            const int ck4 = ck >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(x_row + k0);
            float4* dst4 = reinterpret_cast<float4*>(s_ax);
            for (int i = tx; i < ck4; i += 256) {
                dst4[i] = src4[i];
            }
        } else {
            for (int i = tx; i < ck; i += 256) {
                s_ax[i] = x_row[k0 + i];
            }
        }
        __syncthreads();

        if (valid_o) {
            if (aligned4 && (ck & 3) == 0) {
                const int ck4 = ck >> 2;
                const float4* sax4 = reinterpret_cast<const float4*>(s_ax);
                const float4* wr4 = reinterpret_cast<const float4*>(w_row + k0);
                for (int i = lane; i < ck4; i += 32) {
                    const float4 a4 = sax4[i];
                    const float4 w4 = __ldg(&wr4[i]);
                    acc = fmaf(a4.x, w4.x, acc);
                    acc = fmaf(a4.y, w4.y, acc);
                    acc = fmaf(a4.z, w4.z, acc);
                    acc = fmaf(a4.w, w4.w, acc);
                }
            } else {
                for (int i = lane; i < ck; i += 32) {
                    acc = fmaf(s_ax[i], w_row[k0 + i], acc);
                }
            }
        }
        __syncthreads();
    }

    if (valid_o) {
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            const float v = acc * silu_scale;
            out[static_cast<size_t>(row) * low_rank + o] = v / (1.0f + __expf(-v));
        }
    }
}

float* g_hm_normed = nullptr;
size_t g_hm_normed_cap = 0;

bool ensure_normed(size_t elems) {
    if (elems <= g_hm_normed_cap && g_hm_normed != nullptr) return true;
    if (g_hm_normed) cudaFree(g_hm_normed);
    g_hm_normed = nullptr;
    g_hm_normed_cap = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_hm_normed), elems * sizeof(float)) != cudaSuccess) return false;
    g_hm_normed_cap = elems;
    return true;
}

}  // namespace

extern "C" void hyper_mixer_cuda_launch(
    int rows, int hc, int hidden_size, int low_rank, float eps,
    const float* hidden, const float* norm_w, const float* down_w, float* out, cudaStream_t stream
) {
    if (rows <= 0 || hc <= 0 || hidden_size <= 0 || low_rank <= 0) return;
    const size_t elems = static_cast<size_t>(rows) * hc * hidden_size;
    if (!ensure_normed(elems)) return;

    dim3 ngrid(static_cast<unsigned>(hc), static_cast<unsigned>(rows));
    hyper_mixer_norm_stage_kernel<<<ngrid, 256, 0, stream>>>(
        rows, hc, hidden_size, eps, hidden, norm_w, g_hm_normed);

    dim3 dgrid(static_cast<unsigned>((low_rank + 7) / 8), static_cast<unsigned>(rows));
    hyper_mixer_down_silu_kernel<<<dgrid, 256, 0, stream>>>(
        rows, hc * hidden_size, low_rank, 1.0f / static_cast<float>(hc),
        g_hm_normed, down_w, out);
}
