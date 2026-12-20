// sm_121a adaptive early-exit / layer-skip router gate and scatter-add kernels.
// Zero global atomics and zero PTX register spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define ALG_MAX_BATCH 256

namespace {

__device__ __forceinline__ double alg_warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long b = __double_as_longlong(v);
        b = __shfl_down_sync(0xffffffffu, b, off);
        v += __longlong_as_double(b);
    }
    return v;
}

__global__ void __launch_bounds__(256) adaptive_layer_score_kernel(
    int B, int H, float exit_thresh, float gate_bias,
    const float* __restrict__ h,
    const float* __restrict__ gate_w,
    float* __restrict__ out_conf,
    int32_t* __restrict__ out_keep
) {
    __shared__ double s_red[8];
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* hr = h + static_cast<size_t>(b) * H;
    double acc = 0.0;
    for (int d = tid; d < H; d += 256) {
        acc += static_cast<double>(__ldg(hr + d)) * static_cast<double>(__ldg(gate_w + d));
    }
    acc = alg_warp_sum_d(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += s_red[w];
        const float logit = static_cast<float>(total + static_cast<double>(gate_bias));
        const float c = static_cast<float>(1.0 / (1.0 + exp(-static_cast<double>(logit))));
        out_conf[b] = c;
        out_keep[b] = (c < exit_thresh) ? 1 : 0;
    }
}

__global__ void __launch_bounds__(32) adaptive_layer_select_kernel(
    int B, int K_cap,
    const float* __restrict__ out_conf,
    const int32_t* __restrict__ out_keep,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    __shared__ uint8_t s_chosen[ALG_MAX_BATCH];
    int n_elig = 0;
    for (int b = 0; b < B; ++b) {
        s_chosen[b] = 0u;
        if (out_keep[b]) ++n_elig;
    }
    if (n_elig <= K_cap) {
        for (int b = 0; b < B; ++b) {
            if (out_keep[b]) s_chosen[b] = 1u;
        }
    } else {
        for (int t = 0; t < K_cap; ++t) {
            float best_c = 2.0f;
            int pick = -1;
            for (int b = 0; b < B; ++b) {
                if (!out_keep[b] || s_chosen[b]) continue;
                const float c = out_conf[b];
                if (pick < 0 || c < best_c) {
                    best_c = c;
                    pick = b;
                }
            }
            if (pick >= 0) s_chosen[pick] = 1u;
        }
    }
    int pos = 0;
    for (int b = 0; b < B; ++b) {
        if (!s_chosen[b]) continue;
        if (out_indices) out_indices[pos] = static_cast<int32_t>(b);
        ++pos;
    }
    for (int k = pos; k < K_cap; ++k) {
        if (out_indices) out_indices[k] = -1;
    }
    *out_count = static_cast<int32_t>(pos);
}

__global__ void __launch_bounds__(256) adaptive_layer_gather_kernel(
    int H, int K_cap,
    const int32_t* __restrict__ out_indices,
    const int32_t* __restrict__ out_count,
    const float* __restrict__ h,
    float* __restrict__ out_active
) {
    const int k = static_cast<int>(blockIdx.x);
    if (k >= K_cap || k >= *out_count) return;
    const int idx = out_indices[k];
    if (idx < 0) return;
    const float* src = h + static_cast<size_t>(idx) * H;
    float* dst = out_active + static_cast<size_t>(k) * H;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += 256) {
        dst[d] = __ldg(src + d);
    }
}

__global__ void __launch_bounds__(256) adaptive_layer_scatter_kernel(
    int count, int H, float alpha,
    const int32_t* __restrict__ indices,
    const float* __restrict__ sub_out,
    float* __restrict__ h
) {
    const int k = static_cast<int>(blockIdx.x);
    if (k >= count) return;
    const int idx = __ldg(indices + k);
    if (idx < 0) return;
    const float* sr = sub_out + static_cast<size_t>(k) * H;
    float* hr = h + static_cast<size_t>(idx) * H;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += 256) {
        hr[d] = fmaf(alpha, __ldg(sr + d), hr[d]);
    }
}

}  // namespace

extern "C" void adaptive_layer_gate_cuda_launch(
    int B, int H, int K_cap,
    float exit_thresh, float gate_bias,
    const float* h, const float* gate_w,
    float* out_conf, int32_t* out_keep,
    int32_t* out_indices, int32_t* out_count,
    float* out_active,
    cudaStream_t stream
) {
    if (B <= 0 || B > ALG_MAX_BATCH || H <= 0 || K_cap < 0) return;
    if (!h || !gate_w || !out_conf || !out_keep || !out_count) return;
    adaptive_layer_score_kernel<<<B, 256, 0, stream>>>(
        B, H, exit_thresh, gate_bias, h, gate_w, out_conf, out_keep);
    adaptive_layer_select_kernel<<<1, 32, 0, stream>>>(
        B, K_cap, out_conf, out_keep, out_indices, out_count);
    if (K_cap > 0 && out_indices && out_active) {
        adaptive_layer_gather_kernel<<<K_cap, 256, 0, stream>>>(
            H, K_cap, out_indices, out_count, h, out_active);
    }
}

extern "C" void adaptive_layer_scatter_cuda_launch(
    int count, int H, float alpha,
    const int32_t* indices, const float* sub_out, float* h,
    cudaStream_t stream
) {
    if (count <= 0 || H <= 0 || !indices || !sub_out || !h) return;
    adaptive_layer_scatter_kernel<<<count, 256, 0, stream>>>(
        count, H, alpha, indices, sub_out, h);
}
