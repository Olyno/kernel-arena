// SM121 Challenger (`short_conv_2d_u2`) for recurrence/short_conv:
// 2x temporal unrolling inside the 96-CTA (2 CTAs/SM exact) 2D float4 kernel:
// Overlaps two steps (t, t+1) to hide __expf latency inside SiLU and eliminate rolling register copies,
// with __ldg read-only caching and coalesced float4 global stores. Zero spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float sc_silu(float a) {
    return a / (1.0f + __expf(-a));
}

template <int TILE_T>
__global__ void __launch_bounds__(64) short_conv_2d_u2_kernel(
    int rows, int c4_cnt,
    const float4* __restrict__ x4,
    const float4* __restrict__ state4,
    const float4* __restrict__ conv_w,
    float4* __restrict__ out4
) {
    const int c4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const int t_start = static_cast<int>(blockIdx.y) * TILE_T;
    if (c4 >= c4_cnt || t_start >= rows) return;

    const int t_end = (t_start + TILE_T < rows) ? (t_start + TILE_T) : rows;
    const size_t base_c = static_cast<size_t>(c4) * 4u;

    const float4 w0 = __ldg(conv_w + base_c + 0u);
    const float4 w1 = __ldg(conv_w + base_c + 1u);
    const float4 w2 = __ldg(conv_w + base_c + 2u);
    const float4 w3 = __ldg(conv_w + base_c + 3u);

    auto load_prev = [&](int t_idx) -> float4 {
        if (t_idx < 0) {
            return __ldg(state4 + static_cast<size_t>(3 + t_idx) * c4_cnt + c4);
        }
        return __ldg(x4 + static_cast<size_t>(t_idx) * c4_cnt + c4);
    };

    float4 h0 = load_prev(t_start - 3);
    float4 h1 = load_prev(t_start - 2);
    float4 h2 = load_prev(t_start - 1);

    int t = t_start;
    for (; t + 1 < t_end; t += 2) {
        const float4 x0 = __ldg(x4 + static_cast<size_t>(t) * c4_cnt + c4);
        const float4 x1 = __ldg(x4 + static_cast<size_t>(t + 1) * c4_cnt + c4);

        const float a0 = fmaf(h0.x, w0.x, fmaf(h1.x, w0.y, fmaf(h2.x, w0.z, x0.x * w0.w)));
        const float a1 = fmaf(h0.y, w1.x, fmaf(h1.y, w1.y, fmaf(h2.y, w1.z, x0.y * w1.w)));
        const float a2 = fmaf(h0.z, w2.x, fmaf(h1.z, w2.y, fmaf(h2.z, w2.z, x0.z * w2.w)));
        const float a3 = fmaf(h0.w, w3.x, fmaf(h1.w, w3.y, fmaf(h2.w, w3.z, x0.w * w3.w)));

        const float b0 = fmaf(h1.x, w0.x, fmaf(h2.x, w0.y, fmaf(x0.x, w0.z, x1.x * w0.w)));
        const float b1 = fmaf(h1.y, w1.x, fmaf(h2.y, w1.y, fmaf(x0.y, w1.z, x1.y * w1.w)));
        const float b2 = fmaf(h1.z, w2.x, fmaf(h2.z, w2.y, fmaf(x0.z, w2.z, x1.z * w2.w)));
        const float b3 = fmaf(h1.w, w3.x, fmaf(h2.w, w3.y, fmaf(x0.w, w3.z, x1.w * w3.w)));

        out4[static_cast<size_t>(t) * c4_cnt + c4] =
            make_float4(sc_silu(a0), sc_silu(a1), sc_silu(a2), sc_silu(a3));
        out4[static_cast<size_t>(t + 1) * c4_cnt + c4] =
            make_float4(sc_silu(b0), sc_silu(b1), sc_silu(b2), sc_silu(b3));

        h0 = h2;
        h1 = x0;
        h2 = x1;
    }
    if (t < t_end) {
        const float4 xt = __ldg(x4 + static_cast<size_t>(t) * c4_cnt + c4);
        const float a0 = fmaf(h0.x, w0.x, fmaf(h1.x, w0.y, fmaf(h2.x, w0.z, xt.x * w0.w)));
        const float a1 = fmaf(h0.y, w1.x, fmaf(h1.y, w1.y, fmaf(h2.y, w1.z, xt.y * w1.w)));
        const float a2 = fmaf(h0.z, w2.x, fmaf(h1.z, w2.y, fmaf(h2.z, w2.z, xt.z * w2.w)));
        const float a3 = fmaf(h0.w, w3.x, fmaf(h1.w, w3.y, fmaf(h2.w, w3.z, xt.w * w3.w)));
        out4[static_cast<size_t>(t) * c4_cnt + c4] =
            make_float4(sc_silu(a0), sc_silu(a1), sc_silu(a2), sc_silu(a3));
    }
}

__global__ void __launch_bounds__(128) short_conv_fallback_kernel(
    int rows, int C,
    const float* __restrict__ x,
    const float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    float* __restrict__ out
) {
    const int c = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (c >= C) return;
    float h0 = conv_state[0 * C + c];
    float h1 = conv_state[1 * C + c];
    float h2 = conv_state[2 * C + c];
    const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c) * 4u);
    for (int t = 0; t < rows; ++t) {
        const float xt = x[static_cast<size_t>(t) * C + c];
        const float acc = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, xt * w.w)));
        out[static_cast<size_t>(t) * C + c] = sc_silu(acc);
        h0 = h1; h1 = h2; h2 = xt;
    }
}

}  // namespace

extern "C" void short_conv_cuda_launch(
    int rows, int C, const float* x, const float* conv_state, const float* conv_w, float* out, cudaStream_t stream
) {
    if (rows <= 0 || C <= 0) return;
    const bool vec4_ok =
        (C & 3) == 0 &&
        ((((uintptr_t)x | (uintptr_t)conv_state | (uintptr_t)conv_w | (uintptr_t)out) & 15u) == 0u);
    if (vec4_ok) {
        constexpr int kTileT = 11;
        const int c4_cnt = C >> 2;
        dim3 grid((c4_cnt + 63) / 64, (rows + kTileT - 1) / kTileT);
        short_conv_2d_u2_kernel<kTileT><<<grid, 64, 0, stream>>>(
            rows, c4_cnt,
            reinterpret_cast<const float4*>(x),
            reinterpret_cast<const float4*>(conv_state),
            reinterpret_cast<const float4*>(conv_w),
            reinterpret_cast<float4*>(out));
    } else {
        short_conv_fallback_kernel<<<(C + 127) / 128, 128, 0, stream>>>(
            rows, C, x, conv_state, conv_w, out);
    }
}
