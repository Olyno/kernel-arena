// SM121 Challenger (`rmsnorm_rope_3warp_43cta`) for norms/rmsnorm_rope:
// 3 warps/CTA (96 threads -> 43 CTAs on B*H=128 = 1 wave across 43 SMs vs 32 SMs). Zero spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__global__ void __launch_bounds__(96, 6) rmsnorm_rope_3warp_d128_kernel(
    int total_bh, int H, int rope_dim, float eps,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ out
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int bh = static_cast<int>(blockIdx.x) * 3 + warp_in_blk;
    if (bh >= total_bh) return;

    const int b = bh / H;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(bh) * 128u);
    const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
    float4* __restrict__ o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(bh) * 128u);

    const float4 xv = __ldg(x4 + lane);
    const float4 wv = __ldg(w4 + lane);

    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv_rms = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));

    const float xn0 = xv.x * inv_rms * wv.x;
    const float xn1 = xv.y * inv_rms * wv.y;
    const float xn2 = xv.z * inv_rms * wv.z;
    const float xn3 = xv.w * inv_rms * wv.w;

    const int d0 = lane * 4;
    if (d0 + 3 < rope_dim) {
        const int pair_base = lane * 2;
        const int half_rope = rope_dim >> 1;
        const size_t tab_off = static_cast<size_t>(b) * half_rope + pair_base;
        const float2 cv = __ldg(reinterpret_cast<const float2*>(cos_tab + tab_off));
        const float2 sv = __ldg(reinterpret_cast<const float2*>(sin_tab + tab_off));
        o4[lane] = make_float4(
            xn0 * cv.x - xn1 * sv.x,
            xn0 * sv.x + xn1 * cv.x,
            xn2 * cv.y - xn3 * sv.y,
            xn2 * sv.y + xn3 * cv.y);
    } else if (d0 >= rope_dim) {
        o4[lane] = make_float4(xn0, xn1, xn2, xn3);
    } else {
        const int half_rope = rope_dim >> 1;
        const float* c_ptr = cos_tab + static_cast<size_t>(b) * half_rope;
        const float* s_ptr = sin_tab + static_cast<size_t>(b) * half_rope;
        float r0 = xn0, r1 = xn1, r2 = xn2, r3 = xn3;
        if (d0 + 1 < rope_dim) {
            const float cv = __ldg(&c_ptr[d0 >> 1]), sv = __ldg(&s_ptr[d0 >> 1]);
            r0 = xn0 * cv - xn1 * sv;
            r1 = xn0 * sv + xn1 * cv;
        }
        if (d0 + 3 < rope_dim) {
            const float cv = __ldg(&c_ptr[(d0 + 2) >> 1]), sv = __ldg(&s_ptr[(d0 + 2) >> 1]);
            r2 = xn2 * cv - xn3 * sv;
            r3 = xn2 * sv + xn3 * cv;
        }
        o4[lane] = make_float4(r0, r1, r2, r3);
    }
}

__global__ void __launch_bounds__(128) rmsnorm_rope_fb_kernel(
    int B, int H, int D, int rope_dim, float eps,
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H;
    if (b >= B) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int base = bh * D;
    const int half_rope = rope_dim >> 1;
    const int vpl = (D + 31) >> 5;
    float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sq = 0.0f;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) { const float v = x[base + d]; xv[i] = v; sq += v * v; }
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv_rms = rsqrtf(sq / static_cast<float>(D) + eps);
    const float* c_ptr = cos_tab + static_cast<size_t>(b) * half_rope;
    const float* s_ptr = sin_tab + static_cast<size_t>(b) * half_rope;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d >= D) continue;
        const float xn = xv[i] * inv_rms * weight[d];
        if (d < rope_dim) {
            const float partner = __shfl_xor_sync(0xffffffffu, xn, 1);
            const float c = c_ptr[d >> 1], s = s_ptr[d >> 1];
            out[base + d] = ((d & 1) == 0) ? (xn * c - partner * s) : (partner * s + xn * c);
        } else {
            out[base + d] = xn;
        }
    }
}

}  // namespace

extern "C" void rmsnorm_rope_cuda_launch(
    int B, int H, int D, int rope_dim, float eps,
    const float* x, const float* weight, const float* cos_tab, const float* sin_tab,
    float* out, cudaStream_t stream
) {
    const int total_bh = B * H;
    if (D == 128 && (rope_dim & 1) == 0 && ((((uintptr_t)x | (uintptr_t)weight | (uintptr_t)out) & 15u) == 0u)) {
        rmsnorm_rope_3warp_d128_kernel<<<(total_bh + 2) / 3, 96, 0, stream>>>(
            total_bh, H, rope_dim, eps, x, weight, cos_tab, sin_tab, out);
    } else {
        rmsnorm_rope_fb_kernel<<<total_bh, 32, 0, stream>>>(
            B, H, D, rope_dim, eps, x, weight, cos_tab, sin_tab, out);
    }
}
