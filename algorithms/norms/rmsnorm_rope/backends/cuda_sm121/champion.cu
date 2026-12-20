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

// Fused QK-Norm + Partial/Full interleaved RoPE (rope_dim == 0 -> NoPE) + KV-cache
// scatter write. Geometry-generic rows: query [B, H_q, D], key/value [B, H_kv, D];
// caches are row-major [slots, H_kv, D] written at slot_pos[b], wrapped modulo
// ring_window when ring_window > 0. weight_q / weight_k == NULL -> weightless norm;
// qk_scale multiplies normalized Q/K rows. Value rows are pure scatter copies.
__global__ void __launch_bounds__(96, 6) rmsnorm_rope_kv_write_d128_kernel(
    int total_rows, int n_q, int n_qk, int H_q, int H_kv, int rope_dim, int ring_window,
    float eps, float qk_scale,
    const int* __restrict__ slot_pos,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ weight_q, const float* __restrict__ weight_k,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    float* __restrict__ q_out, float* __restrict__ k_cache, float* __restrict__ v_cache
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t = static_cast<int>(blockIdx.x) * 3 + warp_in_blk;
    if (t >= total_rows) return;

    if (t >= n_qk) {
        const int tv = t - n_qk;
        const int b = tv / H_kv;
        const int h = tv - b * H_kv;
        const int pos = __ldg(&slot_pos[b]);
        const int slot = ring_window > 0 ? pos % ring_window : pos;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(v + static_cast<size_t>(tv) * 128u);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(
            v_cache + (static_cast<size_t>(slot) * H_kv + h) * 128u);
        d4[lane] = __ldg(s4 + lane);
        return;
    }

    const bool is_q = t < n_q;
    const int bh = is_q ? t : t - n_q;
    const int H = is_q ? H_q : H_kv;
    const int b = bh / H;
    const int h = bh - b * H;
    const float* __restrict__ src = is_q ? q : k;
    const float* __restrict__ w = is_q ? weight_q : weight_k;
    float* dst;
    size_t dst_row;
    if (is_q) {
        dst = q_out;
        dst_row = static_cast<size_t>(bh) * 128u;
    } else {
        const int pos = __ldg(&slot_pos[b]);
        const int slot = ring_window > 0 ? pos % ring_window : pos;
        dst = k_cache;
        dst_row = (static_cast<size_t>(slot) * H_kv + h) * 128u;
    }

    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(bh) * 128u);
    float4* __restrict__ o4 = reinterpret_cast<float4*>(dst + dst_row);
    const float4 xv = __ldg(x4 + lane);
    float4 wv = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (w != nullptr) wv = __ldg(reinterpret_cast<const float4*>(w) + lane);

    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv_rms = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));

    const float xn0 = xv.x * inv_rms * wv.x * qk_scale;
    const float xn1 = xv.y * inv_rms * wv.y * qk_scale;
    const float xn2 = xv.z * inv_rms * wv.z * qk_scale;
    const float xn3 = xv.w * inv_rms * wv.w * qk_scale;

    const int d0 = lane * 4;
    if (d0 + 3 < rope_dim) {
        const int half_rope = rope_dim >> 1;
        const size_t tab_off = static_cast<size_t>(b) * half_rope + lane * 2;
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

__global__ void __launch_bounds__(32) rmsnorm_rope_kv_write_fb_kernel(
    int total_rows, int n_q, int n_qk, int H_q, int H_kv, int D, int rope_dim, int ring_window,
    float eps, float qk_scale,
    const int* __restrict__ slot_pos,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ weight_q, const float* __restrict__ weight_k,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    float* __restrict__ q_out, float* __restrict__ k_cache, float* __restrict__ v_cache
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= total_rows) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);

    if (t >= n_qk) {
        const int tv = t - n_qk;
        const int b = tv / H_kv;
        const int h = tv - b * H_kv;
        const int pos = slot_pos[b];
        const int slot = ring_window > 0 ? pos % ring_window : pos;
        const size_t src = static_cast<size_t>(tv) * D;
        const size_t dst = (static_cast<size_t>(slot) * H_kv + h) * static_cast<size_t>(D);
        for (int d = lane; d < D; d += 32) v_cache[dst + d] = v[src + d];
        return;
    }

    const bool is_q = t < n_q;
    const int bh = is_q ? t : t - n_q;
    const int H = is_q ? H_q : H_kv;
    const int b = bh / H;
    const int h = bh - b * H;
    const float* __restrict__ srcp = is_q ? q : k;
    const float* __restrict__ wp = is_q ? weight_q : weight_k;
    float* dstp;
    size_t dst_row;
    if (is_q) {
        dstp = q_out;
        dst_row = static_cast<size_t>(bh) * D;
    } else {
        const int pos = slot_pos[b];
        const int slot = ring_window > 0 ? pos % ring_window : pos;
        dstp = k_cache;
        dst_row = (static_cast<size_t>(slot) * H_kv + h) * static_cast<size_t>(D);
    }

    const size_t base = static_cast<size_t>(bh) * D;
    float sq = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float x = srcp[base + d];
        sq += x * x;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv_rms = rsqrtf(sq / static_cast<float>(D) + eps);
    const int half_rope = rope_dim >> 1;
    const float* c_ptr = rope_dim > 0 ? cos_tab + static_cast<size_t>(b) * half_rope : nullptr;
    const float* s_ptr = rope_dim > 0 ? sin_tab + static_cast<size_t>(b) * half_rope : nullptr;
    for (int d = lane; d < D; d += 32) {
        const float wv = wp != nullptr ? wp[d] : 1.0f;
        const float xn = srcp[base + d] * inv_rms * wv * qk_scale;
        if (d < rope_dim) {
            const float partner = __shfl_xor_sync(0xffffffffu, xn, 1);
            const float c = c_ptr[d >> 1], s = s_ptr[d >> 1];
            dstp[dst_row + d] = ((d & 1) == 0) ? (xn * c - partner * s) : (partner * s + xn * c);
        } else {
            dstp[dst_row + d] = xn;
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

extern "C" void rmsnorm_rope_kv_write_cuda_launch(
    int B, int H_q, int H_kv, int D, int rope_dim, int ring_window,
    float eps, float qk_scale, const int* slot_pos,
    const float* q, const float* k, const float* v,
    const float* weight_q, const float* weight_k,
    const float* cos_tab, const float* sin_tab,
    float* q_out, float* k_cache, float* v_cache, cudaStream_t stream
) {
    const int n_q = B * H_q;
    const int n_kv = B * H_kv;
    const int n_qk = n_q + n_kv;
    const int n_v = (v != nullptr && v_cache != nullptr) ? n_kv : 0;
    const int total_rows = n_qk + n_v;
    if (total_rows <= 0) return;

    uintptr_t align = (uintptr_t)q | (uintptr_t)k | (uintptr_t)q_out | (uintptr_t)k_cache;
    if (weight_q != nullptr) align |= (uintptr_t)weight_q;
    if (weight_k != nullptr) align |= (uintptr_t)weight_k;
    if (n_v > 0) align |= (uintptr_t)v | (uintptr_t)v_cache;
    if (rope_dim > 0) align |= (uintptr_t)cos_tab | (uintptr_t)sin_tab;
    if (D == 128 && (rope_dim % 4) == 0 && ((align & 15u) == 0u)) {
        rmsnorm_rope_kv_write_d128_kernel<<<(total_rows + 2) / 3, 96, 0, stream>>>(
            total_rows, n_q, n_qk, H_q, H_kv, rope_dim, ring_window, eps, qk_scale,
            slot_pos, q, k, v, weight_q, weight_k, cos_tab, sin_tab, q_out, k_cache, v_cache);
    } else {
        rmsnorm_rope_kv_write_fb_kernel<<<total_rows, 32, 0, stream>>>(
            total_rows, n_q, n_qk, H_q, H_kv, D, rope_dim, ring_window, eps, qk_scale,
            slot_pos, q, k, v, weight_q, weight_k, cos_tab, sin_tab, q_out, k_cache, v_cache);
    }
}
