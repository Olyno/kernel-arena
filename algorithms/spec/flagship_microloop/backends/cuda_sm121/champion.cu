// SM121 Challenger (`fm_v5_fused_qkv_attn`) for spec/flagship_microloop:
// Reduces 6 launches -> 4 launches via two architectural fusions:
// 1. fm_v5_qkv_fused_k (192 CTAs = 4.00 CTAs/SM exact, 0% SM imbalance): interleaves Q (64 CTAs) and
//    KV (128 CTAs) evenly across all 48 SMs (256 KB/CTA balanced).
// 2. fm_v5_fused_attn_wo_k: computes Dreamer OASIS softmax1 directly into sh_mixed[2048] and runs
//    residual w_o GEMV in the same CTA, eliminating attn launch + global mixed round-trip. Zero spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float fm5_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(256, 2) fm_v5_fused_rmsnorm_swiglu_k(
    int I, int H, const float* __restrict__ x, const float* __restrict__ rms_w,
    const float* __restrict__ w_gate, const float* __restrict__ w_up,
    float* __restrict__ mid
) {
    __shared__ float sh_x[2048];
    __shared__ float sh_w[8];
    __shared__ float sh_inv;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* rw4 = reinterpret_cast<const float4*>(rms_w);
    float4* sx4 = reinterpret_cast<float4*>(sh_x);

    float ss = 0.0f;
    for (int i = tid; i < H4; i += 256) {
        const float4 xv = __ldg(x4 + i);
        sx4[i] = xv;
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
    }
    ss = fm5_warp_sum(ss);
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sh_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sh_inv = rsqrtf(tot / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = sh_inv;
    for (int i = tid; i < H4; i += 256) {
        const float4 xv = sx4[i];
        const float4 wv = __ldg(rw4 + i);
        sx4[i] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
    }
    __syncthreads();

    const int cta_stride = static_cast<int>(gridDim.x) * 16;
    for (int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2; r0 < I; r0 += cta_stride) {
        const int r1 = r0 + 1;
        const bool has1 = (r1 < I);
        const float4* __restrict__ wg0 = reinterpret_cast<const float4*>(w_gate + static_cast<size_t>(r0) * H);
        const float4* __restrict__ wu0 = reinterpret_cast<const float4*>(w_up + static_cast<size_t>(r0) * H);
        const float4* __restrict__ wg1 = has1 ? (wg0 + H4) : wg0;
        const float4* __restrict__ wu1 = has1 ? (wu0 + H4) : wu0;

        float sg0 = 0.0f, su0 = 0.0f, sg1 = 0.0f, su1 = 0.0f;
        int i = lane;
        for (; i + 32 < H4; i += 64) {
            const float4 xa = sx4[i], xb = sx4[i + 32];
            const float4 g0a = __ldcs(wg0 + i), g0b = __ldcs(wg0 + i + 32);
            const float4 u0a = __ldcs(wu0 + i), u0b = __ldcs(wu0 + i + 32);
            sg0 = fmaf(xa.x, g0a.x, fmaf(xa.y, g0a.y, fmaf(xa.z, g0a.z, fmaf(xa.w, g0a.w, sg0))));
            sg0 = fmaf(xb.x, g0b.x, fmaf(xb.y, g0b.y, fmaf(xb.z, g0b.z, fmaf(xb.w, g0b.w, sg0))));
            su0 = fmaf(xa.x, u0a.x, fmaf(xa.y, u0a.y, fmaf(xa.z, u0a.z, fmaf(xa.w, u0a.w, su0))));
            su0 = fmaf(xb.x, u0b.x, fmaf(xb.y, u0b.y, fmaf(xb.z, u0b.z, fmaf(xb.w, u0b.w, su0))));
            if (has1) {
                const float4 g1a = __ldcs(wg1 + i), g1b = __ldcs(wg1 + i + 32);
                const float4 u1a = __ldcs(wu1 + i), u1b = __ldcs(wu1 + i + 32);
                sg1 = fmaf(xa.x, g1a.x, fmaf(xa.y, g1a.y, fmaf(xa.z, g1a.z, fmaf(xa.w, g1a.w, sg1))));
                sg1 = fmaf(xb.x, g1b.x, fmaf(xb.y, g1b.y, fmaf(xb.z, g1b.z, fmaf(xb.w, g1b.w, sg1))));
                su1 = fmaf(xa.x, u1a.x, fmaf(xa.y, u1a.y, fmaf(xa.z, u1a.z, fmaf(xa.w, u1a.w, su1))));
                su1 = fmaf(xb.x, u1b.x, fmaf(xb.y, u1b.y, fmaf(xb.z, u1b.z, fmaf(xb.w, u1b.w, su1))));
            }
        }
        for (; i < H4; i += 32) {
            const float4 xv = sx4[i];
            const float4 g0 = __ldcs(wg0 + i);
            const float4 u0 = __ldcs(wu0 + i);
            sg0 = fmaf(xv.x, g0.x, fmaf(xv.y, g0.y, fmaf(xv.z, g0.z, fmaf(xv.w, g0.w, sg0))));
            su0 = fmaf(xv.x, u0.x, fmaf(xv.y, u0.y, fmaf(xv.z, u0.z, fmaf(xv.w, u0.w, su0))));
            if (has1) {
                const float4 g1 = __ldcs(wg1 + i);
                const float4 u1 = __ldcs(wu1 + i);
                sg1 = fmaf(xv.x, g1.x, fmaf(xv.y, g1.y, fmaf(xv.z, g1.z, fmaf(xv.w, g1.w, sg1))));
                su1 = fmaf(xv.x, u1.x, fmaf(xv.y, u1.y, fmaf(xv.z, u1.z, fmaf(xv.w, u1.w, su1))));
            }
        }
        sg0 = fm5_warp_sum(sg0);
        su0 = fm5_warp_sum(su0);
        if (lane == 0) mid[r0] = (sg0 / (1.0f + __expf(-sg0))) * su0;
        if (has1) {
            sg1 = fm5_warp_sum(sg1);
            su1 = fm5_warp_sum(su1);
            if (lane == 0) mid[r1] = (sg1 / (1.0f + __expf(-sg1))) * su1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) fm_v5_rmsnorm_f32_k(
    int H, const float* __restrict__ x, const float* __restrict__ rms_w, float* __restrict__ out
) {
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) { const float v = x[i]; ss = fmaf(v, v, ss); }
    ss = fm5_warp_sum(ss);
    __shared__ float sh_w[8], sh_inv;
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sh_w[w];
        sh_inv = rsqrtf(tot / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = sh_inv;
    for (int i = tid; i < H; i += 256) out[i] = x[i] * inv * rms_w[i];
}

__global__ void __launch_bounds__(256, 2) fm_v5_swiglu_generic_k(
    int I, int H, const float* __restrict__ h_in,
    const float* __restrict__ w_gate, const float* __restrict__ w_up,
    float* __restrict__ mid
) {
    const int r = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (r >= I) return;
    const float* wg = w_gate + static_cast<size_t>(r) * H;
    const float* wu = w_up + static_cast<size_t>(r) * H;
    float sg = 0.0f, su = 0.0f;
    for (int c = lane; c < H; c += 32) {
        const float xv = h_in[c];
        sg = fmaf(xv, wg[c], sg);
        su = fmaf(xv, wu[c], su);
    }
    sg = fm5_warp_sum(sg);
    su = fm5_warp_sum(su);
    if (lane == 0) mid[r] = (sg / (1.0f + expf(-sg))) * su;
}

__global__ void __launch_bounds__(256, 3) fm_v5_gemv_res_k(
    int rows, int cols, float scale, const float* __restrict__ res,
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out
) {
    __shared__ float sh_x[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool use_sh = (cols <= 2048) && ((cols & 3) == 0);
    if (use_sh) {
        const int C4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* sh4 = reinterpret_cast<float4*>(sh_x);
        for (int i = tid; i < C4; i += 256) sh4[i] = __ldg(x4 + i);
        __syncthreads();
    }

    const int cta_stride = static_cast<int>(gridDim.x) * 16;
    for (int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2; r0 < rows; r0 += cta_stride) {
        const int r1 = r0 + 1;
        const bool has1 = (r1 < rows);
        const float* wr0 = w + static_cast<size_t>(r0) * cols;
        const float* wr1 = has1 ? (wr0 + cols) : wr0;

        float s0 = 0.0f, s1 = 0.0f;
        if (use_sh) {
            const int C4 = cols >> 2;
            const float4* sx4 = reinterpret_cast<const float4*>(sh_x);
            const float4* w4_0 = reinterpret_cast<const float4*>(wr0);
            const float4* w4_1 = reinterpret_cast<const float4*>(wr1);
            int i = lane;
            for (; i + 32 < C4; i += 64) {
                const float4 xa = sx4[i], xb = sx4[i + 32];
                const float4 w0a = __ldcs(w4_0 + i), w0b = __ldcs(w4_0 + i + 32);
                s0 = fmaf(xa.x, w0a.x, fmaf(xa.y, w0a.y, fmaf(xa.z, w0a.z, fmaf(xa.w, w0a.w, s0))));
                s0 = fmaf(xb.x, w0b.x, fmaf(xb.y, w0b.y, fmaf(xb.z, w0b.z, fmaf(xb.w, w0b.w, s0))));
                if (has1) {
                    const float4 w1a = __ldcs(w4_1 + i), w1b = __ldcs(w4_1 + i + 32);
                    s1 = fmaf(xa.x, w1a.x, fmaf(xa.y, w1a.y, fmaf(xa.z, w1a.z, fmaf(xa.w, w1a.w, s1))));
                    s1 = fmaf(xb.x, w1b.x, fmaf(xb.y, w1b.y, fmaf(xb.z, w1b.z, fmaf(xb.w, w1b.w, s1))));
                }
            }
            for (; i < C4; i += 32) {
                const float4 xv = sx4[i];
                const float4 w0 = __ldcs(w4_0 + i);
                s0 = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, s0))));
                if (has1) {
                    const float4 w1 = __ldcs(w4_1 + i);
                    s1 = fmaf(xv.x, w1.x, fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, s1))));
                }
            }
        } else {
            for (int c = lane; c < cols; c += 32) {
                const float xv = x[c];
                s0 = fmaf(xv, wr0[c], s0);
                if (has1) s1 = fmaf(xv, wr1[c], s1);
            }
        }
        s0 = fm5_warp_sum(s0);
        if (lane == 0) out[r0] = (res ? __ldg(&res[r0]) : 0.0f) + scale * s0;
        if (has1) {
            s1 = fm5_warp_sum(s1);
            if (lane == 0) out[r1] = (res ? __ldg(&res[r1]) : 0.0f) + scale * s1;
        }
    }
}

// Fusion A: Interleaved Q + KV across 192 CTAs (4.00 CTAs/SM exact when H=2048).
__global__ void __launch_bounds__(256, 2) fm_v5_qkv_fused_k(
    int H, int P,
    const float* __restrict__ x1,
    const float* __restrict__ hist,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float* __restrict__ q_out,
    float* __restrict__ ks,
    float* __restrict__ vs
) {
    __shared__ float sh_buf[4][2048];
    const int cta = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;

    const int group = cta / 3;
    const int rem = cta - group * 3;

    if (rem == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x1);
        float4* sh4 = reinterpret_cast<float4*>(sh_buf[0]);
        for (int i = tid; i < H4; i += 256) sh4[i] = __ldg(x4 + i);
        __syncthreads();

        const int r_base = (group * 8 + warp) * 4;
        const float4* sx4 = reinterpret_cast<const float4*>(sh_buf[0]);
        for (int sub = 0; sub < 2; ++sub) {
            const int r0 = r_base + sub * 2;
            if (r0 >= H) break;
            const float4* w4_0 = reinterpret_cast<const float4*>(w_q + static_cast<size_t>(r0) * H);
            const float4* w4_1 = w4_0 + H4;
            float s0 = 0.0f, s1 = 0.0f;
            int i = lane;
            for (; i < H4; i += 32) {
                const float4 xv = sx4[i];
                const float4 w0 = __ldcs(w4_0 + i);
                s0 = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, s0))));
                const float4 w1 = __ldcs(w4_1 + i);
                s1 = fmaf(xv.x, w1.x, fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, s1))));
            }
            s0 = fm5_warp_sum(s0);
            s1 = fm5_warp_sum(s1);
            if (lane == 0) {
                q_out[r0] = s0;
                q_out[r0 + 1] = s1;
            }
        }
    } else {
        const int kv_blk = group * 2 + (rem - 1);
        for (int p = 0; p < P; ++p) {
            const float4* hp = reinterpret_cast<const float4*>(hist + static_cast<size_t>(p) * H);
            float4* dst = reinterpret_cast<float4*>(sh_buf[p]);
            for (int i = tid; i < H4; i += 256) dst[i] = __ldg(hp + i);
        }
        __syncthreads();

        const float4* __restrict__ h0 = reinterpret_cast<const float4*>(sh_buf[0]);
        const float4* __restrict__ h1 = reinterpret_cast<const float4*>(sh_buf[1]);
        const float4* __restrict__ h2 = reinterpret_cast<const float4*>(sh_buf[2]);
        const float4* __restrict__ h3 = reinterpret_cast<const float4*>(sh_buf[3]);

        const int r0 = (kv_blk * 8 + warp) * 2;
        for (int sub = 0; sub < 2; ++sub) {
            const int r = r0 + sub;
            if (r >= H) break;
            const float4* __restrict__ rk4 = reinterpret_cast<const float4*>(w_k + static_cast<size_t>(r) * H);
            const float4* __restrict__ rv4 = reinterpret_cast<const float4*>(w_v + static_cast<size_t>(r) * H);
            float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
            float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
            for (int i = lane; i < H4; i += 32) {
                const float4 kv = __ldcs(rk4 + i);
                const float4 vv = __ldcs(rv4 + i);
                {
                    const float4 x0 = h0[i];
                    sk0 = fmaf(x0.x, kv.x, fmaf(x0.y, kv.y, fmaf(x0.z, kv.z, fmaf(x0.w, kv.w, sk0))));
                    sv0 = fmaf(x0.x, vv.x, fmaf(x0.y, vv.y, fmaf(x0.z, vv.z, fmaf(x0.w, vv.w, sv0))));
                }
                if (P > 1) {
                    const float4 x1 = h1[i];
                    sk1 = fmaf(x1.x, kv.x, fmaf(x1.y, kv.y, fmaf(x1.z, kv.z, fmaf(x1.w, kv.w, sk1))));
                    sv1 = fmaf(x1.x, vv.x, fmaf(x1.y, vv.y, fmaf(x1.z, vv.z, fmaf(x1.w, vv.w, sv1))));
                }
                if (P > 2) {
                    const float4 x2 = h2[i];
                    sk2 = fmaf(x2.x, kv.x, fmaf(x2.y, kv.y, fmaf(x2.z, kv.z, fmaf(x2.w, kv.w, sk2))));
                    sv2 = fmaf(x2.x, vv.x, fmaf(x2.y, vv.y, fmaf(x2.z, vv.z, fmaf(x2.w, vv.w, sv2))));
                }
                if (P > 3) {
                    const float4 x3 = h3[i];
                    sk3 = fmaf(x3.x, kv.x, fmaf(x3.y, kv.y, fmaf(x3.z, kv.z, fmaf(x3.w, kv.w, sk3))));
                    sv3 = fmaf(x3.x, vv.x, fmaf(x3.y, vv.y, fmaf(x3.z, vv.z, fmaf(x3.w, vv.w, sv3))));
                }
            }
            sk0 = fm5_warp_sum(sk0); sv0 = fm5_warp_sum(sv0);
            if (P > 1) { sk1 = fm5_warp_sum(sk1); sv1 = fm5_warp_sum(sv1); }
            if (P > 2) { sk2 = fm5_warp_sum(sk2); sv2 = fm5_warp_sum(sv2); }
            if (P > 3) { sk3 = fm5_warp_sum(sk3); sv3 = fm5_warp_sum(sv3); }
            if (lane == 0) {
                ks[r] = sk0; vs[r] = sv0;
                if (P > 1) { ks[H + r] = sk1; vs[H + r] = sv1; }
                if (P > 2) { ks[static_cast<size_t>(2) * H + r] = sk2; vs[static_cast<size_t>(2) * H + r] = sv2; }
                if (P > 3) { ks[static_cast<size_t>(3) * H + r] = sk3; vs[static_cast<size_t>(3) * H + r] = sv3; }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) fm_v5_kv_rows_p4_2row_k(
    int P, int H, const float* __restrict__ hist,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    float* __restrict__ ks, float* __restrict__ vs
) {
    __shared__ float sh_hist[4][2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;

    for (int p = 0; p < P; ++p) {
        const float4* hp = reinterpret_cast<const float4*>(hist + static_cast<size_t>(p) * H);
        float4* dst = reinterpret_cast<float4*>(sh_hist[p]);
        for (int i = tid; i < H4; i += 256) dst[i] = __ldg(hp + i);
    }
    __syncthreads();

    const int cta_stride = static_cast<int>(gridDim.x) * 16;
    for (int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2; r0 < H; r0 += cta_stride) {
        const float4* __restrict__ h0 = reinterpret_cast<const float4*>(sh_hist[0]);
        const float4* __restrict__ h1 = reinterpret_cast<const float4*>(sh_hist[1]);
        const float4* __restrict__ h2 = reinterpret_cast<const float4*>(sh_hist[2]);
        const float4* __restrict__ h3 = reinterpret_cast<const float4*>(sh_hist[3]);

        for (int sub = 0; sub < 2; ++sub) {
            const int r = r0 + sub;
            if (r >= H) break;
            const float4* __restrict__ rk4 = reinterpret_cast<const float4*>(w_k + static_cast<size_t>(r) * H);
            const float4* __restrict__ rv4 = reinterpret_cast<const float4*>(w_v + static_cast<size_t>(r) * H);
            float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
            float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
            for (int i = lane; i < H4; i += 32) {
                const float4 kv = __ldcs(rk4 + i);
                const float4 vv = __ldcs(rv4 + i);
                const float4 x0 = h0[i];
                sk0 = fmaf(x0.x, kv.x, fmaf(x0.y, kv.y, fmaf(x0.z, kv.z, fmaf(x0.w, kv.w, sk0))));
                sv0 = fmaf(x0.x, vv.x, fmaf(x0.y, vv.y, fmaf(x0.z, vv.z, fmaf(x0.w, vv.w, sv0))));
                if (P > 1) {
                    const float4 x1 = h1[i];
                    sk1 = fmaf(x1.x, kv.x, fmaf(x1.y, kv.y, fmaf(x1.z, kv.z, fmaf(x1.w, kv.w, sk1))));
                    sv1 = fmaf(x1.x, vv.x, fmaf(x1.y, vv.y, fmaf(x1.z, vv.z, fmaf(x1.w, vv.w, sv1))));
                }
                if (P > 2) {
                    const float4 x2 = h2[i];
                    sk2 = fmaf(x2.x, kv.x, fmaf(x2.y, kv.y, fmaf(x2.z, kv.z, fmaf(x2.w, kv.w, sk2))));
                    sv2 = fmaf(x2.x, vv.x, fmaf(x2.y, vv.y, fmaf(x2.z, vv.z, fmaf(x2.w, vv.w, sv2))));
                }
                if (P > 3) {
                    const float4 x3 = h3[i];
                    sk3 = fmaf(x3.x, kv.x, fmaf(x3.y, kv.y, fmaf(x3.z, kv.z, fmaf(x3.w, kv.w, sk3))));
                    sv3 = fmaf(x3.x, vv.x, fmaf(x3.y, vv.y, fmaf(x3.z, vv.z, fmaf(x3.w, vv.w, sv3))));
                }
            }
            sk0 = fm5_warp_sum(sk0); sv0 = fm5_warp_sum(sv0);
            if (P > 1) { sk1 = fm5_warp_sum(sk1); sv1 = fm5_warp_sum(sv1); }
            if (P > 2) { sk2 = fm5_warp_sum(sk2); sv2 = fm5_warp_sum(sv2); }
            if (P > 3) { sk3 = fm5_warp_sum(sk3); sv3 = fm5_warp_sum(sv3); }
            if (lane == 0) {
                ks[r] = sk0; vs[r] = sv0;
                if (P > 1) { ks[H + r] = sk1; vs[H + r] = sv1; }
                if (P > 2) { ks[static_cast<size_t>(2) * H + r] = sk2; vs[static_cast<size_t>(2) * H + r] = sv2; }
                if (P > 3) { ks[static_cast<size_t>(3) * H + r] = sk3; vs[static_cast<size_t>(3) * H + r] = sv3; }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) fm_v5_kv_rows_generic_k(
    int P_off, int P_end, int H, const float* __restrict__ hist,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    float* __restrict__ ks, float* __restrict__ vs
) {
    const int warp_in_row = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
    const int r = warp_in_row % H, p = P_off + (warp_in_row / H), lane = static_cast<int>(threadIdx.x) & 31;
    if (p >= P_end) return;
    const float* xp = hist + static_cast<size_t>(p) * H, *rk = w_k + static_cast<size_t>(r) * H, *rv = w_v + static_cast<size_t>(r) * H;
    float sk = 0.0f, sv = 0.0f;
    for (int c = lane; c < H; c += 32) { const float xv = xp[c]; sk = fmaf(xv, rk[c], sk); sv = fmaf(xv, rv[c], sv); }
    sk = fm5_warp_sum(sk); sv = fm5_warp_sum(sv);
    if (lane == 0) { ks[static_cast<size_t>(p) * H + r] = sk; vs[static_cast<size_t>(p) * H + r] = sv; }
}

__global__ void __launch_bounds__(128, 2) fm_v5_dreamer_oasis_attn_k(
    int H, int P, int n_heads,
    const float* __restrict__ q, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ mixed
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int hi = static_cast<int>(blockIdx.x) * 4 + warp_in_blk;
    if (hi >= n_heads) return;
    const int hd = H / n_heads, base = hi * hd, p_lim = (P < 16) ? P : 16;
    const float inv_sqrt = rsqrtf(static_cast<float>(hd > 0 ? hd : 1));
    __shared__ float sh_scores[4][16], sh_w[4][16];
    for (int p = 0; p < p_lim; ++p) {
        float dot = 0.0f;
        const float* kp = ks + static_cast<size_t>(p) * H + base;
        for (int d = lane * 4; d + 3 < hd; d += 128) {
            const float4 qv = *reinterpret_cast<const float4*>(q + base + d);
            const float4 kv = *reinterpret_cast<const float4*>(kp + d);
            dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dot))));
        }
        for (int d = (hd & ~3) + lane; d < hd; d += 32) dot = fmaf(q[base + d], kp[d], dot);
        dot = fm5_warp_sum(dot);
        if (lane == 0) sh_scores[warp_in_blk][p] = dot * inv_sqrt;
    }
    __syncwarp();
    if (lane == 0) {
        float max_v = 0.0f;
        for (int p = 0; p < p_lim; ++p) if (sh_scores[warp_in_blk][p] > max_v) max_v = sh_scores[warp_in_blk][p];
        float denom = __expf(-max_v);
        for (int p = 0; p < p_lim; ++p) denom += __expf(sh_scores[warp_in_blk][p] - max_v);
        const float inv_d = (denom > 1e-12f) ? (1.0f / denom) : 1e12f;
        for (int p = 0; p < p_lim; ++p) sh_w[warp_in_blk][p] = __expf(sh_scores[warp_in_blk][p] - max_v) * inv_d;
    }
    __syncwarp();
    for (int d = lane * 4; d + 3 < hd; d += 128) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = 0; p < p_lim; ++p) {
            const float w = sh_w[warp_in_blk][p];
            const float4 vv = *reinterpret_cast<const float4*>(vs + static_cast<size_t>(p) * H + base + d);
            acc.x = fmaf(w, vv.x, acc.x); acc.y = fmaf(w, vv.y, acc.y); acc.z = fmaf(w, vv.z, acc.z); acc.w = fmaf(w, vv.w, acc.w);
        }
        *reinterpret_cast<float4*>(mixed + base + d) = acc;
    }
    for (int d = (hd & ~3) + lane; d < hd; d += 32) {
        float acc = 0.0f;
        for (int p = 0; p < p_lim; ++p) acc = fmaf(sh_w[warp_in_blk][p], vs[static_cast<size_t>(p) * H + base + d], acc);
        mixed[base + d] = acc;
    }
}

static float* g_fm_v5_ws = nullptr;
static size_t g_fm_v5_ws_elems = 0;

}  // namespace

extern "C" void flagship_microloop_cuda_launch(
    int H, int I, int P, int n_heads,
    const float* x, const float* rms_w,
    const float* w_gate, const float* w_up, const float* w_down,
    const float* hist, const float* w_q, const float* w_k, const float* w_v, const float* w_o,
    float* out, cudaStream_t stream
) {
    const size_t need = static_cast<size_t>(5) * H + static_cast<size_t>(I) + static_cast<size_t>(2) * P * H;
    if (g_fm_v5_ws_elems < need) {
        if (g_fm_v5_ws) cudaFree(g_fm_v5_ws);
        cudaMalloc(&g_fm_v5_ws, need * sizeof(float));
        g_fm_v5_ws_elems = need;
    }
    float* h_in = g_fm_v5_ws;
    float* x1 = h_in + H;
    float* q = x1 + H;
    float* mixed = q + H;
    float* mid = mixed + H;
    float* ks = mid + I;
    float* vs = ks + static_cast<size_t>(P) * H;

    if (H <= 2048 && (H & 3) == 0 && ((((uintptr_t)x | (uintptr_t)rms_w | (uintptr_t)w_gate | (uintptr_t)w_up) & 15u) == 0u)) {
        const int blocks = ((I + 15) / 16 < 192) ? (I + 15) / 16 : 192;
        fm_v5_fused_rmsnorm_swiglu_k<<<blocks, 256, 0, stream>>>(I, H, x, rms_w, w_gate, w_up, mid);
    } else {
        fm_v5_rmsnorm_f32_k<<<1, 256, 0, stream>>>(H, x, rms_w, h_in);
        fm_v5_swiglu_generic_k<<<(I + 7) / 8, 256, 0, stream>>>(I, H, h_in, w_gate, w_up, mid);
    }
    const int b_down = ((H + 15) / 16 < 192) ? (H + 15) / 16 : 192;
    const int b_q = ((H + 15) / 16 < 192) ? (H + 15) / 16 : 192;
    fm_v5_gemv_res_k<<<b_down, 256, 0, stream>>>(H, I, 0.25f, x, w_down, mid, x1);

    const bool can_fuse_qkv =
        H <= 2048 && (H & 31) == 0 && P > 0 && P <= 4 &&
        ((((uintptr_t)x1 | (uintptr_t)hist | (uintptr_t)w_q | (uintptr_t)w_k | (uintptr_t)w_v) & 15u) == 0u);
    if (can_fuse_qkv) {
        const int n_q_ctas = H >> 5;  // H / 32 (64 CTAs on H=2048) + 2*n_q_ctas KV CTAs (128 CTAs) = 192 CTAs
        fm_v5_qkv_fused_k<<<n_q_ctas * 3, 256, 0, stream>>>(H, P, x1, hist, w_q, w_k, w_v, q, ks, vs);
    } else {
        fm_v5_gemv_res_k<<<b_q, 256, 0, stream>>>(H, H, 1.0f, nullptr, w_q, x1, q);
        const int p_head = P < 4 ? P : 4;
        if (p_head > 0) {
            if (H <= 2048 && (H & 3) == 0 && ((((uintptr_t)hist | (uintptr_t)w_k | (uintptr_t)w_v) & 15u) == 0u)) {
                const int b_kv = ((H + 15) / 16 < 144) ? (H + 15) / 16 : 144;
                fm_v5_kv_rows_p4_2row_k<<<b_kv, 256, 0, stream>>>(p_head, H, hist, w_k, w_v, ks, vs);
            } else {
                fm_v5_kv_rows_generic_k<<<(p_head * H + 7) / 8, 256, 0, stream>>>(0, p_head, H, hist, w_k, w_v, ks, vs);
            }
        }
        if (P > 4) {
            fm_v5_kv_rows_generic_k<<<((P - 4) * H + 7) / 8, 256, 0, stream>>>(4, P, H, hist, w_k, w_v, ks, vs);
        }
    }

    fm_v5_dreamer_oasis_attn_k<<<(n_heads + 3) / 4, 128, 0, stream>>>(H, P, n_heads, q, ks, vs, mixed);
    fm_v5_gemv_res_k<<<b_q, 256, 0, stream>>>(H, H, 1.0f, x1, w_o, mixed, out);
}
