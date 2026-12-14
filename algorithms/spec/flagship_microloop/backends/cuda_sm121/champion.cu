#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Flagship MicroLoop + Dreamer OASIS softmax1 Depth Attention challenger:
// - Vectorized float4 RMSNorm
// - Shared-memory cached activation vector + 2 rows/warp dual-issue SwiGLU & GEMV
// - P-batched KV projection reading W_k / W_v once across all history rows (4x DRAM reduction for P=4)
// - Barrier-free warp-per-head Dreamer OASIS softmax1 Depth Attention

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(256, 2) fm_v2_rmsnorm_f32_k(
    int H, const float* __restrict__ x, const float* __restrict__ rms_w, float* __restrict__ out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < H4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            const float v = x[i];
            ss += v * v;
        }
    }
    ss = warp_reduce_sum_f32(ss);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    __shared__ float sh_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sh_w[w];
        sh_inv = rsqrtf(tot / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = sh_inv;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(rms_w);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = tid; i < H4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            o4[i] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            out[i] = x[i] * inv * rms_w[i];
        }
    }
}

__global__ void __launch_bounds__(256, 2) fm_v2_swiglu_gemv_k(
    int I, int H, const float* __restrict__ h_in,
    const float* __restrict__ w_gate, const float* __restrict__ w_up,
    float* __restrict__ mid
) {
    __shared__ float sh_x[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const bool use_sh = (H <= 2048) && ((H & 3) == 0);
    if (use_sh) {
        const int H4 = H >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(h_in);
        float4* sh4 = reinterpret_cast<float4*>(sh_x);
        for (int i = tid; i < H4; i += blockDim.x) {
            sh4[i] = h4[i];
        }
        __syncthreads();
    }

    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp_in_blk) * 2;
    const int r1 = r0 + 1;
    if (r0 >= I) return;

    const bool has_r1 = (r1 < I);
    const float* wg0 = w_gate + static_cast<size_t>(r0) * H;
    const float* wu0 = w_up + static_cast<size_t>(r0) * H;
    const float* wg1 = has_r1 ? (wg0 + H) : wg0;
    const float* wu1 = has_r1 ? (wu0 + H) : wu0;
    const float* x_src = use_sh ? sh_x : h_in;

    float sg0 = 0.0f, su0 = 0.0f;
    float sg1 = 0.0f, su1 = 0.0f;
    for (int c = lane * 4; c + 3 < H; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x_src + c);
        const float4 g0 = *reinterpret_cast<const float4*>(wg0 + c);
        const float4 u0 = *reinterpret_cast<const float4*>(wu0 + c);
        sg0 += xv.x * g0.x + xv.y * g0.y + xv.z * g0.z + xv.w * g0.w;
        su0 += xv.x * u0.x + xv.y * u0.y + xv.z * u0.z + xv.w * u0.w;
        if (has_r1) {
            const float4 g1 = *reinterpret_cast<const float4*>(wg1 + c);
            const float4 u1 = *reinterpret_cast<const float4*>(wu1 + c);
            sg1 += xv.x * g1.x + xv.y * g1.y + xv.z * g1.z + xv.w * g1.w;
            su1 += xv.x * u1.x + xv.y * u1.y + xv.z * u1.z + xv.w * u1.w;
        }
    }
    for (int c = (H & ~3) + lane; c < H; c += 32) {
        const float xv = x_src[c];
        sg0 += xv * wg0[c];
        su0 += xv * wu0[c];
        if (has_r1) {
            sg1 += xv * wg1[c];
            su1 += xv * wu1[c];
        }
    }
    sg0 = warp_reduce_sum_f32(sg0);
    su0 = warp_reduce_sum_f32(su0);
    if (lane == 0) {
        mid[r0] = (sg0 / (1.0f + expf(-sg0))) * su0;
    }
    if (has_r1) {
        sg1 = warp_reduce_sum_f32(sg1);
        su1 = warp_reduce_sum_f32(su1);
        if (lane == 0) {
            mid[r1] = (sg1 / (1.0f + expf(-sg1))) * su1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) fm_v2_gemv_res_k(
    int rows, int cols, float scale, const float* __restrict__ res,
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out
) {
    __shared__ float sh_x[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const bool use_sh = (cols <= 2048) && ((cols & 3) == 0);
    if (use_sh) {
        const int C4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* sh4 = reinterpret_cast<float4*>(sh_x);
        for (int i = tid; i < C4; i += blockDim.x) {
            sh4[i] = x4[i];
        }
        __syncthreads();
    }

    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp_in_blk) * 2;
    const int r1 = r0 + 1;
    if (r0 >= rows) return;

    const bool has_r1 = (r1 < rows);
    const float* wr0 = w + static_cast<size_t>(r0) * cols;
    const float* wr1 = has_r1 ? (wr0 + cols) : wr0;
    const float* x_src = use_sh ? sh_x : x;

    float s0 = 0.0f, s1 = 0.0f;
    for (int c = lane * 4; c + 3 < cols; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x_src + c);
        const float4 w0 = *reinterpret_cast<const float4*>(wr0 + c);
        s0 += xv.x * w0.x + xv.y * w0.y + xv.z * w0.z + xv.w * w0.w;
        if (has_r1) {
            const float4 w1 = *reinterpret_cast<const float4*>(wr1 + c);
            s1 += xv.x * w1.x + xv.y * w1.y + xv.z * w1.z + xv.w * w1.w;
        }
    }
    for (int c = (cols & ~3) + lane; c < cols; c += 32) {
        const float xv = x_src[c];
        s0 += xv * wr0[c];
        if (has_r1) s1 += xv * wr1[c];
    }
    s0 = warp_reduce_sum_f32(s0);
    if (lane == 0) {
        out[r0] = (res ? res[r0] : 0.0f) + scale * s0;
    }
    if (has_r1) {
        s1 = warp_reduce_sum_f32(s1);
        if (lane == 0) {
            out[r1] = (res ? res[r1] : 0.0f) + scale * s1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) fm_v2_kv_rows_p4_k(
    int P, int H, const float* __restrict__ hist,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    float* __restrict__ ks, float* __restrict__ vs
) {
    // 1 warp computes all P <= 4 projections for one output row r, reading w_k[r,:] and w_v[r,:] ONCE.
    const int r = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (r >= H) return;

    const float* rk = w_k + static_cast<size_t>(r) * H;
    const float* rv = w_v + static_cast<size_t>(r) * H;

    float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
    float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;

    for (int c = lane * 4; c + 3 < H; c += 128) {
        const float4 kv = *reinterpret_cast<const float4*>(rk + c);
        const float4 vv = *reinterpret_cast<const float4*>(rv + c);
        const float4 x0 = *reinterpret_cast<const float4*>(hist + c);
        sk0 += x0.x * kv.x + x0.y * kv.y + x0.z * kv.z + x0.w * kv.w;
        sv0 += x0.x * vv.x + x0.y * vv.y + x0.z * vv.z + x0.w * vv.w;
        if (P > 1) {
            const float4 x1 = *reinterpret_cast<const float4*>(hist + H + c);
            sk1 += x1.x * kv.x + x1.y * kv.y + x1.z * kv.z + x1.w * kv.w;
            sv1 += x1.x * vv.x + x1.y * vv.y + x1.z * vv.z + x1.w * vv.w;
        }
        if (P > 2) {
            const float4 x2 = *reinterpret_cast<const float4*>(hist + static_cast<size_t>(2) * H + c);
            sk2 += x2.x * kv.x + x2.y * kv.y + x2.z * kv.z + x2.w * kv.w;
            sv2 += x2.x * vv.x + x2.y * vv.y + x2.z * vv.z + x2.w * vv.w;
        }
        if (P > 3) {
            const float4 x3 = *reinterpret_cast<const float4*>(hist + static_cast<size_t>(3) * H + c);
            sk3 += x3.x * kv.x + x3.y * kv.y + x3.z * kv.z + x3.w * kv.w;
            sv3 += x3.x * vv.x + x3.y * vv.y + x3.z * vv.z + x3.w * vv.w;
        }
    }
    for (int c = (H & ~3) + lane; c < H; c += 32) {
        const float kv = rk[c];
        const float vv = rv[c];
        const float x0 = hist[c];
        sk0 += x0 * kv;
        sv0 += x0 * vv;
        if (P > 1) {
            const float x1 = hist[H + c];
            sk1 += x1 * kv;
            sv1 += x1 * vv;
        }
        if (P > 2) {
            const float x2 = hist[static_cast<size_t>(2) * H + c];
            sk2 += x2 * kv;
            sv2 += x2 * vv;
        }
        if (P > 3) {
            const float x3 = hist[static_cast<size_t>(3) * H + c];
            sk3 += x3 * kv;
            sv3 += x3 * vv;
        }
    }

    sk0 = warp_reduce_sum_f32(sk0);
    sv0 = warp_reduce_sum_f32(sv0);
    if (P > 1) { sk1 = warp_reduce_sum_f32(sk1); sv1 = warp_reduce_sum_f32(sv1); }
    if (P > 2) { sk2 = warp_reduce_sum_f32(sk2); sv2 = warp_reduce_sum_f32(sv2); }
    if (P > 3) { sk3 = warp_reduce_sum_f32(sk3); sv3 = warp_reduce_sum_f32(sv3); }

    if (lane == 0) {
        ks[r] = sk0;
        vs[r] = sv0;
        if (P > 1) { ks[H + r] = sk1; vs[H + r] = sv1; }
        if (P > 2) { ks[static_cast<size_t>(2) * H + r] = sk2; vs[static_cast<size_t>(2) * H + r] = sv2; }
        if (P > 3) { ks[static_cast<size_t>(3) * H + r] = sk3; vs[static_cast<size_t>(3) * H + r] = sv3; }
    }
}

__global__ void __launch_bounds__(256, 2) fm_v2_kv_rows_generic_k(
    int P_off, int P_end, int H, const float* __restrict__ hist,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    float* __restrict__ ks, float* __restrict__ vs
) {
    const int warp_in_row = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
    const int r = warp_in_row % H;
    const int p = P_off + (warp_in_row / H);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (p >= P_end) return;
    const float* xp = hist + static_cast<size_t>(p) * H;
    const float* rk = w_k + static_cast<size_t>(r) * H;
    const float* rv = w_v + static_cast<size_t>(r) * H;
    float sk = 0.0f, sv = 0.0f;
    for (int c = lane * 4; c + 3 < H; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(xp + c);
        const float4 kv = *reinterpret_cast<const float4*>(rk + c);
        const float4 vv = *reinterpret_cast<const float4*>(rv + c);
        sk += xv.x * kv.x + xv.y * kv.y + xv.z * kv.z + xv.w * kv.w;
        sv += xv.x * vv.x + xv.y * vv.y + xv.z * vv.z + xv.w * vv.w;
    }
    for (int c = (H & ~3) + lane; c < H; c += 32) {
        const float xv = xp[c];
        sk += xv * rk[c];
        sv += xv * rv[c];
    }
    sk = warp_reduce_sum_f32(sk);
    sv = warp_reduce_sum_f32(sv);
    if (lane == 0) {
        ks[static_cast<size_t>(p) * H + r] = sk;
        vs[static_cast<size_t>(p) * H + r] = sv;
    }
}

__global__ void __launch_bounds__(128, 2) fm_v2_dreamer_oasis_attn_k(
    int H, int P, int n_heads,
    const float* __restrict__ q,
    const float* __restrict__ ks,
    const float* __restrict__ vs,
    float* __restrict__ mixed
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int hi = static_cast<int>(blockIdx.x) * 4 + warp_in_blk;
    if (hi >= n_heads) return;

    const int hd = H / n_heads;
    const int base = hi * hd;
    const float inv_sqrt = rsqrtf(static_cast<float>(hd > 0 ? hd : 1));
    const int p_lim = (P < 16) ? P : 16;

    __shared__ float sh_scores[4][16];
    __shared__ float sh_w[4][16];

    for (int p = 0; p < p_lim; ++p) {
        float dot = 0.0f;
        const float* kp = ks + static_cast<size_t>(p) * H + base;
        for (int d = lane * 4; d + 3 < hd; d += 128) {
            const float4 qv = *reinterpret_cast<const float4*>(q + base + d);
            const float4 kv = *reinterpret_cast<const float4*>(kp + d);
            dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        }
        for (int d = (hd & ~3) + lane; d < hd; d += 32) {
            dot += q[base + d] * kp[d];
        }
        dot = warp_reduce_sum_f32(dot);
        if (lane == 0) sh_scores[warp_in_blk][p] = dot * inv_sqrt;
    }
    __syncwarp();

    if (lane == 0) {
        float max_v = 0.0f;
        for (int p = 0; p < p_lim; ++p) {
            const float sv = sh_scores[warp_in_blk][p];
            if (sv > max_v) max_v = sv;
        }
        float denom = expf(-max_v);
        for (int p = 0; p < p_lim; ++p) {
            denom += expf(sh_scores[warp_in_blk][p] - max_v);
        }
        const float inv_d = (denom > 1e-12f) ? (1.0f / denom) : 1e12f;
        for (int p = 0; p < p_lim; ++p) {
            sh_w[warp_in_blk][p] = expf(sh_scores[warp_in_blk][p] - max_v) * inv_d;
        }
    }
    __syncwarp();

    for (int d = lane * 4; d + 3 < hd; d += 128) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = 0; p < p_lim; ++p) {
            const float w = sh_w[warp_in_blk][p];
            const float4 vv = *reinterpret_cast<const float4*>(vs + static_cast<size_t>(p) * H + base + d);
            acc.x += w * vv.x;
            acc.y += w * vv.y;
            acc.z += w * vv.z;
            acc.w += w * vv.w;
        }
        *reinterpret_cast<float4*>(mixed + base + d) = acc;
    }
    for (int d = (hd & ~3) + lane; d < hd; d += 32) {
        float acc = 0.0f;
        for (int p = 0; p < p_lim; ++p) {
            acc += sh_w[warp_in_blk][p] * vs[static_cast<size_t>(p) * H + base + d];
        }
        mixed[base + d] = acc;
    }
}

namespace {
static float* g_fm_v2_ws = nullptr;
static size_t g_fm_v2_ws_elems = 0;
}

extern "C" void flagship_microloop_cuda_launch(
    int H, int I, int P, int n_heads,
    const float* x, const float* rms_w,
    const float* w_gate, const float* w_up, const float* w_down,
    const float* hist, const float* w_q, const float* w_k, const float* w_v, const float* w_o,
    float* out, cudaStream_t stream
) {
    const size_t need = static_cast<size_t>(5) * H + static_cast<size_t>(I) + static_cast<size_t>(2) * P * H;
    if (g_fm_v2_ws_elems < need) {
        if (g_fm_v2_ws) cudaFree(g_fm_v2_ws);
        cudaMalloc(&g_fm_v2_ws, need * sizeof(float));
        g_fm_v2_ws_elems = need;
    }
    float* h_in = g_fm_v2_ws;
    float* x1 = h_in + H;
    float* q = x1 + H;
    float* mixed = q + H;
    float* mid = mixed + H;
    float* ks = mid + I;
    float* vs = ks + static_cast<size_t>(P) * H;

    fm_v2_rmsnorm_f32_k<<<1, 256, 0, stream>>>(H, x, rms_w, h_in);
    fm_v2_swiglu_gemv_k<<<(I + 15) / 16, 256, 0, stream>>>(I, H, h_in, w_gate, w_up, mid);
    fm_v2_gemv_res_k<<<(H + 15) / 16, 256, 0, stream>>>(H, I, 0.25f, x, w_down, mid, x1);
    fm_v2_gemv_res_k<<<(H + 15) / 16, 256, 0, stream>>>(H, H, 1.0f, nullptr, w_q, x1, q);

    const int p_head = P < 4 ? P : 4;
    if (p_head > 0) {
        fm_v2_kv_rows_p4_k<<<(H + 7) / 8, 256, 0, stream>>>(p_head, H, hist, w_k, w_v, ks, vs);
    }
    if (P > 4) {
        fm_v2_kv_rows_generic_k<<<((P - 4) * H + 7) / 8, 256, 0, stream>>>(4, P, H, hist, w_k, w_v, ks, vs);
    }

    fm_v2_dreamer_oasis_attn_k<<<(n_heads + 3) / 4, 128, 0, stream>>>(H, P, n_heads, q, ks, vs, mixed);
    fm_v2_gemv_res_k<<<(H + 15) / 16, 256, 0, stream>>>(H, H, 1.0f, x1, w_o, mixed, out);
}