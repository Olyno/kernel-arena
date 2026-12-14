#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Flagship MicroLoop + Dreamer OASIS softmax1 Depth Attention champion kernel.
// Designed for 0 register spills, persistent scratch workspace, and warp-parallel GEMV.
__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(256, 2) fm_rmsnorm_f32_k(
    int H, const float* __restrict__ x, const float* __restrict__ rms_w, float* __restrict__ out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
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
    for (int i = tid; i < H; i += blockDim.x) {
        out[i] = x[i] * inv * rms_w[i];
    }
}

__global__ void __launch_bounds__(256, 2) fm_swiglu_gemv_k(
    int I, int H, const float* __restrict__ h_in,
    const float* __restrict__ w_gate, const float* __restrict__ w_up,
    float* __restrict__ mid
) {
    const int warp_global = (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= I) return;
    const float* wg = w_gate + static_cast<size_t>(warp_global) * H;
    const float* wu = w_up + static_cast<size_t>(warp_global) * H;
    float sg = 0.0f, su = 0.0f;
    for (int c = lane * 4; c + 3 < H; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(h_in + c);
        const float4 gv = *reinterpret_cast<const float4*>(wg + c);
        const float4 uv = *reinterpret_cast<const float4*>(wu + c);
        sg += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
        su += xv.x * uv.x + xv.y * uv.y + xv.z * uv.z + xv.w * uv.w;
    }
    for (int c = (H & ~3) + lane; c < H; c += 32) {
        if ((c & ~3) == (H & ~3) || lane < 4) {
            sg += h_in[c] * wg[c];
            su += h_in[c] * wu[c];
        }
    }
    sg = warp_reduce_sum_f32(sg);
    su = warp_reduce_sum_f32(su);
    if (lane == 0) {
        mid[warp_global] = (sg / (1.0f + expf(-sg))) * su;
    }
}

__global__ void __launch_bounds__(256, 2) fm_gemv_res_k(
    int rows, int cols, float scale, const float* __restrict__ res,
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out
) {
    const int r = (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (r >= rows) return;
    const float* wr = w + static_cast<size_t>(r) * cols;
    float s = 0.0f;
    for (int c = lane * 4; c + 3 < cols; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x + c);
        const float4 wv = *reinterpret_cast<const float4*>(wr + c);
        s += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    s = warp_reduce_sum_f32(s);
    if (lane == 0) {
        out[r] = (res ? res[r] : 0.0f) + scale * s;
    }
}

__global__ void __launch_bounds__(256, 2) fm_kv_rows_k(
    int P, int H, const float* __restrict__ hist,
    const float* __restrict__ w_k, const float* __restrict__ w_v,
    float* __restrict__ ks, float* __restrict__ vs
) {
    const int warp_in_row = (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)) + (static_cast<int>(threadIdx.x) >> 5);
    const int r = warp_in_row % H;
    const int p = warp_in_row / H;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (p >= P) return;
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
    sk = warp_reduce_sum_f32(sk);
    sv = warp_reduce_sum_f32(sv);
    if (lane == 0) {
        ks[static_cast<size_t>(p) * H + r] = sk;
        vs[static_cast<size_t>(p) * H + r] = sv;
    }
}

__global__ void __launch_bounds__(128, 2) fm_dreamer_oasis_attn_k(
    int H, int P, int n_heads,
    const float* __restrict__ q,
    const float* __restrict__ ks,
    const float* __restrict__ vs,
    float* __restrict__ mixed
) {
    const int hi = static_cast<int>(blockIdx.x);
    if (hi >= n_heads) return;
    const int hd = H / n_heads;
    const int base = hi * hd;
    const int tid = static_cast<int>(threadIdx.x);
    const float inv_sqrt = rsqrtf(static_cast<float>(hd > 0 ? hd : 1));

    __shared__ float sh_scores[16];
    __shared__ float sh_w[16];
    __shared__ float sh_part[4];
    for (int p = 0; p < P && p < 16; ++p) {
        float dot = 0.0f;
        for (int d = tid; d < hd; d += blockDim.x) {
            dot += q[base + d] * ks[static_cast<size_t>(p) * H + base + d];
        }
        dot = warp_reduce_sum_f32(dot);
        if ((tid & 31) == 0) sh_part[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            const int nw = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nw; ++w) sum += sh_part[w];
            sh_scores[p] = sum * inv_sqrt;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float max_v = 0.0f;
        for (int p = 0; p < P && p < 16; ++p) {
            if (sh_scores[p] > max_v) max_v = sh_scores[p];
        }
        float denom = expf(-max_v);
        for (int p = 0; p < P && p < 16; ++p) {
            denom += expf(sh_scores[p] - max_v);
        }
        const float inv_d = (denom > 1e-12f) ? (1.0f / denom) : 1e12f;
        for (int p = 0; p < P && p < 16; ++p) {
            sh_w[p] = expf(sh_scores[p] - max_v) * inv_d;
        }
    }
    __syncthreads();
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p < P && p < 16; ++p) {
            acc += sh_w[p] * vs[static_cast<size_t>(p) * H + base + d];
        }
        mixed[base + d] = acc;
    }
}

namespace {
static float* g_fm_ws = nullptr;
static size_t g_fm_ws_elems = 0;
}

extern "C" void flagship_microloop_cuda_launch(
    int H, int I, int P, int n_heads,
    const float* x, const float* rms_w,
    const float* w_gate, const float* w_up, const float* w_down,
    const float* hist, const float* w_q, const float* w_k, const float* w_v, const float* w_o,
    float* out, cudaStream_t stream
) {
    const size_t need = static_cast<size_t>(5) * H + static_cast<size_t>(I) + static_cast<size_t>(2) * P * H;
    if (g_fm_ws_elems < need) {
        if (g_fm_ws) cudaFree(g_fm_ws);
        cudaMalloc(&g_fm_ws, need * sizeof(float));
        g_fm_ws_elems = need;
    }
    float* h_in = g_fm_ws;
    float* x1 = h_in + H;
    float* q = x1 + H;
    float* mixed = q + H;
    float* mid = mixed + H;
    float* ks = mid + I;
    float* vs = ks + static_cast<size_t>(P) * H;

    fm_rmsnorm_f32_k<<<1, 256, 0, stream>>>(H, x, rms_w, h_in);
    fm_swiglu_gemv_k<<<(I + 7) / 8, 256, 0, stream>>>(I, H, h_in, w_gate, w_up, mid);
    fm_gemv_res_k<<<(H + 7) / 8, 256, 0, stream>>>(H, I, 0.25f, x, w_down, mid, x1);
    fm_gemv_res_k<<<(H + 7) / 8, 256, 0, stream>>>(H, H, 1.0f, nullptr, w_q, x1, q);
    fm_kv_rows_k<<<(P * H + 7) / 8, 256, 0, stream>>>(P, H, hist, w_k, w_v, ks, vs);
    fm_dreamer_oasis_attn_k<<<n_heads, 128, 0, stream>>>(H, P, n_heads, q, ks, vs, mixed);
    fm_gemv_res_k<<<(H + 7) / 8, 256, 0, stream>>>(H, H, 1.0f, x1, w_o, mixed, out);
}
