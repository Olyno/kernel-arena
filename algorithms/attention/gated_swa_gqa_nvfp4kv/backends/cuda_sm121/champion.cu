#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 challenger for attention/gated_swa_gqa_nvfp4kv: warp-per-head online-softmax
// attention with weightless QK-RMSNorm + interleaved RoPE/NoPE, GQA sharing, causal
// sliding-window over a float32 KV ring and global unit-scale NVFP4 KV (E2M1 nibbles +
// group-16 E4M3FN scales, fixed unit global scale), per-head sigmoid output gate.
// Head vector lives in per-lane register slots reduced with __shfl_xor_sync; block-wide
// cooperative fallback kernels keep the launch correct for any head_dim beyond the
// register budget and for the global NVFP4 tier (reductions use shared-memory scratch).

#define GSWA_MAXD 256
#define GSWA_MAXSLOTS ((GSWA_MAXD + 31) / 32)
#define GSWA_RED_SLOTS 16

namespace {

__constant__ float c_e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

__device__ __forceinline__ float e2m1_dec(uint8_t code) {
    const float v = c_e2m1[code & 7u];
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3_dec(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    float v = (e == 0) ? (float)m * 0.001953125f : exp2f((float)(e - 7)) * (1.0f + (float)m * 0.125f);
    return (b & 0x80u) ? -v : v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Full-block reduction for width > 32: per-warp partials into red[], fixed-order
// re-summation so every thread derives the identical value (softmax state stays uniform).
__device__ __forceinline__ float gswa_block_sum(float v, int tid, int width, float* red) {
    v = warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    const int nw = width >> 5;
    for (int w = 0; w < nw; ++w) t += red[w];
    __syncthreads();
    return t;
}

// Weightless RMS norm then interleaved RoPE into the head slot layout [D].
// width <= 32 keeps a warp-only path (syncwarp, safe under partially active blocks);
// width > 32 adds the shared-scratch block reduction and block syncs around the
// phases whose strided reads span warps.
__device__ __forceinline__ void gswa_norm_rope(const float* __restrict__ src, int D,
                                               const float* __restrict__ ctab,
                                               const float* __restrict__ stab,
                                               int use_rope, float eps,
                                               float* __restrict__ s, int tid, int width,
                                               float* __restrict__ red) {
    float sum = 0.0f;
    for (int d = tid; d < D; d += width) sum = fmaf(src[d], src[d], sum);
    const float tot = (width > 32) ? gswa_block_sum(sum, tid, width, red) : warp_sum(sum);
    const float inv = rsqrtf(tot / (float)D + eps);
    for (int d = tid; d < D; d += width) s[d] = src[d] * inv;
    const int half = D >> 1;
    if (width > 32) {
        __syncthreads();
        if (use_rope) {
            for (int i = tid; i < half; i += width) {
                const float a = s[2 * i], b = s[2 * i + 1];
                const float c = ctab[i], sn = stab[i];
                s[2 * i] = a * c - b * sn;
                s[2 * i + 1] = a * sn + b * c;
            }
        }
        __syncthreads();
        return;
    }
    __syncwarp();
    if (use_rope) {
        for (int i = tid; i < half; i += width) {
            const float a = s[2 * i], b = s[2 * i + 1];
            const float c = ctab[i], sn = stab[i];
            s[2 * i] = a * c - b * sn;
            s[2 * i + 1] = a * sn + b * c;
        }
    }
    __syncwarp();
}

__device__ __forceinline__ void gswa_unpack(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ sc,
                                           int D, float* __restrict__ s, int tid, int width) {
    const int groups = D >> 4;
    for (int g = tid; g < groups; g += width) {
        const float s_ = e4m3_dec(sc[g]);
        for (int p = 0; p < 8; ++p) {
            const uint8_t b = nib[g * 8 + p];
            s[g * 16 + p * 2] = e2m1_dec(b & 0xFu) * s_;
            s[g * 16 + p * 2 + 1] = e2m1_dec(b >> 4) * s_;
        }
    }
}

template <int HEAD_TILE>
__global__ void __launch_bounds__(HEAD_TILE * 32) gswa_swa_kernel(
    int M, int H_q, int H_kv, int D, int sliding_window, int use_rope,
    float qk_scale_factor, float eps, int pos_base, int ctx,
    const float* __restrict__ q, const float* __restrict__ k_ring, const float* __restrict__ v_ring,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    const float* __restrict__ gate_z, float* __restrict__ out) {
    const int m = (int)blockIdx.x;
    const int h_base = (int)blockIdx.y * HEAD_TILE;
    const int tx = (int)threadIdx.x;
    const int wid = tx >> 5, lane = tx & 31;
    const int h = h_base + wid;
    const bool act = (m < M && h < H_q);
    const int gqa = H_q / H_kv, half = D >> 1, W = (sliding_window > 0) ? sliding_window : 1;
    const float scale = ((qk_scale_factor > 0.0f) ? qk_scale_factor : 1.0f) * rsqrtf((float)D);

    __shared__ float s_q[HEAD_TILE][GSWA_MAXD];
    __shared__ float s_k[HEAD_TILE][GSWA_MAXD];
    __shared__ float s_v[HEAD_TILE][GSWA_MAXD];

    const float* ctab = rope_cos + (size_t)m * half;
    const float* stab = rope_sin + (size_t)m * half;
    if (act) gswa_norm_rope(q + ((size_t)m * H_q + h) * D, D, ctab, stab, use_rope, eps, s_q[wid], lane, 32, nullptr);

    const int q_pos = pos_base + m;
    int lo = q_pos - W + 1; if (lo < 0) lo = 0;
    const int start = (pos_base - ctx > 0) ? (pos_base - ctx) : 0;
    const int kvh = act ? (h / gqa) : 0;
    float acc[GSWA_MAXSLOTS];
    float m_ = -1e30f, l_ = 0.0f;
    const int nslots = (D + 31) >> 5;
#pragma unroll
    for (int s = 0; s < GSWA_MAXSLOTS; ++s) acc[s] = 0.0f;

    const int nkey = (pos_base - start) + (m + 1);
    for (int ki = 0; ki < nkey; ++ki) {
        if (ki < pos_base - start) {
            const int r = start + ki;
            if (r < lo) continue;
            if (act) {
                const int slot = (sliding_window > 0) ? (r % W) : r;
                const float* ksrc = k_ring + ((size_t)slot * H_kv + kvh) * D;
                const float* vsrc = v_ring + ((size_t)slot * H_kv + kvh) * D;
                for (int d = lane; d < D; d += 32) { s_k[wid][d] = __ldg(&ksrc[d]); s_v[wid][d] = __ldg(&vsrc[d]); }
            }
        } else {
            const int j = ki - (pos_base - start);
            if (pos_base + j < lo) continue;
            if (act) {
                gswa_norm_rope(k_new + ((size_t)j * H_kv + kvh) * D, D,
                               rope_cos + (size_t)j * half, rope_sin + (size_t)j * half, use_rope, eps, s_k[wid], lane, 32, nullptr);
                for (int d = lane; d < D; d += 32) s_v[wid][d] = __ldg(&v_new[((size_t)j * H_kv + kvh) * D + d]);
            }
        }
        __syncwarp();
        if (!act) continue;
        float dot = 0.0f;
#pragma unroll
        for (int s = 0; s < GSWA_MAXSLOTS; ++s) {
            const int d = s * 32 + lane;
            if (s < nslots && d < D) dot = fmaf(s_q[wid][d], s_k[wid][d], dot);
        }
        dot = warp_sum(dot);
        const float sc = dot * scale;
        const float nm = fmaxf(m_, sc);
        const float corr = __expf(m_ - nm);
        const float p = __expf(sc - nm);
        l_ = l_ * corr + p;
#pragma unroll
        for (int s = 0; s < GSWA_MAXSLOTS; ++s) {
            const int d = s * 32 + lane;
            if (s < nslots && d < D) acc[s] = fmaf(p, s_v[wid][d], acc[s] * corr);
        }
        m_ = nm;
        __syncwarp();
    }

    if (!act) return;
    const float inv = 1.0f / l_;
    float* ov = out + ((size_t)m * H_q + h) * D;
#pragma unroll
    for (int s = 0; s < GSWA_MAXSLOTS; ++s) {
        const int d = s * 32 + lane;
        if (s < nslots && d < D) {
            float o = acc[s] * inv;
            if (gate_z) { const float z = __ldg(&gate_z[((size_t)m * H_q + h) * D + d]); o *= 1.0f / (1.0f + __expf(-z)); }
            ov[d] = o;
        }
    }
}

// Scalar generic fallback: any head_dim / batch, block-cooperative softmax per (m, h).
__global__ void gswa_swa_generic(
    int M, int H_q, int H_kv, int D, int sliding_window, int use_rope,
    float qk_scale_factor, float eps, int pos_base, int ctx,
    const float* __restrict__ q, const float* __restrict__ k_ring, const float* __restrict__ v_ring,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    const float* __restrict__ gate_z, float* __restrict__ out) {
    const int task = (int)blockIdx.x;  // (m*H_q)+h
    const int m = task / H_q, h = task % H_q;
    const int tx = (int)threadIdx.x, width = (int)blockDim.x;
    const int gqa = H_q / H_kv, half = D >> 1, W = (sliding_window > 0) ? sliding_window : 1;
    const float scale = ((qk_scale_factor > 0.0f) ? qk_scale_factor : 1.0f) / sqrtf((float)D);
    extern __shared__ float sm[];
    float* s_q = sm; float* s_k = sm + D; float* acc = sm + 2 * D; float* red = sm + 3 * D;
    const float* ctab = rope_cos + (size_t)m * half;
    const float* stab = rope_sin + (size_t)m * half;
    gswa_norm_rope(q + ((size_t)m * H_q + h) * D, D, ctab, stab, use_rope, eps, s_q, tx, width, red);
    const int q_pos = pos_base + m;
    int lo = q_pos - W + 1; if (lo < 0) lo = 0;
    const int start = (pos_base - ctx > 0) ? (pos_base - ctx) : 0;
    const int kvh = h / gqa;
    float m_ = -1e30f, l_ = 0.0f;
    for (int d = tx; d < D; d += width) acc[d] = 0.0f;
    __syncthreads();
    for (int r = start; r < pos_base; ++r) {  // skips below are block-uniform
        if (r < lo) continue;
        const int slot = (sliding_window > 0) ? (r % W) : r;
        for (int d = tx; d < D; d += width) s_k[d] = __ldg(&k_ring[((size_t)slot * H_kv + kvh) * D + d]);
        __syncthreads();
        float dot = 0.0f;
        for (int d = tx; d < D; d += width) dot = fmaf(s_q[d], s_k[d], dot);
        const float sc = gswa_block_sum(dot, tx, width, red) * scale;
        const float nm = fmaxf(m_, sc);
        const float corr = expf(m_ - nm), p = expf(sc - nm);
        l_ = l_ * corr + p; m_ = nm;
        for (int d = tx; d < D; d += width)
            acc[d] = fmaf(p, __ldg(&v_ring[((size_t)slot * H_kv + kvh) * D + d]), acc[d] * corr);
        __syncthreads();
    }
    for (int j = 0; j <= m; ++j) {
        if (pos_base + j < lo) continue;
        gswa_norm_rope(k_new + ((size_t)j * H_kv + kvh) * D, D,
                       rope_cos + (size_t)j * half, rope_sin + (size_t)j * half, use_rope, eps, s_k, tx, width, red);
        float dot = 0.0f;
        for (int d = tx; d < D; d += width) dot = fmaf(s_q[d], s_k[d], dot);
        const float sc = gswa_block_sum(dot, tx, width, red) * scale;
        const float nm = fmaxf(m_, sc);
        const float corr = expf(m_ - nm), p = expf(sc - nm);
        l_ = l_ * corr + p; m_ = nm;
        for (int d = tx; d < D; d += width)
            acc[d] = fmaf(p, __ldg(&v_new[((size_t)j * H_kv + kvh) * D + d]), acc[d] * corr);
        __syncthreads();
    }
    const float inv = 1.0f / l_;
    float* ov = out + ((size_t)m * H_q + h) * D;
    for (int d = tx; d < D; d += width) {
        float o = acc[d] * inv;
        if (gate_z) { const float z = gate_z[((size_t)m * H_q + h) * D + d]; o *= 1.0f / (1.0f + expf(-z)); }
        ov[d] = o;
    }
}

// Global unit-scale NVFP4 KV tier: block-cooperative decode + causal online softmax
// per (m, h). s_k / s_w are the transient K and V rows, acc stays persistent.
__global__ void gswa_nvfp4_kernel(
    int M, int H_q, int H_kv, int D, int S, int use_rope,
    float qk_scale_factor, float eps, int pos_base,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_nib, const uint8_t* __restrict__ k_sc,
    const uint8_t* __restrict__ v_nib, const uint8_t* __restrict__ v_sc,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    const float* __restrict__ gate_z, float* __restrict__ out) {
    const int task = (int)blockIdx.x;
    const int m = task / H_q, h = task % H_q;
    const int tx = (int)threadIdx.x, width = (int)blockDim.x;
    const int gqa = H_q / H_kv, half = D >> 1, hn = D / 2, hs = D / 16;
    const float scale = ((qk_scale_factor > 0.0f) ? qk_scale_factor : 1.0f) / sqrtf((float)D);
    extern __shared__ float sm[];
    float* s_q = sm; float* s_k = sm + D; float* acc = sm + 2 * D; float* s_w = sm + 3 * D;
    float* red = sm + 4 * D;
    gswa_norm_rope(q + ((size_t)m * H_q + h) * D, D, rope_cos + (size_t)m * half,
                   rope_sin + (size_t)m * half, use_rope, eps, s_q, tx, width, red);
    const int q_pos = (pos_base + m < S - 1) ? (pos_base + m) : (S - 1);
    const int kvh = h / gqa;
    float m_ = -1e30f, l_ = 0.0f;
    for (int d = tx; d < D; d += width) acc[d] = 0.0f;
    __syncthreads();
    for (int p = 0; p <= q_pos; ++p) {
        const size_t row = (size_t)p * H_kv + kvh;
        gswa_unpack(k_nib + row * hn, k_sc + row * hs, D, s_k, tx, width);
        gswa_unpack(v_nib + row * hn, v_sc + row * hs, D, s_w, tx, width);
        __syncthreads();
        float dot = 0.0f;
        for (int d = tx; d < D; d += width) dot = fmaf(s_q[d], s_k[d], dot);
        const float sc = gswa_block_sum(dot, tx, width, red) * scale;
        const float nm = fmaxf(m_, sc);
        const float corr = expf(m_ - nm), p_w = expf(sc - nm);
        l_ = l_ * corr + p_w; m_ = nm;
        for (int d = tx; d < D; d += width) acc[d] = fmaf(p_w, s_w[d], acc[d] * corr);
        __syncthreads();
    }
    const float inv = 1.0f / l_;
    float* ov = out + ((size_t)m * H_q + h) * D;
    for (int d = tx; d < D; d += width) {
        float o = acc[d] * inv;
        if (gate_z) { const float z = gate_z[((size_t)m * H_q + h) * D + d]; o *= 1.0f / (1.0f + expf(-z)); }
        ov[d] = o;
    }
}

}  // namespace

extern "C" void gated_swa_gqa_cuda_launch(
    int M, int H_q, int H_kv, int D, int sliding_window, int use_rope,
    float qk_scale_factor, float eps, int pos_base, int ctx,
    const float* q, const float* k_ring, const float* v_ring,
    const float* k_new, const float* v_new,
    const float* rope_cos, const float* rope_sin, const float* gate_z, float* out,
    cudaStream_t stream) {
    if (M <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0) return;
    if (D <= GSWA_MAXD) {
        constexpr int HEAD_TILE = 4;
        dim3 grid((unsigned)M, (unsigned)((H_q + HEAD_TILE - 1) / HEAD_TILE));
        gswa_swa_kernel<HEAD_TILE><<<grid, HEAD_TILE * 32, 0, stream>>>(
            M, H_q, H_kv, D, sliding_window, use_rope, qk_scale_factor, eps, pos_base, ctx,
            q, k_ring, v_ring, k_new, v_new, rope_cos, rope_sin, gate_z, out);
    } else {
        const int blocks = M * H_q;
        const int threads = 128;
        gswa_swa_generic<<<blocks, threads, (3 * D + GSWA_RED_SLOTS) * sizeof(float), stream>>>(
            M, H_q, H_kv, D, sliding_window, use_rope, qk_scale_factor, eps, pos_base, ctx,
            q, k_ring, v_ring, k_new, v_new, rope_cos, rope_sin, gate_z, out);
    }
}

extern "C" void gated_swa_gqa_nvfp4kv_cuda_launch(
    int M, int H_q, int H_kv, int D, int S, int use_rope,
    float qk_scale_factor, float eps, int pos_base,
    const float* q,
    const uint8_t* k_nib, const uint8_t* k_sc, const uint8_t* v_nib, const uint8_t* v_sc,
    const float* rope_cos, const float* rope_sin, const float* gate_z, float* out,
    cudaStream_t stream) {
    if (M <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0 || S <= 0 || (D % 16) != 0) return;
    const int blocks = M * H_q;
    gswa_nvfp4_kernel<<<blocks, 128, (4 * D + GSWA_RED_SLOTS) * sizeof(float), stream>>>(
        M, H_q, H_kv, D, S, use_rope, qk_scale_factor, eps, pos_base,
        q, k_nib, k_sc, v_nib, v_sc, rope_cos, rope_sin, gate_z, out);
}
