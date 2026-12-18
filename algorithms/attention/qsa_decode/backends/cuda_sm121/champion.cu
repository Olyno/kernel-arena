// SM121 Challenger (`qsa_decode_bal12_ca`) for attention/qsa_decode:
// Exact 48-CTA wave (splits=12 x 4 KV_heads = 1 CTA/SM across all 48 SMs), eliminating the
// 64-CTA 2nd-wave tail; 16-token balanced partition + cp.async.ca + __launch_bounds__(32) combine.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxSplits = 32;
static constexpr int kMaxTotalHeads = 128;
static constexpr int kMaxHeadDim = 256;

__device__ float g_dec_m[kMaxTotalHeads * kMaxSplits];
__device__ float g_dec_l[kMaxTotalHeads * kMaxSplits];
__device__ float g_dec_o[kMaxTotalHeads * kMaxSplits * kMaxHeadDim];
__device__ int g_dec_done[kMaxTotalHeads];

__device__ __forceinline__ unsigned qd_pack_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ unsigned qd_i8x2_to_h2(uint16_t packed) {
    const unsigned u = static_cast<unsigned>(packed) ^ 0x8080u;
    const unsigned biased = __byte_perm(u, 0x64006400u, 0x7150u);
    const unsigned bias = 0x64806480u;
    const __half2 res = __hsub2(*reinterpret_cast<const __half2*>(&biased),
                                *reinterpret_cast<const __half2*>(&bias));
    return *reinterpret_cast<const unsigned*>(&res);
}

__device__ __forceinline__ float qd_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void qd_cp16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                     "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src));
}

__device__ __forceinline__ void qd_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void qd_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void qd_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int D>
__device__ __forceinline__ int qd_swz_d(int row, int d) {
    if constexpr (D == 128) {
        return d ^ ((row & 7) << 4);
    } else {
        return d ^ ((row & 1) << 4);
    }
}

template <int D>
__global__ void __launch_bounds__(256) qsa_decode_mma_int8_kernel(
    int B, int Q_heads, int KV_heads, int seq_len, int gqa, int splits,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out
) {
    constexpr int K_SLICES = D >> 4;
    constexpr int T_TILES = D >> 3;
    constexpr int D4_PER_ROW = D >> 2;
    constexpr int D16_PER_ROW = D >> 4;
    constexpr int VPL = D >> 5;
    constexpr int RED_STRIDE = D + 2;
    constexpr float kLog2E = 1.4426950408889634f;
    const float q_scale = rsqrtf(static_cast<float>(D)) * kLog2E;

    const int b = static_cast<int>(blockIdx.z);
    const int kvh = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.x);
    if (b >= B || kvh >= KV_heads || sp >= splits) return;

    const int tid_all = static_cast<int>(threadIdx.x);
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ union {
        struct {
            __align__(16) __half sQ[8][D];
            __align__(16) int8_t sK_i8[8][16][D];
            __align__(16) int8_t sV_i8[8][16][D];
        } kv;
        __align__(16) float red[8 * 8 * RED_STRIDE];
    } smem;
    __shared__ int sh_is_last;

    for (int idx4 = tid_all; idx4 < 8 * D4_PER_ROW; idx4 += 256) {
        const int h_loc = idx4 / D4_PER_ROW;
        const int d4 = (idx4 - h_loc * D4_PER_ROW) << 2;
        if (h_loc < gqa) {
            const int qh = kvh * gqa + h_loc;
            const int bh = b * Q_heads + qh;
            const float4 qv = __ldg(reinterpret_cast<const float4*>(q + static_cast<size_t>(bh) * D + d4));
            *reinterpret_cast<uint2*>(&smem.kv.sQ[h_loc][d4]) = make_uint2(
                qd_pack_h2(qv.x * q_scale, qv.y * q_scale),
                qd_pack_h2(qv.z * q_scale, qv.w * q_scale));
        } else {
            *reinterpret_cast<uint2*>(&smem.kv.sQ[h_loc][d4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    unsigned q_reg[K_SLICES][2];
    const bool valid_h = (gid < gqa);
#pragma unroll
    for (int ks = 0; ks < K_SLICES; ++ks) {
        const int d0 = ks * 16 + tid4 * 2;
        if (valid_h) {
            q_reg[ks][0] = *reinterpret_cast<const unsigned*>(&smem.kv.sQ[gid][d0]);
            q_reg[ks][1] = *reinterpret_cast<const unsigned*>(&smem.kv.sQ[gid][d0 + 8]);
        } else {
            q_reg[ks][0] = 0u;
            q_reg[ks][1] = 0u;
        }
    }

    float o_acc[T_TILES][2];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) { o_acc[t][0] = 0.0f; o_acc[t][1] = 0.0f; }
    float m_row = -1e30f;
    float l_row = 0.0f;

    // 16-token tile balanced partition across splits
    const int n_tok_tiles = (seq_len + 15) >> 4;
    const int q_t = n_tok_tiles / splits;
    const int r_t = n_tok_tiles - q_t * splits;
    const int tile_start = sp * q_t + ((sp < r_t) ? sp : r_t);
    const int tile_cnt = q_t + ((sp < r_t) ? 1 : 0);
    const int t_start = tile_start << 4;
    const int t_end_raw = t_start + (tile_cnt << 4);
    const int t_end = (t_end_raw < seq_len) ? t_end_raw : seq_len;

    const int kv_base = b * KV_heads + kvh;
    const int8_t* kp_base = k_q + static_cast<size_t>(kv_base) * seq_len * D;
    const int8_t* vp_base = v_q + static_cast<size_t>(kv_base) * seq_len * D;
    const float* ks_base = k_scale + static_cast<size_t>(kv_base) * seq_len;
    const float* vs_base = v_scale + static_cast<size_t>(kv_base) * seq_len;

    for (int t0 = t_start + warp * 16; t0 < t_end; t0 += 128) {
        const int valid = (t_end - t0 < 16) ? (t_end - t0) : 16;
        for (int idx16 = lane; idx16 < 16 * D16_PER_ROW; idx16 += 32) {
            const int dt = idx16 / D16_PER_ROW;
            const int d16 = (idx16 - dt * D16_PER_ROW) << 4;
            const int sd = qd_swz_d<D>(dt, d16);
            if (dt < valid) {
                const size_t off = static_cast<size_t>(t0 + dt) * D + d16;
                qd_cp16_ca(&smem.kv.sK_i8[warp][dt][sd], kp_base + off);
                qd_cp16_ca(&smem.kv.sV_i8[warp][dt][sd], vp_base + off);
            } else {
                *reinterpret_cast<uint4*>(&smem.kv.sK_i8[warp][dt][sd]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.kv.sV_i8[warp][dt][sd]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        qd_cp_commit();
        const float ksc_tok = (lane < valid) ? __ldg(ks_base + t0 + lane) : 0.0f;
        const float vsc_tok = (lane < valid) ? __ldg(vs_base + t0 + lane) : 0.0f;
        qd_cp_wait<0>();
        __syncwarp();

        float s0 = 0.0f, s1 = 0.0f, d2u = 0.0f, d3u = 0.0f;
        float s2 = 0.0f, s3 = 0.0f, d2bu = 0.0f, d3bu = 0.0f;
#pragma unroll
        for (int ks = 0; ks < K_SLICES; ++ks) {
            const int d0 = ks * 16 + tid4 * 2;
            const int sd_a = qd_swz_d<D>(gid, d0);
            const uint16_t ka01 = *reinterpret_cast<const uint16_t*>(&smem.kv.sK_i8[warp][gid][sd_a]);
            const uint16_t ka23 = *reinterpret_cast<const uint16_t*>(&smem.kv.sK_i8[warp][gid][sd_a + 8]);
            qd_mma_m16n8k16_f16(
                s0, s1, d2u, d3u, q_reg[ks][0], 0u, q_reg[ks][1], 0u,
                qd_i8x2_to_h2(ka01), qd_i8x2_to_h2(ka23));

            const int sd_b = qd_swz_d<D>(8 + gid, d0);
            const uint16_t kb01 = *reinterpret_cast<const uint16_t*>(&smem.kv.sK_i8[warp][8 + gid][sd_b]);
            const uint16_t kb23 = *reinterpret_cast<const uint16_t*>(&smem.kv.sK_i8[warp][8 + gid][sd_b + 8]);
            qd_mma_m16n8k16_f16(
                s2, s3, d2bu, d3bu, q_reg[ks][0], 0u, q_reg[ks][1], 0u,
                qd_i8x2_to_h2(kb01), qd_i8x2_to_h2(kb23));
        }

        const int col0 = tid4 * 2;
        const float ksc0 = __shfl_sync(0xffffffffu, ksc_tok, col0);
        const float ksc1 = __shfl_sync(0xffffffffu, ksc_tok, col0 + 1);
        const float ksc2 = __shfl_sync(0xffffffffu, ksc_tok, 8 + col0);
        const float ksc3 = __shfl_sync(0xffffffffu, ksc_tok, 8 + col0 + 1);
        s0 = (col0 < valid) ? (s0 * ksc0) : -1e30f;
        s1 = (col0 + 1 < valid) ? (s1 * ksc1) : -1e30f;
        s2 = (8 + col0 < valid) ? (s2 * ksc2) : -1e30f;
        s3 = (8 + col0 + 1 < valid) ? (s3 * ksc3) : -1e30f;

        float rmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        const float m_new = fmaxf(m_row, rmax);
        const float alpha = (l_row > 0.0f) ? qd_ex2(m_row - m_new) : 0.0f;
        const float p0 = (col0 < valid) ? qd_ex2(s0 - m_new) : 0.0f;
        const float p1 = (col0 + 1 < valid) ? qd_ex2(s1 - m_new) : 0.0f;
        const float p2 = (8 + col0 < valid) ? qd_ex2(s2 - m_new) : 0.0f;
        const float p3 = (8 + col0 + 1 < valid) ? qd_ex2(s3 - m_new) : 0.0f;
        float rsum = p0 + p1 + p2 + p3;
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
        l_row = l_row * alpha + rsum;
        m_row = m_new;

        const float vsc0 = __shfl_sync(0xffffffffu, vsc_tok, col0);
        const float vsc1 = __shfl_sync(0xffffffffu, vsc_tok, col0 + 1);
        const float vsc2 = __shfl_sync(0xffffffffu, vsc_tok, 8 + col0);
        const float vsc3 = __shfl_sync(0xffffffffu, vsc_tok, 8 + col0 + 1);
        const unsigned pa0 = qd_pack_h2(p0 * vsc0, p1 * vsc1);
        const unsigned pa2 = qd_pack_h2(p2 * vsc2, p3 * vsc3);

#pragma unroll
        for (int t = 0; t < T_TILES; ++t) {
            o_acc[t][0] *= alpha;
            o_acc[t][1] *= alpha;
            const int d_col = t * 8 + gid;
            const uint16_t v_lo =
                static_cast<uint16_t>(static_cast<uint8_t>(smem.kv.sV_i8[warp][col0][qd_swz_d<D>(col0, d_col)])) |
                (static_cast<uint16_t>(static_cast<uint8_t>(smem.kv.sV_i8[warp][col0 + 1][qd_swz_d<D>(col0 + 1, d_col)])) << 8);
            const uint16_t v_hi =
                static_cast<uint16_t>(static_cast<uint8_t>(smem.kv.sV_i8[warp][8 + col0][qd_swz_d<D>(8 + col0, d_col)])) |
                (static_cast<uint16_t>(static_cast<uint8_t>(smem.kv.sV_i8[warp][8 + col0 + 1][qd_swz_d<D>(8 + col0 + 1, d_col)])) << 8);
            float t2 = 0.0f, t3 = 0.0f;
            qd_mma_m16n8k16_f16(o_acc[t][0], o_acc[t][1], t2, t3, pa0, 0u, pa2, 0u,
                                qd_i8x2_to_h2(v_lo), qd_i8x2_to_h2(v_hi));
        }
        __syncwarp();
    }

    __syncthreads();
    if (valid_h) {
        float* my_o = &smem.red[(warp * 8 + gid) * RED_STRIDE];
        if (tid4 == 0) {
            my_o[D] = m_row;
            my_o[D + 1] = l_row;
        }
#pragma unroll
        for (int t = 0; t < T_TILES; ++t) {
            const int d0 = t * 8 + tid4 * 2;
            my_o[d0 + 0] = o_acc[t][0];
            my_o[d0 + 1] = o_acc[t][1];
        }
    }
    __syncthreads();

    if (warp < gqa) {
        const int h_loc = warp;
        const int qh = kvh * gqa + h_loc;
        const int bh = b * Q_heads + qh;
        float gm = -1e30f;
        for (int w = 0; w < 8; ++w) {
            const float* wp = &smem.red[(w * 8 + h_loc) * RED_STRIDE];
            if (wp[D + 1] > 0.0f) gm = fmaxf(gm, wp[D]);
        }
        float gl = 0.0f;
        float go[VPL];
#pragma unroll
        for (int i = 0; i < VPL; ++i) go[i] = 0.0f;
        for (int w = 0; w < 8; ++w) {
            const float* wp = &smem.red[(w * 8 + h_loc) * RED_STRIDE];
            const float l_w = wp[D + 1];
            if (l_w > 0.0f) {
                const float scale_w = qd_ex2(wp[D] - gm);
                gl += l_w * scale_w;
#pragma unroll
                for (int i = 0; i < VPL; ++i) go[i] = fmaf(wp[lane + i * 32], scale_w, go[i]);
            }
        }
        if (splits == 1) {
            const float inv_l = (gl > 0.0f) ? __fdividef(1.0f, gl) : 0.0f;
            float* op = out + static_cast<size_t>(bh) * D;
#pragma unroll
            for (int i = 0; i < VPL; ++i) op[lane + i * 32] = go[i] * inv_l;
        } else {
            const int slot = bh * kMaxSplits + sp;
            if (lane == 0) {
                g_dec_m[slot] = gm;
                g_dec_l[slot] = gl;
            }
            float* dst = g_dec_o + static_cast<size_t>(slot) * kMaxHeadDim;
#pragma unroll
            for (int i = 0; i < VPL; ++i) dst[lane + i * 32] = go[i];
        }
    }
    if (splits == 1) return;

    __syncthreads();
    __threadfence();
    if (tid_all == 0) {
        const int done = atomicAdd(&g_dec_done[kv_base], 1) + 1;
        sh_is_last = (done == splits) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid_all == 0) g_dec_done[kv_base] = 0;

    if (warp < gqa) {
        const int qh = kvh * gqa + warp;
        const int bh = b * Q_heads + qh;
        float row_gm = -1e30f;
        for (int s_i = 0; s_i < splits; ++s_i) {
            const float l = g_dec_l[bh * kMaxSplits + s_i];
            if (l > 0.0f) row_gm = fmaxf(row_gm, g_dec_m[bh * kMaxSplits + s_i]);
        }
        if ((D & 3) == 0 && (lane * 4) < D) {
            float denom = 0.0f;
            float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int d = lane * 4;
            for (int s_i = 0; s_i < splits; ++s_i) {
                const int slot = bh * kMaxSplits + s_i;
                const float l = g_dec_l[slot];
                if (l > 0.0f) {
                    const float w = qd_ex2(g_dec_m[slot] - row_gm);
                    denom += l * w;
                    const float4 v4 = *reinterpret_cast<const float4*>(
                        g_dec_o + static_cast<size_t>(slot) * kMaxHeadDim + d);
                    o4.x = fmaf(v4.x, w, o4.x);
                    o4.y = fmaf(v4.y, w, o4.y);
                    o4.z = fmaf(v4.z, w, o4.z);
                    o4.w = fmaf(v4.w, w, o4.w);
                }
            }
            const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
            *reinterpret_cast<float4*>(out + static_cast<size_t>(bh) * D + d) =
                make_float4(o4.x * inv_d, o4.y * inv_d, o4.z * inv_d, o4.w * inv_d);
        } else {
            float denom = 0.0f;
            float o_comb[VPL];
#pragma unroll
            for (int i = 0; i < VPL; ++i) o_comb[i] = 0.0f;
            for (int s_i = 0; s_i < splits; ++s_i) {
                const int slot = bh * kMaxSplits + s_i;
                const float l = g_dec_l[slot];
                if (l > 0.0f) {
                    const float w = qd_ex2(g_dec_m[slot] - row_gm);
                    denom += l * w;
                    const float* sp_o = g_dec_o + static_cast<size_t>(slot) * kMaxHeadDim;
#pragma unroll
                    for (int i = 0; i < VPL; ++i) o_comb[i] = fmaf(sp_o[lane + i * 32], w, o_comb[i]);
                }
            }
            const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
            float* op = out + static_cast<size_t>(bh) * D;
#pragma unroll
            for (int i = 0; i < VPL; ++i) op[lane + i * 32] = o_comb[i] * inv_d;
        }
    }
}

__global__ void __launch_bounds__(32) qsa_decode_combine_ex2_kernel(
    int total_bh, int D, int splits, float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (bh >= total_bh) return;
    float gm = -1e30f;
    for (int sp = 0; sp < splits; ++sp) {
        const float l = g_dec_l[bh * kMaxSplits + sp];
        if (l > 0.0f) gm = fmaxf(gm, g_dec_m[bh * kMaxSplits + sp]);
    }
    if ((D & 3) == 0 && (lane * 4) < D) {
        float denom = 0.0f;
        float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int d = lane * 4;
        for (int sp = 0; sp < splits; ++sp) {
            const int slot = bh * kMaxSplits + sp;
            const float l = g_dec_l[slot];
            if (l > 0.0f) {
                const float w = qd_ex2(g_dec_m[slot] - gm);
                denom += l * w;
                const float4 v4 = *reinterpret_cast<const float4*>(g_dec_o + static_cast<size_t>(slot) * kMaxHeadDim + d);
                o4.x = fmaf(v4.x, w, o4.x);
                o4.y = fmaf(v4.y, w, o4.y);
                o4.z = fmaf(v4.z, w, o4.z);
                o4.w = fmaf(v4.w, w, o4.w);
            }
        }
        const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
        *reinterpret_cast<float4*>(out + static_cast<size_t>(bh) * D + d) =
            make_float4(o4.x * inv_d, o4.y * inv_d, o4.z * inv_d, o4.w * inv_d);
        return;
    }
    const int vpl = (D + 31) >> 5;
    if (D <= 0 || D > kMaxHeadDim || vpl > 8) return;
    float denom = 0.0f;
    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < splits; ++sp) {
        const int slot = bh * kMaxSplits + sp;
        const float l = g_dec_l[slot];
        if (l > 0.0f) {
            const float w = qd_ex2(g_dec_m[slot] - gm);
            denom += l * w;
            const float* sp_o = g_dec_o + static_cast<size_t>(slot) * kMaxHeadDim;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) o_acc[i] = fmaf(sp_o[d], w, o_acc[i]);
            }
        }
    }
    const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
    float* op = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) op[d] = o_acc[i] * inv_d;
    }
}

__global__ void __launch_bounds__(128, 4) qsa_decode_fallback_kernel(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / Q_heads;
    const int qh = bh % Q_heads;
    if (b >= B) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int vpl = (D + 31) >> 5;
    if (D <= 0 || D > kMaxHeadDim || KV_heads <= 0 || Q_heads < KV_heads || vpl > 8) return;
    const int gqa = Q_heads / KV_heads;
    const int kvh = qh / gqa;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float* q_ptr = q + static_cast<size_t>(bh) * D;
    const int kv_base = b * KV_heads + kvh;
    float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = q_ptr[d]; }
    float m = -1e30f, s = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        const int s_idx = kv_base * seq_len + t;
        const float ks = k_scale[s_idx], vs = v_scale[s_idx];
        float dot = 0.0f;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) dot += qv[i] * static_cast<float>(k_q[static_cast<size_t>(s_idx) * D + d]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float sc = dot * ks * inv_sqrt_d;
        const float m_new = fmaxf(m, sc);
        const float alpha = (s > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        s = s * alpha + p; m = m_new;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * alpha + p * (static_cast<float>(v_q[static_cast<size_t>(s_idx) * D + d]) * vs);
        }
    }
    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    float* o_ptr = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) o_ptr[d] = acc[i] * inv_s; }
}

}  // namespace

extern "C" void qsa_decode_cuda_launch(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    cudaStream_t stream
) {
    if (KV_heads <= 0 || Q_heads < KV_heads || (Q_heads % KV_heads) != 0) return;  // invalid grouped-query geometry
    const int gqa = Q_heads / KV_heads;
    const int total_bh = B * Q_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_q | (uintptr_t)v_q) & 15u) == 0u);
    if ((D == 128 || D == 32) && gqa <= 8 && total_bh <= kMaxTotalHeads && aligned16) {
        int splits = 1;
        if (seq_len >= 1024) {
            const int max_tiles = (seq_len + 15) >> 4;
            splits = (max_tiles >= 12) ? 12 : max_tiles;
            if (splits < 1) splits = 1;
        } else if (seq_len >= 256) {
            splits = 8;
        }
        dim3 grid(splits, KV_heads, B);
        if (D == 128) {
            qsa_decode_mma_int8_kernel<128><<<grid, 256, 0, stream>>>(
                B, Q_heads, KV_heads, seq_len, gqa, splits, q, k_q, v_q, k_scale, v_scale, out
            );
        } else {
            qsa_decode_mma_int8_kernel<32><<<grid, 256, 0, stream>>>(
                B, Q_heads, KV_heads, seq_len, gqa, splits, q, k_q, v_q, k_scale, v_scale, out
            );
        }
    } else {
        qsa_decode_fallback_kernel<<<total_bh, 32, 0, stream>>>(
            B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out
        );
    }
}
