// SM121 Challenger (`qsa_decode_bal12_ca`) for attention/qsa_decode: exact 48-CTA wave
// (splits=12 x 4 KV_heads = 1 CTA/SM across all 48 SMs, no 2nd-wave tail); 16-token balanced
// partition + cp.async.ca + __launch_bounds__(32) combine. Split state is caller-owned: partials
// and the completion counter live in a stream-ordered workspace sized by geometry, never in shared globals.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "qsa_decode_helpers.cuh"

namespace {

template <int D>
__global__ void __launch_bounds__(256) qsa_decode_mma_int8_kernel(
    int B, int Q_heads, int KV_heads, int seq_len, int gqa, int splits,
    float* __restrict__ ws_m, float* __restrict__ ws_l, float* __restrict__ ws_o,
    int* __restrict__ ws_done, unsigned o_stride_f,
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

    extern __shared__ __align__(16) unsigned char qd_smem_raw[];
    QdSmem<D>& smem = *reinterpret_cast<QdSmem<D>*>(qd_smem_raw);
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
            const int slot = bh * splits + sp;
            if (tid4 == 0) {
                ws_m[slot] = gm;
                ws_l[slot] = gl;
            }
            float* dst = ws_o + static_cast<size_t>(slot) * o_stride_f;
#pragma unroll
            for (int i = 0; i < VPL; ++i) dst[lane + i * 32] = go[i];
        }
    }
    if (splits == 1) return;

    __syncthreads();
    __threadfence();
    if (tid_all == 0) {
        const int done = atomicAdd(&ws_done[kv_base], 1) + 1;
        sh_is_last = (done == splits) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid_all == 0) ws_done[kv_base] = 0;  // self-resetting completion counter

    if (warp < gqa) {
        const int qh = kvh * gqa + warp;
        const int bh = b * Q_heads + qh;
        float row_gm = -1e30f;
        for (int s_i = 0; s_i < splits; ++s_i) {
            const float l = ws_l[bh * splits + s_i];
            if (l > 0.0f) row_gm = fmaxf(row_gm, ws_m[bh * splits + s_i]);
        }
        if ((D & 3) == 0) {
            for (int d = lane * 4; d < D; d += 128) {
                float denom = 0.0f;
                float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s_i = 0; s_i < splits; ++s_i) {
                    const int slot = bh * splits + s_i;
                    const float l = ws_l[slot];
                    if (l > 0.0f) {
                        const float w = qd_ex2(ws_m[slot] - row_gm);
                        denom += l * w;
                        const float4 v4 = *reinterpret_cast<const float4*>(
                            ws_o + static_cast<size_t>(slot) * o_stride_f + d);
                        o4.x = fmaf(v4.x, w, o4.x);
                        o4.y = fmaf(v4.y, w, o4.y);
                        o4.z = fmaf(v4.z, w, o4.z);
                        o4.w = fmaf(v4.w, w, o4.w);
                    }
                }
                const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
                *reinterpret_cast<float4*>(out + static_cast<size_t>(bh) * D + d) =
                    make_float4(o4.x * inv_d, o4.y * inv_d, o4.z * inv_d, o4.w * inv_d);
            }
        } else {
            float denom = 0.0f;
            float o_comb[VPL];
#pragma unroll
            for (int i = 0; i < VPL; ++i) o_comb[i] = 0.0f;
            for (int s_i = 0; s_i < splits; ++s_i) {
                const int slot = bh * splits + s_i;
                const float l = ws_l[slot];
                if (l > 0.0f) {
                    const float w = qd_ex2(ws_m[slot] - row_gm);
                    denom += l * w;
                    const float* sp_o = ws_o + static_cast<size_t>(slot) * o_stride_f;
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

void qd_launch_core(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    void* ws, cudaStream_t stream
) {
    if (KV_heads <= 0 || Q_heads < KV_heads || (Q_heads % KV_heads) != 0) return;
    const int gqa = Q_heads / KV_heads, total_bh = B * Q_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_q | (uintptr_t)v_q) & 15u) == 0u);
    if ((D == 256 || D == 128 || D == 32) && gqa <= 8 && total_bh <= kMaxTotalHeads && aligned16) {
        const int splits = qd_pick_splits(seq_len);
        float* ws_m = nullptr; float* ws_l = nullptr; float* ws_o = nullptr; int* ws_done = nullptr;
        unsigned o_stride_f = 0u;
        if (splits > 1) {
            unsigned char* base = static_cast<unsigned char*>(ws);
            const unsigned long long n = static_cast<unsigned long long>(total_bh) * splits;
            const unsigned long long ml = qd_align_up(n * 4ull, kQdAlign);
            o_stride_f = static_cast<unsigned>((D + 3) & ~3);
            ws_m = reinterpret_cast<float*>(base); ws_l = reinterpret_cast<float*>(base + ml);
            ws_o = reinterpret_cast<float*>(base + 2ull * ml);
            ws_done = reinterpret_cast<int*>(base + qd_align_up(2ull * ml + n * o_stride_f * 4ull, kQdAlign));
            cudaMemsetAsync(ws_done, 0, static_cast<size_t>(B) * KV_heads * sizeof(int), stream);
        }
        dim3 grid(splits, KV_heads, B);
        if (D == 256) {
            constexpr size_t kSmem = sizeof(QdSmem<256>);
            if (cudaFuncSetAttribute(qsa_decode_mma_int8_kernel<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kSmem)) != cudaSuccess) return;
            qsa_decode_mma_int8_kernel<256><<<grid, 256, kSmem, stream>>>(
                B, Q_heads, KV_heads, seq_len, gqa, splits, ws_m, ws_l, ws_o, ws_done, o_stride_f,
                q, k_q, v_q, k_scale, v_scale, out);
        } else if (D == 128) {
            qsa_decode_mma_int8_kernel<128><<<grid, 256, sizeof(QdSmem<128>), stream>>>(
                B, Q_heads, KV_heads, seq_len, gqa, splits, ws_m, ws_l, ws_o, ws_done, o_stride_f,
                q, k_q, v_q, k_scale, v_scale, out);
        } else {
            qsa_decode_mma_int8_kernel<32><<<grid, 256, sizeof(QdSmem<32>), stream>>>(
                B, Q_heads, KV_heads, seq_len, gqa, splits, ws_m, ws_l, ws_o, ws_done, o_stride_f,
                q, k_q, v_q, k_scale, v_scale, out);
        }
    } else {
        qsa_decode_fallback_kernel<<<total_bh, 32, 0, stream>>>(
            B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out
        );
    }
}

}  // namespace

extern "C" unsigned long long qsa_decode_cuda_scratch_bytes(int B, int Q_heads, int KV_heads, int D, int seq_len) {
    if (KV_heads <= 0 || Q_heads < KV_heads || (Q_heads % KV_heads) != 0) return 0ull;
    if ((D != 256 && D != 128 && D != 32) || B <= 0 || Q_heads <= 0 || Q_heads / KV_heads > 8) return 0ull;
    const int total_bh = B * Q_heads;
    if (total_bh > kMaxTotalHeads) return 0ull;
    return qd_scratch_bytes_pure(total_bh, qd_pick_splits(seq_len), D, B * KV_heads, kQdAlign);
}

extern "C" void qsa_decode_cuda_launch_ws(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    const unsigned long long need = qsa_decode_cuda_scratch_bytes(B, Q_heads, KV_heads, D, seq_len);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
    if (need > 0ull && (ws == nullptr || (addr & (kQdAlign - 1ull)) != 0ull || ws_bytes < need)) {
        return;  // caller-owned workspace contract unsatisfied for this geometry
    }
    qd_launch_core(B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out, ws, stream);
}

extern "C" void qsa_decode_cuda_launch(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    cudaStream_t stream
) {
    void* ws = nullptr;
    const unsigned long long need = qsa_decode_cuda_scratch_bytes(B, Q_heads, KV_heads, D, seq_len);
    if (need > 0ull) {
        // stream-ordered private scratch: capture-safe, no shared mutable registry, no cross-stream lock
        if (cudaMallocAsync(&ws, static_cast<size_t>(need), stream) != cudaSuccess) return;
    }
    qd_launch_core(B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out, ws, stream);
    if (need > 0ull) (void)cudaFreeAsync(ws, stream);
}
