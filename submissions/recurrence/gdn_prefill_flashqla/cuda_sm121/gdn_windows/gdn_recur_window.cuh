// Windowed D128 double-buffered FP16 recurrence kernel for the bounded-window
// challenger. The champion ran the WHOLE sequence in one launch with sequence-wide
// slabs and kept the recurrent state only in registers from first to last chunk.
// This kernel processes ONE 4096-token window (chunk indices and slab offsets are
// window-relative, output token rows gain tok_base), reads its initial state as
// FP32 from state_in and, when save_state != 0, writes the final window state
// back to state_out as plain FP32 register bits (no conversion, no truncation),
// so windows chain bit-exactly through the carry buffer. All MMA, decay-scaling,
// barrier and reduction-order details stay champion-verbatim, which keeps every
// output element and every chunk-boundary state bit-identical.
#pragma once

#include "gdn_common.cuh"

namespace {

struct GdnWinRecurSmem {
    __align__(16) __half s_BUF[2][FG_CHUNK][FG_D128];
    __align__(16) float s_UR[FG_CHUNK][32 + 4];
    __align__(16) __half s_UH[FG_CHUNK][32 + 8];
    __align__(16) float s_part[1][FG_CHUNK][32 + 4];
    __align__(16) __half s_A[FG_CHUNK][FG_CHUNK + 8];
    float s_cg[FG_CHUNK + 1];
    float s_ek[FG_CHUNK];
};
static_assert(sizeof(GdnWinRecurSmem) <= 48u * 1024u, "GdnWinRecurSmem exceeds 48 KiB");

__global__ void __launch_bounds__(256, 2)
gdn_win_recur_pipe_kernel(
    int w_seq, int tok_base, int H,
    const float* __restrict__ state_in,
    float* state_out,
    int save_state,
    const __half* __restrict__ fq_q,
    const __half* __restrict__ fq_k,
    const __half* __restrict__ fq_u,
    const __half* __restrict__ fq_w,
    const __half* __restrict__ fq_a,
    const float* __restrict__ fq_cg,
    float* __restrict__ out
) {
    __shared__ GdnWinRecurSmem smem;
    const int h = static_cast<int>(blockIdx.x);
    const int vb = static_cast<int>(blockIdx.y);
    if (h >= H || vb >= 4) return;
    const int v_off = vb * 32;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wt = warp >> 2;   // 0..1 -> 64 K-rows each (ONLY 1 s_part buffer!)
    const int wf = warp & 3;    // 0..3 -> 8 V-cols each
    const int k_off = wt * 64;
    const int v_local = wf * 8;

    float* s_H_init = reinterpret_cast<float*>(&smem.s_BUF[0][0][0]);
    const size_t st_head_off = static_cast<size_t>(h) * FG_D128 * FG_D128;
    for (int idx = tx; idx < 1024; idx += 256) {
        const int r = idx >> 3;
        const int c4 = (idx & 7) << 2;
        fg_cp16(&s_H_init[static_cast<size_t>(r) * 32 + c4],
                state_in + st_head_off + static_cast<size_t>(r) * FG_D128 + v_off + c4);
    }
    fg_cp_commit();
    fg_cp_wait<0>();
    __syncthreads();

    // Hold H[k_off..k_off+63, v_local..v_local+7] in FP32 registers (4 ks of 16 -> 16 floats)
    float h_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kr0 = k_off + ks * 16 + tid4 * 2;
        const int kr2 = kr0 + 8;
        const int nc = v_local + gid;
        h_reg[ks][0] = s_H_init[(kr0 + 0) * 32 + nc];
        h_reg[ks][1] = s_H_init[(kr0 + 1) * 32 + nc];
        h_reg[ks][2] = s_H_init[(kr2 + 0) * 32 + nc];
        h_reg[ks][3] = s_H_init[(kr2 + 1) * 32 + nc];
    }
    __syncthreads();

    const int n_chunks = (w_seq + FG_CHUNK - 1) / FG_CHUNK;
    auto issue_slab_h = [&](int buf_idx, const __half* ptr, size_t slab_base) {
        // 32 rows * 128 halfs = 512 chunks of 8 halfs (16B)
        for (int idx = tx; idx < 512; idx += 256) {
            const int r = idx >> 4;
            const int d = (idx & 15) << 3;
            fg_cp16(&smem.s_BUF[buf_idx][r][fg_swz128(r, d)], ptr + slab_base + static_cast<size_t>(r) * FG_D128 + d);
        }
    };

    if (n_chunks > 0) {
        const size_t ch0 = static_cast<size_t>(0) * H + h;
        issue_slab_h(0, fq_w, ch0 * FG_CHUNK * FG_D128);
        fg_cp_commit();
    }

    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * FG_CHUNK;
        const int len = (t0 + FG_CHUNK <= w_seq) ? FG_CHUNK : (w_seq - t0);
        const size_t ch_idx = static_cast<size_t>(c) * H + h;
        const size_t slab_base = ch_idx * FG_CHUNK * FG_D128;

        // Load U (tx<128) and cp.async A (tx>=128) in parallel across all 8 warps!
        if (tx < 128) {
            const int r = tx >> 2;
            const int c8 = (tx & 3) << 3;
            const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(
                fq_u + slab_base + static_cast<size_t>(r) * FG_D128 + v_off + c8));
            const __half* hp = reinterpret_cast<const __half*>(&u4);
#pragma unroll
            for (int e = 0; e < 8; ++e) smem.s_UR[r][c8 + e] = __half2float(hp[e]);
        } else {
            const int t2 = tx - 128;
            const int r = t2 >> 2;
            const int c8 = (t2 & 3) << 3;
            fg_cp16(&smem.s_A[r][c8], fq_a + ch_idx * (FG_CHUNK * FG_CHUNK) + static_cast<size_t>(r) * FG_CHUNK + c8);
        }
        if (tx < FG_CHUNK + 1) {
            smem.s_cg[tx] = __ldg(fq_cg + ch_idx * (FG_CHUNK + 1) + tx);
        }
        fg_cp_wait<0>();
        __syncthreads();
        if (tx < FG_CHUNK) {
            const float cg_end_v = smem.s_cg[len];
            smem.s_ek[tx] = (tx < len) ? fg_ex2(cg_end_v - smem.s_cg[tx + 1]) : 0.0f;
        }

        // Prefetch Q[c] into s_BUF[1] underneath W[c] @ H
        issue_slab_h(1, fq_q, slab_base);
        fg_cp_commit();

        unsigned bh0[4], bh1[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bh0[ks] = fg_pack_h2(h_reg[ks][0], h_reg[ks][1]);
            bh1[ks] = fg_pack_h2(h_reg[ks][2], h_reg[ks][3]);
        }

        float hw[2][4];
        const int c_lo = v_local + tid4 * 2;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = mt * 16;
            hw[mt][0] = 0.0f; hw[mt][1] = 0.0f; hw[mt][2] = 0.0f; hw[mt][3] = 0.0f;
            const int m_id_r = lane >> 3;
            const int r_ld_r = m0 + (lane & 7) + ((m_id_r & 1) << 3);
            const int c_sub_r = (m_id_r >> 1) << 3;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_off + ks * 16;
                unsigned a0, a1, a2, a3;
                fg_ldmatrix_x4(&smem.s_BUF[0][r_ld_r][fg_swz128(r_ld_r, k0 + c_sub_r)], a0, a1, a2, a3);
                fg_mma_m16n8k16_f16(hw[mt][0], hw[mt][1], hw[mt][2], hw[mt][3], a0, a1, a2, a3, bh0[ks], bh1[ks]);
            }
            if (wt == 1) {
                smem.s_part[0][m0 + gid][c_lo + 0] = hw[mt][0];
                smem.s_part[0][m0 + gid][c_lo + 1] = hw[mt][1];
                smem.s_part[0][m0 + gid + 8][c_lo + 0] = hw[mt][2];
                smem.s_part[0][m0 + gid + 8][c_lo + 1] = hw[mt][3];
            }
        }
        __syncthreads();

        // Prefetch K[c] into s_BUF[0] while reducing R = U - HW and running Q @ H
        issue_slab_h(0, fq_k, slab_base);
        fg_cp_commit();
        if (wt == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                const float r0 = smem.s_UR[m0 + gid][c_lo + 0] - (hw[mt][0] + smem.s_part[0][m0 + gid][c_lo + 0]);
                const float r1 = smem.s_UR[m0 + gid][c_lo + 1] - (hw[mt][1] + smem.s_part[0][m0 + gid][c_lo + 1]);
                const float r2 = smem.s_UR[m0 + gid + 8][c_lo + 0] - (hw[mt][2] + smem.s_part[0][m0 + gid + 8][c_lo + 0]);
                const float r3 = smem.s_UR[m0 + gid + 8][c_lo + 1] - (hw[mt][3] + smem.s_part[0][m0 + gid + 8][c_lo + 1]);
                *reinterpret_cast<unsigned*>(&smem.s_UH[m0 + gid][c_lo]) = fg_pack_h2(r0, r1);
                *reinterpret_cast<unsigned*>(&smem.s_UH[m0 + gid + 8][c_lo]) = fg_pack_h2(r2, r3);
            }
        }
        fg_cp_wait<1>();
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = mt * 16;
            hw[mt][0] = 0.0f; hw[mt][1] = 0.0f; hw[mt][2] = 0.0f; hw[mt][3] = 0.0f;
            const float eg_lo = fg_ex2(smem.s_cg[m0 + gid + 1]);
            const float eg_hi = fg_ex2(smem.s_cg[m0 + gid + 9]);
            const int m_id_r = lane >> 3;
            const int r_ld_r = m0 + (lane & 7) + ((m_id_r & 1) << 3);
            const int c_sub_r = (m_id_r >> 1) << 3;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_off + ks * 16;
                unsigned a0, a1, a2, a3;
                fg_ldmatrix_x4(&smem.s_BUF[1][r_ld_r][fg_swz128(r_ld_r, k0 + c_sub_r)], a0, a1, a2, a3);
                fg_mma_m16n8k16_f16(hw[mt][0], hw[mt][1], hw[mt][2], hw[mt][3], a0, a1, a2, a3, bh0[ks], bh1[ks]);
            }
            hw[mt][0] *= eg_lo; hw[mt][1] *= eg_lo; hw[mt][2] *= eg_hi; hw[mt][3] *= eg_hi;
            if (wt == 1) {
                smem.s_part[0][m0 + gid][c_lo + 0] = hw[mt][0];
                smem.s_part[0][m0 + gid][c_lo + 1] = hw[mt][1];
                smem.s_part[0][m0 + gid + 8][c_lo + 0] = hw[mt][2];
                smem.s_part[0][m0 + gid + 8][c_lo + 1] = hw[mt][3];
            }
        }
        __syncthreads();

        if (wt == 0) {
            const size_t nv = static_cast<size_t>(H) * FG_D128;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                float o0[4] = {
                    hw[mt][0] + smem.s_part[0][m0 + gid][c_lo + 0],
                    hw[mt][1] + smem.s_part[0][m0 + gid][c_lo + 1],
                    hw[mt][2] + smem.s_part[0][m0 + gid + 8][c_lo + 0],
                    hw[mt][3] + smem.s_part[0][m0 + gid + 8][c_lo + 1]
                };
                const int m_id_a = lane >> 3;
                const int r_ld_a = m0 + (lane & 7) + ((m_id_a & 1) << 3);
                const int c_sub_a = (m_id_a >> 1) << 3;
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                    unsigned a0, a1, a2, a3;
                    fg_ldmatrix_x4(&smem.s_A[r_ld_a][k0 + c_sub_a], a0, a1, a2, a3);
                    const unsigned b0 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 1][v_local + gid]);
                    const unsigned b1 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2 + 8][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 9][v_local + gid]);
                    fg_mma_m16n8k16_f16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b0, b1);
                }
                const int r0 = m0 + gid;
                const int r1 = r0 + 8;
                if (r0 < len) {
                    const size_t base = static_cast<size_t>(tok_base + t0 + r0) * nv + static_cast<size_t>(h) * FG_D128 + v_off;
                    *reinterpret_cast<float2*>(out + base + c_lo) = make_float2(o0[0], o0[1]);
                }
                if (r1 < len) {
                    const size_t base = static_cast<size_t>(tok_base + t0 + r1) * nv + static_cast<size_t>(h) * FG_D128 + v_off;
                    *reinterpret_cast<float2*>(out + base + c_lo) = make_float2(o0[2], o0[3]);
                }
            }
        }
        fg_cp_wait<0>();
        __syncthreads();

        // Pre-scale s_BUF[0] (K) in-place by s_ek across all 256 threads in __half2, then use ldmatrix.x4.trans
        for (int idx = tx; idx < 512; idx += 256) {
            const int r = idx >> 4;
            const int d = (idx & 15) << 3;
            const __half2 e2 = __half2half2(__float2half_rn(smem.s_ek[r]));
            const int sd = fg_swz128(r, d);
            uint4 v4 = *reinterpret_cast<const uint4*>(&smem.s_BUF[0][r][sd]);
            __half2* p2 = reinterpret_cast<__half2*>(&v4);
            p2[0] = __hmul2(p2[0], e2);
            p2[1] = __hmul2(p2[1], e2);
            p2[2] = __hmul2(p2[2], e2);
            p2[3] = __hmul2(p2[3], e2);
            *reinterpret_cast<uint4*>(&smem.s_BUF[0][r][sd]) = v4;
        }
        __syncthreads();

        // Update H[k_off..k_off+63, v_local..v_local+7] = gend * H + K^T @ R
        {
            const float cg_end = smem.s_cg[len];
            const float gend = fg_ex2(cg_end);
            const int src_k0 = (tid4 * 2) * 4 + (gid >> 1);
            const int src_k1 = (tid4 * 2 + 1) * 4 + (gid >> 1);
            const bool odd_n = (gid & 1) != 0;
            const int m_id_t = lane >> 3;
            const int t_row_base = ((m_id_t >> 1) << 3) + (lane & 7);
            const int d_col_off = (m_id_t & 1) << 3;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0_k = k_off + ks * 16 + d_col_off;
                float dh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const int k0 = kp * 16;
                    const int t_row = k0 + t_row_base;
                    unsigned a0, a1, a2, a3;
                    fg_ldmatrix_x4_trans(&smem.s_BUF[0][t_row][fg_swz128(t_row, d0_k)], a0, a1, a2, a3);
                    const unsigned b0 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 1][v_local + gid]);
                    const unsigned b1 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2 + 8][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 9][v_local + gid]);
                    fg_mma_m16n8k16_f16(dh[0], dh[1], dh[2], dh[3], a0, a1, a2, a3, b0, b1);
                }
                const float d0_val = odd_n ? dh[1] : dh[0];
                const float d2_val = odd_n ? dh[3] : dh[2];
                const float r0 = __shfl_sync(0xffffffffu, d0_val, src_k0);
                const float r1 = __shfl_sync(0xffffffffu, d0_val, src_k1);
                const float r2 = __shfl_sync(0xffffffffu, d2_val, src_k0);
                const float r3 = __shfl_sync(0xffffffffu, d2_val, src_k1);
                h_reg[ks][0] = h_reg[ks][0] * gend + r0;
                h_reg[ks][1] = h_reg[ks][1] * gend + r1;
                h_reg[ks][2] = h_reg[ks][2] * gend + r2;
                h_reg[ks][3] = h_reg[ks][3] * gend + r3;
            }
            __syncthreads();
        }
        if (c + 1 < n_chunks) {
            const size_t nxt_ch = static_cast<size_t>(c + 1) * H + h;
            issue_slab_h(0, fq_w, nxt_ch * FG_CHUNK * FG_D128);
            fg_cp_commit();
        }
    }

    // Exact FP32 state carry-out: publish the window-final h_reg bits (no cast,
    // no requantization) as the next window's initial state. Stage the per-thread
    // fragments in the retired slab buffer, then store coalesced float4 rows.
    if (save_state != 0) {
        __syncthreads();
        float* s_stage = reinterpret_cast<float*>(&smem.s_BUF[0][0][0]);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kr0 = k_off + ks * 16 + tid4 * 2;
            const int kr2 = kr0 + 8;
            const int nc = v_local + gid;
            s_stage[(kr0 + 0) * FG_CHUNK + nc] = h_reg[ks][0];
            s_stage[(kr0 + 1) * FG_CHUNK + nc] = h_reg[ks][1];
            s_stage[(kr2 + 0) * FG_CHUNK + nc] = h_reg[ks][2];
            s_stage[(kr2 + 1) * FG_CHUNK + nc] = h_reg[ks][3];
        }
        __syncthreads();
        for (int idx = tx; idx < 1024; idx += 256) {
            const int r = idx >> 3;
            const int c4 = (idx & 7) << 2;
            *reinterpret_cast<float4*>(state_out + st_head_off + static_cast<size_t>(r) * FG_D128 + v_off + c4) =
                *reinterpret_cast<const float4*>(&s_stage[static_cast<size_t>(r) * FG_CHUNK + c4]);
        }
    }
}

}  // namespace
