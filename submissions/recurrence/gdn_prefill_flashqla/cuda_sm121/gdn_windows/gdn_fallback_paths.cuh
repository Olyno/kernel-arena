// Champion-verbatim fallback paths for the bounded-window challenger:
// the fused D=32 kernel (state kept in registers across the whole sequence,
// no global slabs, nothing to window) and the generic dynamic-smem kernel.
// Both are byte-for-byte the promoted champion implementations under new names,
// so those dispatch paths stay bit-identical.
#pragma once

#include "gdn_common.cuh"

namespace {

__global__ void __launch_bounds__(256, 2)
gdn_win_fused_d32_kernel(
    int seq_len, int H,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    struct FlashGdn2D32Smem {
        __align__(16) float s_Q[FG_CHUNK][36];
        __align__(16) float s_K[FG_CHUNK][36];
        __align__(16) float s_V[FG_CHUNK][36];
        __align__(16) float s_UR[FG_CHUNK][36];
        __align__(16) float s_M[FG_CHUNK][FG_CHUNK + 4];
        __align__(16) float s_A[FG_CHUNK][FG_CHUNK + 4];
        __align__(16) float s_tmp[16][20];
        float s_gate[FG_CHUNK];
        float s_beta[FG_CHUNK];
        float s_cg[FG_CHUNK + 1];
    };
    __shared__ FlashGdn2D32Smem smem;
    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) return;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int v_col0 = warp * 8;
    const size_t st_head_off = static_cast<size_t>(h) * 32 * 32;
    for (int idx = tx; idx < 256; idx += 256) {
        const int r = idx >> 3;
        const int c4 = (idx & 7) << 2;
        fg_cp16(&smem.s_UR[r][c4], state0 + st_head_off + static_cast<size_t>(r) * 32 + c4);
    }
    fg_cp_commit();
    fg_cp_wait<0>();
    __syncthreads();

    float h_reg[2][4];
    if (warp < 4) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kr0 = ks * 16 + tid4 * 2;
            const int kr2 = kr0 + 8;
            const int nc = v_col0 + gid;
            h_reg[ks][0] = smem.s_UR[kr0 + 0][nc];
            h_reg[ks][1] = smem.s_UR[kr0 + 1][nc];
            h_reg[ks][2] = smem.s_UR[kr2 + 0][nc];
            h_reg[ks][3] = smem.s_UR[kr2 + 1][nc];
        }
    }
    __syncthreads();

    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * FG_CHUNK;
        const int len = (t0 + FG_CHUNK <= seq_len) ? FG_CHUNK : (seq_len - t0);

        for (int r = warp; r < FG_CHUNK; r += 8) {
            if (r >= len) {
                if (lane == 0) { smem.s_beta[r] = 0.0f; smem.s_gate[r] = 0.0f; }
                smem.s_Q[r][lane] = 0.0f; smem.s_K[r][lane] = 0.0f; smem.s_V[r][lane] = 0.0f;
            } else {
                const int tok = t0 + r;
                const float bv = beta[static_cast<size_t>(tok) * H + h];
                if (lane == 0) {
                    smem.s_beta[r] = bv;
                    smem.s_gate[r] = log2f(fmaxf(alpha[static_cast<size_t>(tok) * H + h], 1e-20f));
                }
                const size_t off = (static_cast<size_t>(tok) * H + h) * 32 + lane;
                smem.s_Q[r][lane] = q[off];
                smem.s_K[r][lane] = k[off];
                smem.s_V[r][lane] = v[off] * bv;
            }
        }
        __syncthreads();
        fg_scan_cg_warp(smem.s_gate, smem.s_cg, len, warp, lane);
        __syncthreads();

        {
            const int mt = warp >> 2;
            const int nt = warp & 3;
            const int m0 = mt * 16;
            const int n0 = nt * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < 32; k0 += 16) {
                const unsigned a0 = fg_pack_h2(smem.s_K[m0 + gid][k0 + tid4 * 2], smem.s_K[m0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned a1 = fg_pack_h2(smem.s_K[m0 + gid + 8][k0 + tid4 * 2], smem.s_K[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                const unsigned a2 = fg_pack_h2(smem.s_K[m0 + gid][k0 + tid4 * 2 + 8], smem.s_K[m0 + gid][k0 + tid4 * 2 + 9]);
                const unsigned a3 = fg_pack_h2(smem.s_K[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_K[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                const unsigned b0 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2], smem.s_K[n0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned b1 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2 + 8], smem.s_K[n0 + gid][k0 + tid4 * 2 + 9]);
                fg_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const int r_lo = m0 + gid, r_hi = m0 + gid + 8, c0 = n0 + tid4 * 2, c1 = c0 + 1;
            smem.s_M[r_lo][c0] = (r_lo < len && r_lo > c0) ? (d0 * smem.s_beta[r_lo] * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_M[r_lo][c1] = (r_lo < len && r_lo > c1) ? (d1 * smem.s_beta[r_lo] * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1])) : 0.0f;
            smem.s_M[r_hi][c0] = (r_hi < len && r_hi > c0) ? (d2 * smem.s_beta[r_hi] * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_M[r_hi][c1] = (r_hi < len && r_hi > c1) ? (d3 * smem.s_beta[r_hi] * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        }
        __syncthreads();
        fg_invert_32x32_tril(smem.s_M, smem.s_tmp, len, tx, warp, lane);

        {
            const int mt = warp >> 2, nt = warp & 3, m0 = mt * 16, n0 = nt * 8;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            float a_sc0 = 0.0f, a_sc1 = 0.0f, a_sc2 = 0.0f, a_sc3 = 0.0f;
            for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                const unsigned ma0 = fg_pack_h2(smem.s_M[m0 + gid][k0 + tid4 * 2], smem.s_M[m0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned ma1 = fg_pack_h2(smem.s_M[m0 + gid + 8][k0 + tid4 * 2], smem.s_M[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                const unsigned ma2 = fg_pack_h2(smem.s_M[m0 + gid][k0 + tid4 * 2 + 8], smem.s_M[m0 + gid][k0 + tid4 * 2 + 9]);
                const unsigned ma3 = fg_pack_h2(smem.s_M[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_M[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                const unsigned bu0 = fg_pack_h2(smem.s_V[k0 + tid4 * 2][n0 + gid], smem.s_V[k0 + tid4 * 2 + 1][n0 + gid]);
                const unsigned bu1 = fg_pack_h2(smem.s_V[k0 + tid4 * 2 + 8][n0 + gid], smem.s_V[k0 + tid4 * 2 + 9][n0 + gid]);
                fg_mma_m16n8k16_f16(u0, u1, u2, u3, ma0, ma1, ma2, ma3, bu0, bu1);

                const float b0 = (k0 + tid4 * 2 < len) ? (smem.s_beta[k0 + tid4 * 2] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 1])) : 0.0f;
                const float b1 = (k0 + tid4 * 2 + 1 < len) ? (smem.s_beta[k0 + tid4 * 2 + 1] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 2])) : 0.0f;
                const float b2 = (k0 + tid4 * 2 + 8 < len) ? (smem.s_beta[k0 + tid4 * 2 + 8] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 9])) : 0.0f;
                const float b3 = (k0 + tid4 * 2 + 9 < len) ? (smem.s_beta[k0 + tid4 * 2 + 9] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 10])) : 0.0f;
                const unsigned bw0 = fg_pack_h2(smem.s_K[k0 + tid4 * 2][n0 + gid] * b0, smem.s_K[k0 + tid4 * 2 + 1][n0 + gid] * b1);
                const unsigned bw1 = fg_pack_h2(smem.s_K[k0 + tid4 * 2 + 8][n0 + gid] * b2, smem.s_K[k0 + tid4 * 2 + 9][n0 + gid] * b3);
                fg_mma_m16n8k16_f16(w0, w1, w2, w3, ma0, ma1, ma2, ma3, bw0, bw1);

                const unsigned qa0 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned qa1 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                const unsigned qa2 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 9]);
                const unsigned qa3 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                const unsigned kb0 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2], smem.s_K[n0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned kb1 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2 + 8], smem.s_K[n0 + gid][k0 + tid4 * 2 + 9]);
                fg_mma_m16n8k16_f16(a_sc0, a_sc1, a_sc2, a_sc3, qa0, qa1, qa2, qa3, kb0, kb1);
            }
            const int r_lo = m0 + gid, r_hi = m0 + gid + 8, c0 = n0 + tid4 * 2, c1 = c0 + 1;
            smem.s_UR[r_lo][c0] = u0; smem.s_UR[r_lo][c1] = u1;
            smem.s_UR[r_hi][c0] = u2; smem.s_UR[r_hi][c1] = u3;
            smem.s_V[r_lo][c0] = w0;  smem.s_V[r_lo][c1] = w1;
            smem.s_V[r_hi][c0] = w2;  smem.s_V[r_hi][c1] = w3;
            smem.s_A[r_lo][c0] = (r_lo < len && r_lo >= c0) ? (a_sc0 * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_A[r_lo][c1] = (r_lo < len && r_lo >= c1) ? (a_sc1 * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1])) : 0.0f;
            smem.s_A[r_hi][c0] = (r_hi < len && r_hi >= c0) ? (a_sc2 * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_A[r_hi][c1] = (r_hi < len && r_hi >= c1) ? (a_sc3 * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        }
        __syncthreads();

        if (warp < 4) {
            const int c_lo = v_col0 + tid4 * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                float hw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < 2; ++ks) {
                    const int k0 = ks * 16;
                    const unsigned a0 = fg_pack_h2(smem.s_V[m0 + gid][k0 + tid4 * 2], smem.s_V[m0 + gid][k0 + tid4 * 2 + 1]);
                    const unsigned a1 = fg_pack_h2(smem.s_V[m0 + gid + 8][k0 + tid4 * 2], smem.s_V[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                    const unsigned a2 = fg_pack_h2(smem.s_V[m0 + gid][k0 + tid4 * 2 + 8], smem.s_V[m0 + gid][k0 + tid4 * 2 + 9]);
                    const unsigned a3 = fg_pack_h2(smem.s_V[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_V[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                    const unsigned b0 = fg_pack_h2(h_reg[ks][0], h_reg[ks][1]);
                    const unsigned b1 = fg_pack_h2(h_reg[ks][2], h_reg[ks][3]);
                    fg_mma_m16n8k16_f16(hw[0], hw[1], hw[2], hw[3], a0, a1, a2, a3, b0, b1);
                }
                smem.s_UR[m0 + gid][c_lo + 0] -= hw[0];
                smem.s_UR[m0 + gid][c_lo + 1] -= hw[1];
                smem.s_UR[m0 + gid + 8][c_lo + 0] -= hw[2];
                smem.s_UR[m0 + gid + 8][c_lo + 1] -= hw[3];
            }
            __syncwarp();
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                const float eg_lo = fg_ex2(smem.s_cg[m0 + gid + 1]);
                const float eg_hi = fg_ex2(smem.s_cg[m0 + gid + 9]);
                float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < 2; ++ks) {
                    const int k0 = ks * 16;
                    const unsigned a0 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 1]);
                    const unsigned a1 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                    const unsigned a2 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 9]);
                    const unsigned a3 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                    const unsigned b0 = fg_pack_h2(h_reg[ks][0], h_reg[ks][1]);
                    const unsigned b1 = fg_pack_h2(h_reg[ks][2], h_reg[ks][3]);
                    fg_mma_m16n8k16_f16(o[0], o[1], o[2], o[3], a0, a1, a2, a3, b0, b1);
                }
                o[0] *= eg_lo; o[1] *= eg_lo; o[2] *= eg_hi; o[3] *= eg_hi;
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                    const unsigned a0 = fg_pack_h2(smem.s_A[m0 + gid][k0 + tid4 * 2], smem.s_A[m0 + gid][k0 + tid4 * 2 + 1]);
                    const unsigned a1 = fg_pack_h2(smem.s_A[m0 + gid + 8][k0 + tid4 * 2], smem.s_A[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                    const unsigned a2 = fg_pack_h2(smem.s_A[m0 + gid][k0 + tid4 * 2 + 8], smem.s_A[m0 + gid][k0 + tid4 * 2 + 9]);
                    const unsigned a3 = fg_pack_h2(smem.s_A[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_A[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                    const unsigned b0 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 1][v_col0 + gid]);
                    const unsigned b1 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2 + 8][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 9][v_col0 + gid]);
                    fg_mma_m16n8k16_f16(o[0], o[1], o[2], o[3], a0, a1, a2, a3, b0, b1);
                }
                const int r0 = m0 + gid, r1 = r0 + 8;
                if (r0 < len) *reinterpret_cast<float2*>(out + (static_cast<size_t>(t0 + r0) * H + h) * 32 + c_lo) = make_float2(o[0], o[1]);
                if (r1 < len) *reinterpret_cast<float2*>(out + (static_cast<size_t>(t0 + r1) * H + h) * 32 + c_lo) = make_float2(o[2], o[3]);
            }

            const float cg_end = smem.s_cg[len];
            const float gend = fg_ex2(cg_end);
            const int src_k0 = (tid4 * 2) * 4 + (gid >> 1);
            const int src_k1 = (tid4 * 2 + 1) * 4 + (gid >> 1);
            const bool odd_n = (gid & 1) != 0;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int k_row0 = mt * 16 + gid, k_row1 = k_row0 + 8;
                float dh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                    const float ek0 = (k0 + tid4 * 2 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 1]) : 0.0f;
                    const float ek1 = (k0 + tid4 * 2 + 1 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 2]) : 0.0f;
                    const float ek2 = (k0 + tid4 * 2 + 8 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 9]) : 0.0f;
                    const float ek3 = (k0 + tid4 * 2 + 9 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 10]) : 0.0f;
                    const unsigned a0 = fg_pack_h2(smem.s_K[k0 + tid4 * 2][k_row0] * ek0, smem.s_K[k0 + tid4 * 2 + 1][k_row0] * ek1);
                    const unsigned a1 = fg_pack_h2(smem.s_K[k0 + tid4 * 2][k_row1] * ek0, smem.s_K[k0 + tid4 * 2 + 1][k_row1] * ek1);
                    const unsigned a2 = fg_pack_h2(smem.s_K[k0 + tid4 * 2 + 8][k_row0] * ek2, smem.s_K[k0 + tid4 * 2 + 9][k_row0] * ek3);
                    const unsigned a3 = fg_pack_h2(smem.s_K[k0 + tid4 * 2 + 8][k_row1] * ek2, smem.s_K[k0 + tid4 * 2 + 9][k_row1] * ek3);
                    const unsigned b0 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 1][v_col0 + gid]);
                    const unsigned b1 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2 + 8][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 9][v_col0 + gid]);
                    fg_mma_m16n8k16_f16(dh[0], dh[1], dh[2], dh[3], a0, a1, a2, a3, b0, b1);
                }
                const float d0_val = odd_n ? dh[1] : dh[0];
                const float d2_val = odd_n ? dh[3] : dh[2];
                h_reg[mt][0] = h_reg[mt][0] * gend + __shfl_sync(0xffffffffu, d0_val, src_k0);
                h_reg[mt][1] = h_reg[mt][1] * gend + __shfl_sync(0xffffffffu, d0_val, src_k1);
                h_reg[mt][2] = h_reg[mt][2] * gend + __shfl_sync(0xffffffffu, d2_val, src_k0);
                h_reg[mt][3] = h_reg[mt][3] * gend + __shfl_sync(0xffffffffu, d2_val, src_k1);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
gdn_win_generic_kernel(
    int seq_len, int H, int D,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    const int h = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(threadIdx.x);
    if (h >= H || j >= D) return;

    extern __shared__ float smem[];
    float* sh_k = smem;
    float* sh_q = smem + D;
    float* sh_s = smem + 2 * D;

    const float* s0 = state0 + static_cast<size_t>(h) * D * D;
    for (int i = 0; i < D; ++i) sh_s[i * D + j] = s0[i * D + j];
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        const size_t off = (static_cast<size_t>(t) * H + h) * D;
        sh_k[j] = k[off + j];
        sh_q[j] = q[off + j];
        __syncthreads();

        const float a = alpha[t * H + h];
        const float b = beta[t * H + h];
        float pred = 0.0f;
        for (int i = 0; i < D; ++i) pred += sh_s[i * D + j] * sh_k[i];
        const float dj = b * (v[off + j] - a * pred);
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float nv = a * sh_s[i * D + j] + dj * sh_k[i];
            sh_s[i * D + j] = nv;
            acc += nv * sh_q[i];
        }
        out[off + j] = acc;
        __syncthreads();
    }
}

}  // namespace
