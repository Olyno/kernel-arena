// SPDX-License-Identifier: Apache-2.0
// SM121 certified INT8 LM head argmax with inline Philox4x32-10 Gumbel-Max.
// Streams qw ONCE across M=1..32 rows using 2-slice INT8 __dp4a with rigorous
// FP64 Cauchy-Schwarz intervals (blk_best_lo, blk_best_hi, blk_other_hi).
// Rows 1..8 stay 100% L1-resident; rows 9..32 use SMEM-tiled V_SUB=4 reuse.
// Pass 2 certifies exact FP64 agreement (re-scans only uncertified blocks).
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cert_int8_helpers.cuh"

namespace {

template <int R_MAX>
__global__ void __launch_bounds__(kThreads, 2) cert_int8_dp4a_pass1_k(
    int rows, int vocab, int dim, double temp,
    const int8_t* __restrict__ qx0,
    const int8_t* __restrict__ qx1,
    const double* __restrict__ s0_arr,
    const double* __restrict__ s1_arr,
    const double* __restrict__ err_x_arr,
    const int8_t* __restrict__ qw,
    const float* __restrict__ scale,
    double* __restrict__ part_lo,
    double* __restrict__ part_hi,
    double* __restrict__ part_other_hi,
    uint32_t* __restrict__ part_id
) {
    __shared__ double s_lo[kWarps][R_MAX];
    __shared__ double s_hi[kWarps][R_MAX];
    __shared__ double s_oh[kWarps][R_MAX];
    __shared__ uint32_t s_id[kWarps][R_MAX];
    __shared__ uint8_t s_has[kWarps][R_MAX];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = static_cast<int>(blockIdx.x);
    const int nblk = static_cast<int>(gridDim.x);
    const int dim16 = dim >> 4;

    if (lane == 0) {
        for (int r = 0; r < rows; ++r) {
            s_lo[wid][r] = -1e300;
            s_hi[wid][r] = -1e300;
            s_oh[wid][r] = -1e300;
            s_id[wid][r] = 0xFFFFFFFFu;
            s_has[wid][r] = 0u;
        }
    }
    __syncwarp();

    const int v_start = blk * kWarps + wid;
    const int v_step = nblk * kWarps;

    for (int v = v_start; v < vocab; v += v_step) {
        const int4* wrow = reinterpret_cast<const int4*>(qw + static_cast<size_t>(v) * static_cast<size_t>(dim));
        int norm2 = 0;
        int dot0[R_MAX];
        int dot1[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            dot0[r] = 0;
            dot1[r] = 0;
        }

        for (int j = lane; j < dim16; j += 32) {
            const int4 wv = __ldg(wrow + j);
            norm2 = dp4a_i4(wv, wv, norm2);
#pragma unroll
            for (int r = 0; r < R_MAX; ++r) {
                if (r < rows) {
                    const size_t xoff = static_cast<size_t>(r) * static_cast<size_t>(dim16) + static_cast<size_t>(j);
                    const int4 x0v = __ldg(reinterpret_cast<const int4*>(qx0) + xoff);
                    const int4 x1v = __ldg(reinterpret_cast<const int4*>(qx1) + xoff);
                    dot0[r] = dp4a_i4(wv, x0v, dot0[r]);
                    dot1[r] = dp4a_i4(wv, x1v, dot1[r]);
                }
            }
        }

        const double wnorm = sqrt(static_cast<double>(warp_sum_i32(norm2)));
        const double sc = static_cast<double>(__ldg(scale + v));
        const double abs_sc = fabs(sc);

#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r < rows) {
                const int d0s = warp_sum_i32(dot0[r]);
                const int d1s = warp_sum_i32(dot1[r]);
                if (lane == 0) {
                    const double dot_a = s0_arr[r] * static_cast<double>(d0s) + s1_arr[r] * static_cast<double>(d1s);
                    const double err = wnorm * err_x_arr[r] + static_cast<double>(dim) * 1e-13 * (fabs(dot_a) + 1.0);
                    const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise(static_cast<uint32_t>(r), static_cast<uint32_t>(v));
                    const double lo = sc * dot_a - abs_sc * err + g;
                    const double hi = sc * dot_a + abs_sc * err + g;
                    const uint32_t vid = static_cast<uint32_t>(v);
                    const bool has = s_has[wid][r] != 0u;
                    if (better_cand(has, s_lo[wid][r], s_id[wid][r], lo, vid)) {
                        if (has && s_hi[wid][r] > s_oh[wid][r]) s_oh[wid][r] = s_hi[wid][r];
                        s_lo[wid][r] = lo; s_hi[wid][r] = hi; s_id[wid][r] = vid; s_has[wid][r] = 1u;
                    } else if (hi > s_oh[wid][r]) {
                        s_oh[wid][r] = hi;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < rows) {
        const int r = tid;
        bool has = false;
        double b_lo = -1e300, b_hi = -1e300, oh = -1e300;
        uint32_t b_id = 0xFFFFFFFFu;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (!s_has[w][r]) continue;
            if (s_oh[w][r] > oh) oh = s_oh[w][r];
            if (better_cand(has, b_lo, b_id, s_lo[w][r], s_id[w][r])) {
                if (has && b_hi > oh) oh = b_hi;
                has = true; b_lo = s_lo[w][r]; b_hi = s_hi[w][r]; b_id = s_id[w][r];
            } else if (s_hi[w][r] > oh) {
                oh = s_hi[w][r];
            }
        }
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
        part_lo[off] = b_lo;
        part_hi[off] = b_hi;
        part_other_hi[off] = oh;
        part_id[off] = has ? b_id : 0xFFFFFFFFu;
    }
}

__global__ void __launch_bounds__(kThreads) cert_int8_cert_pass2_k(
    int nblk, int v_sub, int vocab, int dim, double temp,
    const float* __restrict__ x,
    const int8_t* __restrict__ qw,
    const float* __restrict__ scale,
    const double* __restrict__ part_lo,
    const double* __restrict__ part_hi,
    const double* __restrict__ part_other_hi,
    const uint32_t* __restrict__ part_id,
    float* __restrict__ out
) {
    __shared__ double s_lo[kWarps];
    __shared__ double s_sc[kWarps];
    __shared__ double s_lg[kWarps];
    __shared__ uint32_t s_id[kWarps];
    __shared__ uint8_t s_has[kWarps];
    __shared__ double s_gscore;
    __shared__ uint32_t s_gid;
    __shared__ int s_gblk;

    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xrow = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    const double* p_lo = part_lo + static_cast<size_t>(r) * static_cast<size_t>(nblk);
    const double* p_hi = part_hi + static_cast<size_t>(r) * static_cast<size_t>(nblk);
    const double* p_oh = part_other_hi + static_cast<size_t>(r) * static_cast<size_t>(nblk);
    const uint32_t* p_id = part_id + static_cast<size_t>(r) * static_cast<size_t>(nblk);

    if (lane == 0) {
        bool has = false;
        double b_lo = -1e300;
        uint32_t b_id = 0xFFFFFFFFu;
        int b_blk = 0;
        for (int b = wid; b < nblk; b += kWarps) {
            const uint32_t cid = p_id[b];
            if (cid == 0xFFFFFFFFu) continue;
            if (better_cand(has, b_lo, b_id, p_lo[b], cid)) {
                has = true; b_lo = p_lo[b]; b_id = cid; b_blk = b;
            }
        }
        s_lo[wid] = b_lo;
        s_id[wid] = b_id;
        s_sc[wid] = static_cast<double>(b_blk);
        s_has[wid] = has ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0) {
        bool has = false;
        double b_lo = -1e300;
        uint32_t b_id = 0u;
        int b_blk = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (!s_has[w]) continue;
            if (better_cand(has, b_lo, b_id, s_lo[w], s_id[w])) {
                has = true; b_lo = s_lo[w]; b_id = s_id[w]; b_blk = static_cast<int>(s_sc[w]);
            }
        }
        s_gid = b_id;
        s_gblk = b_blk;
    }
    __syncthreads();

    const uint32_t g_id = s_gid;
    const int g_blk = s_gblk;
    double g_logit = 0.0, g_score = -1e300;
    if (wid == 0) {
        const double dot = cert_exact_dot_warp(dim, qw + static_cast<size_t>(g_id) * dim, xrow, lane);
        if (lane == 0) {
            g_logit = static_cast<double>(scale[g_id]) * dot;
            const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise(static_cast<uint32_t>(r), g_id);
            g_score = g_logit + g;
            s_gscore = g_score;
        }
    }
    __syncthreads();
    g_score = s_gscore;

    bool has = (wid == 0);
    double best_s = has ? g_score : -1e300;
    double best_l = has ? g_logit : 0.0;
    uint32_t best_id = has ? g_id : 0u;

    for (int b = wid; b < nblk; b += kWarps) {
        const uint32_t cid = p_id[b];
        if (cid == 0xFFFFFFFFu) continue;
        if (b != g_blk && p_hi[b] >= g_score) {
            const double dot = cert_exact_dot_warp(dim, qw + static_cast<size_t>(cid) * dim, xrow, lane);
            if (lane == 0) {
                const double lg = static_cast<double>(scale[cid]) * dot;
                const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise(static_cast<uint32_t>(r), cid);
                const double sc = lg + g;
                if (better_cand(has, best_s, best_id, sc, cid)) {
                    has = true; best_s = sc; best_l = lg; best_id = cid;
                }
            }
        }
        if (p_oh[b] >= g_score) {
            const int v_step = nblk * kWarps * v_sub;
            for (int vw = 0; vw < kWarps; ++vw) {
                for (int vb = (b * kWarps + vw) * v_sub; vb < vocab; vb += v_step) {
                    for (int vs = 0; vs < v_sub && vb + vs < vocab; ++vs) {
                        const int v = vb + vs;
                        const double dot = cert_exact_dot_warp(dim, qw + static_cast<size_t>(v) * dim, xrow, lane);
                        if (lane == 0) {
                            const double lg = static_cast<double>(scale[v]) * dot;
                            const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise(static_cast<uint32_t>(r), static_cast<uint32_t>(v));
                            const double sc = lg + g;
                            if (better_cand(has, best_s, best_id, sc, static_cast<uint32_t>(v))) {
                                has = true; best_s = sc; best_l = lg; best_id = static_cast<uint32_t>(v);
                            }
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
        s_sc[wid] = best_s;
        s_lg[wid] = best_l;
        s_id[wid] = best_id;
        s_has[wid] = has ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0) {
        bool fh = false;
        double fbs = -1e300, fbl = 0.0;
        uint32_t fbi = 0u;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (!s_has[w]) continue;
            if (better_cand(fh, fbs, fbi, s_sc[w], s_id[w])) {
                fh = true; fbs = s_sc[w]; fbl = s_lg[w]; fbi = s_id[w];
            }
        }
        out[r * 2] = static_cast<float>(fbi);
        out[r * 2 + 1] = static_cast<float>(fbl);
    }
}

__global__ void __launch_bounds__(kThreads) cert_int8_fb_k(
    int rows, int vocab, int dim, double temp,
    const float* __restrict__ x, const int8_t* __restrict__ qw,
    const float* __restrict__ scale, float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xrow = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    bool has = false;
    double bs = -1e300, bl = 0.0;
    uint32_t bid = 0u;
    for (int v = wid; v < vocab; v += kWarps) {
        const double acc = cert_exact_dot_warp(dim, qw + static_cast<size_t>(v) * dim, xrow, lane);
        if (lane == 0) {
            const double lg = static_cast<double>(scale[v]) * acc;
            const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise(static_cast<uint32_t>(r), static_cast<uint32_t>(v));
            const double s = lg + g;
            if (better_cand(has, bs, bid, s, static_cast<uint32_t>(v))) {
                has = true; bs = s; bl = lg; bid = static_cast<uint32_t>(v);
            }
        }
    }
    __shared__ double s_sc[kWarps], s_lg[kWarps];
    __shared__ uint32_t s_id[kWarps];
    __shared__ uint8_t s_has[kWarps];
    if (lane == 0) { s_sc[wid] = bs; s_lg[wid] = bl; s_id[wid] = bid; s_has[wid] = has ? 1u : 0u; }
    __syncthreads();
    if (tid == 0) {
        bool fh = false; double fbs = -1e300, fbl = 0.0; uint32_t fbi = 0u;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (!s_has[w]) continue;
            if (better_cand(fh, fbs, fbi, s_sc[w], s_id[w])) {
                fh = true; fbs = s_sc[w]; fbl = s_lg[w]; fbi = s_id[w];
            }
        }
        out[r * 2] = static_cast<float>(fbi);
        out[r * 2 + 1] = static_cast<float>(fbl);
    }
}

static size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

}  // namespace

extern "C" void cert_int8_lmhead_cuda_launch(
    int rows, int vocab, int dim, float temp,
    const float* x, const int8_t* qw, const float* scale, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    if (rows <= 0 || vocab <= 0 || dim <= 0) return;
    const bool fast_ok = (rows <= kMaxFastRows) && ((dim & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(qw) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)
        && (vocab >= kWarps);
    if (fast_ok && ws) {
        int nblk = (vocab + kWarps - 1) / kWarps;
        if (nblk > 384) nblk = 384;
        const size_t q_bytes = align256(static_cast<size_t>(rows) * static_cast<size_t>(dim));
        const size_t meta_d_bytes = align256(static_cast<size_t>(rows) * sizeof(double));
        const size_t p_d_bytes = align256(static_cast<size_t>(rows) * static_cast<size_t>(nblk) * sizeof(double));
        const size_t p_u_bytes = align256(static_cast<size_t>(rows) * static_cast<size_t>(nblk) * sizeof(uint32_t));
        const size_t need = 2u * q_bytes + 3u * meta_d_bytes + 3u * p_d_bytes + p_u_bytes;
        if (ws_bytes >= need) {
            uint8_t* base = reinterpret_cast<uint8_t*>(ws);
            size_t off = 0u;
            int8_t* qx0 = reinterpret_cast<int8_t*>(base + off); off += q_bytes;
            int8_t* qx1 = reinterpret_cast<int8_t*>(base + off); off += q_bytes;
            double* s0 = reinterpret_cast<double*>(base + off); off += meta_d_bytes;
            double* s1 = reinterpret_cast<double*>(base + off); off += meta_d_bytes;
            double* err_x = reinterpret_cast<double*>(base + off); off += meta_d_bytes;
            double* p_lo = reinterpret_cast<double*>(base + off); off += p_d_bytes;
            double* p_hi = reinterpret_cast<double*>(base + off); off += p_d_bytes;
            double* p_oh = reinterpret_cast<double*>(base + off); off += p_d_bytes;
            uint32_t* p_id = reinterpret_cast<uint32_t*>(base + off);
            const double T = static_cast<double>(temp);
            int v_sub = 1;

            cert_int8_quant_x_k<<<rows, kThreads, 0, stream>>>(dim, x, qx0, qx1, s0, s1, err_x);
            if (rows <= 4) {
                cert_int8_dp4a_pass1_k<4><<<nblk, kThreads, 0, stream>>>(
                    rows, vocab, dim, T, qx0, qx1, s0, s1, err_x, qw, scale, p_lo, p_hi, p_oh, p_id);
            } else if (rows <= 8) {
                cert_int8_dp4a_pass1_k<8><<<nblk, kThreads, 0, stream>>>(
                    rows, vocab, dim, T, qx0, qx1, s0, s1, err_x, qw, scale, p_lo, p_hi, p_oh, p_id);
            } else if (rows <= 16) {
                v_sub = 2;
                cert_int8_dp4a_pass1_tiled_k<16><<<nblk, kThreads, 0, stream>>>(
                    rows, vocab, dim, T, qx0, qx1, s0, s1, err_x, qw, scale, p_lo, p_hi, p_oh, p_id);
            } else {
                v_sub = 2;
                cert_int8_dp4a_pass1_tiled_k<32><<<nblk, kThreads, 0, stream>>>(
                    rows, vocab, dim, T, qx0, qx1, s0, s1, err_x, qw, scale, p_lo, p_hi, p_oh, p_id);
            }
            cert_int8_cert_pass2_k<<<rows, kThreads, 0, stream>>>(
                nblk, v_sub, vocab, dim, T, x, qw, scale, p_lo, p_hi, p_oh, p_id, out);
            return;
        }
    }
    cert_int8_fb_k<<<rows, kThreads, 0, stream>>>(rows, vocab, dim, static_cast<double>(temp), x, qw, scale, out);
}
