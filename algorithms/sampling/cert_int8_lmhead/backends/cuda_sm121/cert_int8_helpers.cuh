// SPDX-License-Identifier: Apache-2.0
// Helper header for SM121 certified INT8 LM head: Philox4x32-10 Gumbel-Max,
// exact FP64 dot/reduction helpers, 2-slice INT8 activation quantizer with
// rigorous FP64 Cauchy-Schwarz residual bound, and SMEM-tiled __dp4a pass1.
#ifndef CERT_INT8_HELPERS_CUH
#define CERT_INT8_HELPERS_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint64_t kPhiloxSeed = 0x9E3779B97F4A7C15ull;
constexpr uint32_t kGumbelSalt = 0x474D424Cu;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxFastRows = 32;

__device__ __forceinline__ void philox_4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint64_t seed, uint32_t& out0, uint32_t& out1
) {
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = 0xD2511F53ull * static_cast<uint64_t>(c0);
        const uint64_t p1 = 0xCD9E8D57ull * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out0 = c0;
    out1 = c1;
}

__device__ __forceinline__ double gumbel_noise(uint32_t row, uint32_t token) {
    uint32_t w0 = 0u, w1 = 0u;
    philox_4x32_10(row, 0u, token, kGumbelSalt, kPhiloxSeed, w0, w1);
    const uint64_t u53 = (static_cast<uint64_t>(w0) << 21) | (static_cast<uint64_t>(w1) >> 11);
    const double u = (static_cast<double>(u53) + 0.5) / 9007199254740992.0;
    return -log(-log(u));
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_max_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ bool better_cand(
    bool has_best, double best_s, uint32_t best_id, double s, uint32_t id
) {
    return !has_best || (s > best_s) || (s == best_s && id < best_id);
}

__device__ __forceinline__ int dp4a_i32(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* ap = reinterpret_cast<const int8_t*>(&a);
    const int8_t* bp = reinterpret_cast<const int8_t*>(&b);
    return c + static_cast<int>(ap[0]) * bp[0] + static_cast<int>(ap[1]) * bp[1]
        + static_cast<int>(ap[2]) * bp[2] + static_cast<int>(ap[3]) * bp[3];
#endif
}

__device__ __forceinline__ int dp4a_i4(int4 a, int4 b, int acc) {
    acc = dp4a_i32(a.x, b.x, acc);
    acc = dp4a_i32(a.y, b.y, acc);
    acc = dp4a_i32(a.z, b.z, acc);
    acc = dp4a_i32(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ double block_sum_f64(double v, double* s_red, int tid) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += s_red[w];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ double block_max_f64(double v, double* s_red, int tid) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    v = warp_max_f64(v);
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    double best = 0.0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (s_red[w] > best) best = s_red[w];
    }
    __syncthreads();
    return best;
}

__device__ __forceinline__ int8_t clamp_i8_rint(double val) {
    long q = lrint(val);
    if (q > 127L) q = 127L;
    if (q < -127L) q = -127L;
    return static_cast<int8_t>(q);
}

__global__ void __launch_bounds__(kThreads) cert_int8_quant_x_k(
    int dim,
    const float* __restrict__ x,
    int8_t* __restrict__ qx0,
    int8_t* __restrict__ qx1,
    double* __restrict__ s0_out,
    double* __restrict__ s1_out,
    double* __restrict__ err_x_out
) {
    __shared__ double s_red[kWarps];
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    int8_t* q0r = qx0 + static_cast<size_t>(r) * static_cast<size_t>(dim);
    int8_t* q1r = qx1 + static_cast<size_t>(r) * static_cast<size_t>(dim);

    double local_max0 = 0.0;
    for (int d = tid; d < dim; d += kThreads) {
        const double a = fabs(static_cast<double>(xr[d]));
        if (a > local_max0) local_max0 = a;
    }
    const double amax0 = block_max_f64(local_max0, s_red, tid);
    const double s0 = (amax0 > 0.0) ? (amax0 / 127.0) : 1.0;
    const double inv0 = 1.0 / s0;

    double local_max1 = 0.0;
    for (int d = tid; d < dim; d += kThreads) {
        const double xv = static_cast<double>(xr[d]);
        const int8_t q0 = clamp_i8_rint(xv * inv0);
        q0r[d] = q0;
        const double res = fabs(xv - s0 * static_cast<double>(q0));
        if (res > local_max1) local_max1 = res;
    }
    const double amax1 = block_max_f64(local_max1, s_red, tid);
    const double s1 = (amax1 > 0.0) ? (amax1 / 127.0) : 0.0;
    const double inv1 = (s1 > 0.0) ? (1.0 / s1) : 0.0;

    double local_err2 = 0.0;
    for (int d = tid; d < dim; d += kThreads) {
        const double xv = static_cast<double>(xr[d]);
        const double res = xv - s0 * static_cast<double>(q0r[d]);
        const int8_t q1 = (s1 > 0.0) ? clamp_i8_rint(res * inv1) : 0;
        q1r[d] = q1;
        const double r2 = res - s1 * static_cast<double>(q1);
        local_err2 += r2 * r2;
    }
    const double err2 = block_sum_f64(local_err2, s_red, tid);
    if (tid == 0) {
        s0_out[r] = s0;
        s1_out[r] = s1;
        err_x_out[r] = sqrt(err2) * (1.0 + 1e-6) + 1e-12;
    }
}

__device__ __forceinline__ double cert_exact_dot_warp(
    int dim, const int8_t* __restrict__ wrow, const float* __restrict__ xrow, int lane
) {
    double acc = 0.0;
    for (int d = lane; d < dim; d += 32) {
        acc += static_cast<double>(wrow[d]) * static_cast<double>(xrow[d]);
    }
    return warp_sum_f64(acc);
}

// SMEM-tiled multi-row __dp4a pass1 for rows=9..32:
// Each 16-lane half-warp owns 1 vocab row (16 vocab rows/CTA) and keeps dot0/dot1
// in registers across all 16-int4 K-slabs -> 16x less L2 traffic, 0 SMEM dot RMWs,
// and only 1 warp reduction per vocab row!
template <int R_MAX>
__global__ void __launch_bounds__(kThreads, 2) cert_int8_dp4a_pass1_tiled_k(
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
    constexpr int kSlabJ = 16;
    constexpr int kVSub = 2;
    __shared__ __align__(16) int4 s_qx0[R_MAX][kSlabJ];
    __shared__ __align__(16) int4 s_qx1[R_MAX][kSlabJ];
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
    const int v_stride = nblk * kWarps * kVSub;
    const int half_lane = lane & 15;
    const int half_id = lane >> 4;

    if (lane == 0) {
        for (int r = 0; r < rows; ++r) {
            s_lo[wid][r] = -1e300;
            s_hi[wid][r] = -1e300;
            s_oh[wid][r] = -1e300;
            s_id[wid][r] = 0xFFFFFFFFu;
            s_has[wid][r] = 0u;
        }
    }
    __syncthreads();

    const int4* qx0_i4 = reinterpret_cast<const int4*>(qx0);
    const int4* qx1_i4 = reinterpret_cast<const int4*>(qx1);

    for (int v_base = (blk * kWarps + wid) * kVSub; v_base < vocab; v_base += v_stride) {
        const int v = v_base + half_id;
        const bool v_ok = (v < vocab);
        const int4* wrow = v_ok ? reinterpret_cast<const int4*>(qw + static_cast<size_t>(v) * dim) : nullptr;
        int norm2 = 0;
        int dot0[R_MAX];
        int dot1[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            dot0[r] = 0;
            dot1[r] = 0;
        }

        for (int j0 = 0; j0 < dim16; j0 += kSlabJ) {
            const int j_cnt = (dim16 - j0 < kSlabJ) ? (dim16 - j0) : kSlabJ;
            const int total_load = rows * kSlabJ;
            for (int idx = tid; idx < total_load; idx += kThreads) {
                const int r = idx / kSlabJ;
                const int lj = idx % kSlabJ;
                if (lj < j_cnt) {
                    const size_t xoff = static_cast<size_t>(r) * dim16 + (j0 + lj);
                    s_qx0[r][lj] = __ldg(qx0_i4 + xoff);
                    s_qx1[r][lj] = __ldg(qx1_i4 + xoff);
                } else {
                    s_qx0[r][lj] = make_int4(0, 0, 0, 0);
                    s_qx1[r][lj] = make_int4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            if (v_ok && half_lane < j_cnt) {
                const int4 wv = __ldg(wrow + j0 + half_lane);
                norm2 = dp4a_i4(wv, wv, norm2);
#pragma unroll
                for (int r = 0; r < R_MAX; ++r) {
                    if (r < rows) {
                        dot0[r] = dp4a_i4(wv, s_qx0[r][half_lane], dot0[r]);
                        dot1[r] = dp4a_i4(wv, s_qx1[r][half_lane], dot1[r]);
                    }
                }
            }
            __syncthreads();
        }

        // Single half-warp reduction per vocab row, then merge half_id=0 and half_id=1 on lane 0.
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) norm2 += __shfl_xor_sync(0xffffffffu, norm2, off);
        const int norm2_other = __shfl_xor_sync(0xffffffffu, norm2, 16);
        const double wnorm0 = sqrt(static_cast<double>(norm2));
        const double wnorm1 = sqrt(static_cast<double>(norm2_other));
        const int v0 = v_base;
        const int v1 = v_base + 1;
        const double sc0 = (v0 < vocab) ? static_cast<double>(__ldg(scale + v0)) : 0.0;
        const double sc1 = (v1 < vocab) ? static_cast<double>(__ldg(scale + v1)) : 0.0;

        auto update_cand = [&](int r, int vid_i, double sc, double wnorm, int d0s, int d1s) {
            if (vid_i >= vocab) return;
            const double dot_a = s0_arr[r] * static_cast<double>(d0s) + s1_arr[r] * static_cast<double>(d1s);
            const double err = wnorm * err_x_arr[r] + static_cast<double>(dim) * 1e-13 * (fabs(dot_a) + 1.0);
            const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise(static_cast<uint32_t>(r), static_cast<uint32_t>(vid_i));
            const double lo = sc * dot_a - fabs(sc) * err + g;
            const double hi = sc * dot_a + fabs(sc) * err + g;
            const uint32_t vid = static_cast<uint32_t>(vid_i);
            const bool has = s_has[wid][r] != 0u;
            if (better_cand(has, s_lo[wid][r], s_id[wid][r], lo, vid)) {
                if (has && s_hi[wid][r] > s_oh[wid][r]) s_oh[wid][r] = s_hi[wid][r];
                s_lo[wid][r] = lo; s_hi[wid][r] = hi; s_id[wid][r] = vid; s_has[wid][r] = 1u;
            } else if (hi > s_oh[wid][r]) {
                s_oh[wid][r] = hi;
            }
        };

#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r < rows) {
                int d0s = dot0[r];
                int d1s = dot1[r];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    d0s += __shfl_xor_sync(0xffffffffu, d0s, off);
                    d1s += __shfl_xor_sync(0xffffffffu, d1s, off);
                }
                const int d0o = __shfl_xor_sync(0xffffffffu, d0s, 16);
                const int d1o = __shfl_xor_sync(0xffffffffu, d1s, 16);
                if (lane == 0) {
                    update_cand(r, v0, sc0, wnorm0, d0s, d1s);
                    update_cand(r, v1, sc1, wnorm1, d0o, d1o);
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

}  // namespace

#endif  // CERT_INT8_HELPERS_CUH
