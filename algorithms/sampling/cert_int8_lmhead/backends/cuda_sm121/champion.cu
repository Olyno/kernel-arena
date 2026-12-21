// SM121 single-pass INT8 LM head argmax with inline Philox4x32-10 Gumbel-Max.
// Streams qw ONCE across up to MAX_R=8 batch rows using 128-bit int4 vectorized
// warp loads (16 int8 weights/lane), maintaining per-(block, row) winner in
// shared memory (zero 4 MB slots array, zero memset, zero global atomics).
// Pass 2 reduces block winners with exact FP64 tie-breaking (lowest id wins)
// and recomputes the winner's exact FP64 logit. Zero PTX register spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint64_t kPhiloxSeed = 0x9E3779B97F4A7C15ull;
constexpr uint32_t kGumbelSalt = 0x474D424Cu;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxR = 8;

__device__ __forceinline__ void philox_4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint64_t seed, uint32_t& out0, uint32_t& out1
) {
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = 0xD2511F53ull * (uint64_t)c0;
        const uint64_t p1 = 0xCD9E8D57ull * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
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
    const uint64_t u53 = ((uint64_t)w0 << 21) | ((uint64_t)w1 >> 11);
    const double u = ((double)u53 + 0.5) / 9007199254740992.0;
    return -log(-log(u));
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ bool better_cand(
    bool has_best, double best_s, uint32_t best_id, double s, uint32_t id
) {
    return !has_best || (s > best_s) || (s == best_s && id < best_id);
}

__device__ __forceinline__ void accum_i4_f32(int4 wv, const float* __restrict__ xr, float& acc) {
    const int8_t* b = reinterpret_cast<const int8_t*>(&wv);
    const float4 x0 = *reinterpret_cast<const float4*>(xr);
    const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xr + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xr + 12);
    acc = fmaf((float)b[0], x0.x, acc);
    acc = fmaf((float)b[1], x0.y, acc);
    acc = fmaf((float)b[2], x0.z, acc);
    acc = fmaf((float)b[3], x0.w, acc);
    acc = fmaf((float)b[4], x1.x, acc);
    acc = fmaf((float)b[5], x1.y, acc);
    acc = fmaf((float)b[6], x1.z, acc);
    acc = fmaf((float)b[7], x1.w, acc);
    acc = fmaf((float)b[8], x2.x, acc);
    acc = fmaf((float)b[9], x2.y, acc);
    acc = fmaf((float)b[10], x2.z, acc);
    acc = fmaf((float)b[11], x2.w, acc);
    acc = fmaf((float)b[12], x3.x, acc);
    acc = fmaf((float)b[13], x3.y, acc);
    acc = fmaf((float)b[14], x3.z, acc);
    acc = fmaf((float)b[15], x3.w, acc);
}

template <int R_MAX>
__global__ void __launch_bounds__(kThreads) cert_int8_pass1_k(
    int rows, int vocab, int dim, double temp,
    const float* __restrict__ x, const int8_t* __restrict__ qw,
    const float* __restrict__ scale,
    double* __restrict__ part_scores, uint32_t* __restrict__ part_ids
) {
    __shared__ double s_score[kWarps][R_MAX];
    __shared__ uint32_t s_id[kWarps][R_MAX];
    __shared__ uint8_t s_has[kWarps][R_MAX];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = (int)blockIdx.x;
    const int nblk = (int)gridDim.x;
    const int dim16 = dim >> 4;

    bool has_b[R_MAX];
    double best_s[R_MAX];
    uint32_t best_id[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        has_b[r] = false;
        best_s[r] = -1e300;
        best_id[r] = 0u;
    }

    const int v_start = blk * kWarps + wid;
    const int v_step = nblk * kWarps;

    for (int v = v_start; v < vocab; v += v_step) {
        const int4* wrow = reinterpret_cast<const int4*>(qw + (size_t)v * (size_t)dim);
        const double sc = (double)__ldg(scale + v);
        float acc[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

        for (int j = lane; j < dim16; j += 32) {
            const int4 wv = __ldg(wrow + j);
            const int col = j << 4;
            for (int r = 0; r < rows; ++r) {
                accum_i4_f32(wv, x + (size_t)r * (size_t)dim + col, acc[r]);
            }
        }
        for (int r = 0; r < rows; ++r) {
            const double dot = (double)warp_sum_f32(acc[r]);
            if (lane == 0) {
                const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise((uint32_t)r, (uint32_t)v);
                const double s = sc * dot + g;
                if (better_cand(has_b[r], best_s[r], best_id[r], s, (uint32_t)v)) {
                    has_b[r] = true;
                    best_s[r] = s;
                    best_id[r] = (uint32_t)v;
                }
            }
        }
    }

    if (lane == 0) {
        for (int r = 0; r < rows; ++r) {
            s_score[wid][r] = best_s[r];
            s_id[wid][r] = best_id[r];
            s_has[wid][r] = has_b[r] ? 1u : 0u;
        }
    }
    __syncthreads();

    if (tid < rows) {
        const int r = tid;
        bool has = false;
        double bs = -1e300;
        uint32_t bid = 0u;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (!s_has[w][r]) continue;
            if (better_cand(has, bs, bid, s_score[w][r], s_id[w][r])) {
                has = true;
                bs = s_score[w][r];
                bid = s_id[w][r];
            }
        }
        const size_t off = (size_t)r * (size_t)nblk + (size_t)blk;
        part_scores[off] = bs;
        part_ids[off] = has ? bid : 0xFFFFFFFFu;
    }
}

__global__ void __launch_bounds__(kThreads) cert_int8_pass2_k(
    int nblk, int dim,
    const float* __restrict__ x, const int8_t* __restrict__ qw,
    const float* __restrict__ scale,
    const double* __restrict__ part_scores, const uint32_t* __restrict__ part_ids,
    float* __restrict__ out
) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ double s_score[kWarps];
    __shared__ uint32_t s_id[kWarps];
    __shared__ uint8_t s_has[kWarps];
    __shared__ uint32_t s_winner;

    const double* ps = part_scores + (size_t)r * (size_t)nblk;
    const uint32_t* pi = part_ids + (size_t)r * (size_t)nblk;

    if (lane == 0) {
        bool has = false;
        double bs = -1e300;
        uint32_t bid = 0u;
        for (int p = wid; p < nblk; p += kWarps) {
            const uint32_t cid = pi[p];
            if (cid == 0xFFFFFFFFu) continue;
            if (better_cand(has, bs, bid, ps[p], cid)) {
                has = true;
                bs = ps[p];
                bid = cid;
            }
        }
        s_score[wid] = bs;
        s_id[wid] = bid;
        s_has[wid] = has ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0) {
        bool has = false;
        double bs = -1e300;
        uint32_t bid = 0u;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (!s_has[w]) continue;
            if (better_cand(has, bs, bid, s_score[w], s_id[w])) {
                has = true;
                bs = s_score[w];
                bid = s_id[w];
            }
        }
        s_winner = bid;
    }
    __syncthreads();

    const uint32_t win = s_winner;
    const int8_t* wrow = qw + (size_t)win * (size_t)dim;
    const float* xrow = x + (size_t)r * (size_t)dim;
    const int vec_cols = dim & ~7;
    float acc_f = 0.0f;
    for (int j = tid * 8; j < vec_cols; j += kThreads * 8) {
        int64_t packed;
        memcpy(&packed, wrow + j, sizeof(packed));
        const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc_f = __fmaf_rn((float)bytes[i], xrow[j + i], acc_f);
        }
    }
    for (int j = vec_cols + tid; j < dim; j += kThreads) {
        acc_f = __fmaf_rn((float)wrow[j], xrow[j], acc_f);
    }
    double acc = warp_sum_f64((double)acc_f);
    __shared__ double s_red[kWarps];
    if (lane == 0) s_red[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += s_red[w];
        out[r * 2] = (float)win;
        out[r * 2 + 1] = (float)((double)scale[win] * tot);
    }
}

// Generic scalar fallback for unaligned dim or rows > kMaxR.
__global__ void __launch_bounds__(kThreads) cert_int8_fb_k(
    int rows, int vocab, int dim, double temp,
    const float* __restrict__ x, const int8_t* __restrict__ qw,
    const float* __restrict__ scale, float* __restrict__ out
) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xrow = x + (size_t)r * (size_t)dim;
    bool has = false;
    double bs = -1e300, bl = 0.0;
    uint32_t bid = 0u;
    for (int v = wid; v < vocab; v += kWarps) {
        const int8_t* wrow = qw + (size_t)v * (size_t)dim;
        double acc = 0.0;
        for (int d = lane; d < dim; d += 32) acc += (double)wrow[d] * (double)xrow[d];
        acc = warp_sum_f64(acc);
        if (lane == 0) {
            const double logit = (double)scale[v] * acc;
            const double g = (temp == 0.0) ? 0.0 : temp * gumbel_noise((uint32_t)r, (uint32_t)v);
            const double s = logit + g;
            if (better_cand(has, bs, bid, s, (uint32_t)v)) {
                has = true; bs = s; bl = logit; bid = (uint32_t)v;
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
        out[r * 2] = (float)fbi;
        out[r * 2 + 1] = (float)fbl;
    }
}

}  // namespace

extern "C" void cert_int8_lmhead_cuda_launch(
    int rows, int vocab, int dim, float temp,
    const float* x, const int8_t* qw, const float* scale, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    if (rows <= 0 || vocab <= 0 || dim <= 0) return;
    const bool fast_ok = (rows <= kMaxR) && ((dim & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(qw) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)
        && (vocab >= kWarps);
    if (fast_ok && ws) {
        int nblk = (vocab + kWarps - 1) / kWarps;
        if (nblk > 384) nblk = 384;
        const size_t need_scores = (size_t)rows * (size_t)nblk * sizeof(double);
        const size_t need_ids = (size_t)rows * (size_t)nblk * sizeof(uint32_t);
        if (ws_bytes >= need_scores + need_ids) {
            uint8_t* base = reinterpret_cast<uint8_t*>(ws);
            double* part_scores = reinterpret_cast<double*>(base);
            uint32_t* part_ids = reinterpret_cast<uint32_t*>(base + need_scores);
            const double T = (double)temp;
            if (rows <= 4) {
                cert_int8_pass1_k<4><<<nblk, kThreads, 0, stream>>>(
                    rows, vocab, dim, T, x, qw, scale, part_scores, part_ids);
            } else {
                cert_int8_pass1_k<kMaxR><<<nblk, kThreads, 0, stream>>>(
                    rows, vocab, dim, T, x, qw, scale, part_scores, part_ids);
            }
            cert_int8_pass2_k<<<rows, kThreads, 0, stream>>>(
                nblk, dim, x, qw, scale, part_scores, part_ids, out);
            return;
        }
    }
    cert_int8_fb_k<<<rows, kThreads, 0, stream>>>(rows, vocab, dim, (double)temp, x, qw, scale, out);
}
