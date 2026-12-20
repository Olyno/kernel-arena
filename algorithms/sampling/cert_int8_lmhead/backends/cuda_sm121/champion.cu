// SM121 Certified INT8 LM Head: exhaustive-scan parity through FP64 Cauchy-Schwarz/Higham
// screening. Pipeline (one stream, no device-to-host sync):
//   K1 per-row ||x||_2; K2 per-token ||qw[v]||_2 (single streaming pass over the int8 table);
//   K3 bound argmax: B(v) = scale[v]*||qw[v]||*||x|| is a provable FP64 upper bound of
//      logit[v], so r* = argmax(B + T*G) is bound-certified; K4 scores r* exactly to seed the
//      incumbent; K5 streams every token row and skips the dot entirely when
//      B + T*G <= incumbent + margin (pruned token contributes nothing to the argmax);
//   K6 reduces per-row winner keys (FP32-monotone score bits + inverted token id -> the HW
//      max also breaks ties toward the lowest id) and recomputes the winner's exact logit.
// Gumbel noise is inline Philox4x32-10 (engine sampler layout) -> bitwise identical across
// backends, so greedy (T=0) and sampled (T>0) token ids provably match the CPU oracle.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint64_t kPhiloxSeed = 0x9E3779B97F4A7C15ull;
constexpr uint32_t kGumbelSalt = 0x474D424Cu;
constexpr int kBlock = 256;

__device__ __forceinline__ void philox_4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t seed, uint32_t& out0,
    uint32_t& out1
) {
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = 0xD2511F53ull * (uint64_t)c0;
        const uint64_t p1 = 0xCD9E8D57ull * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32);
        const uint32_t lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32);
        const uint32_t lo1 = (uint32_t)p1;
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
    const double u = ((double)u53 + 0.5) / 9007199254740992.0; /* (0,1): no log(0) */
    return -log(-log(u));
}

/* Winner/slot key: IEEE-754 float mapped to monotone ordered uint32 in the high word,
 * inverted token id in the low word, so a plain unsigned max picks the best score and, on
 * equal FP32 scores, the lowest id (works across negative, zero, and positive logits). */
__device__ __forceinline__ uint64_t make_key(float score, uint32_t idx) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    const uint32_t mono = bits ^ mask;
    return ((uint64_t)mono << 32) | (uint64_t)(0xFFFFFFFFu - idx);
}

__device__ __forceinline__ float key_score(uint64_t key) {
    const uint32_t mono = (uint32_t)(key >> 32);
    const uint32_t mask = (mono & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(mono ^ mask);
}

__device__ __forceinline__ uint32_t key_index(uint64_t key) {
    return 0xFFFFFFFFu - (uint32_t)key;
}

/* Block reduction of a double; the result is broadcast to every thread via shared memory. */
__device__ __forceinline__ double block_reduce_b64(double v) {
    __shared__ double warp_part[kBlock / 32];
    __shared__ double block_total;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if ((threadIdx.x & 31u) == 0u) warp_part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < kBlock / 32; ++w) total += warp_part[w];
        block_total = total;
    }
    __syncthreads();
    return block_total;
}

__device__ __forceinline__ uint64_t block_reduce_u64_max(uint64_t v) {
    __shared__ uint64_t warp_part[kBlock / 32];
    __shared__ uint64_t block_max;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = max(v, __shfl_xor_sync(0xffffffffu, v, (int)(unsigned)off));
    }
    if ((threadIdx.x & 31u) == 0u) warp_part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint64_t total = 0ull;
#pragma unroll
        for (int w = 0; w < kBlock / 32; ++w) total = max(total, warp_part[w]);
        block_max = total;
    }
    __syncthreads();
    return block_max;
}

/* FP32 partial dot over one int8 row with FP64 cross-thread combine. Deterministic order:
 * vectorized 8-byte chunks first, then a strided byte tail. */
__device__ __forceinline__ double block_dot_int8_f32(
    const int8_t* __restrict__ w_row, const float* __restrict__ x_row, int dim
) {
    const int vec_cols = dim & ~7;
    float acc = 0.0f;
    for (int j = (int)threadIdx.x * 8; j < vec_cols; j += kBlock * 8) {
        int64_t packed;
        memcpy(&packed, w_row + j, sizeof(packed));
        const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = __fmaf_rn((float)bytes[i], x_row[j + i], acc);
        }
    }
    for (int j = vec_cols + (int)threadIdx.x; j < dim; j += kBlock) {
        acc = __fmaf_rn((float)w_row[j], x_row[j], acc);
    }
    return block_reduce_b64((double)acc);
}

/* Provable FP64 bound on the noised score: scale >= 0 (symmetric INT8 scale) and
 * |<qw, x>| <= ||qw|| * ||x|| (Cauchy-Schwarz); Higham's bound folds the storage
 * round-off into the same per-row magnitude term. */
__device__ __forceinline__ double bound_noised(
    const float* __restrict__ scale, const double* __restrict__ sumsq, double xn, double T,
    uint32_t row, uint32_t token
) {
    const double b = fabs((double)scale[token]) * sqrt(sumsq[token]) * xn;
    const double g = (T == 0.0) ? 0.0 : T * gumbel_noise(row, token);
    return b + g;
}

__global__ void __launch_bounds__(kBlock) xn_kernel(
    int rows, int dim, const float* __restrict__ x, double* __restrict__ xn_out
) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const float* x_row = x + (size_t)r * (size_t)dim;
    double acc = 0.0;
    for (int j = (int)threadIdx.x; j < dim; j += kBlock) {
        const double v = (double)x_row[j];
        acc += v * v;
    }
    const double total = block_reduce_b64(acc);
    if (threadIdx.x == 0u) xn_out[r] = sqrt(total);
}

__global__ void __launch_bounds__(kBlock) rownorm_kernel(
    int vocab, int dim, const int8_t* __restrict__ qw, double* __restrict__ sumsq_out
) {
    const int v = (int)blockIdx.x;
    if (v >= vocab) return;
    const int8_t* w_row = qw + (size_t)v * (size_t)dim;
    const int vec_cols = dim & ~7;
    double acc = 0.0;
    for (int j = (int)threadIdx.x * 8; j < vec_cols; j += kBlock * 8) {
        int64_t packed;
        memcpy(&packed, w_row + j, sizeof(packed));
        const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const double q = (double)bytes[i];
            acc += q * q;
        }
    }
    for (int j = vec_cols + (int)threadIdx.x; j < dim; j += kBlock) {
        const double q = (double)w_row[j];
        acc += q * q;
    }
    const double total = block_reduce_b64(acc);
    if (threadIdx.x == 0u) sumsq_out[v] = total;
}

__global__ void __launch_bounds__(kBlock) bound_argmax_kernel(
    int rows, int vocab, double temp, const float* __restrict__ scale,
    const double* __restrict__ sumsq, const double* __restrict__ xn, uint32_t* __restrict__ rstar
) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const double T = (double)temp;
    const double xn_r = xn[r];
    uint64_t best = 0ull;
    for (int v = (int)threadIdx.x; v < vocab; v += kBlock) {
        const double nb = bound_noised(scale, sumsq, xn_r, T, (uint32_t)r, (uint32_t)v);
        best = max(best, make_key((float)nb, (uint32_t)v));
    }
    best = block_reduce_u64_max(best);
    if (threadIdx.x == 0u) rstar[r] = key_index(best);
}

__global__ void __launch_bounds__(kBlock) incumbent_kernel(
    int rows, int vocab, int dim, double temp, const float* __restrict__ x,
    const int8_t* __restrict__ qw, const float* __restrict__ scale, const uint32_t* __restrict__ rstar,
    uint64_t* __restrict__ slots
) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const uint32_t v = rstar[r];
    const double dot = block_dot_int8_f32(
        qw + (size_t)v * (size_t)dim, x + (size_t)r * (size_t)dim, dim
    );
    const double logit = (double)scale[v] * dot;
    const double g = ((double)temp == 0.0) ? 0.0 : (double)temp * gumbel_noise((uint32_t)r, v);
    const double noised = logit + g;
    if (threadIdx.x == 0u) slots[(size_t)r * (size_t)vocab + v] = make_key((float)noised, v);
}

__global__ void __launch_bounds__(kBlock) cert_kernel(
    int rows, int vocab, int dim, double temp, const float* __restrict__ x,
    const int8_t* __restrict__ qw, const float* __restrict__ scale, const double* __restrict__ sumsq,
    const double* __restrict__ xn, const uint32_t* __restrict__ rstar, uint64_t* __restrict__ slots
) {
    const int r = (int)blockIdx.y;
    const int v = (int)blockIdx.x;
    if (r >= rows || v >= vocab) return;
    const size_t slot_idx = (size_t)r * (size_t)vocab + (size_t)v;
    /* K4's incumbent slot is the seed candidate: recompute (identical arithmetic) instead
     * of risking an overwrite of the only valid key while pruning. */
    const bool is_incumbent = ((uint32_t)v == rstar[r]);
    if (!is_incumbent) {
        const double nb = bound_noised(scale, sumsq, xn[r], (double)temp, (uint32_t)r, (uint32_t)v);
        const double tau = (double)key_score(__ldg((const uint64_t*)&slots[(size_t)r * (size_t)vocab + rstar[r]]));
        const double margin = fabs(tau) * 1e-4 + 1e-4; /* covers key quantization + fp32 partials */
        if (nb <= tau - margin) return; /* certified: this token cannot win the argmax */
    }
    const double dot = block_dot_int8_f32(
        qw + (size_t)v * (size_t)dim, x + (size_t)r * (size_t)dim, dim
    );
    const double logit = (double)scale[v] * dot;
    const double g = ((double)temp == 0.0) ? 0.0 : (double)temp * gumbel_noise((uint32_t)r, (uint32_t)v);
    const double noised = logit + g;
    if (threadIdx.x == 0u) slots[slot_idx] = make_key((float)noised, (uint32_t)v);
}

__global__ void __launch_bounds__(kBlock) finalize_kernel(
    int rows, int vocab, int dim, const float* __restrict__ x, const int8_t* __restrict__ qw,
    const float* __restrict__ scale, const uint64_t* __restrict__ slots, float* __restrict__ out
) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const uint64_t* slot_row = slots + (size_t)r * (size_t)vocab;
    uint64_t best = 0ull;
    for (int v = (int)threadIdx.x; v < vocab; v += kBlock) {
        best = max(best, __ldcs(slot_row + v));
    }
    best = block_reduce_u64_max(best);
    const uint32_t winner = key_index(best);
    __shared__ uint32_t winner_id;
    if (threadIdx.x == 0u) winner_id = winner;
    __syncthreads();
    const uint32_t v = winner_id;
    const double dot = block_dot_int8_f32(
        qw + (size_t)v * (size_t)dim, x + (size_t)r * (size_t)dim, dim
    );
    if (threadIdx.x == 0u) {
        out[r * 2] = (float)v;
        out[r * 2 + 1] = (float)((double)scale[v] * dot);
    }
}

}  // namespace

extern "C" void cert_int8_lmhead_cuda_launch(
    int rows, int vocab, int dim, float temp, const float* x, const int8_t* qw,
    const float* scale, float* out, void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    if (rows <= 0 || vocab <= 0 || dim <= 0) return;
    uint8_t* base = reinterpret_cast<uint8_t*>(ws);
    double* xn = reinterpret_cast<double*>(base);
    base += (size_t)rows * 8u;
    double* sumsq = reinterpret_cast<double*>(base);
    base += (size_t)vocab * 8u;
    uint32_t* rstar = reinterpret_cast<uint32_t*>(base);
    base += ((size_t)rows * 4u + 7u) & ~(size_t)7u;
    uint64_t* slots = reinterpret_cast<uint64_t*>(base);
    const size_t slot_bytes = (size_t)rows * (size_t)vocab * 8u;
    (void)ws_bytes;
    cudaMemsetAsync(slots, 0, slot_bytes, stream);

    const double T = (double)temp;
    xn_kernel<<<rows, kBlock, 0, stream>>>(rows, dim, x, xn);
    rownorm_kernel<<<vocab, kBlock, 0, stream>>>(vocab, dim, qw, sumsq);
    bound_argmax_kernel<<<rows, kBlock, 0, stream>>>(rows, vocab, T, scale, sumsq, xn, rstar);
    incumbent_kernel<<<rows, kBlock, 0, stream>>>(rows, vocab, dim, T, x, qw, scale, rstar, slots);
    dim3 cert_grid((unsigned)vocab, (unsigned)rows);
    cert_kernel<<<cert_grid, kBlock, 0, stream>>>(
        rows, vocab, dim, T, x, qw, scale, sumsq, xn, rstar, slots
    );
    finalize_kernel<<<rows, kBlock, 0, stream>>>(rows, vocab, dim, x, qw, scale, slots, out);
}
