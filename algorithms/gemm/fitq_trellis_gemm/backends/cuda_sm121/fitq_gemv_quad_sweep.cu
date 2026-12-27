// SM121a M=1 trellis GEMV micro-benchmark comparing:
//   0: baseline          (fitq_gemv_m1_pipe_kernel: hoisted StepMeta, xor 2->1)
//   1: quad_xor1         (adjacent-lane xor(1) state-word exchange, xor 1->2)
//   2: contig_coeff      (row = lane & 15, half_k = lane >> 4, 2-step reuse, xor(16), coalesced store)
//   3: quad_xor1_contig  (row = lane >> 1, half_k = lane & 1, xor(1) state exchange + 2-step reuse + xor(1))

#include "fitq_gemv_gemm.cuh"

#include <algorithm>
#include <vector>

namespace fitq2 {

template <int MODE>
__device__ __forceinline__ uint32_t decode_step_words(
    const uint32_t w_cur,
    const uint32_t w_prev,
    const uint32_t fw,
    const int row,
    const int col
) {
    const uint32_t state = (col == 3)
        ? w_cur
        : shf_l_wrap(w_cur, w_prev, static_cast<uint32_t>((col + 1) * 8));
    const uint32_t prod_a = state * hash0(col);
    const uint32_t q2 = prod_a - 15u * ((prod_a >> 4) & 0x0F0F0F0Fu);
    if constexpr (MODE == MODE_FQ3) {
        const int fine_shift = ((row & 1) << 2) | col;
        const uint32_t fine_bits = (fw >> fine_shift) & 0x01010101u;
        return q2 + (fine_bits << 3);
    } else {
        const uint32_t prod_b = state * hash1(col);
        return q2 + (prod_b & 0x0F0F0F0Fu);
    }
}

__device__ __forceinline__ float dot_u8x4_f4(const uint32_t q, const float4 xv, float acc) {
    acc = fmaf(static_cast<float>(q & 0xFFu), xv.x, acc);
    acc = fmaf(static_cast<float>((q >> 8) & 0xFFu), xv.y, acc);
    acc = fmaf(static_cast<float>((q >> 16) & 0xFFu), xv.z, acc);
    acc = fmaf(static_cast<float>((q >> 24) & 0xFFu), xv.w, acc);
    return acc;
}

template <int MODE, int WARPS, int SLAB_TILES, int STAGES, int VARIANT, typename OutT>
__global__ void __launch_bounds__(WARPS * 32, 4)
fitq_gemv_m1_variant_kernel(
    const int N,
    const int K,
    const float unit,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const float* __restrict__ x,
    OutT* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    constexpr int kThreads = WARPS * 32;
    constexpr int kTileWords = Cfg::kWords;
    constexpr int kSmemWords = (kTileWords + 3) & ~3;
    constexpr int kVecPerTile = kTileWords / 4;
    constexpr int kBVectors = SLAB_TILES * WARPS * kVecPerTile;

    __shared__ __align__(16) uint32_t sB[STAGES][SLAB_TILES][WARPS][kSmemWords];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int n_tiles = N >> 4;
    const int nt_base = static_cast<int>(blockIdx.x) * WARPS;
    if (nt_base >= n_tiles) return;

    const int n_slabs = (K >> 4) / SLAB_TILES;
    const size_t stride_k = static_cast<size_t>(n_tiles) * kTileWords;

    const StepMeta meta0 = make_step_meta<MODE>(lane);
    const StepMeta meta1 = make_step_meta<MODE>(lane + 32);

    auto load_slab = [&](const int st) {
        const int buf = st % STAGES;
        const int kt_base = st * SLAB_TILES;
        #pragma unroll
        for (int idx = tx; idx < kBVectors; idx += kThreads) {
            const int vec_in_tile = idx % kVecPerTile;
            const int t_idx = idx / kVecPerTile;
            const int kt_loc = t_idx / WARPS;
            const int nt_loc = t_idx % WARPS;
            const int nt_glb = nt_base + nt_loc;
            if (nt_glb < n_tiles) {
                const uint32_t* src = streams
                    + static_cast<size_t>(kt_base + kt_loc) * stride_k
                    + static_cast<size_t>(nt_glb) * kTileWords
                    + vec_in_tile * 4;
                cp_async16_cg(&sB[buf][kt_loc][nt_loc][vec_in_tile * 4], src);
            }
        }
        cp_commit();
    };

    const int preload = (n_slabs < (STAGES - 1)) ? n_slabs : (STAGES - 1);
    for (int i = 0; i < preload; ++i) {
        load_slab(i);
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float sx = 0.0f;
    int cur_buf = 0;

    for (int st = 0; st < n_slabs; ++st) {
        if (st + (STAGES - 1) < n_slabs) {
            load_slab(st + (STAGES - 1));
            cp_wait<STAGES - 1>();
        } else {
            const int rem = n_slabs - 1 - st;
            if constexpr (STAGES >= 3) {
                if (rem == 1) cp_wait<1>();
                else cp_wait<0>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const int cur = cur_buf;
        cur_buf = (cur_buf + 1 == STAGES) ? 0 : (cur_buf + 1);
        const int kt_base = st * SLAB_TILES;

        #pragma unroll
        for (int sub = 0; sub < SLAB_TILES; ++sub) {
            const int k_base = (kt_base + sub) << 4;
            if constexpr (VARIANT == 1) {
                const int gid = lane >> 2;
                const int tid = lane & 3;
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x + k_base + (tid << 2)));
                sx += (xv.x + xv.y) + (xv.z + xv.w);

                if constexpr (MODE == MODE_FQ2P5) {
                    const uint32_t w_lane = (lane < kTileWords) ? sB[cur][sub][warp][lane] : 0u;
                    acc0 = dot_u8x4_f4(decode_step_meta<MODE>(w_lane, meta0), xv, acc0);
                    acc1 = dot_u8x4_f4(decode_step_meta<MODE>(w_lane, meta1), xv, acc1);
                } else {
                    const bool is_odd = (lane & 1) != 0;
                    const int r0 = gid;
                    const int r1 = gid + 8;
                    const uint32_t my0 = sB[cur][sub][warp][is_odd ? r0 : ((r0 - 1) & 15)];
                    const uint32_t ot0 = __shfl_xor_sync(0xFFFFFFFFu, my0, 1);
                    const uint32_t w0_cur = is_odd ? my0 : ot0;
                    const uint32_t w0_prv = is_odd ? ot0 : my0;
                    const uint32_t fw0 = (MODE == MODE_FQ3) ? sB[cur][sub][warp][16 + (r0 >> 1)] : 0u;

                    const uint32_t my1 = sB[cur][sub][warp][is_odd ? r1 : ((r1 - 1) & 15)];
                    const uint32_t ot1 = __shfl_xor_sync(0xFFFFFFFFu, my1, 1);
                    const uint32_t w1_cur = is_odd ? my1 : ot1;
                    const uint32_t w1_prv = is_odd ? ot1 : my1;
                    const uint32_t fw1 = (MODE == MODE_FQ3) ? sB[cur][sub][warp][16 + (r1 >> 1)] : 0u;

                    acc0 = dot_u8x4_f4(decode_step_words<MODE>(w0_cur, w0_prv, fw0, r0, tid), xv, acc0);
                    acc1 = dot_u8x4_f4(decode_step_words<MODE>(w1_cur, w1_prv, fw1, r1, tid), xv, acc1);
                }
            } else {
                const int row = (VARIANT == 2) ? (lane & 15) : (lane >> 1);
                const int half_k = (VARIANT == 2) ? (lane >> 4) : (lane & 1);
                const int col0 = half_k << 1;
                const int col1 = col0 + 1;
                const float4 xv0 = __ldg(reinterpret_cast<const float4*>(x + k_base + (col0 << 2)));
                const float4 xv1 = __ldg(reinterpret_cast<const float4*>(x + k_base + (col1 << 2)));
                sx += ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));

                if constexpr (MODE == MODE_FQ2P5) {
                    const uint32_t w_lane = (lane < kTileWords) ? sB[cur][sub][warp][lane] : 0u;
                    acc0 = dot_u8x4_f4(decode_step_from_warp<MODE>(w_lane, (row << 2) | col0), xv0, acc0);
                    acc0 = dot_u8x4_f4(decode_step_from_warp<MODE>(w_lane, (row << 2) | col1), xv1, acc0);
                } else {
                    uint32_t w_cur = 0u;
                    uint32_t w_prv = 0u;
                    if constexpr (VARIANT == 3) {
                        const bool is_odd = (lane & 1) != 0;
                        const uint32_t my_w = sB[cur][sub][warp][is_odd ? row : ((row - 1) & 15)];
                        const uint32_t ot_w = __shfl_xor_sync(0xFFFFFFFFu, my_w, 1);
                        w_cur = is_odd ? my_w : ot_w;
                        w_prv = is_odd ? ot_w : my_w;
                    } else {
                        w_cur = sB[cur][sub][warp][row];
                        w_prv = sB[cur][sub][warp][(row - 1) & 15];
                    }
                    const uint32_t fw = (MODE == MODE_FQ3) ? sB[cur][sub][warp][16 + (row >> 1)] : 0u;
                    acc0 = dot_u8x4_f4(decode_step_words<MODE>(w_cur, w_prv, fw, row, col0), xv0, acc0);
                    acc0 = dot_u8x4_f4(decode_step_words<MODE>(w_cur, w_prv, fw, row, col1), xv1, acc0);
                }
            }
        }
        __syncthreads();
    }

    const int nt = nt_base + warp;
    if (nt >= n_tiles) return;

    if constexpr (VARIANT == 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 1);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 2);
        if ((lane & 3) == 0) {
            const int r0 = (nt << 4) + (lane >> 2);
            const int r1 = r0 + 8;
            store_out(out, r0, fmaf(-Cfg::kCentre, sx, acc0) * (unit * __ldg(s_row + r0)));
            store_out(out, r1, fmaf(-Cfg::kCentre, sx, acc1) * (unit * __ldg(s_row + r1)));
        }
    } else if constexpr (VARIANT == 2) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 16);
        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 16);
        if (lane < 16) {
            const int row_out = (nt << 4) + lane;
            store_out(out, row_out, fmaf(-Cfg::kCentre, sx, acc0) * (unit * __ldg(s_row + row_out)));
        }
    } else {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 1);
        if ((lane & 1) == 0) {
            const int row_out = (nt << 4) + (lane >> 1);
            store_out(out, row_out, fmaf(-Cfg::kCentre, sx, acc0) * (unit * __ldg(s_row + row_out)));
        }
    }
}

}  // namespace fitq2

namespace {

__global__ void fitq_gemv_l2_flush_kernel(uint4* __restrict__ buf, const size_t vec_count, const uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_count) {
        buf[idx] = make_uint4(seed, seed ^ static_cast<uint32_t>(idx), seed + 1u, seed + 2u);
    }
}

static float fitq_gemv_median_ms(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    const size_t mid = samples.size() >> 1;
    if (samples.size() & 1u) return samples[mid];
    return 0.5f * (samples[mid - 1] + samples[mid]);
}

template <int MODE, int VARIANT>
static cudaError_t fitq_launch_gemv_mv(
    const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const float* x, float* out, cudaStream_t stream
) {
    constexpr int kWarps = 4;
    const dim3 grid(static_cast<unsigned>(((N >> 4) + kWarps - 1) / kWarps));
    if constexpr (VARIANT == 0) {
        fitq2::fitq_gemv_m1_pipe_kernel<MODE, kWarps, 4, 3, float><<<grid, kWarps * 32, 0, stream>>>(
            N, K, unit, streams, s_row, x, out
        );
    } else {
        fitq2::fitq_gemv_m1_variant_kernel<MODE, kWarps, 4, 3, VARIANT, float><<<grid, kWarps * 32, 0, stream>>>(
            N, K, unit, streams, s_row, x, out
        );
    }
    return cudaGetLastError();
}

static cudaError_t fitq_dispatch_gemv_variant(
    const int variant, const int mode, const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const float* x, float* out, cudaStream_t stream
) {
#define FITQ_TRY_GV(M, V) \
    if (mode == (M) && variant == (V)) { \
        return fitq_launch_gemv_mv<M, V>(N, K, unit, streams, s_row, x, out, stream); \
    }
    FITQ_TRY_GV(0, 0) FITQ_TRY_GV(0, 1) FITQ_TRY_GV(0, 2) FITQ_TRY_GV(0, 3)
    FITQ_TRY_GV(1, 0) FITQ_TRY_GV(1, 1) FITQ_TRY_GV(1, 2) FITQ_TRY_GV(1, 3)
    FITQ_TRY_GV(2, 0) FITQ_TRY_GV(2, 1) FITQ_TRY_GV(2, 2) FITQ_TRY_GV(2, 3)
#undef FITQ_TRY_GV
    return cudaErrorInvalidValue;
}

}  // namespace

extern "C" int fitq_gemv_variant_launch(
    const int variant, const int mode, const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const float* x, float* out, cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0 || !streams || !s_row || !x || !out) return 2;
    return (fitq_dispatch_gemv_variant(variant, mode, N, K, unit, streams, s_row, x, out, stream) == cudaSuccess) ? 0 : 1;
}

extern "C" int fitq_gemv_variant_cold_ms(
    const int variant, const int mode, const int N, const int K, const float unit,
    const uint32_t* streams, const float* s_row, const float* x, float* out,
    uint4* flush_buf, const size_t flush_vecs,
    const int warmup, const int iters, float* out_ms, cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0 || !out_ms) return 2;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        return -1;
    }
    const int flush_blocks = static_cast<int>((flush_vecs + 255u) / 256u);
    for (int i = 0; i < warmup; ++i) {
        if (fitq_dispatch_gemv_variant(variant, mode, N, K, unit, streams, s_row, x, out, stream) != cudaSuccess) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return -2;
        }
    }
    cudaStreamSynchronize(stream);

    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        fitq_gemv_l2_flush_kernel<<<flush_blocks, 256, 0, stream>>>(flush_buf, flush_vecs, static_cast<uint32_t>(i + 1));
        cudaEventRecord(ev0, stream);
        if (fitq_dispatch_gemv_variant(variant, mode, N, K, unit, streams, s_row, x, out, stream) != cudaSuccess) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return -3;
        }
        cudaEventRecord(ev1, stream);
        if (cudaEventSynchronize(ev1) != cudaSuccess) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return -4;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        samples.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    *out_ms = fitq_gemv_median_ms(samples);
    return 0;
}
