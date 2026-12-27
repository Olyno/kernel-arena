#pragma once

// Tuned SM121a M=32 FITQ 2.0 (fq3) TC GEMM, float4 split-K reduce, and
// single-launch deterministic last-CTA FlatQuant FWHT prologue kernels.

#include "../../../../../algorithms/gemm/fitq_trellis_gemm/backends/cuda_sm121/fitq_cache_hints.cuh"
#include "../../../../../algorithms/gemm/fitq_trellis_gemm/backends/cuda_sm121/fitq_decode.cuh"
#include "../../../../../algorithms/gemm/fitq_trellis_gemm/backends/cuda_sm121/fitq_rot_tiled.cuh"

namespace fitq2_m32 {

using namespace fitq2;

__device__ __forceinline__ void red_add_f32(float* addr, const float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val));
#else
    atomicAdd(addr, val);
#endif
}

// EP_MODE: 0 = direct (sk==1) or partial_out (sk>1), 1 = atomicAdd, 2 = fire-and-forget red.add.
template <int MODE, int BM_TILES, int BN_TILES, int STAGES, int EP_MODE, int CACHE_HINT>
__global__ void __launch_bounds__(BN_TILES * 32, (BM_TILES <= 2 && BN_TILES <= 4) ? 4 : 2)
tc_m32_opt_kernel(
    const int M,
    const int N,
    const int K,
    const float unit,
    const int split_k,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const __half* __restrict__ x_h,
    const float* __restrict__ sum_x,
    float* __restrict__ partial_out,
    float* __restrict__ out
) {
    using Cfg = ModeCfg<MODE>;
    constexpr int kThreads = BN_TILES * 32;
    constexpr int kBm = BM_TILES * 16;
    constexpr int kSlab = 64;
    constexpr int kSlabTiles = 4;
    constexpr int kTileWords = Cfg::kWords;
    constexpr int kSmemWords = (kTileWords + 3) & ~3;
    constexpr int kVecPerTile = kTileWords / 4;
    constexpr int kTileVecs = BN_TILES * kVecPerTile;
    constexpr int kAChunks = (kBm * kSlab) / 8;
    constexpr int kBVectors = kSlabTiles * kTileVecs;

    __shared__ __align__(16) __half sA[STAGES][kBm][kSlab];
    __shared__ __align__(16) uint32_t sB[STAGES][kSlabTiles][BN_TILES][kSmemWords];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int wf = tx >> 5;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int n_tiles = N >> 4;
    const int n_tile_base = static_cast<int>(blockIdx.x) * BN_TILES;
    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int kz = static_cast<int>(blockIdx.z);
    const int total_st = K >> 6;
    const int st_beg = (kz * total_st) / split_k;
    const int st_end = ((kz + 1) * total_st) / split_k;
    const int nst = st_end - st_beg;
    if (nst <= 0) return;

    const StepMeta meta0 = make_step_meta<MODE>((gid << 2) | tid);
    const StepMeta meta1 = make_step_meta<MODE>(((8 + gid) << 2) | tid);
    const uint64_t l2_pol = (CACHE_HINT == CACHE_HINT_EVICT_FIRST || CACHE_HINT == CACHE_HINT_EVICT_128B)
        ? fitq_evict_first_pol()
        : 0ull;
    const size_t stride_k = static_cast<size_t>(n_tiles) * kTileWords;

    const auto load_stage = [&](const int local_st, const int global_st) {
        const int buf = (STAGES == 2) ? (local_st & 1) : (local_st % STAGES);
        const int k_elem = global_st * kSlab;

        #pragma unroll
        for (int idx = tx; idx < kAChunks; idx += kThreads) {
            const int ar = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int tok = m_base + ar;
            const bool valid = tok < M;
            cp_async16_ca_z(&sA[buf][ar][c8], x_h + static_cast<size_t>(valid ? tok : 0) * K + k_elem + c8, valid);
        }

        const int kt_base = global_st * kSlabTiles;
        #pragma unroll
        for (int idx = tx; idx < kBVectors; idx += kThreads) {
            const int kt_loc = idx / kTileVecs;
            const int rem = idx - kt_loc * kTileVecs;
            const int nt_loc = rem / kVecPerTile;
            const int vec_in_tile = rem - nt_loc * kVecPerTile;
            const int nt_glb = n_tile_base + nt_loc;
            if (nt_glb < n_tiles) {
                const uint32_t* src = streams
                    + static_cast<size_t>(kt_base + kt_loc) * stride_k
                    + static_cast<size_t>(nt_glb) * kTileWords
                    + vec_in_tile * 4;
                cp_async16_cg_hint<CACHE_HINT>(&sB[buf][kt_loc][nt_loc][vec_in_tile * 4], src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sB[buf][kt_loc][nt_loc][vec_in_tile * 4]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
    };

    const int preload = (nst < (STAGES - 1)) ? nst : (STAGES - 1);
    for (int i = 0; i < preload; ++i) load_stage(i, st_beg + i);

    float acc[BM_TILES][2][4] = {};
    const int m_id = lane >> 3;
    const int r_ld_off = (lane & 7) + ((m_id & 1) << 3);
    const int c_sub = (m_id >> 1) << 3;
    int cur = 0;

    for (int lst = 0; lst < nst; ++lst) {
        if (lst + (STAGES - 1) < nst) {
            load_stage(lst + (STAGES - 1), st_beg + lst + (STAGES - 1));
            cp_wait<STAGES - 1>();
        } else {
            const int rem = nst - 1 - lst;
            if constexpr (STAGES >= 3) {
                if (rem == 1) cp_wait<1>();
                else cp_wait<0>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < kSlabTiles; ++sub) {
            const int k_off = sub * 16;
            unsigned a0[BM_TILES], a1[BM_TILES], a2[BM_TILES], a3[BM_TILES];
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                const int r_ld = mt * 16 + r_ld_off;
                ldmatrix_x4(&sA[cur][r_ld][swz64h(r_ld, k_off + c_sub)], a0[mt], a1[mt], a2[mt], a3[mt]);
            }

            const uint32_t w_lane = (lane < kTileWords) ? sB[cur][sub][wf][lane] : 0u;
            unsigned u00, u01, b00, b01, u10, u11, b10, b11;
            u8x4_to_f16x2_biased(decode_step_meta<MODE>(w_lane, meta0), u00, u01);
            u8x4_to_f16x2_biased(decode_step_meta<MODE>(w_lane, meta1), u10, u11);
            pack_mma_b_frag(u00, u01, gid, tid, b00, b01);
            pack_mma_b_frag(u10, u11, gid, tid, b10, b11);

            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                mma_m16n8k16_f16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0[mt], a1[mt], a2[mt], a3[mt], b00, b01);
                mma_m16n8k16_f16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0[mt], a1[mt], a2[mt], a3[mt], b10, b11);
            }
        }
        cur = (cur + 1 == STAGES) ? 0 : (cur + 1);
        __syncthreads();
    }

    const int col_base = n_tile_base * 16 + wf * 16 + tid * 2;
    constexpr bool kScaleHere = (EP_MODE != 0);
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col0 = col_base + ni * 8;
        const int col1 = col0 + 1;
        const bool direct_sk1 = (EP_MODE == 0 && partial_out == nullptr);
        const float sc0 = (kScaleHere || direct_sk1) ? ((col0 < N) ? (unit * __ldg(s_row + col0)) : 0.0f) : 0.0f;
        const float sc1 = (kScaleHere || direct_sk1) ? ((col1 < N) ? (unit * __ldg(s_row + col1)) : 0.0f) : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            const int r0 = m_base + mt * 16 + gid;
            const int r1 = r0 + 8;
            if (r0 < M) {
                const size_t row_off = static_cast<size_t>(r0) * N;
                if constexpr (EP_MODE == 2) {
                    const float sx = (kz == 0) ? ((1024.0f + Cfg::kCentre) * __ldg(sum_x + r0)) : 0.0f;
                    if (col0 < N) red_add_f32(out + row_off + col0, (acc[mt][ni][0] - sx) * sc0);
                    if (col1 < N) red_add_f32(out + row_off + col1, (acc[mt][ni][1] - sx) * sc1);
                } else if constexpr (EP_MODE == 1) {
                    const float sx = (kz == 0) ? ((1024.0f + Cfg::kCentre) * __ldg(sum_x + r0)) : 0.0f;
                    if (col0 < N) atomicAdd(out + row_off + col0, (acc[mt][ni][0] - sx) * sc0);
                    if (col1 < N) atomicAdd(out + row_off + col1, (acc[mt][ni][1] - sx) * sc1);
                } else if (partial_out == nullptr) {
                    const float sx = (1024.0f + Cfg::kCentre) * __ldg(sum_x + r0);
                    if (col0 < N) out[row_off + col0] = (acc[mt][ni][0] - sx) * sc0;
                    if (col1 < N) out[row_off + col1] = (acc[mt][ni][1] - sx) * sc1;
                } else {
                    const size_t part_off = static_cast<size_t>(kz) * M * N + row_off;
                    if (col0 < N) partial_out[part_off + col0] = acc[mt][ni][0];
                    if (col1 < N) partial_out[part_off + col1] = acc[mt][ni][1];
                }
            }

            if (r1 < M) {
                const size_t row_off = static_cast<size_t>(r1) * N;
                if constexpr (EP_MODE == 2) {
                    const float sx = (kz == 0) ? ((1024.0f + Cfg::kCentre) * __ldg(sum_x + r1)) : 0.0f;
                    if (col0 < N) red_add_f32(out + row_off + col0, (acc[mt][ni][2] - sx) * sc0);
                    if (col1 < N) red_add_f32(out + row_off + col1, (acc[mt][ni][3] - sx) * sc1);
                } else if constexpr (EP_MODE == 1) {
                    const float sx = (kz == 0) ? ((1024.0f + Cfg::kCentre) * __ldg(sum_x + r1)) : 0.0f;
                    if (col0 < N) atomicAdd(out + row_off + col0, (acc[mt][ni][2] - sx) * sc0);
                    if (col1 < N) atomicAdd(out + row_off + col1, (acc[mt][ni][3] - sx) * sc1);
                } else if (partial_out == nullptr) {
                    const float sx = (1024.0f + Cfg::kCentre) * __ldg(sum_x + r1);
                    if (col0 < N) out[row_off + col0] = (acc[mt][ni][2] - sx) * sc0;
                    if (col1 < N) out[row_off + col1] = (acc[mt][ni][3] - sx) * sc1;
                } else {
                    const size_t part_off = static_cast<size_t>(kz) * M * N + row_off;
                    if (col0 < N) partial_out[part_off + col0] = acc[mt][ni][2];
                    if (col1 < N) partial_out[part_off + col1] = acc[mt][ni][3];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
splitk_reduce_f4_rt_kernel(
    const int M,
    const int N,
    const float unit,
    const int split_k,
    const float* __restrict__ s_row,
    const float* __restrict__ sum_x,
    const float* __restrict__ partial_out,
    float* __restrict__ out
) {
    const int n4 = N >> 2;
    const int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (idx4 >= n4 || row >= M) return;

    const size_t total4 = static_cast<size_t>(M) * n4;
    const size_t base4 = static_cast<size_t>(row) * n4 + idx4;
    const float4* p4 = reinterpret_cast<const float4*>(partial_out);
    float4 acc = __ldg(p4 + base4);
    for (int kz = 1; kz < split_k; ++kz) {
        const float4 val = __ldg(p4 + static_cast<size_t>(kz) * total4 + base4);
        acc.x += val.x;
        acc.y += val.y;
        acc.z += val.z;
        acc.w += val.w;
    }

    const float sx = (1024.0f + ModeCfg<MODE_FQ3>::kCentre) * __ldg(sum_x + row);
    const float4 sr = __ldg(reinterpret_cast<const float4*>(s_row) + idx4);
    reinterpret_cast<float4*>(out)[base4] = make_float4(
        (acc.x - sx) * (unit * sr.x),
        (acc.y - sx) * (unit * sr.y),
        (acc.z - sx) * (unit * sr.z),
        (acc.w - sx) * (unit * sr.w)
    );
}

__global__ void __launch_bounds__(PREP_ROT_THREADS)
prep_x_rot_lastcta_kernel(
    const int M,
    const int K,
    const int k_chunks,
    const int eff_block,
    const float* __restrict__ in_scale,
    const float* __restrict__ signs,
    const float* __restrict__ x,
    __half* __restrict__ x_h,
    float* __restrict__ partial_sum,
    unsigned int* __restrict__ counters,
    float* __restrict__ sum_x
) {
    const int row = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (row >= M || chunk >= k_chunks) return;

    __shared__ float s_part[PREP_ROT_WARPS];
    __shared__ int s_last;

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int swz_off = (row & 7) << 3;
    const int k_base = chunk * PREP_ROT_CHUNK_ELEMS + warp * 128;
    const float* x_row = x + static_cast<size_t>(row) * K;
    __half* xh_row = x_h + static_cast<size_t>(row) * K;

    float local_sum = 0.0f;
    if (k_base < K) {
        const float4 fv = load_rot_x128_warp(k_base, K, eff_block, lane, in_scale, signs, x_row);
        const int col = k_base + (lane << 2);
        if (col < K) {
            const __half2 h01 = __floats2half2_rn(fv.x, fv.y);
            const __half2 h23 = __floats2half2_rn(fv.z, fv.w);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            local_sum = (f01.x + f01.y) + (f23.x + f23.y);
            *reinterpret_cast<uint2*>(xh_row + (col & ~63) + ((col & 63) ^ swz_off)) = make_uint2(
                *reinterpret_cast<const unsigned*>(&h01),
                *reinterpret_cast<const unsigned*>(&h23)
            );
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }

    if (lane == 0) s_part[warp] = local_sum;
    __syncthreads();

    if (tx == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < PREP_ROT_WARPS; ++i) total += s_part[i];

        partial_sum[static_cast<size_t>(row) * k_chunks + chunk] = total;
        __threadfence();
        const unsigned int prev = atomicAdd(&counters[row], 1u);
        if (prev + 1u == static_cast<unsigned int>(k_chunks)) {
            counters[row] = 0u;
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();

    if (s_last && warp == 0) {
        const float* row_part = partial_sum + static_cast<size_t>(row) * k_chunks;
        float acc = 0.0f;
        for (int i = lane; i < k_chunks; i += 32) acc += row_part[i];

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) sum_x[row] = acc;
    }
}

template <int BM, int BN, int ST, int EP>
inline void launch_tc_ep(
    const int M, const int N, const int K, const float unit, const int sk,
    const uint32_t* w, const float* sr, const __half* xh, const float* sx,
    float* part, float* out, cudaStream_t stream
) {
    const int bm = BM * 16;
    const dim3 grid(
        static_cast<unsigned>(((N >> 4) + BN - 1) / BN),
        static_cast<unsigned>((M + bm - 1) / bm),
        static_cast<unsigned>(sk)
    );
    tc_m32_opt_kernel<fitq2::MODE_FQ3, BM, BN, ST, EP, fitq2::CACHE_HINT_EVICT_FIRST>
        <<<grid, BN * 32, 0, stream>>>(M, N, K, unit, sk, w, sr, xh, sx, part, out);
}

}  // namespace fitq2_m32
