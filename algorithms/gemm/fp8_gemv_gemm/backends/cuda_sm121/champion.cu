#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// SM121 FP8 Challenger (`fp8_bm128_cpasync`):
// 1. Register-only warp-level 3-term E4M3 activation quantizer (float4 loads, zero SMEM).
// 2. M <= 32: BN=32, BK=64 double-buffered cp.async Tensor Core kernel (48-SM balanced CTAs).
// 3. M >= 64: BM=64, BN=64, BK=64 double-buffered cp.async + bank-conflict-free XOR swizzle
//    m16n8k32 FP8 Tensor Core GEMM (32 KiB SMEM -> high occupancy, zero spills).

namespace {

constexpr int ARENA_FP8_TERMS = 3;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    (void)ptr;
    return 0u;
#endif
}

__device__ __forceinline__ void cp16_z(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) =
        pred ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ int swz64(int row, int c16) {
    return (c16 ^ ((row >> 1) & 3)) << 4;
}

__device__ __forceinline__ uint8_t arena_e4m3_encode(float v) {
    const unsigned bits = __float_as_uint(v);
    const unsigned sign = (bits >> 31) ? 0x80u : 0x00u;
    const float a = fabsf(v);
    if (a != a) return 0x7Fu;
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a == 0.0f) return static_cast<uint8_t>(sign);
    const unsigned abits = __float_as_uint(a);
    const int ebits = static_cast<int>((abits >> 23) & 0xFFu);
    const unsigned mant = abits & 0x7FFFFFu;
    const int e = ebits - 127 + 7;
    if (e >= 1) {
        unsigned cm = (mant + (1u << 19)) >> 20;
        int ce = e;
        if (cm == 8u) {
            cm = 0;
            ce += 1;
        }
        if (ce > 15) return static_cast<uint8_t>(sign | 0x7Eu);
        return static_cast<uint8_t>(sign | static_cast<unsigned>((ce << 3) | static_cast<int>(cm)));
    }
    const int shift = 127 - ebits + 9 - 20;
    if (shift >= 32 || shift < 0) return static_cast<uint8_t>(sign);
    int code = static_cast<int>(((mant | 0x800000u) + (1u << (shift - 1))) >> shift);
    if (code > 7) code = 7;
    return static_cast<uint8_t>(sign | static_cast<unsigned>(code));
}

__device__ __forceinline__ float arena_e4m3_decode(uint8_t v) {
    const int sign = (v & 0x80u) ? -1 : 1;
    const int exp = (v >> 3) & 0x0Fu;
    const int mant = v & 0x07u;
    if ((exp == 0 && mant == 0) || (exp == 15 && mant == 7)) return 0.0f;
    if (exp == 0) return static_cast<float>(sign) * ldexpf(static_cast<float>(mant) * 0.125f, -6);
    return static_cast<float>(sign) * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

__device__ __forceinline__ void arena_mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int TERMS>
__global__ void __launch_bounds__(256) fp8_warp_quant_act_kernel(
    int M, int K, int block_size,
    const float* __restrict__ a,
    uint8_t* __restrict__ aq,
    float* __restrict__ as_out
) {
    const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int blocks_per_row = K / block_size;
    const int total_warps = M * blocks_per_row;
    if (warp_id >= total_warps) return;

    const int m = warp_id / blocks_per_row;
    const int b = warp_id - m * blocks_per_row;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int vpt = block_size >> 5;  // 2 for bs=64, 4 for bs=128, 8 for bs=256

    const float* a_blk = a + static_cast<size_t>(m) * K + static_cast<size_t>(b) * block_size;
    const size_t term_q_stride = static_cast<size_t>(M) * K;
    const size_t term_s_stride = static_cast<size_t>(M) * blocks_per_row;
    const size_t q_off = static_cast<size_t>(m) * K + static_cast<size_t>(b) * block_size;
    const size_t s_off = static_cast<size_t>(m) * blocks_per_row + b;

    float reg[8];
    if (vpt == 4 && ((((uintptr_t)a_blk) & 15u) == 0u)) {
        const float4 v4 = reinterpret_cast<const float4*>(a_blk)[lane];
        reg[0] = v4.x; reg[1] = v4.y; reg[2] = v4.z; reg[3] = v4.w;
    } else if (vpt == 8 && ((((uintptr_t)a_blk) & 15u) == 0u)) {
        const float4* src4 = reinterpret_cast<const float4*>(a_blk);
        const float4 v0 = src4[lane * 2 + 0];
        const float4 v1 = src4[lane * 2 + 1];
        reg[0] = v0.x; reg[1] = v0.y; reg[2] = v0.z; reg[3] = v0.w;
        reg[4] = v1.x; reg[5] = v1.y; reg[6] = v1.z; reg[7] = v1.w;
    } else {
        for (int i = 0; i < vpt; ++i) {
            reg[i] = a_blk[lane * vpt + i];
        }
    }

    for (int p = 0; p < TERMS; ++p) {
        float rmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < vpt) rmax = fmaxf(rmax, fabsf(reg[i]));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        }
        const float sc = (rmax > 0.0f) ? (rmax / 448.0f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (448.0f / rmax) : 0.0f;
        if (lane == 0) {
            as_out[static_cast<size_t>(p) * term_s_stride + s_off] = sc;
        }
        if (vpt == 4) {
            uint8_t q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[i] = arena_e4m3_encode(reg[i] * inv);
                if (p + 1 < TERMS) reg[i] -= arena_e4m3_decode(q[i]) * sc;
            }
            const uint32_t packed4 =
                static_cast<uint32_t>(q[0]) |
                (static_cast<uint32_t>(q[1]) << 8) |
                (static_cast<uint32_t>(q[2]) << 16) |
                (static_cast<uint32_t>(q[3]) << 24);
            reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(p) * term_q_stride + q_off)[lane] = packed4;
        } else {
            for (int i = 0; i < vpt; ++i) {
                const uint8_t qp = arena_e4m3_encode(reg[i] * inv);
                aq[static_cast<size_t>(p) * term_q_stride + q_off + lane * vpt + i] = qp;
                if (p + 1 < TERMS) reg[i] -= arena_e4m3_decode(qp) * sc;
            }
        }
    }
}

// M <= 32 fast path: BM=16, BN=32, BK=64, 128 threads (4 warps), 2-stage cp.async + swz64 SMEM.
template <int TERMS>
__global__ void __launch_bounds__(128, 4) fp8_tn_tc_m16n32_cpasync_kernel(
    int M, int N, int K, int block_size,
    const uint8_t* __restrict__ aq,
    const float* __restrict__ as_in,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scales,
    float* __restrict__ out
) {
    const int m_blk = static_cast<int>(blockIdx.y) * 16;
    const int n_blk = static_cast<int>(blockIdx.x) * 32;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int blocks_per_row = K / block_size;
    const int k_stages = K >> 6;  // BK = 64
    const int stages_per_block = block_size >> 6;
    const size_t term_q_stride = static_cast<size_t>(M) * K;
    const size_t term_s_stride = static_cast<size_t>(M) * blocks_per_row;

    __shared__ __align__(16) uint8_t sA[2][TERMS][16][64];
    __shared__ __align__(16) uint8_t sW[2][32][64];

    auto load_stage = [&](int st) {
        const int buf = st & 1;
        const int k_base = st << 6;
        // sW: 32 rows x 64 bytes = 128 uint4 loads -> 1 per thread.
        {
            const int wr = tx >> 2;
            const int wc16 = tx & 3;
            const int nr = n_blk + wr;
            const bool valid = (nr < N) && (k_base + (wc16 << 4) < K);
            cp16_z(&sW[buf][wr][swz64(wr, wc16)],
                   w_fp8 + static_cast<size_t>(nr) * K + k_base + (wc16 << 4), valid);
        }
        // sA: 16 rows x 64 bytes = 64 uint4 loads -> 2 rows per 4-thread group? No: 128 threads, 64 items.
        if (tx < 64) {
            const int ar = tx >> 2;
            const int ac16 = tx & 3;
            const int mr = m_blk + ar;
            const bool valid = (mr < M) && (k_base + (ac16 << 4) < K);
            const size_t qoff = static_cast<size_t>(mr) * K + k_base + (ac16 << 4);
#pragma unroll
            for (int p = 0; p < TERMS; ++p) {
                cp16_z(&sA[buf][p][ar][swz64(ar, ac16)],
                       aq + static_cast<size_t>(p) * term_q_stride + qoff, valid);
            }
        }
    };

    if (k_stages > 0) {
        load_stage(0);
        cp_commit();
    }

    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    float d[TERMS][4];
#pragma unroll
    for (int p = 0; p < TERMS; ++p) {
        d[p][0] = 0.0f; d[p][1] = 0.0f; d[p][2] = 0.0f; d[p][3] = 0.0f;
    }

    const int wr_base = warp * 8 + gid;
    const int r_lo = m_blk + gid;
    const int r_hi = m_blk + gid + 8;
    const int c_lo = warp * 8 + tid * 2;
    const int c_hi = c_lo + 1;

    for (int st = 0; st < k_stages; ++st) {
        if (st + 1 < k_stages) {
            load_stage(st + 1);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int cur = st & 1;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c0 = ks << 1;
            const int c1 = c0 + 1;
            const int wc0 = swz64(wr_base, c0) + (tid << 2);
            const int wc1 = swz64(wr_base, c1) + (tid << 2);
            const unsigned breg0 = *reinterpret_cast<const unsigned*>(&sW[cur][wr_base][wc0]);
            const unsigned breg1 = *reinterpret_cast<const unsigned*>(&sW[cur][wr_base][wc1]);
            const int ac_lo0 = swz64(gid, c0) + (tid << 2);
            const int ac_lo1 = swz64(gid, c1) + (tid << 2);
            const int ac_hi0 = swz64(gid + 8, c0) + (tid << 2);
            const int ac_hi1 = swz64(gid + 8, c1) + (tid << 2);
#pragma unroll
            for (int p = 0; p < TERMS; ++p) {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&sA[cur][p][gid][ac_lo0]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&sA[cur][p][gid + 8][ac_hi0]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&sA[cur][p][gid][ac_lo1]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&sA[cur][p][gid + 8][ac_hi1]);
                arena_mma_fp8_m16n8k32(d[p][0], d[p][1], d[p][2], d[p][3], a0, a1, a2, a3, breg0, breg1);
            }
        }
        __syncthreads();

        if (((st + 1) % stages_per_block) == 0) {
            const int b = st / stages_per_block;
            const float ws_0 = (n_blk + c_lo < N) ? __ldg(&w_scales[static_cast<size_t>(n_blk + c_lo) * blocks_per_row + b]) : 0.0f;
            const float ws_1 = (n_blk + c_hi < N) ? __ldg(&w_scales[static_cast<size_t>(n_blk + c_hi) * blocks_per_row + b]) : 0.0f;
            const size_t s_lo = static_cast<size_t>(r_lo) * blocks_per_row + b;
            const size_t s_hi = static_cast<size_t>(r_hi) * blocks_per_row + b;
#pragma unroll
            for (int p = 0; p < TERMS; ++p) {
                const float as_lo = (r_lo < M) ? __ldg(&as_in[static_cast<size_t>(p) * term_s_stride + s_lo]) : 0.0f;
                const float as_hi = (r_hi < M) ? __ldg(&as_in[static_cast<size_t>(p) * term_s_stride + s_hi]) : 0.0f;
                total0 = fmaf(d[p][0], as_lo * ws_0, total0);
                total1 = fmaf(d[p][1], as_lo * ws_1, total1);
                total2 = fmaf(d[p][2], as_hi * ws_0, total2);
                total3 = fmaf(d[p][3], as_hi * ws_1, total3);
                d[p][0] = 0.0f; d[p][1] = 0.0f; d[p][2] = 0.0f; d[p][3] = 0.0f;
            }
        }
    }

    const int n0 = n_blk + c_lo;
    const int n1 = n_blk + c_hi;
    if (r_lo < M) {
        if (n0 < N) out[static_cast<size_t>(r_lo) * N + n0] = total0;
        if (n1 < N) out[static_cast<size_t>(r_lo) * N + n1] = total1;
    }
    if (r_hi < M) {
        if (n0 < N) out[static_cast<size_t>(r_hi) * N + n0] = total2;
        if (n1 < N) out[static_cast<size_t>(r_hi) * N + n1] = total3;
    }
}

// Prefill M >= 64 path: BM=64, BN=64, BK=64, 256 threads (8 warps: 2x4 -> 32x16 per warp = 2x2 tiles),
// 2-stage cp.async + bank-conflict-free swz64 SMEM (32 KiB for TERMS=3 -> high SM occupancy, 0 spills).
template <int TERMS>
__global__ void __launch_bounds__(256, 2) fp8_tn_tc_bm64n64_cpasync_kernel(
    int M, int N, int K, int block_size,
    const uint8_t* __restrict__ aq,
    const float* __restrict__ as_in,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scales,
    float* __restrict__ out
) {
    const int m_blk = static_cast<int>(blockIdx.y) * 64;
    const int n_blk = static_cast<int>(blockIdx.x) * 64;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int mw = warp >> 2;  // 0..1 -> 32 M rows per warp (2 tiles of 16)
    const int nw = warp & 3;   // 0..3 -> 16 N cols per warp (2 tiles of 8)
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int blocks_per_row = K / block_size;
    const int k_stages = K >> 6;
    const int stages_per_block = block_size >> 6;
    const size_t term_q_stride = static_cast<size_t>(M) * K;
    const size_t term_s_stride = static_cast<size_t>(M) * blocks_per_row;

    __shared__ __align__(16) uint8_t sA[2][TERMS][64][64];
    __shared__ __align__(16) uint8_t sW[2][64][64];

    auto load_stage = [&](int st) {
        const int buf = st & 1;
        const int k_base = st << 6;
        // 64 rows x 64 bytes = 256 uint4 loads -> 1 per thread.
        const int r = tx >> 2;
        const int c16 = tx & 3;
        const int nr = n_blk + r;
        const int mr = m_blk + r;
        const int k_off = k_base + (c16 << 4);
        const int sw = swz64(r, c16);
        const bool k_ok = (k_off < K);
        cp16_z(&sW[buf][r][sw], w_fp8 + static_cast<size_t>(nr) * K + k_off, (nr < N) && k_ok);
        const size_t qoff = static_cast<size_t>(mr) * K + k_off;
        const bool m_ok = (mr < M) && k_ok;
#pragma unroll
        for (int p = 0; p < TERMS; ++p) {
            cp16_z(&sA[buf][p][r][sw], aq + static_cast<size_t>(p) * term_q_stride + qoff, m_ok);
        }
    };

    if (k_stages > 0) {
        load_stage(0);
        cp_commit();
    }

    float total[2][2][4];
    float d[TERMS][2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                total[mt][nt][i] = 0.0f;
#pragma unroll
                for (int p = 0; p < TERMS; ++p) d[p][mt][nt][i] = 0.0f;
            }
        }
    }

    const int m_base = mw * 32;
    const int n_base = nw * 16;

    for (int st = 0; st < k_stages; ++st) {
        if (st + 1 < k_stages) {
            load_stage(st + 1);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int cur = st & 1;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c0 = ks << 1;
            const int c1 = c0 + 1;
            unsigned b0[2], b1[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = n_base + nt * 8 + gid;
                b0[nt] = *reinterpret_cast<const unsigned*>(&sW[cur][wr][swz64(wr, c0) + (tid << 2)]);
                b1[nt] = *reinterpret_cast<const unsigned*>(&sW[cur][wr][swz64(wr, c1) + (tid << 2)]);
            }
#pragma unroll
            for (int p = 0; p < TERMS; ++p) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r_lo = m_base + mt * 16 + gid;
                    const int r_hi = r_lo + 8;
                    const unsigned a0 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_lo][swz64(r_lo, c0) + (tid << 2)]);
                    const unsigned a1 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_hi][swz64(r_hi, c0) + (tid << 2)]);
                    const unsigned a2 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_lo][swz64(r_lo, c1) + (tid << 2)]);
                    const unsigned a3 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_hi][swz64(r_hi, c1) + (tid << 2)]);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        arena_mma_fp8_m16n8k32(
                            d[p][mt][nt][0], d[p][mt][nt][1], d[p][mt][nt][2], d[p][mt][nt][3],
                            a0, a1, a2, a3, b0[nt], b1[nt]);
                    }
                }
            }
        }
        __syncthreads();

        if (((st + 1) % stages_per_block) == 0) {
            const int b = st / stages_per_block;
            float ws0[2], ws1[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c_lo = n_blk + n_base + nt * 8 + tid * 2;
                const int c_hi = c_lo + 1;
                ws0[nt] = (c_lo < N) ? __ldg(&w_scales[static_cast<size_t>(c_lo) * blocks_per_row + b]) : 0.0f;
                ws1[nt] = (c_hi < N) ? __ldg(&w_scales[static_cast<size_t>(c_hi) * blocks_per_row + b]) : 0.0f;
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r_lo = m_blk + m_base + mt * 16 + gid;
                const int r_hi = r_lo + 8;
                const size_t s_lo = static_cast<size_t>(r_lo) * blocks_per_row + b;
                const size_t s_hi = static_cast<size_t>(r_hi) * blocks_per_row + b;
#pragma unroll
                for (int p = 0; p < TERMS; ++p) {
                    const float as_lo = (r_lo < M) ? __ldg(&as_in[static_cast<size_t>(p) * term_s_stride + s_lo]) : 0.0f;
                    const float as_hi = (r_hi < M) ? __ldg(&as_in[static_cast<size_t>(p) * term_s_stride + s_hi]) : 0.0f;
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        total[mt][nt][0] = fmaf(d[p][mt][nt][0], as_lo * ws0[nt], total[mt][nt][0]);
                        total[mt][nt][1] = fmaf(d[p][mt][nt][1], as_lo * ws1[nt], total[mt][nt][1]);
                        total[mt][nt][2] = fmaf(d[p][mt][nt][2], as_hi * ws0[nt], total[mt][nt][2]);
                        total[mt][nt][3] = fmaf(d[p][mt][nt][3], as_hi * ws1[nt], total[mt][nt][3]);
                        d[p][mt][nt][0] = 0.0f; d[p][mt][nt][1] = 0.0f;
                        d[p][mt][nt][2] = 0.0f; d[p][mt][nt][3] = 0.0f;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m_blk + m_base + mt * 16 + gid;
        const int r_hi = r_lo + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n0 = n_blk + n_base + nt * 8 + tid * 2;
            const int n1 = n0 + 1;
            if (r_lo < M) {
                if (n0 < N) out[static_cast<size_t>(r_lo) * N + n0] = total[mt][nt][0];
                if (n1 < N) out[static_cast<size_t>(r_lo) * N + n1] = total[mt][nt][1];
            }
            if (r_hi < M) {
                if (n0 < N) out[static_cast<size_t>(r_hi) * N + n0] = total[mt][nt][2];
                if (n1 < N) out[static_cast<size_t>(r_hi) * N + n1] = total[mt][nt][3];
            }
        }
    }
}

__global__ void __launch_bounds__(256) fp8_tn_fallback_kernel(
    int M, int N, int K, int block_size,
    const float* __restrict__ a,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ scales,
    float* __restrict__ out
) {
    const int m = static_cast<int>(blockIdx.y);
    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M || n >= N) return;
    const int blocks_per_row = K / block_size;
    const float* a_row = a + static_cast<size_t>(m) * K;
    const uint8_t* w_row = w_fp8 + static_cast<size_t>(n) * K;
    const float* s_row = scales + static_cast<size_t>(n) * blocks_per_row;
    float acc = 0.0f;
    for (int b = lane; b < blocks_per_row; b += 32) {
        const int k0 = b * block_size;
        float sub = 0.0f;
        for (int k = 0; k < block_size; k += 4) {
            const uint32_t w4 = *reinterpret_cast<const uint32_t*>(w_row + k0 + k);
            const float4 a4 = *reinterpret_cast<const float4*>(a_row + k0 + k);
            sub = fmaf(arena_e4m3_decode(static_cast<uint8_t>(w4 & 0xFFu)), a4.x, sub);
            sub = fmaf(arena_e4m3_decode(static_cast<uint8_t>((w4 >> 8) & 0xFFu)), a4.y, sub);
            sub = fmaf(arena_e4m3_decode(static_cast<uint8_t>((w4 >> 16) & 0xFFu)), a4.z, sub);
            sub = fmaf(arena_e4m3_decode(static_cast<uint8_t>((w4 >> 24) & 0xFFu)), a4.w, sub);
        }
        acc = fmaf(sub, s_row[b], acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[static_cast<size_t>(m) * N + n] = acc;
}

uint8_t* g_aq = nullptr;
float* g_as = nullptr;
size_t g_aq_cap = 0;
size_t g_as_cap = 0;

bool ensure_ws(size_t aq_bytes, size_t as_floats) {
    if (aq_bytes > g_aq_cap) {
        if (g_aq) cudaFree(g_aq);
        g_aq = nullptr;
        g_aq_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_aq), aq_bytes) != cudaSuccess) return false;
        g_aq_cap = aq_bytes;
    }
    if (as_floats > g_as_cap) {
        if (g_as) cudaFree(g_as);
        g_as = nullptr;
        g_as_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_as), as_floats * sizeof(float)) != cudaSuccess) return false;
        g_as_cap = as_floats;
    }
    return true;
}

}  // namespace

extern "C" void fp8_gemv_gemm_cuda_launch(
    int M, int N, int K, int block_size,
    const float* a, const uint8_t* w_fp8, const float* scales, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || block_size <= 0) return;
    const size_t blocks_per_row = static_cast<size_t>(K / block_size);
    if ((block_size & 63) == 0 && (K & 63) == 0 && (K % block_size) == 0 && block_size <= 256 &&
        ensure_ws(static_cast<size_t>(ARENA_FP8_TERMS) * M * K,
                  static_cast<size_t>(ARENA_FP8_TERMS) * M * blocks_per_row)) {
        const size_t total_warps = static_cast<size_t>(M) * blocks_per_row;
        const dim3 qgrid(static_cast<unsigned>((total_warps + 7) / 8));
        fp8_warp_quant_act_kernel<ARENA_FP8_TERMS><<<qgrid, 256, 0, stream>>>(
            M, K, block_size, a, g_aq, g_as);
        if (M >= 64) {
            dim3 mgrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
            fp8_tn_tc_bm64n64_cpasync_kernel<ARENA_FP8_TERMS><<<mgrid, 256, 0, stream>>>(
                M, N, K, block_size, g_aq, g_as, w_fp8, scales, out);
        } else {
            dim3 mgrid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 15) / 16));
            fp8_tn_tc_m16n32_cpasync_kernel<ARENA_FP8_TERMS><<<mgrid, 128, 0, stream>>>(
                M, N, K, block_size, g_aq, g_as, w_fp8, scales, out);
        }
        return;
    }
    dim3 block(32, 8);
    dim3 grid((N + 7) / 8, M);
    fp8_tn_fallback_kernel<<<grid, block, 0, stream>>>(M, N, K, block_size, a, w_fp8, scales, out);
}
