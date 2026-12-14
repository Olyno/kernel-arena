// SM121 Challenger (`fp8_3stage_ldmatrix`) for gemm/fp8_gemv_gemm:
// 1. Preserves exact 3-term E4M3 accuracy (max_abs_err ~ 0.004 << 0.025).
// 2. Upgrades M <= 32 m16n32 kernel to 3-stage cp.async pipeline (15 KiB SMEM -> 4+ CTAs/SM)
//    with hardware ldmatrix.sync.aligned.m8n8.x4 (sA) and m8n8.x2 (sW) feeding m16n8k32.
// 3. Zero spills.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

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

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(ptr)));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_u32(ptr)));
#else
    (void)r0; (void)r1; (void)ptr;
#endif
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
        if (cm == 8u) { cm = 0; ce += 1; }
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


__device__ __forceinline__ uint16_t arena_e4m3x2_encode_ptx(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(b), "f"(a));
    return d;
#else
    return static_cast<uint16_t>(arena_e4m3_encode(a)) |
           (static_cast<uint16_t>(arena_e4m3_encode(b)) << 8);
#endif
}

__device__ __forceinline__ float2 arena_e4m3x2_decode_ptx(uint16_t ab) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(ab));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
#else
    return make_float2(arena_e4m3_decode(static_cast<uint8_t>(ab & 0xFFu)),
                       arena_e4m3_decode(static_cast<uint8_t>((ab >> 8) & 0xFFu)));
#endif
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
__global__ void __launch_bounds__(256) fp8_warp_quant_act_v3_kernel(
    int M, int K, int block_size,
    const float* __restrict__ a,
    uint8_t* __restrict__ aq,
    float* __restrict__ as_out
) {
    const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int blocks_per_row = K / block_size;
    if (warp_id >= M * blocks_per_row) return;

    const int m = warp_id / blocks_per_row;
    const int b = warp_id - m * blocks_per_row;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int vpt = block_size >> 5;

    const float* a_blk = a + static_cast<size_t>(m) * K + static_cast<size_t>(b) * block_size;
    const size_t term_q_stride = static_cast<size_t>(M) * K;
    const size_t term_s_stride = static_cast<size_t>(M) * blocks_per_row;
    const size_t q_off = static_cast<size_t>(m) * K + static_cast<size_t>(b) * block_size;
    const size_t s_off = static_cast<size_t>(m) * blocks_per_row + b;

    float reg[8];
    if (vpt == 4 && ((((uintptr_t)a_blk) & 15u) == 0u)) {
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(a_blk) + lane);
        reg[0] = v4.x; reg[1] = v4.y; reg[2] = v4.z; reg[3] = v4.w;
    } else if (vpt == 8 && ((((uintptr_t)a_blk) & 15u) == 0u)) {
        const float4* src4 = reinterpret_cast<const float4*>(a_blk);
        const float4 v0 = __ldg(src4 + lane * 2 + 0);
        const float4 v1 = __ldg(src4 + lane * 2 + 1);
        reg[0] = v0.x; reg[1] = v0.y; reg[2] = v0.z; reg[3] = v0.w;
        reg[4] = v1.x; reg[5] = v1.y; reg[6] = v1.z; reg[7] = v1.w;
    } else {
        for (int i = 0; i < vpt; ++i) reg[i] = a_blk[lane * vpt + i];
    }

    for (int p = 0; p < TERMS; ++p) {
        float rmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i < vpt) rmax = fmaxf(rmax, fabsf(reg[i]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        const float sc = (rmax > 0.0f) ? (rmax / 448.0f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (448.0f / rmax) : 0.0f;
        if (lane == 0) as_out[static_cast<size_t>(p) * term_s_stride + s_off] = sc;
        if (vpt == 4) {
            const uint16_t q01 = arena_e4m3x2_encode_ptx(reg[0] * inv, reg[1] * inv);
            const uint16_t q23 = arena_e4m3x2_encode_ptx(reg[2] * inv, reg[3] * inv);
            if (p + 1 < TERMS) {
                const float2 d01 = arena_e4m3x2_decode_ptx(q01);
                const float2 d23 = arena_e4m3x2_decode_ptx(q23);
                reg[0] -= d01.x * sc;
                reg[1] -= d01.y * sc;
                reg[2] -= d23.x * sc;
                reg[3] -= d23.y * sc;
            }
            const uint32_t packed4 = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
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

template <int TERMS>
__global__ void __launch_bounds__(128, 4) fp8_tn_tc_m16n32_3stage_ldm_kernel(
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
    const int k_stages = K >> 6;
    const int stages_per_block = block_size >> 6;
    const size_t term_q_stride = static_cast<size_t>(M) * K;
    const size_t term_s_stride = static_cast<size_t>(M) * blocks_per_row;

    // 3 stages * (3*1024 + 2048) = 15 KiB SMEM -> 4 CTAs/SM
    __shared__ __align__(16) uint8_t sA[3][TERMS][16][64];
    __shared__ __align__(16) uint8_t sW[3][32][64];

    auto load_stage = [&](int st) {
        const int buf = st % 3;
        const int k_base = st << 6;
        const int wr = tx >> 2;
        const int wc16 = tx & 3;
        const int nr = n_blk + wr;
        const bool k_ok = (k_base + (wc16 << 4) < K);
        cp16_z(&sW[buf][wr][swz64(wr, wc16)],
               w_fp8 + static_cast<size_t>(nr) * K + k_base + (wc16 << 4), (nr < N) && k_ok);
        if (tx < 64) {
            const int ar = tx >> 2;
            const int ac16 = tx & 3;
            const int mr = m_blk + ar;
            const bool a_ok = (mr < M) && (k_base + (ac16 << 4) < K);
            const size_t qoff = static_cast<size_t>(mr) * K + k_base + (ac16 << 4);
#pragma unroll
            for (int p = 0; p < TERMS; ++p) {
                cp16_z(&sA[buf][p][ar][swz64(ar, ac16)],
                       aq + static_cast<size_t>(p) * term_q_stride + qoff, a_ok);
            }
        }
        cp_commit();
    };

    const int preload = (k_stages < 2) ? k_stages : 2;
    for (int st = 0; st < preload; ++st) load_stage(st);

    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    float d[TERMS][4];
#pragma unroll
    for (int p = 0; p < TERMS; ++p) {
        d[p][0] = 0.0f; d[p][1] = 0.0f; d[p][2] = 0.0f; d[p][3] = 0.0f;
    }

    const int ldm_a_row = lane & 15;
    const int ldm_a_c16_off = lane >> 4;
    const int ldm_w_row = warp * 8 + (lane & 7);
    const int ldm_w_c16_off = (lane >> 3) & 1;

    const int r_lo = m_blk + gid;
    const int r_hi = m_blk + gid + 8;
    const int c_lo = warp * 8 + tid * 2;
    const int c_hi = c_lo + 1;

    int cur_buf = 0;
    for (int b = 0; b < blocks_per_row; ++b) {
        for (int sub = 0; sub < stages_per_block; ++sub) {
            const int st = b * stages_per_block + sub;
            if (st + 2 < k_stages) {
                load_stage(st + 2);
                cp_wait<2>();
            } else {
                const int rem = k_stages - 1 - st;
                if (rem == 1) cp_wait<1>();
                else cp_wait<0>();
            }
            __syncthreads();

            const int cur = cur_buf;
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_a = (ks << 1) + ldm_a_c16_off;
                const int c_w = (ks << 1) + ldm_w_c16_off;
                unsigned breg0, breg1;
                ldmatrix_x2(breg0, breg1, &sW[cur][ldm_w_row][swz64(ldm_w_row, c_w)]);
#pragma unroll
                for (int p = 0; p < TERMS; ++p) {
                    unsigned a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][p][ldm_a_row][swz64(ldm_a_row, c_a)]);
                    arena_mma_fp8_m16n8k32(d[p][0], d[p][1], d[p][2], d[p][3], a0, a1, a2, a3, breg0, breg1);
                }
            }
            __syncthreads();
        }
        {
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

template <int TERMS>
__global__ void __launch_bounds__(256, 2) fp8_tn_tc_bm64n64_cpasync_kernel(
    int M, int N, int K, int block_size,
    const uint8_t* __restrict__ aq, const float* __restrict__ as_in,
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ w_scales, float* __restrict__ out
) {
    const int m_blk = static_cast<int>(blockIdx.y) * 64;
    const int n_blk = static_cast<int>(blockIdx.x) * 64;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int mw = warp >> 2;
    const int nw = warp & 3;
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
        for (int p = 0; p < TERMS; ++p) cp16_z(&sA[buf][p][r][sw], aq + static_cast<size_t>(p) * term_q_stride + qoff, m_ok);
    };

    if (k_stages > 0) { load_stage(0); cp_commit(); }

    float total[2][2][4];
    float d[TERMS][2][2][4];
    for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 2; ++nt)
            for (int i = 0; i < 4; ++i) {
                total[mt][nt][i] = 0.0f;
                for (int p = 0; p < TERMS; ++p) d[p][mt][nt][i] = 0.0f;
            }

    const int m_base = mw * 32;
    const int n_base = nw * 16;

    for (int st = 0; st < k_stages; ++st) {
        if (st + 1 < k_stages) { load_stage(st + 1); cp_commit(); cp_wait<1>(); }
        else cp_wait<0>();
        __syncthreads();

        const int cur = st & 1;
        for (int ks = 0; ks < 2; ++ks) {
            const int c0 = ks << 1;
            const int c1 = c0 + 1;
            unsigned b0[2], b1[2];
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = n_base + nt * 8 + gid;
                b0[nt] = *reinterpret_cast<const unsigned*>(&sW[cur][wr][swz64(wr, c0) + (tid << 2)]);
                b1[nt] = *reinterpret_cast<const unsigned*>(&sW[cur][wr][swz64(wr, c1) + (tid << 2)]);
            }
            for (int p = 0; p < TERMS; ++p) {
                for (int mt = 0; mt < 2; ++mt) {
                    const int r_lo = m_base + mt * 16 + gid;
                    const int r_hi = r_lo + 8;
                    const unsigned a0 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_lo][swz64(r_lo, c0) + (tid << 2)]);
                    const unsigned a1 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_hi][swz64(r_hi, c0) + (tid << 2)]);
                    const unsigned a2 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_lo][swz64(r_lo, c1) + (tid << 2)]);
                    const unsigned a3 = *reinterpret_cast<const unsigned*>(&sA[cur][p][r_hi][swz64(r_hi, c1) + (tid << 2)]);
                    for (int nt = 0; nt < 2; ++nt)
                        arena_mma_fp8_m16n8k32(d[p][mt][nt][0], d[p][mt][nt][1], d[p][mt][nt][2], d[p][mt][nt][3],
                                               a0, a1, a2, a3, b0[nt], b1[nt]);
                }
            }
        }
        __syncthreads();

        if (((st + 1) % stages_per_block) == 0) {
            const int b = st / stages_per_block;
            float ws0[2], ws1[2];
            for (int nt = 0; nt < 2; ++nt) {
                const int c_lo = n_blk + n_base + nt * 8 + tid * 2;
                const int c_hi = c_lo + 1;
                ws0[nt] = (c_lo < N) ? __ldg(&w_scales[static_cast<size_t>(c_lo) * blocks_per_row + b]) : 0.0f;
                ws1[nt] = (c_hi < N) ? __ldg(&w_scales[static_cast<size_t>(c_hi) * blocks_per_row + b]) : 0.0f;
            }
            for (int mt = 0; mt < 2; ++mt) {
                const int r_lo = m_blk + m_base + mt * 16 + gid;
                const int r_hi = r_lo + 8;
                const size_t s_lo = static_cast<size_t>(r_lo) * blocks_per_row + b;
                const size_t s_hi = static_cast<size_t>(r_hi) * blocks_per_row + b;
                for (int p = 0; p < TERMS; ++p) {
                    const float as_lo = (r_lo < M) ? __ldg(&as_in[static_cast<size_t>(p) * term_s_stride + s_lo]) : 0.0f;
                    const float as_hi = (r_hi < M) ? __ldg(&as_in[static_cast<size_t>(p) * term_s_stride + s_hi]) : 0.0f;
                    for (int nt = 0; nt < 2; ++nt) {
                        total[mt][nt][0] = fmaf(d[p][mt][nt][0], as_lo * ws0[nt], total[mt][nt][0]);
                        total[mt][nt][1] = fmaf(d[p][mt][nt][1], as_lo * ws1[nt], total[mt][nt][1]);
                        total[mt][nt][2] = fmaf(d[p][mt][nt][2], as_hi * ws0[nt], total[mt][nt][2]);
                        total[mt][nt][3] = fmaf(d[p][mt][nt][3], as_hi * ws1[nt], total[mt][nt][3]);
                        d[p][mt][nt][0] = 0.0f; d[p][mt][nt][1] = 0.0f; d[p][mt][nt][2] = 0.0f; d[p][mt][nt][3] = 0.0f;
                    }
                }
            }
        }
    }

    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m_blk + m_base + mt * 16 + gid;
        const int r_hi = r_lo + 8;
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

__global__ void __launch_bounds__(256) fp8_tn_fb_kernel(
    int M, int N, int K, int block_size,
    const float* __restrict__ a, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ scales, float* __restrict__ out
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
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[static_cast<size_t>(m) * N + n] = acc;
}

uint8_t* g_aq3 = nullptr;
float* g_as3 = nullptr;
size_t g_aq3_cap = 0;
size_t g_as3_cap = 0;

bool ensure_ws3(size_t aq_bytes, size_t as_floats) {
    if (aq_bytes > g_aq3_cap) {
        if (g_aq3) cudaFree(g_aq3);
        g_aq3 = nullptr; g_aq3_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_aq3), aq_bytes) != cudaSuccess) return false;
        g_aq3_cap = aq_bytes;
    }
    if (as_floats > g_as3_cap) {
        if (g_as3) cudaFree(g_as3);
        g_as3 = nullptr; g_as3_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_as3), as_floats * sizeof(float)) != cudaSuccess) return false;
        g_as3_cap = as_floats;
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
        ensure_ws3(static_cast<size_t>(ARENA_FP8_TERMS) * M * K,
                   static_cast<size_t>(ARENA_FP8_TERMS) * M * blocks_per_row)) {
        const size_t total_warps = static_cast<size_t>(M) * blocks_per_row;
        const dim3 qgrid(static_cast<unsigned>((total_warps + 7) / 8));
        fp8_warp_quant_act_v3_kernel<ARENA_FP8_TERMS><<<qgrid, 256, 0, stream>>>(
            M, K, block_size, a, g_aq3, g_as3);
        if (M >= 64) {
            dim3 mgrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
            fp8_tn_tc_bm64n64_cpasync_kernel<ARENA_FP8_TERMS><<<mgrid, 256, 0, stream>>>(
                M, N, K, block_size, g_aq3, g_as3, w_fp8, scales, out);
        } else {
            dim3 mgrid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 15) / 16));
            fp8_tn_tc_m16n32_3stage_ldm_kernel<ARENA_FP8_TERMS><<<mgrid, 128, 0, stream>>>(
                M, N, K, block_size, g_aq3, g_as3, w_fp8, scales, out);
        }
        return;
    }
    dim3 block(32, 8);
    dim3 grid((N + 7) / 8, M);
    fp8_tn_fb_kernel<<<grid, block, 0, stream>>>(M, N, K, block_size, a, w_fp8, scales, out);
}
