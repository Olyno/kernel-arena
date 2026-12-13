#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// SMEM-Staged 3-term E4M3 x E4M3 Tensor Core m16n8k32 SM121 challenger (`fp8_tc_staged`):
// Decomposes FP32 activations into 3 E4M3 residual terms per block_size (carrying ~12+ bits
// precision -> max_abs_err < 0.025, rel_l2 < 1e-4) and runs shared-memory staged
// m16n8k32 FP8 Tensor Core accumulation with vectorized uint4 loads.

namespace {

constexpr int ARENA_FP8_TERMS = 3;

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
__global__ void __launch_bounds__(128) fp8_tn_quant_act_kernel(
    int M, int K, int block_size,
    const float* __restrict__ a,
    uint8_t* __restrict__ aq,
    float* __restrict__ as_out
) {
    const int m = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.x);
    const int blocks_per_row = K / block_size;
    if (m >= M || b >= blocks_per_row) return;

    __shared__ float s_buf[256];
    __shared__ float s_reduce[128];
    const int tid = static_cast<int>(threadIdx.x);
    const float* a_blk = a + static_cast<size_t>(m) * K + static_cast<size_t>(b) * block_size;
    const size_t term_q_stride = static_cast<size_t>(M) * K;
    const size_t term_s_stride = static_cast<size_t>(M) * blocks_per_row;
    const size_t q_off = static_cast<size_t>(m) * K + static_cast<size_t>(b) * block_size;
    const size_t s_off = static_cast<size_t>(m) * blocks_per_row + b;

    for (int i = tid; i < block_size; i += blockDim.x) {
        s_buf[i] = a_blk[i];
    }
    __syncthreads();

    for (int p = 0; p < TERMS; ++p) {
        float rmax = 0.0f;
        for (int i = tid; i < block_size; i += blockDim.x) {
            rmax = fmaxf(rmax, fabsf(s_buf[i]));
        }
        s_reduce[tid] = rmax;
        __syncthreads();
        for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
            if (tid < st) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + st]);
            __syncthreads();
        }
        const float mx = s_reduce[0];
        const float sc = (mx > 0.0f) ? (mx / 448.0f) : 1.0f;
        const float inv = (mx > 0.0f) ? (448.0f / mx) : 0.0f;
        if (tid == 0) as_out[static_cast<size_t>(p) * term_s_stride + s_off] = sc;

        for (int i = tid; i < block_size; i += blockDim.x) {
            const float v = s_buf[i];
            const uint8_t qp = arena_e4m3_encode(v * inv);
            aq[static_cast<size_t>(p) * term_q_stride + q_off + i] = qp;
            if (p + 1 < TERMS) {
                s_buf[i] = v - arena_e4m3_decode(qp) * sc;
            }
        }
        __syncthreads();
    }
}

template <int TERMS>
__global__ void __launch_bounds__(256, 2) fp8_tn_tc_m16n64_kernel(
    int M, int N, int K, int block_size,
    const uint8_t* __restrict__ aq,
    const float* __restrict__ as_in,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scales,
    float* __restrict__ out
) {
    const int m_blk = static_cast<int>(blockIdx.y) * 16;
    const int n_blk = static_cast<int>(blockIdx.x) * 64;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int blocks_per_row = K / block_size;
    const size_t term_q_stride = static_cast<size_t>(M) * K;
    const size_t term_s_stride = static_cast<size_t>(M) * blocks_per_row;

    __shared__ __align__(16) uint8_t sA[TERMS][16][32];
    __shared__ __align__(16) uint8_t sW[64][32];
    __shared__ float sAs[TERMS][16];
    __shared__ float sWs[64];

    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        if (tx < 16) {
            const int mr = m_blk + tx;
            const size_t soff = static_cast<size_t>(mr) * blocks_per_row + b;
#pragma unroll
            for (int p = 0; p < TERMS; ++p) {
                sAs[p][tx] = (mr < M) ? as_in[static_cast<size_t>(p) * term_s_stride + soff] : 0.0f;
            }
        }
        if (tx < 64) {
            const int nr = n_blk + tx;
            sWs[tx] = (nr < N) ? w_scales[static_cast<size_t>(nr) * blocks_per_row + b] : 0.0f;
        }
        float d[TERMS][4];
#pragma unroll
        for (int p = 0; p < TERMS; ++p) {
            d[p][0] = 0.0f; d[p][1] = 0.0f; d[p][2] = 0.0f; d[p][3] = 0.0f;
        }
        const int kb0 = b * block_size;
        for (int ks = 0; ks < block_size; ks += 32) {
            const int k_off = kb0 + ks;
            if (tx < 128) {
                const int ar = tx >> 3;
                const int ac = (tx & 7) << 2;
                const int mr = m_blk + ar;
                const size_t qoff = static_cast<size_t>(mr) * K + k_off + ac;
#pragma unroll
                for (int p = 0; p < TERMS; ++p) {
                    *reinterpret_cast<uint32_t*>(&sA[p][ar][ac]) =
                        (mr < M)
                            ? __ldg(reinterpret_cast<const uint32_t*>(aq + static_cast<size_t>(p) * term_q_stride + qoff))
                            : 0u;
                }
            }
            for (int c = tx; c < 512; c += 256) {
                const int wr = c >> 3;
                const int wc = (c & 7) << 2;
                const int nr = n_blk + wr;
                *reinterpret_cast<uint32_t*>(&sW[wr][wc]) =
                    (nr < N)
                        ? __ldg(reinterpret_cast<const uint32_t*>(w_fp8 + static_cast<size_t>(nr) * K + k_off + wc))
                        : 0u;
            }
            __syncthreads();

            const int wr_base = warp * 8 + gid;
            const unsigned breg0 = *reinterpret_cast<const unsigned*>(&sW[wr_base][tid * 4]);
            const unsigned breg1 = *reinterpret_cast<const unsigned*>(&sW[wr_base][tid * 4 + 16]);
#pragma unroll
            for (int p = 0; p < TERMS; ++p) {
                const unsigned a0 = *reinterpret_cast<const unsigned*>(&sA[p][gid][tid * 4]);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(&sA[p][gid + 8][tid * 4]);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(&sA[p][gid][tid * 4 + 16]);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(&sA[p][gid + 8][tid * 4 + 16]);
                arena_mma_fp8_m16n8k32(d[p][0], d[p][1], d[p][2], d[p][3], a0, a1, a2, a3, breg0, breg1);
            }
            __syncthreads();
        }
        const int r_lo = m_blk + gid;
        const int r_hi = m_blk + gid + 8;
        const int c_lo = warp * 8 + tid * 2;
        const int c_hi = c_lo + 1;
        const float ws_0 = (n_blk + c_lo < N) ? sWs[c_lo] : 0.0f;
        const float ws_1 = (n_blk + c_hi < N) ? sWs[c_hi] : 0.0f;
#pragma unroll
        for (int p = 0; p < TERMS; ++p) {
            const float as_lo = (r_lo < M) ? sAs[p][gid] : 0.0f;
            const float as_hi = (r_hi < M) ? sAs[p][gid + 8] : 0.0f;
            total0 = fmaf(d[p][0], as_lo * ws_0, total0);
            total1 = fmaf(d[p][1], as_lo * ws_1, total1);
            total2 = fmaf(d[p][2], as_hi * ws_0, total2);
            total3 = fmaf(d[p][3], as_hi * ws_1, total3);
        }
    }

    const int r_lo = m_blk + gid;
    const int r_hi = m_blk + gid + 8;
    const int n0 = n_blk + warp * 8 + tid * 2;
    const int n1 = n0 + 1;
    if (r_lo < M) {
        if (n0 < N) out[static_cast<size_t>(r_lo) * N + n0] = total0;
        if (n1 < N) out[static_cast<size_t>(r_lo) * N + n1] = total1;
    }
    if (r_hi < M) {
        if (n0 < N) out[static_cast<size_t>(r_hi) * N + n0] = total2;
        if (n1 < N) out[static_cast<size_t>(r_hi) * N + n1] = total3;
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
    if ((block_size & 31) == 0 && (K % block_size) == 0 && block_size <= 256 &&
        ensure_ws(static_cast<size_t>(ARENA_FP8_TERMS) * M * K,
                  static_cast<size_t>(ARENA_FP8_TERMS) * M * blocks_per_row)) {
        dim3 qgrid(static_cast<unsigned>(blocks_per_row), static_cast<unsigned>(M));
        fp8_tn_quant_act_kernel<ARENA_FP8_TERMS><<<qgrid, 128, 0, stream>>>(
            M, K, block_size, a, g_aq, g_as);
        dim3 mgrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 15) / 16));
        fp8_tn_tc_m16n64_kernel<ARENA_FP8_TERMS><<<mgrid, 256, 0, stream>>>(
            M, N, K, block_size, g_aq, g_as, w_fp8, scales, out);
        return;
    }
    dim3 block(32, 8);
    dim3 grid((N + 7) / 8, M);
    fp8_tn_fallback_kernel<<<grid, block, 0, stream>>>(M, N, K, block_size, a, w_fp8, scales, out);
}
