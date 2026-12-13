#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// SM121 BF16 Challenger (`bf16_tc_ldmatrix`):
// 1. M <= 8: Batched BF16 GEMV reusing __ldcs streaming weight loads across M inputs with 2x ILP.
// 2. M >= 16: BM=128, BN=64, BK=32 BF16 Tensor Core GEMM (ldmatrix.sync.aligned.m8n8.x4.shared.b16
//    + mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, padded conflict-free SMEM, 0 spills).

namespace {

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

template <int M_BATCH>
__global__ void __launch_bounds__(128) bf16_gemv_batch_ilp_kernel(
    const float* __restrict__ w,
    const float* __restrict__ a,
    float* __restrict__ y,
    int N,
    int K
) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int row = static_cast<int>(blockIdx.x) * warps + static_cast<int>(threadIdx.x >> 5);
    if (row >= N) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const float* wr = w + static_cast<size_t>(row) * K;

    float acc[M_BATCH];
#pragma unroll
    for (int t = 0; t < M_BATCH; ++t) acc[t] = 0.0f;

    int base = lane * 4;
    for (; base + 384 < K; base += 512) {
        const float4 wv0 = __ldcs(reinterpret_cast<const float4*>(wr + base));
        const float4 wv1 = __ldcs(reinterpret_cast<const float4*>(wr + base + 128));
        const float4 wv2 = __ldcs(reinterpret_cast<const float4*>(wr + base + 256));
        const float4 wv3 = __ldcs(reinterpret_cast<const float4*>(wr + base + 384));
#pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            const float* ar = a + static_cast<size_t>(t) * K;
            const float4 xv0 = __ldg(reinterpret_cast<const float4*>(ar + base));
            const float4 xv1 = __ldg(reinterpret_cast<const float4*>(ar + base + 128));
            const float4 xv2 = __ldg(reinterpret_cast<const float4*>(ar + base + 256));
            const float4 xv3 = __ldg(reinterpret_cast<const float4*>(ar + base + 384));
            acc[t] = fmaf(wv0.x, xv0.x, acc[t]);
            acc[t] = fmaf(wv0.y, xv0.y, acc[t]);
            acc[t] = fmaf(wv0.z, xv0.z, acc[t]);
            acc[t] = fmaf(wv0.w, xv0.w, acc[t]);
            acc[t] = fmaf(wv1.x, xv1.x, acc[t]);
            acc[t] = fmaf(wv1.y, xv1.y, acc[t]);
            acc[t] = fmaf(wv1.z, xv1.z, acc[t]);
            acc[t] = fmaf(wv1.w, xv1.w, acc[t]);
            acc[t] = fmaf(wv2.x, xv2.x, acc[t]);
            acc[t] = fmaf(wv2.y, xv2.y, acc[t]);
            acc[t] = fmaf(wv2.z, xv2.z, acc[t]);
            acc[t] = fmaf(wv2.w, xv2.w, acc[t]);
            acc[t] = fmaf(wv3.x, xv3.x, acc[t]);
            acc[t] = fmaf(wv3.y, xv3.y, acc[t]);
            acc[t] = fmaf(wv3.z, xv3.z, acc[t]);
            acc[t] = fmaf(wv3.w, xv3.w, acc[t]);
        }
    }
    for (; base < K; base += 128) {
        const float4 wv = __ldcs(reinterpret_cast<const float4*>(wr + base));
#pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(t) * K + base));
            acc[t] = fmaf(wv.x, xv.x, acc[t]);
            acc[t] = fmaf(wv.y, xv.y, acc[t]);
            acc[t] = fmaf(wv.z, xv.z, acc[t]);
            acc[t] = fmaf(wv.w, xv.w, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < M_BATCH; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[static_cast<size_t>(t) * N + row] = v;
    }
}

// BM=128, BN=64, BK=32 BF16 Tensor Core GEMM (256 threads = 4x2 warps, ldmatrix.x4 for A,
// bank-conflict-free stride-40 b16 SMEM, <= 30 KiB SMEM -> 2 CTAs/SM occupancy).
__global__ void __launch_bounds__(256, 2) bf16_gemm_bm128n64_ldmatrix_kernel(
    int M, int N, int K,
    const float* __restrict__ a,
    const float* __restrict__ w,
    float* __restrict__ out
) {
    __shared__ __align__(16) __nv_bfloat16 sA[128][40];
    __shared__ __align__(16) __nv_bfloat16 sW[64][40];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int mw = warp >> 1;  // 0..3 -> 32 M rows/warp (2 tiles of 16)
    const int nw = warp & 1;   // 0..1 -> 32 N cols/warp (4 tiles of 8)
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int m_blk = static_cast<int>(blockIdx.y) * 128;
    const int n_blk = static_cast<int>(blockIdx.x) * 64;
    const int m_base = m_blk + mw * 32;
    const int n_base = n_blk + nw * 32;
    const bool active = (m_base < M && n_base < N);
    const int nst = (K + 31) >> 5;

    auto pack_bf16x4 = [](float4 f) -> uint2 {
        const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f.x, f.y));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f.z, f.w));
        uint2 u;
        u.x = *reinterpret_cast<const unsigned*>(&b0);
        u.y = *reinterpret_cast<const unsigned*>(&b1);
        return u;
    };

    auto stage_to_smem = [&](int st) {
        const int k_base = st * 32;
        // sA: 128 rows x 32 cols = 1024 float4 -> 4 iterations of 256 threads
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = tx + c * 256;
            const int ar = idx >> 3;         // 0..127
            const int aq = (idx & 7) << 2;   // 0, 4, ..., 28
            const int mr = m_blk + ar;
            const int kc = k_base + aq;
            uint2 u = make_uint2(0u, 0u);
            if (mr < M && kc + 3 < K) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(mr) * K + kc));
                u = pack_bf16x4(fv);
            }
            *reinterpret_cast<uint2*>(&sA[ar][aq]) = u;
        }
        // sW: 64 rows x 32 cols = 512 float4 -> 2 iterations of 256 threads
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = tx + c * 256;
            const int wr = idx >> 3;         // 0..63
            const int wq = (idx & 7) << 2;   // 0, 4, ..., 28
            const int nr = n_blk + wr;
            const int kc = k_base + wq;
            uint2 u = make_uint2(0u, 0u);
            if (nr < N && kc + 3 < K) {
                const float4 fv = __ldcs(reinterpret_cast<const float4*>(w + static_cast<size_t>(nr) * K + kc));
                u = pack_bf16x4(fv);
            }
            *reinterpret_cast<uint2*>(&sW[wr][wq]) = u;
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[mt][t][0] = 0.0f; acc[mt][t][1] = 0.0f;
            acc[mt][t][2] = 0.0f; acc[mt][t][3] = 0.0f;
        }
    }

    const int ld_r = lane & 7;
    const int ld_tile = lane >> 3;  // 0: (r 0..7, k0), 1: (r 8..15, k0), 2: (r 0..7, k0+8), 3: (r 8..15, k0+8)
    const int ld_r_off = (ld_tile & 1) << 3;
    const int ld_k_off = (ld_tile >> 1) << 3;

    for (int st = 0; st < nst; ++st) {
        stage_to_smem(st);
        __syncthreads();
        if (active) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k_off = sub << 4;
                unsigned b0[4], b1[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int nl = nw * 32 + t * 8 + gid;
                    const __nv_bfloat16* ws = &sW[nl][k_off + tid * 2];
                    b0[t] = *reinterpret_cast<const unsigned*>(ws);
                    b1[t] = *reinterpret_cast<const unsigned*>(ws + 8);
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    unsigned a0, a1, a2, a3;
                    const int mr = mw * 32 + mt * 16 + ld_r_off + ld_r;
                    ldmatrix_x4(a0, a1, a2, a3, &sA[mr][k_off + ld_k_off]);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        mma_bf16_m16n8k16(
                            acc[mt][t][0], acc[mt][t][1], acc[mt][t][2], acc[mt][t][3],
                            a0, a1, a2, a3, b0[t], b1[t]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = m_base + mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int n0 = n_base + t * 8 + tid * 2;
            const int n1 = n0 + 1;
            if (r0 < M) {
                if (n0 < N) out[static_cast<size_t>(r0) * N + n0] = acc[mt][t][0];
                if (n1 < N) out[static_cast<size_t>(r0) * N + n1] = acc[mt][t][1];
            }
            if (r1 < M) {
                if (n0 < N) out[static_cast<size_t>(r1) * N + n0] = acc[mt][t][2];
                if (n1 < N) out[static_cast<size_t>(r1) * N + n1] = acc[mt][t][3];
            }
        }
    }
}

}  // namespace

extern "C" void bf16_gemv_gemm_cuda_launch(
    int M, int N, int K,
    const float* a, const float* w, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M >= 16 && (K & 3) == 0) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 127) / 128));
        bf16_gemm_bm128n64_ldmatrix_kernel<<<grid, 256, 0, stream>>>(M, N, K, a, w, out);
        return;
    }
    const int warps = 4;
    const int blocks = (N + warps - 1) / warps;
    if (M == 4) {
        bf16_gemv_batch_ilp_kernel<4><<<blocks, warps * 32, 0, stream>>>(w, a, out, N, K);
    } else if (M == 8) {
        bf16_gemv_batch_ilp_kernel<8><<<blocks, warps * 32, 0, stream>>>(w, a, out, N, K);
    } else {
        for (int m = 0; m < M; ++m) {
            bf16_gemv_batch_ilp_kernel<1><<<blocks, warps * 32, 0, stream>>>(w, a + static_cast<size_t>(m) * K, out + static_cast<size_t>(m) * N, N, K);
        }
    }
}
