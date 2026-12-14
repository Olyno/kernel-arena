// SM121 Challenger (`nvfp4_bm64_bn64`) for gemm/nvfp4_gemm:
// Doubles M-tile from BM=32 -> BM=64 (BN=64, BK=64) so M=64 finishes in 1 M-wave
// (2x fewer DRAM reads of b_packed & b_scales -> ~12.6 MB vs ~25.2 MB), using 26 KiB
// double-buffered cp.async SMEM (>=2 CTAs/SM), cvt.rn.f16x2.e2m1x2 nibble decode, and 0 spills.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

struct Nvfp4Bm64Smem {
    __align__(16) __half sA[2][64][72];       // 18,432 B
    __align__(16) uint8_t sB[2][64][48];     // 6,144 B
    __align__(16) float sSB[2][64][4];       // 2,048 B
};
static_assert(sizeof(Nvfp4Bm64Smem) <= 32u * 1024u,
              "Nvfp4Bm64Smem exceeds 32 KiB SMEM limit");

__device__ __forceinline__ void nv4_pf_l2(const void* src_glob, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src_glob), "r"(bytes)
                 : "memory");
#else
    (void)src_glob;
    (void)bytes;
#endif
}

__device__ __forceinline__ void nv4_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                     "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                 "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void nv4_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void nv4_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ float nv4_e2m1_decode(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ unsigned nv4_e2m1x2_to_f16x2_bits(unsigned low8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
    unsigned raw = 0u;
    asm("{ .reg .b8 s; cvt.u8.u32 s, %1; cvt.rn.f16x2.e2m1x2 %0, s; }"
        : "=r"(raw)
        : "r"(low8));
    return raw;
#else
    const __half2 h2 = __floats2half2_rn(nv4_e2m1_decode(static_cast<uint8_t>(low8 & 0xFu)),
                                         nv4_e2m1_decode(static_cast<uint8_t>((low8 >> 4) & 0xFu)));
    return *reinterpret_cast<const unsigned*>(&h2);
#endif
}

__device__ __forceinline__ void nv4_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__global__ void __launch_bounds__(256, 2)
nvfp4_bm64_bn64_gemm_kernel(
    int M, int N, int K,
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_packed,
    const float* __restrict__ b_scales,
    float* __restrict__ out
) {
    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int tid = lane & 3;
    const int gid = lane >> 2;
    const int wt = warp >> 2;   // 0..1 -> 32 M rows/warp (mt=0..1)
    const int wf = warp & 3;    // 0..3 -> 16 N cols/warp (ni=0..1)
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    const size_t half_k = static_cast<size_t>(K >> 1);
    const int groups = K >> 4;
    const int nst = K >> 6;

    __shared__ Nvfp4Bm64Smem smem;

    if (tx < 64 && (n_base + tx) < N && half_k >= 32u) {
        const uint32_t pf_b = static_cast<uint32_t>(half_k < 256u ? half_k : 256u) & ~15u;
        if (pf_b >= 16u) {
            nv4_pf_l2(b_packed + static_cast<size_t>(n_base + tx) * half_k, pf_b);
        }
    }

    auto load_stage = [&](int st) {
        const int buf = st & 1;
        const size_t kbyte = static_cast<size_t>(st) * 32u;
        const int g0 = st * 4;

        if (tx < 128) {
            const int r = tx >> 1;
            const int q = tx & 1;
            const int gr = n_base + r;
            if (gr < N) {
                nv4_cp16(&smem.sB[buf][r][q * 16],
                         b_packed + static_cast<size_t>(gr) * half_k + kbyte + static_cast<size_t>(q) * 16u);
            } else {
                *reinterpret_cast<uint4*>(&smem.sB[buf][r][q * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tx >= 128 && tx < 192) {
            const int r = tx - 128;
            const int gr = n_base + r;
            if (gr < N) {
                nv4_cp16(&smem.sSB[buf][r][0],
                         b_scales + static_cast<size_t>(gr) * groups + g0);
            } else {
                *reinterpret_cast<uint4*>(&smem.sSB[buf][r][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const int k_elem = st * 64;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int c = tx + pass * 256;
            const int ar = c >> 4;          // 0..63
            const int aq = (c & 15) * 4;
            const int tok = m_base + ar;
            uint2 h2_pair = make_uint2(0u, 0u);
            if (tok < M) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(
                    a + static_cast<size_t>(tok) * K + k_elem + aq));
                const __half2 h01 = __floats2half2_rn(fv.x, fv.y);
                const __half2 h23 = __floats2half2_rn(fv.z, fv.w);
                h2_pair.x = *reinterpret_cast<const unsigned*>(&h01);
                h2_pair.y = *reinterpret_cast<const unsigned*>(&h23);
            }
            *reinterpret_cast<uint2*>(&smem.sA[buf][ar][aq]) = h2_pair;
        }
    };

    if (nst > 0) {
        load_stage(0);
        nv4_cp_commit();
    }

    float acc[2][2][4] = {};
    const int m0 = wt * 32;

    for (int st = 0; st < nst; ++st) {
        if (st + 1 < nst) {
            load_stage(st + 1);
            nv4_cp_commit();
            nv4_cp_wait<1>();
        } else {
            nv4_cp_wait<0>();
        }
        __syncthreads();

        const int cur = st & 1;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k_off = sub * 16;
            unsigned a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const __half* arow0 = &smem.sA[cur][m0 + mt * 16 + gid][k_off + tid * 2];
                const __half* arow1 = &smem.sA[cur][m0 + mt * 16 + gid + 8][k_off + tid * 2];
                a0[mt] = *reinterpret_cast<const unsigned*>(arow0);
                a1[mt] = *reinterpret_cast<const unsigned*>(arow1);
                a2[mt] = *reinterpret_cast<const unsigned*>(arow0 + 8);
                a3[mt] = *reinterpret_cast<const unsigned*>(arow1 + 8);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int n_loc = wf * 16 + ni * 8 + gid;
                const unsigned b0 = nv4_e2m1x2_to_f16x2_bits(smem.sB[cur][n_loc][sub * 8 + tid]);
                const unsigned b1 = nv4_e2m1x2_to_f16x2_bits(smem.sB[cur][n_loc][sub * 8 + 4 + tid]);
                const float sc_mine = smem.sSB[cur][n_loc][sub];
                const float sc0 = __shfl_sync(0xffffffffu, sc_mine, tid * 8 + tid);
                const float sc1 = __shfl_sync(0xffffffffu, sc_mine, tid * 8 + 4 + tid);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    nv4_mma_m16n8k16_f16(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    acc[mt][ni][0] = fmaf(d0, sc0, acc[mt][ni][0]);
                    acc[mt][ni][1] = fmaf(d1, sc1, acc[mt][ni][1]);
                    acc[mt][ni][2] = fmaf(d2, sc0, acc[mt][ni][2]);
                    acc[mt][ni][3] = fmaf(d3, sc1, acc[mt][ni][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = m_base + m0 + mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + wf * 16 + ni * 8 + tid * 2;
            if (r0 < M) {
                if (c0 < N) out[static_cast<size_t>(r0) * N + c0] = acc[mt][ni][0];
                if (c0 + 1 < N) out[static_cast<size_t>(r0) * N + c0 + 1] = acc[mt][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) out[static_cast<size_t>(r1) * N + c0] = acc[mt][ni][2];
                if (c0 + 1 < N) out[static_cast<size_t>(r1) * N + c0 + 1] = acc[mt][ni][3];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
hyper_down_m32_generic_kernel(
    int M, int N, int K, int group_size,
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_packed,
    const float* __restrict__ b_scales,
    float* __restrict__ out
) {
    const int row = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
    if (row >= M || col >= N) return;

    const int half_k = K >> 1;
    const int groups = K / group_size;
    const float* a_row = a + static_cast<size_t>(row) * K;
    const uint8_t* b_row = b_packed + static_cast<size_t>(col) * half_k;
    const float* s_row = b_scales + static_cast<size_t>(col) * groups;

    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int k0 = g * group_size;
        float sub = 0.0f;
        for (int p = 0; p < (group_size >> 1); ++p) {
            const uint8_t byte = __ldg(&b_row[(k0 >> 1) + p]);
            sub = fmaf(nv4_e2m1_decode(byte & 0x0Fu), a_row[k0 + p * 2], sub);
            sub = fmaf(nv4_e2m1_decode(byte >> 4), a_row[k0 + p * 2 + 1], sub);
        }
        acc = fmaf(sub, s_row[g], acc);
    }
    out[static_cast<size_t>(row) * N + col] = acc;
}

}  // namespace

extern "C" void nvfp4_gemm_cuda_launch(
    int M, int N, int K, int group_size,
    const float* a, const uint8_t* b_packed, const float* b_scales, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0) return;

    const bool aligned16 =
        ((((uintptr_t)a | (uintptr_t)b_packed | (uintptr_t)b_scales) & 15u) == 0u);
    if (group_size == 16 && (K & 63) == 0 && aligned16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        nvfp4_bm64_bn64_gemm_kernel<<<grid, 256, 0, stream>>>(
            M, N, K, a, b_packed, b_scales, out
        );
        return;
    }

    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
    hyper_down_m32_generic_kernel<<<grid, block, 0, stream>>>(
        M, N, K, group_size, a, b_packed, b_scales, out
    );
}
