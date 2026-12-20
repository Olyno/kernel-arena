// SM121 Challenger (`nvfp4_3stage_2cta`) for gemm/nvfp4_gemm:
// 3-stage cp.async pipeline for sB+sSB + double-buffered XOR-swizzled sA + uint32_t coalesced sB loads
// at __launch_bounds__(256, 2) -> 2 CTAs/SM = 96 CTAs/wave -> 192 CTAs (Split-K=3) in 2 exact full waves.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "nvfp4_rmsnorm_fp4.cuh"

namespace {

constexpr int NV4_SPLIT_K = 3;

struct Nvfp4Smem3Stage {
    __align__(16) __half sA[3][64][64];     // 24,576 B (XOR-swizzled)
    __align__(16) uint8_t sB[3][64][48];    //  9,216 B
    __align__(16) float sSB[3][64][4];      //  3,072 B
};
static_assert(sizeof(Nvfp4Smem3Stage) <= 40u * 1024u,
              "Nvfp4Smem3Stage exceeds 40 KiB SMEM limit");

__device__ __forceinline__ int nv4_swz64h(int row, int col) {
    return col ^ ((row & 7) << 3);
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

__device__ __forceinline__ void nv4_cp16_ca_z(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::
                     "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                 "l"(src), "r"(pred ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = pred ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__global__ void __launch_bounds__(256)
nvfp4_cast_a_fp16_kernel(
    int M, int K, const float* __restrict__ a, __half* __restrict__ a_h
) {
    const int total4 = (M * K) >> 2;
    const int k4_per_row = K >> 2;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         idx4 < total4; idx4 += stride) {
        const int row = idx4 / k4_per_row;
        const int aq_tot = (idx4 - row * k4_per_row) << 2;
        const int k64 = aq_tot & ~63;
        const int aq = aq_tot & 63;
        const float4 fv = __ldg(reinterpret_cast<const float4*>(a) + idx4);
        const __half2 h01 = __floats2half2_rn(fv.x, fv.y);
        const __half2 h23 = __floats2half2_rn(fv.z, fv.w);
        const uint2 pair = make_uint2(*reinterpret_cast<const unsigned*>(&h01),
                                      *reinterpret_cast<const unsigned*>(&h23));
        *reinterpret_cast<uint2*>(
            a_h + static_cast<size_t>(row) * K + k64 + nv4_swz64h(row, aq)) = pair;
    }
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

__device__ __forceinline__ void nv4_ldmatrix_x4(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(sa));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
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

template <int SPLIT_K>
__global__ void __launch_bounds__(256, 2)
nvfp4_bm64_bn64_3stage_kernel(
    int M, int N, int K,
    const __half* __restrict__ a_h,
    const uint8_t* __restrict__ b_packed,
    const float* __restrict__ b_scales,
    float* __restrict__ partial_out
) {
    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int tid = lane & 3;
    const int gid = lane >> 2;
    const int wt = warp >> 2;
    const int wf = warp & 3;
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    const int kz = (SPLIT_K > 1) ? static_cast<int>(blockIdx.z) : 0;
    const int total_st = K >> 6;
    const int st_beg = (SPLIT_K > 1) ? ((kz * total_st) / SPLIT_K) : 0;
    const int st_end = (SPLIT_K > 1) ? (((kz + 1) * total_st) / SPLIT_K) : total_st;
    const int nst = st_end - st_beg;
    if (nst <= 0) return;

    const size_t half_k = static_cast<size_t>(K >> 1);
    const int groups = K >> 4;

    __shared__ Nvfp4Smem3Stage smem;

    auto load_stage = [&](int local_st, int global_st) {
        const int buf = local_st % 3;
        const size_t kbyte = static_cast<size_t>(global_st) * 32u;
        const int g0 = global_st * 4;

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

        const int k_elem = global_st * 64;
        const int ar0 = tx >> 3;
        const int c8 = (tx & 7) << 3;
        const int tok0 = m_base + ar0;
        const int tok1 = tok0 + 32;
        nv4_cp16_ca_z(&smem.sA[buf][ar0][c8],
                      a_h + static_cast<size_t>(tok0 < M ? tok0 : 0) * K + k_elem + c8, tok0 < M);
        nv4_cp16_ca_z(&smem.sA[buf][ar0 + 32][c8],
                      a_h + static_cast<size_t>(tok1 < M ? tok1 : 0) * K + k_elem + c8, tok1 < M);
        nv4_cp_commit();
    };

    const int preload = (nst < 2) ? nst : 2;
    for (int i = 0; i < preload; ++i) load_stage(i, st_beg + i);

    float acc[2][2][4] = {};
    const int m0 = wt * 32;
    const int m_id = lane >> 3;
    const int r_ld_off = (lane & 7) + ((m_id & 1) << 3);
    const int c_sub = (m_id >> 1) << 3;

    int cur_buf = 0;
    for (int lst = 0; lst < nst; ++lst) {
        if (lst + 2 < nst) {
            load_stage(lst + 2, st_beg + lst + 2);
            nv4_cp_wait<2>();
        } else {
            const int rem = nst - 1 - lst;
            if (rem == 1) nv4_cp_wait<1>();
            else nv4_cp_wait<0>();
        }
        __syncthreads();

        const int cur = cur_buf;
        cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k_off = sub * 16;
            unsigned a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r_ld = m0 + mt * 16 + r_ld_off;
                nv4_ldmatrix_x4(&smem.sA[cur][r_ld][nv4_swz64h(r_ld, k_off + c_sub)],
                                a0[mt], a1[mt], a2[mt], a3[mt]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int n_base_loc = wf * 16 + ni * 8;
                const int n_loc = n_base_loc + gid;
                const uint32_t bpack0 = *reinterpret_cast<const uint32_t*>(&smem.sB[cur][n_loc][sub * 8]);
                const uint32_t bpack1 = *reinterpret_cast<const uint32_t*>(&smem.sB[cur][n_loc][sub * 8 + 4]);
                const unsigned b0 = nv4_e2m1x2_to_f16x2_bits((bpack0 >> (tid * 8)) & 0xFFu);
                const unsigned b1 = nv4_e2m1x2_to_f16x2_bits((bpack1 >> (tid * 8)) & 0xFFu);
                const float sc0 = smem.sSB[cur][n_base_loc + tid * 2][sub];
                const float sc1 = smem.sSB[cur][n_base_loc + tid * 2 + 1][sub];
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

    float* dst = (SPLIT_K > 1) ? (partial_out + static_cast<size_t>(kz) * M * N) : partial_out;
    const bool vec2 = ((((uintptr_t)dst) & 7u) == 0u) && ((N & 1) == 0);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = m_base + m0 + mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = n_base + wf * 16 + ni * 8 + tid * 2;
            if (r0 < M) {
                if (vec2 && c0 + 1 < N) {
                    *reinterpret_cast<float2*>(dst + static_cast<size_t>(r0) * N + c0) =
                        make_float2(acc[mt][ni][0], acc[mt][ni][1]);
                } else {
                    if (c0 < N) dst[static_cast<size_t>(r0) * N + c0] = acc[mt][ni][0];
                    if (c0 + 1 < N) dst[static_cast<size_t>(r0) * N + c0 + 1] = acc[mt][ni][1];
                }
            }
            if (r1 < M) {
                if (vec2 && c0 + 1 < N) {
                    *reinterpret_cast<float2*>(dst + static_cast<size_t>(r1) * N + c0) =
                        make_float2(acc[mt][ni][2], acc[mt][ni][3]);
                } else {
                    if (c0 < N) dst[static_cast<size_t>(r1) * N + c0] = acc[mt][ni][2];
                    if (c0 + 1 < N) dst[static_cast<size_t>(r1) * N + c0 + 1] = acc[mt][ni][3];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
nvfp4_splitk3_reduce_kernel(int MN, const float* __restrict__ p, float* __restrict__ out) {
    const int i4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int MN4 = MN >> 2;
    if (i4 < MN4) {
        const float4* p0 = reinterpret_cast<const float4*>(p);
        const float4* p1 = p0 + MN4;
        const float4* p2 = p1 + MN4;
        const float4 a = p0[i4], b = p1[i4], c = p2[i4];
        reinterpret_cast<float4*>(out)[i4] = make_float4(a.x + b.x + c.x, a.y + b.y + c.y,
                                                         a.z + b.z + c.z, a.w + b.w + c.w);
    }
    const int tail_base = MN4 << 2;
    if (i4 == 0 && tail_base < MN) {
        for (int idx = tail_base; idx < MN; ++idx) {
            out[idx] = p[idx] + p[static_cast<size_t>(MN) + idx] + p[static_cast<size_t>(2) * MN + idx];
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

static float* g_nv4_split_ws = nullptr;
static size_t g_nv4_split_cap = 0;
static __half* g_nv4_ah_ws = nullptr;
static size_t g_nv4_ah_cap = 0;

}  // namespace

extern "C" void nvfp4_gemm_cuda_launch(
    int M, int N, int K, int group_size,
    const float* a, const uint8_t* b_packed, const float* b_scales, float* out,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0) return;

    const bool aligned16 =
        ((((uintptr_t)a | (uintptr_t)b_packed | (uintptr_t)b_scales | (uintptr_t)out) & 15u) == 0u);
    const int total_st = K >> 6;
    if (group_size == 16 && (K & 63) == 0 && aligned16) {
        const size_t need_ah = static_cast<size_t>(M) * K;
        if (g_nv4_ah_cap < need_ah) {
            if (g_nv4_ah_ws) cudaFree(g_nv4_ah_ws);
            g_nv4_ah_ws = nullptr;
            if (cudaMalloc(&g_nv4_ah_ws, need_ah * sizeof(__half)) == cudaSuccess) {
                g_nv4_ah_cap = need_ah;
            } else {
                g_nv4_ah_cap = 0;
            }
        }
        if (g_nv4_ah_cap >= need_ah) {
            const int total4 = static_cast<int>(need_ah >> 2);
            int cast_blocks = (total4 + 255) / 256;
            if (cast_blocks > 48) cast_blocks = 48;
            if (cast_blocks < 1) cast_blocks = 1;
            nvfp4_cast_a_fp16_kernel<<<cast_blocks, 256, 0, stream>>>(M, K, a, g_nv4_ah_ws);
            if (total_st >= NV4_SPLIT_K && ((static_cast<size_t>(M) * N) & 3u) == 0u) {
                const size_t need = static_cast<size_t>(NV4_SPLIT_K) * M * N;
                if (g_nv4_split_cap < need) {
                    if (g_nv4_split_ws) cudaFree(g_nv4_split_ws);
                    g_nv4_split_ws = nullptr;
                    if (cudaMalloc(&g_nv4_split_ws, need * sizeof(float)) == cudaSuccess) {
                        g_nv4_split_cap = need;
                    } else {
                        g_nv4_split_cap = 0;
                    }
                }
                if (g_nv4_split_cap >= need) {
                    dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64), NV4_SPLIT_K);
                    nvfp4_bm64_bn64_3stage_kernel<NV4_SPLIT_K><<<grid, 256, 0, stream>>>(
                        M, N, K, g_nv4_ah_ws, b_packed, b_scales, g_nv4_split_ws
                    );
                    const int MN = M * N;
                    const int red_blocks = ((MN >> 2) + 255) / 256;
                    nvfp4_splitk3_reduce_kernel<<<red_blocks, 256, 0, stream>>>(MN, g_nv4_split_ws, out);
                    return;
                }
            }
            dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
            nvfp4_bm64_bn64_3stage_kernel<1><<<grid, 256, 0, stream>>>(
                M, N, K, g_nv4_ah_ws, b_packed, b_scales, out
            );
            return;
        }
    }

    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
    hyper_down_m32_generic_kernel<<<grid, block, 0, stream>>>(
        M, N, K, group_size, a, b_packed, b_scales, out
    );
}
