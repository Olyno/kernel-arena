#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// SM121 BF16 GEMV+GEMM Challenger (`gemv_reuse`):
// - M == 4: 4-output-row per warp GEMV tile sharing each __ldg activation load
//   across four weight rows while preserving exact FP32 FMA and shuffle order.
// - All other M / tail K: retains the verified baseline path bit-for-bit.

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
__global__ void __launch_bounds__(64) bf16_gemv_batch_quad_kernel(
    const float* __restrict__ w,
    const float* __restrict__ a,
    float* __restrict__ y,
    int N,
    int K
) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp_idx = static_cast<int>(blockIdx.x) * warps + static_cast<int>(threadIdx.x >> 5);
    const int row0 = warp_idx * 4;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const int row2 = row0 + 2;
    const int row3 = row0 + 3;
    const bool has_row1 = (row1 < N);
    const bool has_row2 = (row2 < N);
    const bool has_row3 = (row3 < N);
    const int lane = static_cast<int>(threadIdx.x & 31);

    const size_t stride_k = static_cast<size_t>(K);
    const float* wr0 = w + static_cast<size_t>(row0) * stride_k;

    float acc[4][M_BATCH];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    auto apply_row = [&](int r_idx, const float4* xv, int offset) {
        const float4 wr = __ldcs(reinterpret_cast<const float4*>(wr0 + static_cast<size_t>(r_idx) * stride_k + offset));
#pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            acc[r_idx][t] = fmaf(wr.x, xv[t].x, acc[r_idx][t]);
            acc[r_idx][t] = fmaf(wr.y, xv[t].y, acc[r_idx][t]);
            acc[r_idx][t] = fmaf(wr.z, xv[t].z, acc[r_idx][t]);
            acc[r_idx][t] = fmaf(wr.w, xv[t].w, acc[r_idx][t]);
        }
    };

    int base = lane * 4;
    for (; base + 128 < K; base += 256) {
        {
            float4 xva[M_BATCH];
#pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                xva[t] = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(t) * stride_k + base));
            }
            apply_row(0, xva, base);
            if (has_row1) apply_row(1, xva, base);
            if (has_row2) apply_row(2, xva, base);
            if (has_row3) apply_row(3, xva, base);
        }
        {
            float4 xvb[M_BATCH];
#pragma unroll
            for (int t = 0; t < M_BATCH; ++t) {
                xvb[t] = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(t) * stride_k + base + 128));
            }
            apply_row(0, xvb, base + 128);
            if (has_row1) apply_row(1, xvb, base + 128);
            if (has_row2) apply_row(2, xvb, base + 128);
            if (has_row3) apply_row(3, xvb, base + 128);
        }
    }
    for (; base < K; base += 128) {
        float4 xv[M_BATCH];
#pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            xv[t] = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(t) * stride_k + base));
        }
        apply_row(0, xv, base);
        if (has_row1) apply_row(1, xv, base);
        if (has_row2) apply_row(2, xv, base);
        if (has_row3) apply_row(3, xv, base);
    }

#pragma unroll
    for (int t = 0; t < M_BATCH; ++t) {
        float v0 = acc[0][t];
        float v1 = acc[1][t];
        float v2 = acc[2][t];
        float v3 = acc[3][t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
            v2 += __shfl_down_sync(0xffffffffu, v2, off);
            v3 += __shfl_down_sync(0xffffffffu, v3, off);
        }
        if (lane == 0) {
            y[static_cast<size_t>(t) * N + row0] = v0;
            if (has_row1) y[static_cast<size_t>(t) * N + row1] = v1;
            if (has_row2) y[static_cast<size_t>(t) * N + row2] = v2;
            if (has_row3) y[static_cast<size_t>(t) * N + row3] = v3;
        }
    }
}

template <int M_BATCH>
__global__ void __launch_bounds__(128) bf16_gemv_batch_pair_kernel(
    const float* __restrict__ w,
    const float* __restrict__ a,
    float* __restrict__ y,
    int N,
    int K
) {
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int warp_idx = static_cast<int>(blockIdx.x) * warps + static_cast<int>(threadIdx.x >> 5);
    const int row0 = warp_idx * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has_row1 = (row1 < N);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const float* wr0 = w + static_cast<size_t>(row0) * K;
    const float* wr1 = has_row1 ? (w + static_cast<size_t>(row1) * K) : wr0;

    float acc0[M_BATCH];
    float acc1[M_BATCH];
#pragma unroll
    for (int t = 0; t < M_BATCH; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    int base = lane * 4;
    for (; base + 128 < K; base += 256) {
        const float4 w0a = __ldcs(reinterpret_cast<const float4*>(wr0 + base));
        const float4 w0b = __ldcs(reinterpret_cast<const float4*>(wr0 + base + 128));
        const float4 w1a = has_row1 ? __ldcs(reinterpret_cast<const float4*>(wr1 + base))
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 w1b = has_row1 ? __ldcs(reinterpret_cast<const float4*>(wr1 + base + 128))
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            const float* ar = a + static_cast<size_t>(t) * K;
            const float4 xva = __ldg(reinterpret_cast<const float4*>(ar + base));
            const float4 xvb = __ldg(reinterpret_cast<const float4*>(ar + base + 128));
            acc0[t] = fmaf(w0a.x, xva.x, acc0[t]);
            acc0[t] = fmaf(w0a.y, xva.y, acc0[t]);
            acc0[t] = fmaf(w0a.z, xva.z, acc0[t]);
            acc0[t] = fmaf(w0a.w, xva.w, acc0[t]);
            acc0[t] = fmaf(w0b.x, xvb.x, acc0[t]);
            acc0[t] = fmaf(w0b.y, xvb.y, acc0[t]);
            acc0[t] = fmaf(w0b.z, xvb.z, acc0[t]);
            acc0[t] = fmaf(w0b.w, xvb.w, acc0[t]);
            if (has_row1) {
                acc1[t] = fmaf(w1a.x, xva.x, acc1[t]);
                acc1[t] = fmaf(w1a.y, xva.y, acc1[t]);
                acc1[t] = fmaf(w1a.z, xva.z, acc1[t]);
                acc1[t] = fmaf(w1a.w, xva.w, acc1[t]);
                acc1[t] = fmaf(w1b.x, xvb.x, acc1[t]);
                acc1[t] = fmaf(w1b.y, xvb.y, acc1[t]);
                acc1[t] = fmaf(w1b.z, xvb.z, acc1[t]);
                acc1[t] = fmaf(w1b.w, xvb.w, acc1[t]);
            }
        }
    }
    for (; base < K; base += 128) {
        const float4 w0 = __ldcs(reinterpret_cast<const float4*>(wr0 + base));
        const float4 w1 = has_row1 ? __ldcs(reinterpret_cast<const float4*>(wr1 + base))
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int t = 0; t < M_BATCH; ++t) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(t) * K + base));
            acc0[t] = fmaf(w0.x, xv.x, acc0[t]);
            acc0[t] = fmaf(w0.y, xv.y, acc0[t]);
            acc0[t] = fmaf(w0.z, xv.z, acc0[t]);
            acc0[t] = fmaf(w0.w, xv.w, acc0[t]);
            if (has_row1) {
                acc1[t] = fmaf(w1.x, xv.x, acc1[t]);
                acc1[t] = fmaf(w1.y, xv.y, acc1[t]);
                acc1[t] = fmaf(w1.z, xv.z, acc1[t]);
                acc1[t] = fmaf(w1.w, xv.w, acc1[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < M_BATCH; ++t) {
        float v0 = acc0[t];
        float v1 = acc1[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
        }
        if (lane == 0) {
            y[static_cast<size_t>(t) * N + row0] = v0;
            if (has_row1) y[static_cast<size_t>(t) * N + row1] = v1;
        }
    }
}

__device__ __forceinline__ int swz_bk64(int row, int col_b16) {
    return col_b16 ^ ((row & 7) << 3);
}

// BM=128, BN=64, BK=64 BF16 Tensor Core GEMM (24 KiB SMEM -> high occupancy, 0 bank conflicts).
__global__ void __launch_bounds__(256, 2) bf16_gemm_bm128n64_bk64_ldm_kernel(
    int M, int N, int K,
    const float* __restrict__ a,
    const float* __restrict__ w,
    float* __restrict__ out
) {
    __shared__ __align__(16) __nv_bfloat16 sA[128][64];
    __shared__ __align__(16) __nv_bfloat16 sW[64][64];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int mw = warp >> 1;
    const int nw = warp & 1;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int m_blk = static_cast<int>(blockIdx.y) * 128;
    const int n_blk = static_cast<int>(blockIdx.x) * 64;
    const int m_base = m_blk + mw * 32;
    const int n_base = n_blk + nw * 32;
    const bool active = (m_base < M && n_base < N);
    const int nst = (K + 63) >> 6;

    auto pack_bf16x4 = [](float4 f) -> uint2 {
        const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f.x, f.y));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f.z, f.w));
        uint2 u;
        u.x = *reinterpret_cast<const unsigned*>(&b0);
        u.y = *reinterpret_cast<const unsigned*>(&b1);
        return u;
    };

    auto stage_to_smem = [&](int st) {
        const int k_base = st * 64;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int idx = tx + c * 256;
            const int ar = idx >> 4;
            const int aq = (idx & 15) << 2;
            const int mr = m_blk + ar;
            const int kc = k_base + aq;
            uint2 u = make_uint2(0u, 0u);
            if (mr < M && kc + 3 < K) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(mr) * K + kc));
                u = pack_bf16x4(fv);
            }
            *reinterpret_cast<uint2*>(&sA[ar][swz_bk64(ar, aq)]) = u;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int idx = tx + c * 256;
            const int wr = idx >> 4;
            const int wq = (idx & 15) << 2;
            const int nr = n_blk + wr;
            const int kc = k_base + wq;
            uint2 u = make_uint2(0u, 0u);
            if (nr < N && kc + 3 < K) {
                const float4 fv = __ldcs(reinterpret_cast<const float4*>(w + static_cast<size_t>(nr) * K + kc));
                u = pack_bf16x4(fv);
            }
            *reinterpret_cast<uint2*>(&sW[wr][swz_bk64(wr, wq)]) = u;
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[mt][t][0] = 0.0f;
            acc[mt][t][1] = 0.0f;
            acc[mt][t][2] = 0.0f;
            acc[mt][t][3] = 0.0f;
        }
    }

    const int ld_r = lane & 15;
    const int ld_k_off = (lane >> 4) << 3;

    for (int st = 0; st < nst; ++st) {
        stage_to_smem(st);
        __syncthreads();
        if (active) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k_off = sub << 4;
                unsigned b0[4], b1[4];
#pragma unroll
                for (int t2 = 0; t2 < 2; ++t2) {
                    const int wr = nw * 32 + t2 * 16 + ld_r;
                    const int wk = swz_bk64(wr, k_off + ld_k_off);
                    ldmatrix_x4(b0[t2 * 2], b0[t2 * 2 + 1], b1[t2 * 2], b1[t2 * 2 + 1], &sW[wr][wk]);
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    unsigned a0, a1, a2, a3;
                    const int mr = mw * 32 + mt * 16 + ld_r;
                    const int mk = swz_bk64(mr, k_off + ld_k_off);
                    ldmatrix_x4(a0, a1, a2, a3, &sA[mr][mk]);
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
        bf16_gemm_bm128n64_bk64_ldm_kernel<<<grid, 256, 0, stream>>>(M, N, K, a, w, out);
        return;
    }
    const int warps = 4;
    if (M == 4) {
        const int quad_warps = 2;
        const int n_quads = (N + 3) >> 2;
        const int blocks = (n_quads + quad_warps - 1) / quad_warps;
        bf16_gemv_batch_quad_kernel<4><<<blocks, quad_warps * 32, 0, stream>>>(w, a, out, N, K);
        return;
    }
    const int n_pairs = (N + 1) >> 1;
    const int blocks = (n_pairs + warps - 1) / warps;
    if (M == 8) {
        bf16_gemv_batch_pair_kernel<8><<<blocks, warps * 32, 0, stream>>>(w, a, out, N, K);
    } else {
        for (int m = 0; m < M; ++m) {
            bf16_gemv_batch_pair_kernel<1><<<blocks, warps * 32, 0, stream>>>(
                w, a + static_cast<size_t>(m) * K, out + static_cast<size_t>(m) * N, N, K);
        }
    }
}
