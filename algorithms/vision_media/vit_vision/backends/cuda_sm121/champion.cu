// SM121 Challenger (`vit_fp16_bm64_bn64_splitk3`) for vision_media/vit_vision:
// Upgrades BM=16,BN=64 (192 CTAs reading 4.2 MB W 4x) to BM=64,BN=64,BK=32,Split-K=3
// (256 threads = 8 warps, 48 CTAs = 1 per SM across all 48 SMs, 4x less W traffic/convert)
// inside 32 KiB 2-stage SMEM with 0 spills.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kLoScale = 2048.0f;
constexpr float kInvLoScale = 1.0f / 2048.0f;
constexpr int kSplitK = 3;

float* g_vit_part = nullptr;
size_t g_vit_part_cap = 0;

bool ensure_vit_part(size_t elems) {
    if (elems <= g_vit_part_cap && g_vit_part != nullptr) return true;
    if (g_vit_part) cudaFree(g_vit_part);
    g_vit_part = nullptr;
    g_vit_part_cap = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_vit_part), elems * sizeof(float)) != cudaSuccess) return false;
    g_vit_part_cap = elems;
    return true;
}

__device__ __forceinline__ uint32_t cvt_smem_u32(const void* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(cvt_smem_u32(ptr)));
#else
    (void)ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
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

__device__ __forceinline__ int swz32(int row, int col) {
    return (((col >> 3) ^ ((row >> 1) & 3)) << 3) | (col & 7);
}

__device__ __forceinline__ void split_f4_to_h2x2(float4 v, uint2& hi_out, uint2& lo_out) {
    const __half h0 = __float2half_rn(v.x);
    const __half h1 = __float2half_rn(v.y);
    const __half h2 = __float2half_rn(v.z);
    const __half h3 = __float2half_rn(v.w);
    const __half l0 = __float2half_rn((v.x - __half2float(h0)) * kLoScale);
    const __half l1 = __float2half_rn((v.y - __half2float(h1)) * kLoScale);
    const __half l2 = __float2half_rn((v.z - __half2float(h2)) * kLoScale);
    const __half l3 = __float2half_rn((v.w - __half2float(h3)) * kLoScale);
    const __half2 h01 = make_half2(h0, h1);
    const __half2 h23 = make_half2(h2, h3);
    const __half2 l01 = make_half2(l0, l1);
    const __half2 l23 = make_half2(l2, l3);
    hi_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    lo_out = make_uint2(*reinterpret_cast<const uint32_t*>(&l01), *reinterpret_cast<const uint32_t*>(&l23));
}

template <int SPLIT_K>
__global__ void __launch_bounds__(256, 1) vit_fp16_bm64_bn64_kernel(
    const float* __restrict__ a,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ part,
    int m, int n, int k
) {
    const int m_blk = static_cast<int>(blockIdx.y) * 64;
    const int n_blk = static_cast<int>(blockIdx.x) * 64;
    const int kz = static_cast<int>(blockIdx.z);
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int wm = warp >> 1;   // 0..3 -> 16 rows each
    const int wn = warp & 1;    // 0..1 -> 32 cols each

    // 2 * (64*32*2 + 64*32*2) * 2B = 32 KiB/CTA
    __shared__ __align__(16) __half sA_hi[2][64][32];
    __shared__ __align__(16) __half sA_lo[2][64][32];
    __shared__ __align__(16) __half sW_hi[2][64][32];
    __shared__ __align__(16) __half sW_lo[2][64][32];

    const int total_stages = k >> 5;
    const int st_start = (total_stages * kz) / SPLIT_K;
    const int st_end = (total_stages * (kz + 1)) / SPLIT_K;
    const int n_stages = st_end - st_start;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // 64 rows * 8 chunks = 512 chunks across 256 threads -> 2 passes
    auto load_regs = [&](int st, float4 (&ra)[2], float4 (&rw)[2]) {
        const int k_base = st << 5;
        const int c4 = (tx & 7) << 2;
        const int r_base = tx >> 3;  // 0..31
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r_base + p * 32;
            const int mr = m_blk + r;
            const int nr = n_blk + r;
            ra[p] = (mr < m)
                ? __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(mr) * k + k_base + c4))
                : zero4;
            rw[p] = (nr < n)
                ? __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(nr) * k + k_base + c4))
                : zero4;
        }
    };

    auto store_stage = [&](int buf, const float4 (&ra)[2], const float4 (&rw)[2]) {
        const int c4 = (tx & 7) << 2;
        const int r_base = tx >> 3;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r_base + p * 32;
            const int cs = swz32(r, c4);
            uint2 ahi2, alo2, whi2, wlo2;
            split_f4_to_h2x2(ra[p], ahi2, alo2);
            split_f4_to_h2x2(rw[p], whi2, wlo2);
            *reinterpret_cast<uint2*>(&sA_hi[buf][r][cs]) = ahi2;
            *reinterpret_cast<uint2*>(&sA_lo[buf][r][cs]) = alo2;
            *reinterpret_cast<uint2*>(&sW_hi[buf][r][cs]) = whi2;
            *reinterpret_cast<uint2*>(&sW_lo[buf][r][cs]) = wlo2;
        }
    };

    float4 nextA[2], nextW[2];
    if (n_stages > 0) {
        load_regs(st_start, nextA, nextW);
        store_stage(0, nextA, nextW);
        __syncthreads();
    }

    float d_hh[4][4] = {{0}};
    float d_hl[4][4] = {{0}};

    const int a_r = wm * 16 + (lane & 15);
    const int a_koff = ((lane >> 4) & 1) << 3;
    const int w_r_base = wn * 32 + (lane & 15);
    const int w_koff = ((lane >> 4) & 1) << 3;

    for (int it = 0; it < n_stages; ++it) {
        const int cur = it & 1;
        const bool has_next = (it + 1 < n_stages);
        if (has_next) {
            load_regs(st_start + it + 1, nextA, nextW);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            const int a_col = swz32(a_r, k0 + a_koff);
            uint32_t ahi0, ahi1, ahi2, ahi3, alo0, alo1, alo2, alo3;
            ldmatrix_x4(ahi0, ahi1, ahi2, ahi3, &sA_hi[cur][a_r][a_col]);
            ldmatrix_x4(alo0, alo1, alo2, alo3, &sA_lo[cur][a_r][a_col]);

#pragma unroll
            for (int wt = 0; wt < 2; ++wt) {
                const int w_r = w_r_base + wt * 16;
                const int w_col = swz32(w_r, k0 + w_koff);
                uint32_t bhi0, bhi1, bhi2, bhi3, blo0, blo1, blo2, blo3;
                ldmatrix_x4(bhi0, bhi1, bhi2, bhi3, &sW_hi[cur][w_r][w_col]);
                ldmatrix_x4(blo0, blo1, blo2, blo3, &sW_lo[cur][w_r][w_col]);

                const int c0 = wt * 2;
                const int c1 = c0 + 1;
                mma_f16_m16n8k16(d_hh[c0][0], d_hh[c0][1], d_hh[c0][2], d_hh[c0][3],
                                 ahi0, ahi1, ahi2, ahi3, bhi0, bhi2);
                mma_f16_m16n8k16(d_hh[c1][0], d_hh[c1][1], d_hh[c1][2], d_hh[c1][3],
                                 ahi0, ahi1, ahi2, ahi3, bhi1, bhi3);
                mma_f16_m16n8k16(d_hl[c0][0], d_hl[c0][1], d_hl[c0][2], d_hl[c0][3],
                                 ahi0, ahi1, ahi2, ahi3, blo0, blo2);
                mma_f16_m16n8k16(d_hl[c1][0], d_hl[c1][1], d_hl[c1][2], d_hl[c1][3],
                                 ahi0, ahi1, ahi2, ahi3, blo1, blo3);
                mma_f16_m16n8k16(d_hl[c0][0], d_hl[c0][1], d_hl[c0][2], d_hl[c0][3],
                                 alo0, alo1, alo2, alo3, bhi0, bhi2);
                mma_f16_m16n8k16(d_hl[c1][0], d_hl[c1][1], d_hl[c1][2], d_hl[c1][3],
                                 alo0, alo1, alo2, alo3, bhi1, bhi3);
            }
        }

        if (has_next) {
            store_stage(cur ^ 1, nextA, nextW);
            __syncthreads();
        }
    }

    const int mr_lo = m_blk + wm * 16 + gid;
    const int mr_hi = mr_lo + 8;

    if constexpr (SPLIT_K == 1) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        auto gelu = [&](float v) { return 0.5f * v * (1.0f + erff(v * kInvSqrt2)); };
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n_blk + wn * 32 + nt * 8 + tid * 2;
            const int nc1 = nc0 + 1;
            const float b0 = (nc0 < n) ? __ldg(&bias[nc0]) : 0.0f;
            const float b1 = (nc1 < n) ? __ldg(&bias[nc1]) : 0.0f;
            if (mr_lo < m) {
                if (nc0 < n) out[static_cast<size_t>(mr_lo) * n + nc0] = gelu(fmaf(d_hl[nt][0], kInvLoScale, d_hh[nt][0]) + b0);
                if (nc1 < n) out[static_cast<size_t>(mr_lo) * n + nc1] = gelu(fmaf(d_hl[nt][1], kInvLoScale, d_hh[nt][1]) + b1);
            }
            if (mr_hi < m) {
                if (nc0 < n) out[static_cast<size_t>(mr_hi) * n + nc0] = gelu(fmaf(d_hl[nt][2], kInvLoScale, d_hh[nt][2]) + b0);
                if (nc1 < n) out[static_cast<size_t>(mr_hi) * n + nc1] = gelu(fmaf(d_hl[nt][3], kInvLoScale, d_hh[nt][3]) + b1);
            }
        }
    } else {
        float* dst = part + static_cast<size_t>(kz) * m * n;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc0 = n_blk + wn * 32 + nt * 8 + tid * 2;
            const int nc1 = nc0 + 1;
            if (mr_lo < m) {
                if (nc0 < n) dst[static_cast<size_t>(mr_lo) * n + nc0] = fmaf(d_hl[nt][0], kInvLoScale, d_hh[nt][0]);
                if (nc1 < n) dst[static_cast<size_t>(mr_lo) * n + nc1] = fmaf(d_hl[nt][1], kInvLoScale, d_hh[nt][1]);
            }
            if (mr_hi < m) {
                if (nc0 < n) dst[static_cast<size_t>(mr_hi) * n + nc0] = fmaf(d_hl[nt][2], kInvLoScale, d_hh[nt][2]);
                if (nc1 < n) dst[static_cast<size_t>(mr_hi) * n + nc1] = fmaf(d_hl[nt][3], kInvLoScale, d_hh[nt][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(256) vit_splitk3_reduce_gelu_kernel(
    const float* __restrict__ part,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int m, int n
) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const size_t mn = static_cast<size_t>(m) * n;
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n4 = static_cast<size_t>(n) >> 2;
    if (idx4 >= static_cast<size_t>(m) * n4) return;

    const size_t r = idx4 / n4;
    const size_t c4 = idx4 - r * n4;
    const float4* p0 = reinterpret_cast<const float4*>(part + idx4 * 4u);
    const float4* p1 = reinterpret_cast<const float4*>(part + mn + idx4 * 4u);
    const float4* p2 = reinterpret_cast<const float4*>(part + 2u * mn + idx4 * 4u);
    const float4 b = __ldg(reinterpret_cast<const float4*>(bias) + c4);
    const float4 s0 = *p0, s1 = *p1, s2 = *p2;

    float v0 = s0.x + s1.x + s2.x + b.x;
    float v1 = s0.y + s1.y + s2.y + b.y;
    float v2 = s0.z + s1.z + s2.z + b.z;
    float v3 = s0.w + s1.w + s2.w + b.w;

    v0 = 0.5f * v0 * (1.0f + erff(v0 * kInvSqrt2));
    v1 = 0.5f * v1 * (1.0f + erff(v1 * kInvSqrt2));
    v2 = 0.5f * v2 * (1.0f + erff(v2 * kInvSqrt2));
    v3 = 0.5f * v3 * (1.0f + erff(v3 * kInvSqrt2));

    reinterpret_cast<float4*>(out)[idx4] = make_float4(v0, v1, v2, v3);
}

__global__ void __launch_bounds__(256) vit_fallback_kernel(
    const float* __restrict__ a, const float* __restrict__ w, const float* __restrict__ bias,
    float* __restrict__ c, int m, int n, int k
) {
    const int r = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
    if (r >= m || col >= n) return;
    float acc = 0.0f;
    for (int kk = 0; kk < k; ++kk) acc = fmaf(a[static_cast<size_t>(r) * k + kk], w[static_cast<size_t>(col) * k + kk], acc);
    const float v = acc + bias[col];
    c[static_cast<size_t>(r) * n + col] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

}  // namespace

extern "C" void vit_vision_cuda_launch(
    int m, int n, int k, const float* a, const float* w, const float* bias, float* out, cudaStream_t stream
) {
    if ((k & 31) == 0 && (n & 3) == 0 && ((((uintptr_t)a | (uintptr_t)w | (uintptr_t)bias | (uintptr_t)out) & 15u) == 0u)) {
        const int n_stages = k >> 5;
        if (n_stages >= 6 && ensure_vit_part(static_cast<size_t>(kSplitK) * m * n)) {
            dim3 grid((n + 63) / 64, (m + 63) / 64, kSplitK);
            vit_fp16_bm64_bn64_kernel<kSplitK><<<grid, 256, 0, stream>>>(a, w, bias, out, g_vit_part, m, n, k);
            const int n_vec4 = (m * n) >> 2;
            vit_splitk3_reduce_gelu_kernel<<<(n_vec4 + 255) / 256, 256, 0, stream>>>(g_vit_part, bias, out, m, n);
        } else {
            dim3 grid((n + 63) / 64, (m + 63) / 64, 1);
            vit_fp16_bm64_bn64_kernel<1><<<grid, 256, 0, stream>>>(a, w, bias, out, nullptr, m, n, k);
        }
    } else {
        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (m + 15) / 16);
        vit_fallback_kernel<<<grid, block, 0, stream>>>(a, w, bias, out, m, n, k);
    }
}
