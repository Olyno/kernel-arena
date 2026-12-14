// SM121 Challenger (`vit_tf32_3term`) for vision_media/vit_vision:
// Exact 3-term TF32 error-free split (a = a_hi + a_lo, b = b_hi + b_lo) on mma.sync.m16n8k8
// with 2-stage cp.async SMEM double buffering (BM=16, BN=64, BK=16 -> 64 CTAs on 48 SMs). Zero spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t cvt_smem_u32(const void* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0u;
#endif
}

__device__ __forceinline__ unsigned to_tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void mma_tf32_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void cp16_z(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(cvt_smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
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

__global__ void __launch_bounds__(128, 4) vit_tf32_3term_kernel(
    const float* __restrict__ a,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ c,
    int m, int n, int k
) {
    // Tile: BM=16, BN=64, BK=16. 4 warps along N (16 cols each = 2 tiles of m16n8k8).
    // Grid: (n/64, m/16) = (16, 4) = 64 CTAs on target.
    const int m_blk = static_cast<int>(blockIdx.y) * 16;
    const int n_blk = static_cast<int>(blockIdx.x) * 64;
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    // 2 stages * (16*20 + 64*20) * 4B = 12.8 KiB
    __shared__ __align__(16) float sA[2][16][20];
    __shared__ __align__(16) float sW[2][64][20];

    const int n_stages = (k + 15) >> 4;
    auto load_stage = [&](int st) {
        const int buf = st & 1;
        const int k_base = st << 4;
        // sW: 64 rows * 4 float4/row = 256 float4 loads -> 2 per thread
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tx + pass * 128;
            const int r = idx >> 2;
            const int c4 = (idx & 3) << 2;
            const int nr = n_blk + r;
            const int kc = k_base + c4;
            cp16_z(&sW[buf][r][c4], w + static_cast<size_t>(nr) * k + kc, (nr < n) && (kc + 3 < k));
        }
        // sA: 16 rows * 4 float4/row = 64 float4 loads
        if (tx < 64) {
            const int r = tx >> 2;
            const int c4 = (tx & 3) << 2;
            const int mr = m_blk + r;
            const int kc = k_base + c4;
            cp16_z(&sA[buf][r][c4], a + static_cast<size_t>(mr) * k + kc, (mr < m) && (kc + 3 < k));
        }
    };

    if (n_stages > 0) {
        load_stage(0);
        cp_commit();
    }

    float d_hh[2][4] = {{0}};
    float d_hl[2][4] = {{0}};
    const int r_lo = gid;
    const int r_hi = gid + 8;

    for (int st = 0; st < n_stages; ++st) {
        if (st + 1 < n_stages) {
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
            const int c0 = ks * 8 + tid;
            const int c1 = c0 + 4;
            const float fa0 = sA[cur][r_lo][c0], fa1 = sA[cur][r_hi][c0];
            const float fa2 = sA[cur][r_lo][c1], fa3 = sA[cur][r_hi][c1];
            const unsigned a0_hi = to_tf32(fa0), a1_hi = to_tf32(fa1);
            const unsigned a2_hi = to_tf32(fa2), a3_hi = to_tf32(fa3);
            const unsigned a0_lo = to_tf32(fa0 - __uint_as_float(a0_hi));
            const unsigned a1_lo = to_tf32(fa1 - __uint_as_float(a1_hi));
            const unsigned a2_lo = to_tf32(fa2 - __uint_as_float(a2_hi));
            const unsigned a3_lo = to_tf32(fa3 - __uint_as_float(a3_hi));

#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = warp * 16 + nt * 8 + gid;
                const float fb0 = sW[cur][wr][c0], fb1 = sW[cur][wr][c1];
                const unsigned b0_hi = to_tf32(fb0), b1_hi = to_tf32(fb1);
                const unsigned b0_lo = to_tf32(fb0 - __uint_as_float(b0_hi));
                const unsigned b1_lo = to_tf32(fb1 - __uint_as_float(b1_hi));
                mma_tf32_m16n8k8(d_hh[nt][0], d_hh[nt][1], d_hh[nt][2], d_hh[nt][3],
                                 a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
                mma_tf32_m16n8k8(d_hl[nt][0], d_hl[nt][1], d_hl[nt][2], d_hl[nt][3],
                                 a0_hi, a1_hi, a2_hi, a3_hi, b0_lo, b1_lo);
                mma_tf32_m16n8k8(d_hl[nt][0], d_hl[nt][1], d_hl[nt][2], d_hl[nt][3],
                                 a0_lo, a1_lo, a2_lo, a3_lo, b0_hi, b1_hi);
            }
        }
        __syncthreads();
    }

    constexpr float kInvSqrt2 = 0.7071067811865475f;
    auto gelu = [&](float v) { return 0.5f * v * (1.0f + erff(v * kInvSqrt2)); };

    const int mr_lo = m_blk + gid;
    const int mr_hi = mr_lo + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int nc0 = n_blk + warp * 16 + nt * 8 + tid * 2;
        const int nc1 = nc0 + 1;
        const float b0 = (nc0 < n) ? __ldg(&bias[nc0]) : 0.0f;
        const float b1 = (nc1 < n) ? __ldg(&bias[nc1]) : 0.0f;
        if (mr_lo < m) {
            if (nc0 < n) c[static_cast<size_t>(mr_lo) * n + nc0] = gelu(d_hh[nt][0] + d_hl[nt][0] + b0);
            if (nc1 < n) c[static_cast<size_t>(mr_lo) * n + nc1] = gelu(d_hh[nt][1] + d_hl[nt][1] + b1);
        }
        if (mr_hi < m) {
            if (nc0 < n) c[static_cast<size_t>(mr_hi) * n + nc0] = gelu(d_hh[nt][2] + d_hl[nt][2] + b0);
            if (nc1 < n) c[static_cast<size_t>(mr_hi) * n + nc1] = gelu(d_hh[nt][3] + d_hl[nt][3] + b1);
        }
    }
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
    if ((k & 3) == 0 && ((((uintptr_t)a | (uintptr_t)w) & 15u) == 0u)) {
        dim3 grid((n + 63) / 64, (m + 15) / 16);
        vit_tf32_3term_kernel<<<grid, 128, 0, stream>>>(a, w, bias, out, m, n, k);
    } else {
        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (m + 15) / 16);
        vit_fallback_kernel<<<grid, block, 0, stream>>>(a, w, bias, out, m, n, k);
    }
}
