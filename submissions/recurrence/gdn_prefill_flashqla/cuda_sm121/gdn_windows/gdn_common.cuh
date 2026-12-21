// Bit-exact device helpers shared by the bounded-window GDN prefill challenger.
// Every routine mirrors the promoted champion instruction-for-instruction so the
// D128 fast path keeps identical FP16 conversion, half2 multiply, Tensor Core and
// FP32 reduction results; only the workspace lifetime (windowed reuse) changes.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FG_CHUNK = 32;
constexpr int FG_D128 = 128;
// Reusable window: 128 exact 32-token chunks -> 4096 tokens of scratch, reused
// across every window of a longer sequence; the sequence state crosses windows
// only through the FP32 carry buffer, never through a widened slab.
constexpr int FG_WIN_CHUNKS = 128;
constexpr int FG_WIN_TOKENS = FG_WIN_CHUNKS * FG_CHUNK;

__device__ __forceinline__ float fg_ex2(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ unsigned fg_pack_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ unsigned fg_pack_hh(__half a, __half b) {
    const __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ int fg_swz128(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void fg_ldmatrix_x4(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void fg_ldmatrix_x4_trans(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void fg_mma_m16n8k16_f16(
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

__device__ __forceinline__ void fg_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                     "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                 "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void fg_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void fg_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void fg_scan_cg_warp(
    const float* __restrict__ s_gate,
    float* __restrict__ s_cg,
    int len, int warp, int lane
) {
    if (warp == 0) {
        if (lane == 0) s_cg[0] = 0.0f;
        float gval = (lane < len) ? s_gate[lane] : 0.0f;
#pragma unroll
        for (int off = 1; off < FG_CHUNK; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, gval, off);
            if (lane >= off) gval += prev;
        }
        s_cg[lane + 1] = gval;
    }
}

__device__ __forceinline__ void fg_invert_32x32_tril(
    float (&s_M)[FG_CHUNK][FG_CHUNK + 4],
    float (*s_tmp)[20],
    int len, int tx, int warp, int lane
) {
    if (warp < 4) {
        const int base = warp * 8;
        const int sub_len = (len > base) ? ((len - base < 8) ? (len - base) : 8) : 0;
        const int col = lane;
        for (int r = 1; r < sub_len; ++r) {
            float acc = 0.0f;
            if (col < r) {
                for (int j = col; j < r; ++j) {
                    const float t_jc = (j == col) ? 1.0f : s_M[base + j][base + col];
                    acc -= s_M[base + r][base + j] * t_jc;
                }
            }
            __syncwarp();
            if (col < r) s_M[base + r][base + col] = acc;
            __syncwarp();
        }
        if (col < 8) {
            for (int r = 0; r < 8; ++r) {
                if (col == r) s_M[base + r][base + col] = (r < sub_len) ? 1.0f : 0.0f;
                else if (col > r) s_M[base + r][base + col] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (len > 8 && tx < 128) {
        const int p = tx >> 6;
        const int loc = tx & 63;
        const int rr = loc >> 3;
        const int cc = loc & 7;
        const int base = p * 16;
        float x_rc = 0.0f;
        if (base + 8 + rr < len) {
            for (int j = cc; j < 8; ++j) {
                x_rc += s_M[base + 8 + rr][base + j] * s_M[base + j][base + cc];
            }
        }
        s_tmp[p * 8 + rr][cc] = x_rc;
    }
    __syncthreads();
    if (len > 8 && tx < 128) {
        const int p = tx >> 6;
        const int loc = tx & 63;
        const int rr = loc >> 3;
        const int cc = loc & 7;
        const int base = p * 16;
        if (base + 8 + rr < len) {
            float t_rc = 0.0f;
            for (int j = 0; j <= rr; ++j) {
                t_rc -= s_M[base + 8 + rr][base + 8 + j] * s_tmp[p * 8 + j][cc];
            }
            s_M[base + 8 + rr][base + cc] = t_rc;
        } else {
            s_M[base + 8 + rr][base + cc] = 0.0f;
        }
        s_M[base + rr][base + 8 + cc] = 0.0f;
    }
    __syncthreads();

    if (len > 16) {
        const int rr = tx >> 4;
        const int cc = tx & 15;
        float x_rc = 0.0f;
        if (16 + rr < len) {
            for (int j = cc; j < 16; ++j) {
                x_rc += s_M[16 + rr][j] * s_M[j][cc];
            }
        }
        s_tmp[rr][cc] = x_rc;
        __syncthreads();
        if (16 + rr < len) {
            float t_rc = 0.0f;
            for (int j = 0; j <= rr; ++j) {
                t_rc -= s_M[16 + rr][16 + j] * s_tmp[j][cc];
            }
            s_M[16 + rr][cc] = t_rc;
        } else {
            s_M[16 + rr][cc] = 0.0f;
        }
        s_M[rr][16 + cc] = 0.0f;
    }
    __syncthreads();
}

}  // namespace
