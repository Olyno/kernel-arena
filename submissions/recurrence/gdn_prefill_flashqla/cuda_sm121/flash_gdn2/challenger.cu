// Flash-GDN2 SM121 Challenger for recurrence/gdn_prefill_flashqla:
// Warp-parallel decay prefix scan, block-recursive 32x32 unit-lower-triangular inversion,
// TF32 Tensor-Core m16n8k8 chunked WY recurrence, splitv4 + cp.async + float4 state staging.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FG_CHUNK = 32;
constexpr int FG_D128 = 128;

__device__ __forceinline__ unsigned fg_f32_to_tf32_bits(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
#else
    (void)x;
    return 0u;
#endif
}

__device__ __forceinline__ void fg_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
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

// Warp-parallel inclusive prefix scan over FG_CHUNK=32 decay gates.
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

// Block-recursive 4x(8x8) -> 2x(16x16) -> 32x32 unit-lower-triangular inversion T = (I + L)^{-1}.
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

// Stage 1 (D=128): Chunked WY preparation kernel using warp scan + 32x32 tril invert + TF32 m16n8k8.
struct FlashGdn2PrepSmem {
    __align__(16) float s_K[FG_CHUNK][FG_D128 + 4];
    __align__(16) float s_A_buf[FG_CHUNK][FG_D128 + 4];
    __align__(16) float s_M[FG_CHUNK][FG_CHUNK + 4];
    __align__(16) float s_tmp[16][20];
    float s_gate[FG_CHUNK];
    float s_beta[FG_CHUNK];
    float s_beta_exp[FG_CHUNK];
    float s_cg[FG_CHUNK + 1];
};
static_assert(sizeof(FlashGdn2PrepSmem) <= 48u * 1024u, "FlashGdn2PrepSmem exceeds 48 KiB");

__global__ void __launch_bounds__(256, 2)
flash_gdn2_prep_s128_kernel(
    int seq_len, int H,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ fq_q,
    float* __restrict__ fq_k,
    float* __restrict__ fq_u,
    float* __restrict__ fq_w,
    float* __restrict__ fq_a,
    float* __restrict__ fq_cg
) {
    __shared__ FlashGdn2PrepSmem smem;
    const int h = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (h >= H) return;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int t0 = c * FG_CHUNK;
    const int len = (t0 + FG_CHUNK <= seq_len) ? FG_CHUNK : (seq_len - t0);

    for (int r = warp; r < FG_CHUNK; r += 8) {
        if (r >= len) {
            if (lane == 0) {
                smem.s_beta[r] = 0.0f;
                smem.s_gate[r] = 0.0f;
            }
            for (int u = 0; u < 4; ++u) {
                const int d = lane + u * 32;
                smem.s_K[r][d] = 0.0f;
                smem.s_A_buf[r][d] = 0.0f;
            }
            continue;
        }
        const int tok = t0 + r;
        const float bv = beta[static_cast<size_t>(tok) * H + h];
        if (lane == 0) {
            const float av = alpha[static_cast<size_t>(tok) * H + h];
            smem.s_beta[r] = bv;
            smem.s_gate[r] = logf(fmaxf(av, 1e-20f));
        }
        const size_t off = (static_cast<size_t>(tok) * H + h) * FG_D128;
        const int d0 = lane * 4;
        const float4 k4 = *reinterpret_cast<const float4*>(k + off + d0);
        const float4 v4 = *reinterpret_cast<const float4*>(v + off + d0);
        *reinterpret_cast<float4*>(&smem.s_K[r][d0]) = k4;
        *reinterpret_cast<float4*>(&smem.s_A_buf[r][d0]) =
            make_float4(v4.x * bv, v4.y * bv, v4.z * bv, v4.w * bv);
    }
    __syncthreads();

    fg_scan_cg_warp(smem.s_gate, smem.s_cg, len, warp, lane);
    if (warp == 0) {
        smem.s_beta_exp[lane] = (lane < len) ? (smem.s_beta[lane] * __expf(smem.s_cg[lane + 1])) : 0.0f;
    }
    __syncthreads();

    // L = strictly lower (K @ K^T) * beta * exp(cg_r - cg_c) via TF32 m16n8k8
    {
        const int mt = warp >> 2;
        const int nt = warp & 3;
        const int m0 = mt * 16;
        const int n0 = nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int k0 = 0; k0 < FG_D128; k0 += 8) {
            const unsigned a0 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid][k0 + tid4]);
            const unsigned a1 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid + 8][k0 + tid4]);
            const unsigned a2 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid][k0 + tid4 + 4]);
            const unsigned a3 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid + 8][k0 + tid4 + 4]);
            const unsigned b0 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4]);
            const unsigned b1 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4 + 4]);
            fg_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int r_lo = m0 + gid;
        const int r_hi = m0 + gid + 8;
        const int c0 = n0 + tid4 * 2;
        const int c1 = c0 + 1;
        smem.s_M[r_lo][c0] = (r_lo < len && r_lo > c0)
                                 ? (d0 * smem.s_beta[r_lo] * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1]))
                                 : 0.0f;
        smem.s_M[r_lo][c1] = (r_lo < len && r_lo > c1)
                                 ? (d1 * smem.s_beta[r_lo] * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1]))
                                 : 0.0f;
        smem.s_M[r_hi][c0] = (r_hi < len && r_hi > c0)
                                 ? (d2 * smem.s_beta[r_hi] * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1]))
                                 : 0.0f;
        smem.s_M[r_hi][c1] = (r_hi < len && r_hi > c1)
                                 ? (d3 * smem.s_beta[r_hi] * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1]))
                                 : 0.0f;
    }
    __syncthreads();

    fg_invert_32x32_tril(smem.s_M, smem.s_tmp, len, tx, warp, lane);

    const size_t ch_idx = static_cast<size_t>(c) * H + h;
    const size_t slab_base = ch_idx * FG_CHUNK * FG_D128;

    // U = T @ (V * beta) -> fq_u, W = T @ (K * beta * exp(cg)) -> fq_w
    for (int tile = warp; tile < 32; tile += 8) {
        const int mt = tile >> 4;
        const int nt = tile & 15;
        const int m0 = mt * 16;
        const int n0 = nt * 8;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        for (int k0 = 0; k0 < FG_CHUNK; k0 += 8) {
            const unsigned a0 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid][k0 + tid4]);
            const unsigned a1 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid + 8][k0 + tid4]);
            const unsigned a2 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid][k0 + tid4 + 4]);
            const unsigned a3 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid + 8][k0 + tid4 + 4]);
            const unsigned bu0 = fg_f32_to_tf32_bits(smem.s_A_buf[k0 + tid4][n0 + gid]);
            const unsigned bu1 = fg_f32_to_tf32_bits(smem.s_A_buf[k0 + tid4 + 4][n0 + gid]);
            fg_mma_m16n8k8_tf32(u0, u1, u2, u3, a0, a1, a2, a3, bu0, bu1);

            const float s_lo = smem.s_beta_exp[k0 + tid4];
            const float s_hi = smem.s_beta_exp[k0 + tid4 + 4];
            const unsigned bw0 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4][n0 + gid] * s_lo);
            const unsigned bw1 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4 + 4][n0 + gid] * s_hi);
            fg_mma_m16n8k8_tf32(w0, w1, w2, w3, a0, a1, a2, a3, bw0, bw1);
        }
        const int c0 = n0 + tid4 * 2;
        const size_t r0 = slab_base + static_cast<size_t>(m0 + gid) * FG_D128 + c0;
        const size_t r1 = slab_base + static_cast<size_t>(m0 + gid + 8) * FG_D128 + c0;
        *reinterpret_cast<float2*>(fq_u + r0) = make_float2(u0, u1);
        *reinterpret_cast<float2*>(fq_u + r1) = make_float2(u2, u3);
        *reinterpret_cast<float2*>(fq_w + r0) = make_float2(w0, w1);
        *reinterpret_cast<float2*>(fq_w + r1) = make_float2(w2, w3);
    }
    __syncthreads();

    // Load Q into smem.s_A_buf (s_A_buf is free now) and write K, Q slabs
    for (int r = warp; r < FG_CHUNK; r += 8) {
        const int d0 = lane * 4;
        float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < len) {
            const size_t off = (static_cast<size_t>(t0 + r) * H + h) * FG_D128 + d0;
            q4 = *reinterpret_cast<const float4*>(q + off);
        }
        *reinterpret_cast<float4*>(&smem.s_A_buf[r][d0]) = q4;
        const size_t dst = slab_base + static_cast<size_t>(r) * FG_D128 + d0;
        *reinterpret_cast<float4*>(fq_q + dst) = q4;
        *reinterpret_cast<float4*>(fq_k + dst) = *reinterpret_cast<const float4*>(&smem.s_K[r][d0]);
    }
    __syncthreads();

    // A = causal((Q * exp(cg)) @ (K * exp(-cg))^T) -> fq_a
    {
        const int mt = warp >> 2;
        const int nt = warp & 3;
        const int m0 = mt * 16;
        const int n0 = nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int k0 = 0; k0 < FG_D128; k0 += 8) {
            const unsigned a0 = fg_f32_to_tf32_bits(smem.s_A_buf[m0 + gid][k0 + tid4]);
            const unsigned a1 = fg_f32_to_tf32_bits(smem.s_A_buf[m0 + gid + 8][k0 + tid4]);
            const unsigned a2 = fg_f32_to_tf32_bits(smem.s_A_buf[m0 + gid][k0 + tid4 + 4]);
            const unsigned a3 = fg_f32_to_tf32_bits(smem.s_A_buf[m0 + gid + 8][k0 + tid4 + 4]);
            const unsigned b0 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4]);
            const unsigned b1 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4 + 4]);
            fg_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int r_lo = m0 + gid;
        const int r_hi = m0 + gid + 8;
        const int c0 = n0 + tid4 * 2;
        const int c1 = c0 + 1;
        const size_t a_base = ch_idx * (FG_CHUNK * FG_CHUNK);
        fq_a[a_base + static_cast<size_t>(r_lo) * FG_CHUNK + c0] =
            (r_lo < len && r_lo >= c0) ? (d0 * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1])) : 0.0f;
        fq_a[a_base + static_cast<size_t>(r_lo) * FG_CHUNK + c1] =
            (r_lo < len && r_lo >= c1) ? (d1 * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        fq_a[a_base + static_cast<size_t>(r_hi) * FG_CHUNK + c0] =
            (r_hi < len && r_hi >= c0) ? (d2 * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1])) : 0.0f;
        fq_a[a_base + static_cast<size_t>(r_hi) * FG_CHUNK + c1] =
            (r_hi < len && r_hi >= c1) ? (d3 * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1])) : 0.0f;
    }
    if (tx < FG_CHUNK + 1) {
        fq_cg[ch_idx * (FG_CHUNK + 1) + tx] = smem.s_cg[tx];
    }
}

// Stage 2 (D=128): SplitV4 recurrence with cp.async + float4 state staging + TF32 m16n8k8.
struct FlashGdn2SplitV4Smem {
    __align__(16) float s_BUF[FG_CHUNK][FG_D128 + 4];
    __align__(16) float s_UR[FG_CHUNK][32 + 4];
    __align__(16) float s_part[3][FG_CHUNK][32 + 4];
    __align__(16) float s_A[FG_CHUNK][FG_CHUNK + 4];
    float s_cg[FG_CHUNK + 1];
};
static_assert(sizeof(FlashGdn2SplitV4Smem) <= 48u * 1024u, "FlashGdn2SplitV4Smem exceeds 48 KiB");

__global__ void __launch_bounds__(256, 2)
flash_gdn2_recur_splitv4_s128_kernel(
    int seq_len, int H,
    const float* __restrict__ state0,
    const float* __restrict__ fq_q,
    const float* __restrict__ fq_k,
    const float* __restrict__ fq_u,
    const float* __restrict__ fq_w,
    const float* __restrict__ fq_a,
    const float* __restrict__ fq_cg,
    float* __restrict__ out
) {
    __shared__ FlashGdn2SplitV4Smem smem;
    const int h = static_cast<int>(blockIdx.x);
    const int vb = static_cast<int>(blockIdx.y);
    if (h >= H || vb >= 4) return;
    const int v_off = vb * 32;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wt = warp >> 1;
    const int wf = warp & 1;
    const int k_off = wt * 32;
    const int v_local = wf * 16;

    // Load initial state0[h, 0..127, v_off..v_off+31] via float4 cp.async into s_BUF alias.
    float* s_H_init = &smem.s_BUF[0][0];
    const size_t st_head_off = static_cast<size_t>(h) * FG_D128 * FG_D128;
    for (int idx = tx; idx < 1024; idx += 256) {
        const int r = idx >> 3;
        const int c4 = (idx & 7) << 2;
        fg_cp16(&s_H_init[static_cast<size_t>(r) * 32 + c4],
                state0 + st_head_off + static_cast<size_t>(r) * FG_D128 + v_off + c4);
    }
    fg_cp_commit();
    fg_cp_wait<0>();
    __syncthreads();

    // Hold H[k_off..k_off+31, v_global..v_global+15] in registers in m16n8k8 B-fragment layout.
    float h_reg[4][2][2];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kr0 = k_off + ks * 8 + tid4;
        const int kr1 = kr0 + 4;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nc = v_local + nt * 8 + gid;
            h_reg[ks][nt][0] = s_H_init[kr0 * 32 + nc];
            h_reg[ks][nt][1] = s_H_init[kr1 * 32 + nc];
        }
    }
    __syncthreads();

    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * FG_CHUNK;
        const int len = (t0 + FG_CHUNK <= seq_len) ? FG_CHUNK : (seq_len - t0);
        const size_t ch_idx = static_cast<size_t>(c) * H + h;
        const size_t slab_base = ch_idx * FG_CHUNK * FG_D128;

        for (int idx = tx; idx < 1024; idx += 256) {
            const int r = idx >> 5;
            const int d = (idx & 31) << 2;
            fg_cp16(&smem.s_BUF[r][d], fq_w + slab_base + static_cast<size_t>(r) * FG_D128 + d);
        }
        fg_cp16(&smem.s_UR[tx >> 3][(tx & 7) << 2],
                fq_u + slab_base + static_cast<size_t>(tx >> 3) * FG_D128 + v_off + ((tx & 7) << 2));
        fg_cp16(&smem.s_A[tx >> 3][(tx & 7) << 2],
                fq_a + ch_idx * (FG_CHUNK * FG_CHUNK) + static_cast<size_t>(tx >> 3) * FG_CHUNK +
                    ((tx & 7) << 2));
        fg_cp_commit();
        if (tx < FG_CHUNK + 1) {
            smem.s_cg[tx] = fq_cg[ch_idx * (FG_CHUNK + 1) + tx];
        }
        fg_cp_wait<0>();
        __syncthreads();

        float hw0[2][4];
        float hw1[2][4];
        const int c_lo = v_local + tid4 * 2;
        const int c_hi = v_local + 8 + tid4 * 2;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = mt * 16;
            hw0[mt][0] = 0.0f; hw0[mt][1] = 0.0f; hw0[mt][2] = 0.0f; hw0[mt][3] = 0.0f;
            hw1[mt][0] = 0.0f; hw1[mt][1] = 0.0f; hw1[mt][2] = 0.0f; hw1[mt][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_off + ks * 8;
                const unsigned a0 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid][k0 + tid4]);
                const unsigned a1 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid + 8][k0 + tid4]);
                const unsigned a2 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid][k0 + tid4 + 4]);
                const unsigned a3 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid + 8][k0 + tid4 + 4]);
                fg_mma_m16n8k8_tf32(hw0[mt][0], hw0[mt][1], hw0[mt][2], hw0[mt][3], a0, a1, a2, a3,
                                    fg_f32_to_tf32_bits(h_reg[ks][0][0]),
                                    fg_f32_to_tf32_bits(h_reg[ks][0][1]));
                fg_mma_m16n8k8_tf32(hw1[mt][0], hw1[mt][1], hw1[mt][2], hw1[mt][3], a0, a1, a2, a3,
                                    fg_f32_to_tf32_bits(h_reg[ks][1][0]),
                                    fg_f32_to_tf32_bits(h_reg[ks][1][1]));
            }
            if (mt != wt) {
                const int slot = (wt < mt) ? wt : (wt - 1);
                smem.s_part[slot][m0 + gid][c_lo + 0] = hw0[mt][0];
                smem.s_part[slot][m0 + gid][c_lo + 1] = hw0[mt][1];
                smem.s_part[slot][m0 + gid + 8][c_lo + 0] = hw0[mt][2];
                smem.s_part[slot][m0 + gid + 8][c_lo + 1] = hw0[mt][3];
                smem.s_part[slot][m0 + gid][c_hi + 0] = hw1[mt][0];
                smem.s_part[slot][m0 + gid][c_hi + 1] = hw1[mt][1];
                smem.s_part[slot][m0 + gid + 8][c_hi + 0] = hw1[mt][2];
                smem.s_part[slot][m0 + gid + 8][c_hi + 1] = hw1[mt][3];
            }
        }
        __syncthreads();

        for (int idx = tx; idx < 1024; idx += 256) {
            const int r = idx >> 5;
            const int d = (idx & 31) << 2;
            fg_cp16(&smem.s_BUF[r][d], fq_q + slab_base + static_cast<size_t>(r) * FG_D128 + d);
        }
        fg_cp_commit();
        if (wt < 2) {
            const int mt = wt;
            const int m0 = mt * 16;
            smem.s_UR[m0 + gid][c_lo + 0] -= hw0[mt][0] + smem.s_part[0][m0 + gid][c_lo + 0] +
                                               smem.s_part[1][m0 + gid][c_lo + 0] +
                                               smem.s_part[2][m0 + gid][c_lo + 0];
            smem.s_UR[m0 + gid][c_lo + 1] -= hw0[mt][1] + smem.s_part[0][m0 + gid][c_lo + 1] +
                                               smem.s_part[1][m0 + gid][c_lo + 1] +
                                               smem.s_part[2][m0 + gid][c_lo + 1];
            smem.s_UR[m0 + gid + 8][c_lo + 0] -= hw0[mt][2] + smem.s_part[0][m0 + gid + 8][c_lo + 0] +
                                                   smem.s_part[1][m0 + gid + 8][c_lo + 0] +
                                                   smem.s_part[2][m0 + gid + 8][c_lo + 0];
            smem.s_UR[m0 + gid + 8][c_lo + 1] -= hw0[mt][3] + smem.s_part[0][m0 + gid + 8][c_lo + 1] +
                                                   smem.s_part[1][m0 + gid + 8][c_lo + 1] +
                                                   smem.s_part[2][m0 + gid + 8][c_lo + 1];
            smem.s_UR[m0 + gid][c_hi + 0] -= hw1[mt][0] + smem.s_part[0][m0 + gid][c_hi + 0] +
                                               smem.s_part[1][m0 + gid][c_hi + 0] +
                                               smem.s_part[2][m0 + gid][c_hi + 0];
            smem.s_UR[m0 + gid][c_hi + 1] -= hw1[mt][1] + smem.s_part[0][m0 + gid][c_hi + 1] +
                                               smem.s_part[1][m0 + gid][c_hi + 1] +
                                               smem.s_part[2][m0 + gid][c_hi + 1];
            smem.s_UR[m0 + gid + 8][c_hi + 0] -= hw1[mt][2] + smem.s_part[0][m0 + gid + 8][c_hi + 0] +
                                                   smem.s_part[1][m0 + gid + 8][c_hi + 0] +
                                                   smem.s_part[2][m0 + gid + 8][c_hi + 0];
            smem.s_UR[m0 + gid + 8][c_hi + 1] -= hw1[mt][3] + smem.s_part[0][m0 + gid + 8][c_hi + 1] +
                                                   smem.s_part[1][m0 + gid + 8][c_hi + 1] +
                                                   smem.s_part[2][m0 + gid + 8][c_hi + 1];
        }
        fg_cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = mt * 16;
            hw0[mt][0] = 0.0f; hw0[mt][1] = 0.0f; hw0[mt][2] = 0.0f; hw0[mt][3] = 0.0f;
            hw1[mt][0] = 0.0f; hw1[mt][1] = 0.0f; hw1[mt][2] = 0.0f; hw1[mt][3] = 0.0f;
            const float eg_lo = __expf(smem.s_cg[m0 + gid + 1]);
            const float eg_hi = __expf(smem.s_cg[m0 + gid + 9]);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_off + ks * 8;
                const unsigned a0 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid][k0 + tid4]);
                const unsigned a1 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid + 8][k0 + tid4]);
                const unsigned a2 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid][k0 + tid4 + 4]);
                const unsigned a3 = fg_f32_to_tf32_bits(smem.s_BUF[m0 + gid + 8][k0 + tid4 + 4]);
                fg_mma_m16n8k8_tf32(hw0[mt][0], hw0[mt][1], hw0[mt][2], hw0[mt][3], a0, a1, a2, a3,
                                    fg_f32_to_tf32_bits(h_reg[ks][0][0]),
                                    fg_f32_to_tf32_bits(h_reg[ks][0][1]));
                fg_mma_m16n8k8_tf32(hw1[mt][0], hw1[mt][1], hw1[mt][2], hw1[mt][3], a0, a1, a2, a3,
                                    fg_f32_to_tf32_bits(h_reg[ks][1][0]),
                                    fg_f32_to_tf32_bits(h_reg[ks][1][1]));
            }
            hw0[mt][0] *= eg_lo; hw0[mt][1] *= eg_lo; hw0[mt][2] *= eg_hi; hw0[mt][3] *= eg_hi;
            hw1[mt][0] *= eg_lo; hw1[mt][1] *= eg_lo; hw1[mt][2] *= eg_hi; hw1[mt][3] *= eg_hi;
            if (mt != wt) {
                const int slot = (wt < mt) ? wt : (wt - 1);
                smem.s_part[slot][m0 + gid][c_lo + 0] = hw0[mt][0];
                smem.s_part[slot][m0 + gid][c_lo + 1] = hw0[mt][1];
                smem.s_part[slot][m0 + gid + 8][c_lo + 0] = hw0[mt][2];
                smem.s_part[slot][m0 + gid + 8][c_lo + 1] = hw0[mt][3];
                smem.s_part[slot][m0 + gid][c_hi + 0] = hw1[mt][0];
                smem.s_part[slot][m0 + gid][c_hi + 1] = hw1[mt][1];
                smem.s_part[slot][m0 + gid + 8][c_hi + 0] = hw1[mt][2];
                smem.s_part[slot][m0 + gid + 8][c_hi + 1] = hw1[mt][3];
            }
        }
        __syncthreads();

        for (int idx = tx; idx < 1024; idx += 256) {
            const int r = idx >> 5;
            const int d = (idx & 31) << 2;
            fg_cp16(&smem.s_BUF[r][d], fq_k + slab_base + static_cast<size_t>(r) * FG_D128 + d);
        }
        fg_cp_commit();
        if (wt < 2) {
            const int mt = wt;
            const int m0 = mt * 16;
            float o0[4] = {
                hw0[mt][0] + smem.s_part[0][m0 + gid][c_lo + 0] + smem.s_part[1][m0 + gid][c_lo + 0] +
                    smem.s_part[2][m0 + gid][c_lo + 0],
                hw0[mt][1] + smem.s_part[0][m0 + gid][c_lo + 1] + smem.s_part[1][m0 + gid][c_lo + 1] +
                    smem.s_part[2][m0 + gid][c_lo + 1],
                hw0[mt][2] + smem.s_part[0][m0 + gid + 8][c_lo + 0] +
                    smem.s_part[1][m0 + gid + 8][c_lo + 0] + smem.s_part[2][m0 + gid + 8][c_lo + 0],
                hw0[mt][3] + smem.s_part[0][m0 + gid + 8][c_lo + 1] +
                    smem.s_part[1][m0 + gid + 8][c_lo + 1] + smem.s_part[2][m0 + gid + 8][c_lo + 1]
            };
            float o1[4] = {
                hw1[mt][0] + smem.s_part[0][m0 + gid][c_hi + 0] + smem.s_part[1][m0 + gid][c_hi + 0] +
                    smem.s_part[2][m0 + gid][c_hi + 0],
                hw1[mt][1] + smem.s_part[0][m0 + gid][c_hi + 1] + smem.s_part[1][m0 + gid][c_hi + 1] +
                    smem.s_part[2][m0 + gid][c_hi + 1],
                hw1[mt][2] + smem.s_part[0][m0 + gid + 8][c_hi + 0] +
                    smem.s_part[1][m0 + gid + 8][c_hi + 0] + smem.s_part[2][m0 + gid + 8][c_hi + 0],
                hw1[mt][3] + smem.s_part[0][m0 + gid + 8][c_hi + 1] +
                    smem.s_part[1][m0 + gid + 8][c_hi + 1] + smem.s_part[2][m0 + gid + 8][c_hi + 1]
            };
            for (int k0 = 0; k0 < FG_CHUNK; k0 += 8) {
                const unsigned a0 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid][k0 + tid4]);
                const unsigned a1 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid + 8][k0 + tid4]);
                const unsigned a2 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid][k0 + tid4 + 4]);
                const unsigned a3 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid + 8][k0 + tid4 + 4]);
                const unsigned b0_lo = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4][v_local + gid]);
                const unsigned b1_lo = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4 + 4][v_local + gid]);
                fg_mma_m16n8k8_tf32(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b0_lo, b1_lo);
                const unsigned b0_hi = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4][v_local + 8 + gid]);
                const unsigned b1_hi = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4 + 4][v_local + 8 + gid]);
                fg_mma_m16n8k8_tf32(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b0_hi, b1_hi);
            }
            const int r0 = m0 + gid;
            const int r1 = r0 + 8;
            const size_t nv = static_cast<size_t>(H) * FG_D128;
            if (r0 < len) {
                const size_t base = static_cast<size_t>(t0 + r0) * nv + static_cast<size_t>(h) * FG_D128 + v_off;
                *reinterpret_cast<float2*>(out + base + c_lo) = make_float2(o0[0], o0[1]);
                *reinterpret_cast<float2*>(out + base + c_hi) = make_float2(o1[0], o1[1]);
            }
            if (r1 < len) {
                const size_t base = static_cast<size_t>(t0 + r1) * nv + static_cast<size_t>(h) * FG_D128 + v_off;
                *reinterpret_cast<float2*>(out + base + c_lo) = make_float2(o0[2], o0[3]);
                *reinterpret_cast<float2*>(out + base + c_hi) = make_float2(o1[2], o1[3]);
            }
        }
        fg_cp_wait<0>();
        __syncthreads();

        // Update H = gend * H + (K * exp(cg_end - cg))^T @ R via in-register warp transpose
        {
            const float cg_end = smem.s_cg[len];
            const float gend = __expf(cg_end);
            const int src_lo = tid4 * 4 + (gid >> 1);
            const int src_hi = (tid4 + 4) * 4 + (gid >> 1);
            const bool odd_n = (gid & 1) != 0;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int k_row0 = k_off + mt * 16 + gid;
                const int k_row1 = k_row0 + 8;
                float dh0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dh1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 8) {
                    const float ek0 = (k0 + tid4 < len) ? __expf(cg_end - smem.s_cg[k0 + tid4 + 1]) : 0.0f;
                    const float ek1 = (k0 + tid4 + 4 < len) ? __expf(cg_end - smem.s_cg[k0 + tid4 + 5]) : 0.0f;
                    const unsigned a0 = fg_f32_to_tf32_bits(smem.s_BUF[k0 + tid4][k_row0] * ek0);
                    const unsigned a1 = fg_f32_to_tf32_bits(smem.s_BUF[k0 + tid4][k_row1] * ek0);
                    const unsigned a2 = fg_f32_to_tf32_bits(smem.s_BUF[k0 + tid4 + 4][k_row0] * ek1);
                    const unsigned a3 = fg_f32_to_tf32_bits(smem.s_BUF[k0 + tid4 + 4][k_row1] * ek1);
                    const unsigned b0_lo = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4][v_local + gid]);
                    const unsigned b1_lo = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4 + 4][v_local + gid]);
                    fg_mma_m16n8k8_tf32(dh0[0], dh0[1], dh0[2], dh0[3], a0, a1, a2, a3, b0_lo, b1_lo);
                    const unsigned b0_hi = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4][v_local + 8 + gid]);
                    const unsigned b1_hi = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4 + 4][v_local + 8 + gid]);
                    fg_mma_m16n8k8_tf32(dh1[0], dh1[1], dh1[2], dh1[3], a0, a1, a2, a3, b0_hi, b1_hi);
                }
                const float* dh_ptrs[2] = {dh0, dh1};
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const float d0_val = odd_n ? dh_ptrs[nt][1] : dh_ptrs[nt][0];
                    const float d2_val = odd_n ? dh_ptrs[nt][3] : dh_ptrs[nt][2];
                    const float r0_lo = __shfl_sync(0xffffffffu, d0_val, src_lo);
                    const float r0_hi = __shfl_sync(0xffffffffu, d0_val, src_hi);
                    const float r1_lo = __shfl_sync(0xffffffffu, d2_val, src_lo);
                    const float r1_hi = __shfl_sync(0xffffffffu, d2_val, src_hi);
                    const int ks0 = mt * 2;
                    const int ks1 = mt * 2 + 1;
                    h_reg[ks0][nt][0] = h_reg[ks0][nt][0] * gend + r0_lo;
                    h_reg[ks0][nt][1] = h_reg[ks0][nt][1] * gend + r0_hi;
                    h_reg[ks1][nt][0] = h_reg[ks1][nt][0] * gend + r1_lo;
                    h_reg[ks1][nt][1] = h_reg[ks1][nt][1] * gend + r1_hi;
                }
            }
            __syncthreads();
        }
    }
}

// Single-pass fused Flash-GDN2 kernel for D=32 (verify shape) using warp scan + 32x32 tril + TF32 m16n8k8.
struct FlashGdn2D32Smem {
    __align__(16) float s_Q[FG_CHUNK][36];
    __align__(16) float s_K[FG_CHUNK][36];
    __align__(16) float s_V[FG_CHUNK][36];
    __align__(16) float s_UR[FG_CHUNK][36];
    __align__(16) float s_M[FG_CHUNK][FG_CHUNK + 4];
    __align__(16) float s_A[FG_CHUNK][FG_CHUNK + 4];
    __align__(16) float s_tmp[16][20];
    float s_gate[FG_CHUNK];
    float s_beta[FG_CHUNK];
    float s_cg[FG_CHUNK + 1];
};
static_assert(sizeof(FlashGdn2D32Smem) <= 48u * 1024u, "FlashGdn2D32Smem exceeds 48 KiB");

__global__ void __launch_bounds__(256, 2)
flash_gdn2_fused_d32_kernel(
    int seq_len, int H,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    __shared__ FlashGdn2D32Smem smem;
    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) return;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wt = warp >> 1;   // 0..3 -> 4 k-slices of 8 (0..31) -> wait: 2 mt=16 tiles? Use wt in 0..1 (16 cols of V), wf in 0..3!
    // Map 8 warps cleanly: warp 0..3 own V-cols [warp*8 .. warp*8+7]; or warp 0..3 own mt=0 (V 0..31) and warp 4..7?
    // Even simpler: 4 warps (warp 0..3) own V-cols [warp*8 .. warp*8+7] across all 32 K-rows (ks = 0..3),
    // and warp 0..7 cooperate on prep/invert/GEMMs!
    (void)wt;
    const int v_col0 = warp * 8;
    const size_t st_head_off = static_cast<size_t>(h) * 32 * 32;
    for (int idx = tx; idx < 256; idx += 256) {
        const int r = idx >> 3;
        const int c4 = (idx & 7) << 2;
        fg_cp16(&smem.s_UR[r][c4], state0 + st_head_off + static_cast<size_t>(r) * 32 + c4);
    }
    fg_cp_commit();
    fg_cp_wait<0>();
    __syncthreads();

    // Only warps 0..3 hold H[0..31, warp*8..warp*8+7] in registers (ks = 0..3 -> 8 floats/thread)
    float h_reg[4][2];
    if (warp < 4) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kr0 = ks * 8 + tid4;
            const int kr1 = kr0 + 4;
            h_reg[ks][0] = smem.s_UR[kr0][v_col0 + gid];
            h_reg[ks][1] = smem.s_UR[kr1][v_col0 + gid];
        }
    }
    __syncthreads();

    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * FG_CHUNK;
        const int len = (t0 + FG_CHUNK <= seq_len) ? FG_CHUNK : (seq_len - t0);

        for (int r = warp; r < FG_CHUNK; r += 8) {
            if (r >= len) {
                if (lane == 0) {
                    smem.s_beta[r] = 0.0f;
                    smem.s_gate[r] = 0.0f;
                }
                smem.s_Q[r][lane] = 0.0f;
                smem.s_K[r][lane] = 0.0f;
                smem.s_V[r][lane] = 0.0f;
            } else {
                const int tok = t0 + r;
                const float bv = beta[static_cast<size_t>(tok) * H + h];
                if (lane == 0) {
                    smem.s_beta[r] = bv;
                    smem.s_gate[r] = logf(fmaxf(alpha[static_cast<size_t>(tok) * H + h], 1e-20f));
                }
                const size_t off = (static_cast<size_t>(tok) * H + h) * 32;
                smem.s_Q[r][lane] = q[off + lane];
                smem.s_K[r][lane] = k[off + lane];
                smem.s_V[r][lane] = v[off + lane] * bv;
            }
        }
        __syncthreads();

        fg_scan_cg_warp(smem.s_gate, smem.s_cg, len, warp, lane);
        __syncthreads();

        // L = strict lower(K @ K^T * beta * exp(cg))
        {
            const int mt = warp >> 2;
            const int nt = warp & 3;
            const int m0 = mt * 16;
            const int n0 = nt * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < 32; k0 += 8) {
                const unsigned a0 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid][k0 + tid4]);
                const unsigned a1 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid + 8][k0 + tid4]);
                const unsigned a2 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid][k0 + tid4 + 4]);
                const unsigned a3 = fg_f32_to_tf32_bits(smem.s_K[m0 + gid + 8][k0 + tid4 + 4]);
                const unsigned b0 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4]);
                const unsigned b1 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4 + 4]);
                fg_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const int r_lo = m0 + gid;
            const int r_hi = m0 + gid + 8;
            const int c0 = n0 + tid4 * 2;
            const int c1 = c0 + 1;
            smem.s_M[r_lo][c0] = (r_lo < len && r_lo > c0)
                                     ? (d0 * smem.s_beta[r_lo] * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1]))
                                     : 0.0f;
            smem.s_M[r_lo][c1] = (r_lo < len && r_lo > c1)
                                     ? (d1 * smem.s_beta[r_lo] * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1]))
                                     : 0.0f;
            smem.s_M[r_hi][c0] = (r_hi < len && r_hi > c0)
                                     ? (d2 * smem.s_beta[r_hi] * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1]))
                                     : 0.0f;
            smem.s_M[r_hi][c1] = (r_hi < len && r_hi > c1)
                                     ? (d3 * smem.s_beta[r_hi] * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1]))
                                     : 0.0f;
        }
        __syncthreads();

        fg_invert_32x32_tril(smem.s_M, smem.s_tmp, len, tx, warp, lane);

        // U = T @ (V * beta) -> s_UR, W = T @ (K * beta * exp(cg)) -> s_V (reused), A = Q @ K^T -> s_A
        {
            const int mt = warp >> 2;
            const int nt = warp & 3;
            const int m0 = mt * 16;
            const int n0 = nt * 8;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            for (int k0 = 0; k0 < FG_CHUNK; k0 += 8) {
                const unsigned a0 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid][k0 + tid4]);
                const unsigned a1 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid + 8][k0 + tid4]);
                const unsigned a2 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid][k0 + tid4 + 4]);
                const unsigned a3 = fg_f32_to_tf32_bits(smem.s_M[m0 + gid + 8][k0 + tid4 + 4]);
                const unsigned bu0 = fg_f32_to_tf32_bits(smem.s_V[k0 + tid4][n0 + gid]);
                const unsigned bu1 = fg_f32_to_tf32_bits(smem.s_V[k0 + tid4 + 4][n0 + gid]);
                fg_mma_m16n8k8_tf32(u0, u1, u2, u3, a0, a1, a2, a3, bu0, bu1);

                const float s_lo = (k0 + tid4 < len) ? (smem.s_beta[k0 + tid4] * __expf(smem.s_cg[k0 + tid4 + 1])) : 0.0f;
                const float s_hi = (k0 + tid4 + 4 < len) ? (smem.s_beta[k0 + tid4 + 4] * __expf(smem.s_cg[k0 + tid4 + 5])) : 0.0f;
                const unsigned bw0 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4][n0 + gid] * s_lo);
                const unsigned bw1 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4 + 4][n0 + gid] * s_hi);
                fg_mma_m16n8k8_tf32(w0, w1, w2, w3, a0, a1, a2, a3, bw0, bw1);

                const unsigned qa0 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid][k0 + tid4]);
                const unsigned qa1 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid + 8][k0 + tid4]);
                const unsigned qa2 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid][k0 + tid4 + 4]);
                const unsigned qa3 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid + 8][k0 + tid4 + 4]);
                const unsigned kb0 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4]);
                const unsigned kb1 = fg_f32_to_tf32_bits(smem.s_K[n0 + gid][k0 + tid4 + 4]);
                fg_mma_m16n8k8_tf32(qk0, qk1, qk2, qk3, qa0, qa1, qa2, qa3, kb0, kb1);
            }
            const int c0 = n0 + tid4 * 2;
            const int r_lo = m0 + gid;
            const int r_hi = m0 + gid + 8;
            smem.s_UR[r_lo][c0] = u0;
            smem.s_UR[r_lo][c0 + 1] = u1;
            smem.s_UR[r_hi][c0] = u2;
            smem.s_UR[r_hi][c0 + 1] = u3;
            __syncthreads();
            smem.s_V[r_lo][c0] = w0;
            smem.s_V[r_lo][c0 + 1] = w1;
            smem.s_V[r_hi][c0] = w2;
            smem.s_V[r_hi][c0 + 1] = w3;

            const int c1 = c0 + 1;
            smem.s_A[r_lo][c0] = (r_lo < len && r_lo >= c0) ? (qk0 * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_A[r_lo][c1] = (r_lo < len && r_lo >= c1) ? (qk1 * __expf(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1])) : 0.0f;
            smem.s_A[r_hi][c0] = (r_hi < len && r_hi >= c0) ? (qk2 * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_A[r_hi][c1] = (r_hi < len && r_hi >= c1) ? (qk3 * __expf(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        }
        __syncthreads();

        // R = U - W @ H -> s_UR (warps 0..3 own V-cols 0..31)
        if (warp < 4) {
            const int c_lo = v_col0 + tid4 * 2;
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                float hw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k0 = ks * 8;
                    const unsigned a0 = fg_f32_to_tf32_bits(smem.s_V[m0 + gid][k0 + tid4]);
                    const unsigned a1 = fg_f32_to_tf32_bits(smem.s_V[m0 + gid + 8][k0 + tid4]);
                    const unsigned a2 = fg_f32_to_tf32_bits(smem.s_V[m0 + gid][k0 + tid4 + 4]);
                    const unsigned a3 = fg_f32_to_tf32_bits(smem.s_V[m0 + gid + 8][k0 + tid4 + 4]);
                    fg_mma_m16n8k8_tf32(hw[0], hw[1], hw[2], hw[3], a0, a1, a2, a3,
                                        fg_f32_to_tf32_bits(h_reg[ks][0]),
                                        fg_f32_to_tf32_bits(h_reg[ks][1]));
                }
                smem.s_UR[m0 + gid][c_lo + 0] -= hw[0];
                smem.s_UR[m0 + gid][c_lo + 1] -= hw[1];
                smem.s_UR[m0 + gid + 8][c_lo + 0] -= hw[2];
                smem.s_UR[m0 + gid + 8][c_lo + 1] -= hw[3];
            }
        }
        __syncthreads();

        // O = (Q * eg) @ H + A @ R -> out; and H = gend * H + (K_scaled)^T @ R
        if (warp < 4) {
            const int c_lo = v_col0 + tid4 * 2;
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k0 = ks * 8;
                    const unsigned a0 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid][k0 + tid4]);
                    const unsigned a1 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid + 8][k0 + tid4]);
                    const unsigned a2 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid][k0 + tid4 + 4]);
                    const unsigned a3 = fg_f32_to_tf32_bits(smem.s_Q[m0 + gid + 8][k0 + tid4 + 4]);
                    fg_mma_m16n8k8_tf32(o[0], o[1], o[2], o[3], a0, a1, a2, a3,
                                        fg_f32_to_tf32_bits(h_reg[ks][0]),
                                        fg_f32_to_tf32_bits(h_reg[ks][1]));
                }
                const float eg_lo = __expf(smem.s_cg[m0 + gid + 1]);
                const float eg_hi = __expf(smem.s_cg[m0 + gid + 9]);
                o[0] *= eg_lo;
                o[1] *= eg_lo;
                o[2] *= eg_hi;
                o[3] *= eg_hi;
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 8) {
                    const unsigned a0 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid][k0 + tid4]);
                    const unsigned a1 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid + 8][k0 + tid4]);
                    const unsigned a2 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid][k0 + tid4 + 4]);
                    const unsigned a3 = fg_f32_to_tf32_bits(smem.s_A[m0 + gid + 8][k0 + tid4 + 4]);
                    const unsigned b0 = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4][v_col0 + gid]);
                    const unsigned b1 = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4 + 4][v_col0 + gid]);
                    fg_mma_m16n8k8_tf32(o[0], o[1], o[2], o[3], a0, a1, a2, a3, b0, b1);
                }
                const int r0 = m0 + gid;
                const int r1 = r0 + 8;
                if (r0 < len) {
                    const size_t base = (static_cast<size_t>(t0 + r0) * H + h) * 32 + c_lo;
                    *reinterpret_cast<float2*>(out + base) = make_float2(o[0], o[1]);
                }
                if (r1 < len) {
                    const size_t base = (static_cast<size_t>(t0 + r1) * H + h) * 32 + c_lo;
                    *reinterpret_cast<float2*>(out + base) = make_float2(o[2], o[3]);
                }
            }

            const float cg_end = smem.s_cg[len];
            const float gend = __expf(cg_end);
            const int src_lo = tid4 * 4 + (gid >> 1);
            const int src_hi = (tid4 + 4) * 4 + (gid >> 1);
            const bool odd_n = (gid & 1) != 0;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int k_row0 = mt * 16 + gid;
                const int k_row1 = k_row0 + 8;
                float dh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 8) {
                    const float ek0 = (k0 + tid4 < len) ? __expf(cg_end - smem.s_cg[k0 + tid4 + 1]) : 0.0f;
                    const float ek1 = (k0 + tid4 + 4 < len) ? __expf(cg_end - smem.s_cg[k0 + tid4 + 5]) : 0.0f;
                    const unsigned a0 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4][k_row0] * ek0);
                    const unsigned a1 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4][k_row1] * ek0);
                    const unsigned a2 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4 + 4][k_row0] * ek1);
                    const unsigned a3 = fg_f32_to_tf32_bits(smem.s_K[k0 + tid4 + 4][k_row1] * ek1);
                    const unsigned b0 = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4][v_col0 + gid]);
                    const unsigned b1 = fg_f32_to_tf32_bits(smem.s_UR[k0 + tid4 + 4][v_col0 + gid]);
                    fg_mma_m16n8k8_tf32(dh[0], dh[1], dh[2], dh[3], a0, a1, a2, a3, b0, b1);
                }
                const float d0_val = odd_n ? dh[1] : dh[0];
                const float d2_val = odd_n ? dh[3] : dh[2];
                const float r0_lo = __shfl_sync(0xffffffffu, d0_val, src_lo);
                const float r0_hi = __shfl_sync(0xffffffffu, d0_val, src_hi);
                const float r1_lo = __shfl_sync(0xffffffffu, d2_val, src_lo);
                const float r1_hi = __shfl_sync(0xffffffffu, d2_val, src_hi);
                const int ks0 = mt * 2;
                const int ks1 = mt * 2 + 1;
                h_reg[ks0][0] = h_reg[ks0][0] * gend + r0_lo;
                h_reg[ks0][1] = h_reg[ks0][1] * gend + r0_hi;
                h_reg[ks1][0] = h_reg[ks1][0] * gend + r1_lo;
                h_reg[ks1][1] = h_reg[ks1][1] * gend + r1_hi;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
flash_gdn2_generic_kernel(
    int seq_len, int H, int D,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    const int h = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(threadIdx.x);
    if (h >= H || j >= D) return;

    extern __shared__ float smem[];
    float* sh_k = smem;
    float* sh_q = smem + D;
    float* sh_s = smem + 2 * D;

    const float* s0 = state0 + static_cast<size_t>(h) * D * D;
    for (int i = 0; i < D; ++i) sh_s[i * D + j] = s0[i * D + j];
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        const size_t off = (static_cast<size_t>(t) * H + h) * D;
        sh_k[j] = k[off + j];
        sh_q[j] = q[off + j];
        __syncthreads();

        const float a = alpha[t * H + h];
        const float b = beta[t * H + h];
        float pred = 0.0f;
        for (int i = 0; i < D; ++i) pred += sh_s[i * D + j] * sh_k[i];
        const float dj = b * (v[off + j] - a * pred);
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float nv = a * sh_s[i * D + j] + dj * sh_k[i];
            sh_s[i * D + j] = nv;
            acc += nv * sh_q[i];
        }
        out[off + j] = acc;
        __syncthreads();
    }
}

static float* g_fg_slab = nullptr;
static float* g_fg_a = nullptr;
static float* g_fg_cg = nullptr;
static size_t g_fg_slab_cap = 0;
static size_t g_fg_a_cap = 0;
static size_t g_fg_cg_cap = 0;

static bool fg_ensure_workspace(int seq_len, int H) {
    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    const size_t slab_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_D128;
    const size_t a_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_CHUNK;
    const size_t cg_elems = static_cast<size_t>(n_chunks) * H * (FG_CHUNK + 1);
    if (slab_elems > g_fg_slab_cap) {
        if (g_fg_slab) cudaFree(g_fg_slab);
        g_fg_slab = nullptr;
        g_fg_slab_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_fg_slab), 4u * slab_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_fg_slab_cap = slab_elems;
    }
    if (a_elems > g_fg_a_cap) {
        if (g_fg_a) cudaFree(g_fg_a);
        g_fg_a = nullptr;
        g_fg_a_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_fg_a), a_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_fg_a_cap = a_elems;
    }
    if (cg_elems > g_fg_cg_cap) {
        if (g_fg_cg) cudaFree(g_fg_cg);
        g_fg_cg = nullptr;
        g_fg_cg_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_fg_cg), cg_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_fg_cg_cap = cg_elems;
    }
    return true;
}

}  // namespace

extern "C" void gdn_prefill_flashqla_cuda_launch(
    int seq_len, int H, int D,
    const float* state0, const float* q, const float* k, const float* v,
    const float* alpha, const float* beta, float* out, cudaStream_t stream
) {
    if (seq_len <= 0 || H <= 0 || D <= 0) return;

    const bool ptrs_aligned16 =
        ((((uintptr_t)state0 | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)out) & 15u) == 0u);

    if (D == 32 && ptrs_aligned16) {
        flash_gdn2_fused_d32_kernel<<<H, 256, 0, stream>>>(
            seq_len, H, state0, q, k, v, alpha, beta, out
        );
        return;
    }

    if (D == FG_D128 && ptrs_aligned16 && fg_ensure_workspace(seq_len, H)) {
        const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
        const size_t slab_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_D128;
        float* fq_q = g_fg_slab;
        float* fq_k = g_fg_slab + slab_elems;
        float* fq_u = g_fg_slab + 2u * slab_elems;
        float* fq_w = g_fg_slab + 3u * slab_elems;
        dim3 prep_grid(static_cast<unsigned>(H), static_cast<unsigned>(n_chunks));
        flash_gdn2_prep_s128_kernel<<<prep_grid, 256, 0, stream>>>(
            seq_len, H, q, k, v, alpha, beta, fq_q, fq_k, fq_u, fq_w, g_fg_a, g_fg_cg
        );
        dim3 rec_grid(static_cast<unsigned>(H), 4u);
        flash_gdn2_recur_splitv4_s128_kernel<<<rec_grid, 256, 0, stream>>>(
            seq_len, H, state0, fq_q, fq_k, fq_u, fq_w, g_fg_a, g_fg_cg, out
        );
        return;
    }

    const size_t smem_bytes = static_cast<size_t>(D * D + 2 * D) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            flash_gdn2_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
    }
    flash_gdn2_generic_kernel<<<H, D, smem_bytes, stream>>>(
        seq_len, H, D, state0, q, k, v, alpha, beta, out
    );
}
