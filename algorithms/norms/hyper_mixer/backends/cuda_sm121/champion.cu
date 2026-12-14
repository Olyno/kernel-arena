// SM121 Hyper-Mixer Challenger (`hyper_rinv_tc_splitk`):
// Eliminates the 1 MB g_hm_normed global buffer & 32x redundant down_w DRAM reads:
// 1. hyper_mixer_rinv_kernel computes only g_rinv[rows * hc] (512B) via coalesced float4.
// 2. hyper_mixer_tc_splitk_kernel runs Split-K=48 CTAs across all 48 SMs, fuses
//    hidden * rinv * (1 + norm_w) on the fly into 3-term scaled FP16 mma.m16n8k16,
//    and reduces partials in-kernel before writing silu(acc * silu_scale).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kHmLoScale = 2048.0f;
constexpr float kHmInvLoScale = 1.0f / 2048.0f;
constexpr int kMaxSplitK = 96;

float* g_hm_rinv = nullptr;
size_t g_hm_rinv_cap = 0;
float* g_hm_part = nullptr;
size_t g_hm_part_cap = 0;
int* g_hm_done = nullptr;

float* g_hm_normed_fb = nullptr;
size_t g_hm_normed_fb_cap = 0;

bool ensure_tc_buffers(size_t rinv_elems, int split_k) {
    if (rinv_elems > g_hm_rinv_cap || g_hm_rinv == nullptr) {
        if (g_hm_rinv) cudaFree(g_hm_rinv);
        g_hm_rinv = nullptr;
        g_hm_rinv_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_hm_rinv), rinv_elems * sizeof(float)) != cudaSuccess) return false;
        g_hm_rinv_cap = rinv_elems;
    }
    const size_t part_elems = static_cast<size_t>(split_k) * 1024u;
    if (part_elems > g_hm_part_cap || g_hm_part == nullptr) {
        if (g_hm_part) cudaFree(g_hm_part);
        g_hm_part = nullptr;
        g_hm_part_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_hm_part), part_elems * sizeof(float)) != cudaSuccess) return false;
        g_hm_part_cap = part_elems;
    }
    if (g_hm_done == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&g_hm_done), sizeof(int)) != cudaSuccess) return false;
    }
    return true;
}

bool ensure_normed_fb(size_t elems) {
    if (elems <= g_hm_normed_fb_cap && g_hm_normed_fb != nullptr) return true;
    if (g_hm_normed_fb) cudaFree(g_hm_normed_fb);
    g_hm_normed_fb = nullptr;
    g_hm_normed_fb_cap = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_hm_normed_fb), elems * sizeof(float)) != cudaSuccess) return false;
    g_hm_normed_fb_cap = elems;
    return true;
}

__device__ __forceinline__ uint32_t hm_smem_u32(const void* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0u;
#endif
}

__device__ __forceinline__ void hm_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(hm_smem_u32(ptr)));
#else
    (void)ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void hm_mma_f16_m16n8k16(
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

__device__ __forceinline__ int hm_swz32(int row, int col) {
    return (((col >> 3) ^ ((row >> 1) & 3)) << 3) | (col & 7);
}

__device__ __forceinline__ void hm_split_f4(float4 v, uint2& hi_out, uint2& lo_out) {
    const __half h0 = __float2half_rn(v.x);
    const __half h1 = __float2half_rn(v.y);
    const __half h2 = __float2half_rn(v.z);
    const __half h3 = __float2half_rn(v.w);
    const __half l0 = __float2half_rn((v.x - __half2float(h0)) * kHmLoScale);
    const __half l1 = __float2half_rn((v.y - __half2float(h1)) * kHmLoScale);
    const __half l2 = __float2half_rn((v.z - __half2float(h2)) * kHmLoScale);
    const __half l3 = __float2half_rn((v.w - __half2float(h3)) * kHmLoScale);
    const __half2 h01 = make_half2(h0, h1);
    const __half2 h23 = make_half2(h2, h3);
    const __half2 l01 = make_half2(l0, l1);
    const __half2 l23 = make_half2(l2, l3);
    hi_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    lo_out = make_uint2(*reinterpret_cast<const uint32_t*>(&l01), *reinterpret_cast<const uint32_t*>(&l23));
}

__global__ void __launch_bounds__(128) hyper_mixer_rinv_kernel(
    int rows, int hc, int hidden_size, float eps,
    const float* __restrict__ hidden,
    float* __restrict__ rinv_out,
    int* __restrict__ done_flag
) {
    const int row = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.x);
    if (row >= rows || s >= hc) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (row == 0 && s == 0 && tid == 0) {
        *done_flag = 0;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_warp[4];

    const float4* hr4 = reinterpret_cast<const float4*>(
        hidden + (static_cast<size_t>(row) * hc + s) * hidden_size);
    const int n4 = hidden_size >> 2;

    float ss = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        const float4 v = __ldg(hr4 + i);
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();

    if (tid == 0) {
        const float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        rinv_out[static_cast<size_t>(row) * hc + s] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
}

__global__ void __launch_bounds__(128, 2) hyper_mixer_tc_splitk_kernel(
    int rows, int hc, int hidden_size, int low_rank, int split_k, float silu_scale,
    const float* __restrict__ hidden,
    const float* __restrict__ norm_w,
    const float* __restrict__ rinv_buf,
    const float* __restrict__ down_w,
    float* __restrict__ part_buf,
    int* __restrict__ done_flag,
    float* __restrict__ out
) {
    const int cta = static_cast<int>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int wm = warp >> 1;   // 0..1 -> M_off = wm*16
    const int wn = warp & 1;    // 0..1 -> N_off = wn*16
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int cols = hc * hidden_size;
    const int total_tiles = cols >> 5;  // BK = 32
    const int t_start = (total_tiles * cta) / split_k;
    const int t_end = (total_tiles * (cta + 1)) / split_k;
    const int n_tiles = t_end - t_start;

    // 2 * (32*32*2 + 32*32*2) * 2B = 16 KiB SMEM
    __shared__ __align__(16) __half sA_hi[2][32][32];
    __shared__ __align__(16) __half sA_lo[2][32][32];
    __shared__ __align__(16) __half sB_hi[2][32][32];
    __shared__ __align__(16) __half sB_lo[2][32][32];
    __shared__ uint32_t s_last_cta;

    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    auto load_tile_regs = [&](int tile_idx, float4 (&ra)[2], float4 (&rb)[2]) {
        const int k_base = tile_idx << 5;
        const int s = k_base / hidden_size;
        const int c_base = k_base - s * hidden_size;
        const int c4 = (tx & 7) << 2;
        const int r_base = tx >> 3;  // 0..15
        const int kc = k_base + c4;

        const float4 nw = __ldg(reinterpret_cast<const float4*>(
            norm_w + static_cast<size_t>(s) * hidden_size + c_base + c4));
        const float4 gscale = make_float4(1.0f + nw.x, 1.0f + nw.y, 1.0f + nw.z, 1.0f + nw.w);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int ar = r_base + p * 16;
            if (ar < rows) {
                const float ri = __ldg(&rinv_buf[static_cast<size_t>(ar) * hc + s]);
                const float4 hv = __ldg(reinterpret_cast<const float4*>(
                    hidden + (static_cast<size_t>(ar) * hc + s) * hidden_size + c_base + c4));
                ra[p] = make_float4(
                    hv.x * ri * gscale.x,
                    hv.y * ri * gscale.y,
                    hv.z * ri * gscale.z,
                    hv.w * ri * gscale.w);
            } else {
                ra[p] = zero4;
            }

            const int br = r_base + p * 16;
            rb[p] = (br < low_rank)
                ? __ldg(reinterpret_cast<const float4*>(down_w + static_cast<size_t>(br) * cols + kc))
                : zero4;
        }
    };

    auto store_tile_smem = [&](int buf, const float4 (&ra)[2], const float4 (&rb)[2]) {
        const int c4 = (tx & 7) << 2;
        const int r_base = tx >> 3;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r_base + p * 16;
            const int cs = hm_swz32(r, c4);
            uint2 hi_a, lo_a, hi_b, lo_b;
            hm_split_f4(ra[p], hi_a, lo_a);
            hm_split_f4(rb[p], hi_b, lo_b);
            *reinterpret_cast<uint2*>(&sA_hi[buf][r][cs]) = hi_a;
            *reinterpret_cast<uint2*>(&sA_lo[buf][r][cs]) = lo_a;
            *reinterpret_cast<uint2*>(&sB_hi[buf][r][cs]) = hi_b;
            *reinterpret_cast<uint2*>(&sB_lo[buf][r][cs]) = lo_b;
        }
    };

    float4 nextA[2], nextB[2];
    if (n_tiles > 0) {
        load_tile_regs(t_start, nextA, nextB);
        store_tile_smem(0, nextA, nextB);
        __syncthreads();
    }

    float d_hh[2][4] = {{0}};
    float d_hl[2][4] = {{0}};

    const int a_r = wm * 16 + (lane & 15);
    const int b_r = wn * 16 + (lane & 15);
    const int k_off = ((lane >> 4) & 1) << 3;

    for (int it = 0; it < n_tiles; ++it) {
        const int cur = it & 1;
        const bool has_next = (it + 1 < n_tiles);
        if (has_next) {
            load_tile_regs(t_start + it + 1, nextA, nextB);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            const int a_col = hm_swz32(a_r, k0 + k_off);
            const int b_col = hm_swz32(b_r, k0 + k_off);

            uint32_t ahi0, ahi1, ahi2, ahi3, alo0, alo1, alo2, alo3;
            uint32_t bhi0, bhi1, bhi2, bhi3, blo0, blo1, blo2, blo3;
            hm_ldmatrix_x4(ahi0, ahi1, ahi2, ahi3, &sA_hi[cur][a_r][a_col]);
            hm_ldmatrix_x4(bhi0, bhi1, bhi2, bhi3, &sB_hi[cur][b_r][b_col]);
            hm_ldmatrix_x4(alo0, alo1, alo2, alo3, &sA_lo[cur][a_r][a_col]);
            hm_ldmatrix_x4(blo0, blo1, blo2, blo3, &sB_lo[cur][b_r][b_col]);

            hm_mma_f16_m16n8k16(d_hh[0][0], d_hh[0][1], d_hh[0][2], d_hh[0][3],
                                ahi0, ahi1, ahi2, ahi3, bhi0, bhi2);
            hm_mma_f16_m16n8k16(d_hh[1][0], d_hh[1][1], d_hh[1][2], d_hh[1][3],
                                ahi0, ahi1, ahi2, ahi3, bhi1, bhi3);
            hm_mma_f16_m16n8k16(d_hl[0][0], d_hl[0][1], d_hl[0][2], d_hl[0][3],
                                ahi0, ahi1, ahi2, ahi3, blo0, blo2);
            hm_mma_f16_m16n8k16(d_hl[1][0], d_hl[1][1], d_hl[1][2], d_hl[1][3],
                                ahi0, ahi1, ahi2, ahi3, blo1, blo3);
            hm_mma_f16_m16n8k16(d_hl[0][0], d_hl[0][1], d_hl[0][2], d_hl[0][3],
                                alo0, alo1, alo2, alo3, bhi0, bhi2);
            hm_mma_f16_m16n8k16(d_hl[1][0], d_hl[1][1], d_hl[1][2], d_hl[1][3],
                                alo0, alo1, alo2, alo3, bhi1, bhi3);
        }

        if (has_next) {
            store_tile_smem(cur ^ 1, nextA, nextB);
            __syncthreads();
        }
    }

    float* my_part = part_buf + static_cast<size_t>(cta) * 1024u;
    const int mr_lo = wm * 16 + gid;
    const int mr_hi = mr_lo + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int nc0 = wn * 16 + nt * 8 + tid * 2;
        const int nc1 = nc0 + 1;
        my_part[mr_lo * 32 + nc0] = fmaf(d_hl[nt][0], kHmInvLoScale, d_hh[nt][0]);
        my_part[mr_lo * 32 + nc1] = fmaf(d_hl[nt][1], kHmInvLoScale, d_hh[nt][1]);
        my_part[mr_hi * 32 + nc0] = fmaf(d_hl[nt][2], kHmInvLoScale, d_hh[nt][2]);
        my_part[mr_hi * 32 + nc1] = fmaf(d_hl[nt][3], kHmInvLoScale, d_hh[nt][3]);
    }

    __threadfence();
    __syncthreads();

    if (tx == 0) {
        const int prev = atomicAdd(done_flag, 1);
        s_last_cta = (prev == split_k - 1) ? 1u : 0u;
    }
    __syncthreads();

    if (s_last_cta == 0u) return;

    // Last arriving CTA reduces all split_k 32x32 partials cleanly (1024 elems across 128 threads = 8/thread)
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = tx + p * 128;
        const int r = idx >> 5;
        const int c = idx & 31;
        if (r < rows && c < low_rank) {
            float acc = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                acc += part_buf[static_cast<size_t>(sk) * 1024u + idx];
            }
            const float v = acc * silu_scale;
            out[static_cast<size_t>(r) * low_rank + c] = v / (1.0f + __expf(-v));
        }
    }
}

__global__ void __launch_bounds__(256, 2) hyper_mixer_norm_stage_fb(
    int rows, int hc, int hidden_size, float eps,
    const float* __restrict__ hidden, const float* __restrict__ norm_w, float* __restrict__ normed
) {
    __shared__ float s_warp[8];
    const int row = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.x);
    if (row >= rows || s >= hc) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const size_t soff = static_cast<size_t>(s) * hidden_size;
    const size_t row_off = (static_cast<size_t>(row) * hc + s) * hidden_size;
    const float* hr = hidden + row_off;
    const float* wr = norm_w + soff;
    float* yr = normed + row_off;
    float ss = 0.0f;
    for (int c = tid; c < hidden_size; c += 256) {
        const float v = hr[c];
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        s_warp[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float rinv = s_warp[0];
    for (int c = tid; c < hidden_size; c += 256) yr[c] = hr[c] * rinv * (1.0f + wr[c]);
}

__global__ void __launch_bounds__(256, 2) hyper_mixer_down_silu_fb(
    int rows, int cols, int low_rank, float silu_scale,
    const float* __restrict__ normed, const float* __restrict__ down_w, float* __restrict__ out
) {
    const int row = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows || o >= low_rank) return;
    float acc = 0.0f;
    for (int k = lane; k < cols; k += 32) {
        acc = fmaf(normed[static_cast<size_t>(row) * cols + k], down_w[static_cast<size_t>(o) * cols + k], acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const float v = acc * silu_scale;
        out[static_cast<size_t>(row) * low_rank + o] = v / (1.0f + __expf(-v));
    }
}

}  // namespace

extern "C" void hyper_mixer_cuda_launch(
    int rows, int hc, int hidden_size, int low_rank, float eps,
    const float* hidden, const float* norm_w, const float* down_w, float* out, cudaStream_t stream
) {
    if (rows <= 0 || hc <= 0 || hidden_size <= 0 || low_rank <= 0) return;

    const bool tc_ok =
        rows <= 32 && low_rank <= 32 && (hidden_size & 31) == 0 &&
        ((((uintptr_t)hidden | (uintptr_t)norm_w | (uintptr_t)down_w) & 15u) == 0u);

    if (tc_ok) {
        const int total_tiles = (hc * hidden_size) >> 5;
        const int split_k = (total_tiles >= 48) ? 48 : ((total_tiles > 0) ? total_tiles : 1);
        if (ensure_tc_buffers(static_cast<size_t>(rows) * hc, split_k)) {
            hyper_mixer_rinv_kernel<<<dim3(hc, rows), 128, 0, stream>>>(
                rows, hc, hidden_size, eps, hidden, g_hm_rinv, g_hm_done);
            hyper_mixer_tc_splitk_kernel<<<split_k, 128, 0, stream>>>(
                rows, hc, hidden_size, low_rank, split_k, 1.0f / static_cast<float>(hc),
                hidden, norm_w, g_hm_rinv, down_w, g_hm_part, g_hm_done, out);
            return;
        }
    }

    const size_t elems = static_cast<size_t>(rows) * hc * hidden_size;
    if (!ensure_normed_fb(elems)) return;
    hyper_mixer_norm_stage_fb<<<dim3(hc, rows), 256, 0, stream>>>(
        rows, hc, hidden_size, eps, hidden, norm_w, g_hm_normed_fb);
    hyper_mixer_down_silu_fb<<<dim3((low_rank + 7) / 8, rows), 256, 0, stream>>>(
        rows, hc * hidden_size, low_rank, 1.0f / static_cast<float>(hc),
        g_hm_normed_fb, down_w, out);
}
