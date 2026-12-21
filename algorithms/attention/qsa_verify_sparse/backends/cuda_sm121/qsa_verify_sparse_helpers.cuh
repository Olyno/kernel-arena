// Helper tier for the SM121 `qsa_verify_sparse` champion: geometry constants,
// the pure-C99 scratch sizer, device-side primitives and the two secondary
// kernels (split combine, generic fallback). Included by champion.cu into one
// translation unit; every entity here has internal linkage (unnamed
// namespace), so nothing but the champion's extern "C" wrappers ever escapes.
#ifndef QSA_VERIFY_SPARSE_HELPERS_CUH
#define QSA_VERIFY_SPARSE_HELPERS_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kMaxSplits = 24;
constexpr int kMaxQSlots = 512;
constexpr unsigned long long kVsAlign = 256ull;

/* --8<-- ws-sizing-begin (pure C99: the scratch suite compiles this block verbatim) */
static unsigned long long vs_align_up(unsigned long long v, unsigned long long a) {
    return (v + (a - 1ull)) & ~(a - 1ull);
}
static unsigned long long vs_scratch_bytes_pure(int slots, int splits, int D, unsigned long long align) {
    if (slots <= 0 || splits <= 1 || D <= 0) return 0ull;
    const unsigned long long n = (unsigned long long)slots * (unsigned long long)splits;
    const unsigned long long ml = vs_align_up(n * 4ull, align);
    const unsigned long long row = (unsigned long long)((D + 3) & ~3) * 4ull;
    return vs_align_up(2ull * ml + n * row, align);
}
/* --8<-- ws-sizing-end */

inline int vs_pick_splits(int page_tokens, int n_sel_pages) {
    const int tiles_per_page = (page_tokens + 15) >> 4;
    const int total = n_sel_pages * tiles_per_page;
    int splits = (total >= 24) ? 12 : total;
    if (splits > kMaxSplits) splits = kMaxSplits;
    return (splits < 1) ? 1 : splits;
}

__device__ __forceinline__ unsigned vs_pack_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ float vs_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

template <int D>
__device__ __forceinline__ int vs_swz(int row, int col8) {
    constexpr int kMask = ((D >> 3) >= 8) ? 7 : ((D >> 3) - 1);
    return (col8 ^ (row & kMask)) << 3;
}

template <bool TRANS>
__device__ __forceinline__ void vs_ldmatrix_x4(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    if (TRANS) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
    }
}

__device__ __forceinline__ void vs_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128) qsa_verify_combine_ex2_kernel(
    int total_slots, int D, int splits, unsigned o_stride_f,
    const float* __restrict__ ws_m, const float* __restrict__ ws_l,
    const float* __restrict__ ws_o, float* __restrict__ out
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int bh = static_cast<int>(blockIdx.x) * 4 + warp;
    if (bh >= total_slots) return;
    float gm = -1e30f;
    for (int sp = 0; sp < splits; ++sp) {
        const int slot = bh * splits + sp;
        if (ws_l[slot] > 0.0f) gm = fmaxf(gm, ws_m[slot]);
    }
    if ((D & 3) == 0 && (lane * 4) < D) {
        float denom = 0.0f;
        float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int d = lane * 4;
        for (int sp = 0; sp < splits; ++sp) {
            const int slot = bh * splits + sp;
            const float l = ws_l[slot];
            if (l > 0.0f) {
                const float w = vs_ex2(ws_m[slot] - gm);
                denom += l * w;
                const float4 v4 = *reinterpret_cast<const float4*>(ws_o + static_cast<size_t>(slot) * o_stride_f + d);
                o4.x = fmaf(v4.x, w, o4.x);
                o4.y = fmaf(v4.y, w, o4.y);
                o4.z = fmaf(v4.z, w, o4.z);
                o4.w = fmaf(v4.w, w, o4.w);
            }
        }
        const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
        *reinterpret_cast<float4*>(out + static_cast<size_t>(bh) * D + d) =
            make_float4(o4.x * inv_d, o4.y * inv_d, o4.z * inv_d, o4.w * inv_d);
        return;
    }
    const int vpl = (D + 31) >> 5;
    if (D <= 0 || vpl > 8) return;
    float denom = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < splits; ++sp) {
        const int slot = bh * splits + sp;
        const float l = ws_l[slot];
        if (l > 0.0f) {
            const float w = vs_ex2(ws_m[slot] - gm);
            denom += l * w;
            const float* sp_o = ws_o + static_cast<size_t>(slot) * o_stride_f;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) acc[i] = fmaf(sp_o[d], w, acc[i]);
            }
        }
    }
    const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
    float* op = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) op[d] = acc[i] * inv_d;
    }
}

__global__ void __launch_bounds__(128, 2) qsa_verify_fallback_kernel(
    int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages,
    const float* __restrict__ q,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    const int32_t* __restrict__ sel_pages,
    float* __restrict__ out
) {
    const int qt = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (qt >= q_tokens || qh >= Q_heads) return;
    const int vpl = (D + 31) >> 5;
    if (D <= 0 || D > 256 || KV_heads <= 0 || Q_heads < KV_heads || page_tokens <= 0 || vpl > 8) return;
    const int kvh = qh / (Q_heads / KV_heads);
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    const size_t page_kv_stride = static_cast<size_t>(KV_heads) * page_tokens * D;
    float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = qp[d]; }
    float m = -1e30f, l = 0.0f;
    for (int sp = 0; sp < n_sel_pages; ++sp) {
        const int pg = sel_pages[kvh * n_sel_pages + sp];
        const size_t pg_base = static_cast<size_t>(pg) * page_kv_stride + static_cast<size_t>(kvh) * page_tokens * D;
        for (int pt = 0; pt < page_tokens; ++pt) {
            const size_t tok_off = pg_base + static_cast<size_t>(pt) * D;
            float dot = 0.0f;
            for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) dot += qv[i] * k_pages[tok_off + d]; }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float sc = dot * scale;
            const float m_new = fmaxf(m, sc);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l = l * alpha + p; m = m_new;
            for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) acc[i] = acc[i] * alpha + p * v_pages[tok_off + d]; }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) op[d] = acc[i] * inv_l; }
}

}  // namespace

#endif  // QSA_VERIFY_SPARSE_HELPERS_CUH
