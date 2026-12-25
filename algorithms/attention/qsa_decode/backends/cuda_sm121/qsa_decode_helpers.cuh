// Helper tier for the SM121 `qsa_decode` challenger: geometry constants, the pure-C99
// scratch sizer, host-side split picker, device-side primitives and the generic
// fallback kernel. Included by champion.cu into one translation unit; every entity
// here has internal linkage (unnamed namespace), so nothing but the champion's
// extern "C" wrappers ever escapes.
#ifndef QSA_DECODE_HELPERS_CUH
#define QSA_DECODE_HELPERS_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kMaxSplits = 32;
constexpr int kMaxTotalHeads = 128;
constexpr int kMaxHeadDim = 256;
constexpr unsigned long long kQdAlign = 256ull;

/* --8<-- ws-sizing-begin (pure C99: the scratch suite compiles this block verbatim) */
static unsigned long long qd_align_up(unsigned long long v, unsigned long long a) {
    return (v + (a - 1ull)) & ~(a - 1ull);
}
static unsigned long long qd_scratch_bytes_pure(
    int slots, int splits, int D, int kv_rows, unsigned long long align
) {
    if (slots <= 0 || splits <= 1 || D <= 0 || kv_rows <= 0) return 0ull;
    const unsigned long long n = (unsigned long long)slots * (unsigned long long)splits;
    const unsigned long long ml = qd_align_up(n * 4ull, align);
    const unsigned long long row = (unsigned long long)((D + 3) & ~3) * 4ull;
    const unsigned long long done = qd_align_up((unsigned long long)kv_rows * 4ull, align);
    return qd_align_up(2ull * ml + n * row, align) + done;
}
/* --8<-- ws-sizing-end */

inline int qd_pick_splits(int seq_len) {
    if (seq_len >= 1024) {
        const int max_tiles = (seq_len + 15) >> 4;
        int splits = (max_tiles >= 12) ? 12 : max_tiles;
        if (splits < 1) splits = 1;
        return splits;
    }
    return (seq_len >= 256) ? 8 : 1;
}

__device__ __forceinline__ unsigned qd_pack_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ unsigned qd_i8x2_to_h2(uint16_t packed) {
    const unsigned u = static_cast<unsigned>(packed) ^ 0x8080u;
    const unsigned biased = __byte_perm(u, 0x64006400u, 0x7150u);
    const unsigned bias = 0x64806480u;
    const __half2 res = __hsub2(*reinterpret_cast<const __half2*>(&biased),
                                *reinterpret_cast<const __half2*>(&bias));
    return *reinterpret_cast<const unsigned*>(&res);
}

__device__ __forceinline__ float qd_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void qd_cp16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                     "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src));
}

__device__ __forceinline__ void qd_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void qd_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void qd_mma_m16n8k16_f16(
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

template <int D>
__device__ __forceinline__ int qd_swz_d(int row, int d) {
    if constexpr (D >= 128) {
        return d ^ ((row & 7) << 4);
    } else {
        return d ^ ((row & 1) << 4);
    }
}

template <int D>
union QdSmem {
    struct {
        __align__(16) __half sQ[8][D];
        __align__(16) int8_t sK_i8[8][16][D];
        __align__(16) int8_t sV_i8[8][16][D];
    } kv;
    __align__(16) float red[8 * 8 * (D + 2)];
};

__global__ void __launch_bounds__(128, 4) qsa_decode_fallback_kernel(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / Q_heads;
    const int qh = bh % Q_heads;
    if (b >= B) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int vpl = (D + 31) >> 5;
    if (D <= 0 || D > kMaxHeadDim || KV_heads <= 0 || Q_heads < KV_heads || vpl > 8) return;
    const int gqa = Q_heads / KV_heads;
    const int kvh = qh / gqa;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float* q_ptr = q + static_cast<size_t>(bh) * D;
    const int kv_base = b * KV_heads + kvh;
    float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = q_ptr[d]; }
    float m = -1e30f, s = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        const int s_idx = kv_base * seq_len + t;
        const float ks = k_scale[s_idx], vs = v_scale[s_idx];
        float dot = 0.0f;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) dot += qv[i] * static_cast<float>(k_q[static_cast<size_t>(s_idx) * D + d]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float sc = dot * ks * inv_sqrt_d;
        const float m_new = fmaxf(m, sc);
        const float alpha = (s > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        s = s * alpha + p; m = m_new;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * alpha + p * (static_cast<float>(v_q[static_cast<size_t>(s_idx) * D + d]) * vs);
        }
    }
    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    float* o_ptr = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) o_ptr[d] = acc[i] * inv_s; }
}

}  // namespace

#endif  // QSA_DECODE_HELPERS_CUH
