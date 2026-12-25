#pragma once

// LUT-free FITQ 2.0 SM121a trellis decode & Tensor-Core PTX primitives.
// Modes: 0 = fq2 (Q3, kS_c=8, W=16), 1 = fq2p5 (Q3, kS_c=10, W=20), 2 = fq3 (Q2+1f, kS_c=8, W=24).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace fitq2 {

constexpr int MODE_FQ2 = 0;
constexpr int MODE_FQ2P5 = 1;
constexpr int MODE_FQ3 = 2;
constexpr int TILE_DIM = 16;

__device__ __forceinline__ uint32_t hash0(const int phase) {
    switch (phase & 3) {
        case 0: return 0xA4B0A0D3u;
        case 1: return 0x56A38BFBu;
        case 2: return 0x67BC822Du;
        default: return 0xED744423u;
    }
}

__device__ __forceinline__ uint32_t hash1(const int phase) {
    switch (phase & 3) {
        case 0: return 0xCA260199u;
        case 1: return 0xE0A3BAE7u;
        case 2: return 0x30541CA5u;
        default: return 0x6764AA37u;
    }
}

template <int MODE>
struct ModeCfg {
    static constexpr int kCoarseBits = (MODE == MODE_FQ2P5) ? 10 : 8;
    static constexpr int kCoarseWords = (MODE == MODE_FQ2P5) ? 20 : 16;
    static constexpr int kFineWords = (MODE == MODE_FQ3) ? 8 : 0;
    static constexpr int kWords = kCoarseWords + kFineWords;
    static constexpr float kCentre = (MODE == MODE_FQ3) ? 19.0f : 22.5f;
};

__device__ __forceinline__ int swz64h(const int row, const int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ uint32_t shf_l_wrap(
    const uint32_t lo,
    const uint32_t hi,
    const uint32_t shift
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    uint32_t out;
    asm("shf.l.wrap.b32 %0, %1, %2, %3;"
        : "=r"(out)
        : "r"(lo), "r"(hi), "r"(shift));
    return out;
#else
    const uint32_t masked = shift & 31u;
    return (masked == 0u) ? hi : ((hi << masked) | (lo >> (32u - masked)));
#endif
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void cp_async16_ca_z(void* dst, const void* src, const bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::
                 "r"(sa), "l"(src), "r"(pred ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = pred
        ? *reinterpret_cast<const uint4*>(src)
        : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    const __half* smem_ptr,
    unsigned& r0,
    unsigned& r1,
    unsigned& r2,
    unsigned& r3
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

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    const unsigned a0,
    const unsigned a1,
    const unsigned a2,
    const unsigned a3,
    const unsigned b0,
    const unsigned b1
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

struct StepMeta {
    int j;
    int j_next;
    uint32_t off;
    uint32_t k0;
    uint32_t k1;
    int fine_idx;
    int fine_shift;
};

template <int MODE>
__device__ __forceinline__ StepMeta make_step_meta(const int step) {
    StepMeta m;
    const int phase = step & 3;
    m.k0 = hash0(phase);
    m.k1 = hash1(phase);
    if constexpr (MODE == MODE_FQ2P5) {
        int s0 = step * 10 + 618;
        if (s0 >= 640) s0 -= 640;
        const int j = s0 >> 5;
        m.j = j;
        m.j_next = (j == 19) ? 0 : (j + 1);
        m.off = static_cast<uint32_t>(s0 & 31);
        m.fine_idx = 0;
        m.fine_shift = 0;
    } else {
        const int row = step >> 2;
        m.j = (phase == 3) ? row : ((row - 1) & 15);
        m.j_next = row;
        m.off = static_cast<uint32_t>(((phase + 1) & 3) * 8);
        m.fine_idx = 16 + (step >> 3);
        m.fine_shift = step & 7;
    }
    return m;
}

template <int MODE>
__device__ __forceinline__ uint32_t decode_step_meta(
    const uint32_t w_lane,
    const StepMeta& m
) {
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_lane, m.j);
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_lane, m.j_next);
    const uint32_t state = shf_l_wrap(lo, hi, m.off);
    const uint32_t prod_a = state * m.k0;
    const uint32_t q2 = prod_a - 15u * ((prod_a >> 4) & 0x0F0F0F0Fu);
    if constexpr (MODE == MODE_FQ3) {
        const uint32_t fw = __shfl_sync(0xFFFFFFFFu, w_lane, m.fine_idx);
        const uint32_t fine_bits = (fw >> m.fine_shift) & 0x01010101u;
        return q2 + (fine_bits << 3);
    } else {
        const uint32_t prod_b = state * m.k1;
        return q2 + (prod_b & 0x0F0F0F0Fu);
    }
}

// Compute packed 4-lane uint8 codes q[0..3] in [0..45] (Q3) or [0..38] (Q2+1f).
template <int MODE>
__device__ __forceinline__ uint32_t decode_step_u8x4(
    const uint32_t state,
    const int phase,
    const uint32_t fine_word,
    const int step
) {
    const uint32_t prod_a = state * hash0(phase);
    const uint32_t q2 = prod_a - 15u * ((prod_a >> 4) & 0x0F0F0F0Fu);
    if constexpr (MODE == MODE_FQ3) {
        const uint32_t fine_bits = (fine_word >> (step & 7)) & 0x01010101u;
        return q2 + (fine_bits << 3);
    } else {
        const uint32_t prod_b = state * hash1(phase);
        return q2 + (prod_b & 0x0F0F0F0Fu);
    }
}

// Exact branch-free uint8x4 -> two f16x2 pairs biased by +1024.0h (zero LUT, zero cvt, zero sub).
__device__ __forceinline__ void u8x4_to_f16x2_biased(
    const uint32_t packed,
    unsigned& u01,
    unsigned& u23
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    u01 = __byte_perm(packed, 0x00000064u, 0x4140u);
    u23 = __byte_perm(packed, 0x00000064u, 0x4342u);
#else
    const __half2 h01 = __floats2half2_rn(
        1024.0f + static_cast<float>(packed & 0xFFu),
        1024.0f + static_cast<float>((packed >> 8) & 0xFFu)
    );
    const __half2 h23 = __floats2half2_rn(
        1024.0f + static_cast<float>((packed >> 16) & 0xFFu),
        1024.0f + static_cast<float>((packed >> 24) & 0xFFu)
    );
    u01 = *reinterpret_cast<const unsigned*>(&h01);
    u23 = *reinterpret_cast<const unsigned*>(&h23);
#endif
}

// Exact branch-free uint8x4 -> two f16x2 pairs via IEEE-754 1024.0h trick (zero LUT, zero cvt).
__device__ __forceinline__ void u8x4_to_f16x2(
    const uint32_t packed,
    unsigned& u01,
    unsigned& u23
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const unsigned lo_biased = __byte_perm(packed, 0x00000064u, 0x4140u);
    const unsigned hi_biased = __byte_perm(packed, 0x00000064u, 0x4342u);
    const unsigned bias = 0x64006400u;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(u01) : "r"(lo_biased), "r"(bias));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(u23) : "r"(hi_biased), "r"(bias));
#else
    const __half2 h01 = __floats2half2_rn(
        static_cast<float>(packed & 0xFFu),
        static_cast<float>((packed >> 8) & 0xFFu)
    );
    const __half2 h23 = __floats2half2_rn(
        static_cast<float>((packed >> 16) & 0xFFu),
        static_cast<float>((packed >> 24) & 0xFFu)
    );
    u01 = *reinterpret_cast<const unsigned*>(&h01);
    u23 = *reinterpret_cast<const unsigned*>(&h23);
#endif
}

// Extract circular 32-bit state window for step [0..63] from warp register holding tile words.
template <int MODE>
__device__ __forceinline__ uint32_t extract_state_shfl(
    const uint32_t w_lane,
    const int step
) {
    if constexpr (MODE == MODE_FQ2P5) {
        int s0 = step * 10 + 618;
        if (s0 >= 640) s0 -= 640;
        const int j = s0 >> 5;
        const uint32_t off = static_cast<uint32_t>(s0 & 31);
        const int j_next = (j == 19) ? 0 : (j + 1);
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_lane, j);
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_lane, j_next);
        return shf_l_wrap(lo, hi, off);
    } else {
        const int row = step >> 2;
        const int col = step & 3;
        const int j_prev = (col == 3) ? row : ((row - 1) & 15);
        const uint32_t w_cur = __shfl_sync(0xFFFFFFFFu, w_lane, row);
        const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w_lane, j_prev);
        const uint32_t off = static_cast<uint32_t>(((col + 1) & 3) * 8);
        return shf_l_wrap(w_cur, w_prev, off);
    }
}

template <int MODE>
__device__ __forceinline__ uint32_t decode_step_from_warp(
    const uint32_t w_lane,
    const int step
) {
    const uint32_t state = extract_state_shfl<MODE>(w_lane, step);
    const uint32_t fine_word = (MODE == MODE_FQ3)
        ? __shfl_sync(0xFFFFFFFFu, w_lane, 16 + (step >> 3))
        : 0u;
    return decode_step_u8x4<MODE>(state, step & 3, fine_word, step);
}

// Shuffle 4 consecutive decoded steps in a lane group (tid=0..3) into m16n8k16 B fragment regs.
__device__ __forceinline__ void pack_mma_b_frag(
    const unsigned u0,
    const unsigned u1,
    const int gid,
    const int tid,
    unsigned& b0,
    unsigned& b1
) {
    const int src0 = (gid << 2) | (tid >> 1);
    const int src1 = src0 | 2;
    const unsigned e0 = __shfl_sync(0xFFFFFFFFu, u0, src0);
    const unsigned o0 = __shfl_sync(0xFFFFFFFFu, u1, src0);
    b0 = (tid & 1) ? o0 : e0;
    const unsigned e1 = __shfl_sync(0xFFFFFFFFu, u0, src1);
    const unsigned o1 = __shfl_sync(0xFFFFFFFFu, u1, src1);
    b1 = (tid & 1) ? o1 : e1;
}

template <typename OutT>
__device__ __forceinline__ void store_out(OutT* dst, const size_t idx, const float val) {
    dst[idx] = val;
}

template <>
__device__ __forceinline__ void store_out<__nv_bfloat16>(
    __nv_bfloat16* dst,
    const size_t idx,
    const float val
) {
    dst[idx] = __float2bfloat16_rn(val);
}

}  // namespace fitq2
