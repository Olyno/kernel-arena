// SPDX-License-Identifier: Apache-2.0
// Adapted from the B16R v2 exponent-pair rANS BF16 design by Layr Labs.
// Helper header: B16R v2 constants, buffered 16-bit rANS word reader,
// lop3.b32(0xEA) bit-exact BF16 reconstruction, MMA m16n8k16 wrapper, and raw fallback.
#ifndef BF16_RANS_HELPERS_CUH
#define BF16_RANS_HELPERS_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr uint32_t kBrMagic = 0x52363142u;
constexpr uint32_t kBrVersion = 2u;
constexpr uint32_t kBrRansM = 4096u;
constexpr uint32_t kBrRansL = 65536u;
constexpr size_t kBrLutOff = 32u;
constexpr size_t kBrMetaOff = kBrLutOff + static_cast<size_t>(kBrRansM) * 4u;
constexpr uint32_t kBrEscSym = 15u;
constexpr int kBrTileN = 32;
constexpr int kBrStepK = 32;
constexpr int kBrRowStride = kBrStepK + 4;

__host__ __device__ __forceinline__ uint32_t br_load_u32(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0])
        | (static_cast<uint32_t>(ptr[1]) << 8)
        | (static_cast<uint32_t>(ptr[2]) << 16)
        | (static_cast<uint32_t>(ptr[3]) << 24);
}

__device__ __forceinline__ uint16_t br_load_u16(const uint8_t* ptr) {
    return static_cast<uint16_t>(ptr[0]) | static_cast<uint16_t>(ptr[1] << 8);
}

__device__ __forceinline__ uint32_t br_pack_bf16x2_lop3(
    uint8_t sm0, uint8_t sm1, uint32_t exp0, uint32_t exp1
) {
    const uint32_t sm_packed = (static_cast<uint32_t>(sm0 & 0x80u) << 8)
        | static_cast<uint32_t>(sm0 & 0x7Fu)
        | (static_cast<uint32_t>(sm1 & 0x80u) << 24)
        | (static_cast<uint32_t>(sm1 & 0x7Fu) << 16);
    const uint32_t exp_shifted = (exp0 << 7) | (exp1 << 23);
    const uint32_t mask = 0x807F807Fu;
    uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(sm_packed), "r"(mask), "r"(exp_shifted));
#else
    out = (sm_packed & mask) | exp_shifted;
#endif
    return out;
}

__device__ __forceinline__ uint32_t br_f2bf16x2(float lo, float hi) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    uint32_t word = 0u;
    memcpy(&word, &pair, sizeof(word));
    return word;
}

__device__ __forceinline__ uint32_t br_unmap_exp(
    uint32_t sym4, uint32_t base_exp, const uint8_t* esc_bytes, uint32_t& epos
) {
    if (sym4 == 0u) return 0u;
    if (sym4 == kBrEscSym) {
        const uint32_t raw = static_cast<uint32_t>(__ldg(esc_bytes + epos));
        ++epos;
        return raw;
    }
    return base_exp + (sym4 - 1u);
}

__device__ __forceinline__ void br_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 4-word (64-bit) register lookahead reader for 16-bit rANS words (cuts GMEM loads 4x).
struct BrWordReader {
    const uint16_t* base;
    uint32_t pos;
    uint32_t end;
    uint64_t buf;
    int avail;

    __device__ __forceinline__ void init(const uint8_t* rans_words, uint32_t p, uint32_t e) {
        base = reinterpret_cast<const uint16_t*>(rans_words);
        pos = p;
        end = e;
        buf = 0ull;
        avail = 0;
        refill();
    }

    __device__ __forceinline__ void refill() {
        while (avail < 4 && pos < end) {
            const uint32_t w = static_cast<uint32_t>(__ldg(base + pos));
            buf |= static_cast<uint64_t>(w) << (avail * 16);
            ++pos;
            ++avail;
        }
    }

    __device__ __forceinline__ uint32_t next_u16() {
        if (avail == 0) refill();
        if (avail == 0) return 0u;
        const uint32_t w = static_cast<uint32_t>(buf & 0xFFFFu);
        buf >>= 16;
        --avail;
        return w;
    }

    __device__ __forceinline__ bool has_more() const {
        return avail > 0 || pos < end;
    }
};

__device__ __forceinline__ uint32_t br_rans_decode_pair_buf(
    const uint32_t* lut, uint32_t& state, BrWordReader& rd
) {
    const uint32_t slot = state & (kBrRansM - 1u);
    const uint32_t entry = lut[slot];
    const uint32_t pair_sym = entry & 0xFFu;
    const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
    const uint32_t bias = entry >> 20;
    state = freq * (state >> 12) + bias;
    if (state < kBrRansL && rd.has_more()) {
        state = (state << 16) | rd.next_u16();
    }
    return pair_sym;
}

__device__ __forceinline__ uint32_t br_rans_decode_pair(
    const uint32_t* lut,
    const uint8_t* rans_words,
    uint32_t& state,
    uint32_t& wpos,
    uint32_t wend
) {
    const uint32_t slot = state & (kBrRansM - 1u);
    const uint32_t entry = lut[slot];
    const uint32_t pair_sym = entry & 0xFFu;
    const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
    const uint32_t bias = entry >> 20;
    state = freq * (state >> 12) + bias;
    if (state < kBrRansL && wpos < wend) {
        state = (state << 16) | static_cast<uint32_t>(br_load_u16(rans_words + static_cast<size_t>(wpos) * 2u));
        ++wpos;
    }
    return pair_sym;
}

__global__ void __launch_bounds__(128) br_raw_fallback_kernel(
    int M, int N, int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ blob,
    float* __restrict__ out
) {
    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (n >= N) return;
    const uint16_t* w_row = reinterpret_cast<const uint16_t*>(blob) + static_cast<size_t>(n) * K;
    for (int m = 0; m < M; ++m) {
        const float* x_row = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float x_val = __bfloat162float(__float2bfloat16_rn(x_row[k]));
            uint16_t bits = w_row[k];
            if ((bits & 0x7F80u) == 0x7F80u) bits = 0u;
            const uint32_t w_u32 = static_cast<uint32_t>(bits) << 16;
            float w_val = 0.0f;
            memcpy(&w_val, &w_u32, sizeof(w_val));
            acc += x_val * w_val;
        }
        out[static_cast<size_t>(m) * N + n] = acc;
    }
}

}  // namespace

#endif  // BF16_RANS_HELPERS_CUH
