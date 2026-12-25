// SPDX-License-Identifier: Apache-2.0
// Adapted from the TMA4 super-block rANS NVFP4 block-scale design by Layr Labs.
// Helper header: 1D TMA (cp.async.bulk) mbarrier primitives, rANS LUT step,
// hardware E2M1->FP16x2 conversion, ldmatrix/MMA m16n8k16 wrappers, and fallback kernel.
#ifndef SRANS_TMA_HELPERS_CUH
#define SRANS_TMA_HELPERS_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kSrMagic = 0x53524134u;
constexpr uint32_t kSrVersion = 1u;
constexpr int kSrTileN = 128;
constexpr int kSrTileK = 128;
constexpr int kSrSubK = 64;
constexpr int kSrGroup = 16;
constexpr int kSrSbStages = 4;
constexpr int kSrGroupsPerTile = kSrTileK / kSrGroup;
constexpr int kSrStageSyms = kSrTileN * kSrGroupsPerTile;
constexpr int kSrLanes = 32;
constexpr uint32_t kSrRansM = 1024u;
constexpr uint32_t kSrRansL = 65536u;
constexpr size_t kSrLutOff = 32u;
constexpr size_t kSrOffTableOff = kSrLutOff + static_cast<size_t>(kSrRansM) * 4u;
constexpr int kSrSbHdrBytes = 256;
constexpr int kSrSbCapBytes = 6144;

__device__ __constant__ float kSrE2m1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__host__ __device__ inline size_t sr_align16(size_t value) {
    return (value + 15u) & ~static_cast<size_t>(15u);
}

__device__ __forceinline__ int sr_swz64h(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__host__ __device__ __forceinline__ uint32_t sr_load_u32(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0])
        | (static_cast<uint32_t>(ptr[1]) << 8)
        | (static_cast<uint32_t>(ptr[2]) << 16)
        | (static_cast<uint32_t>(ptr[3]) << 24);
}

__device__ __forceinline__ uint16_t sr_load_u16(const uint8_t* ptr) {
    return static_cast<uint16_t>(ptr[0]) | static_cast<uint16_t>(ptr[1] << 8);
}

__device__ __forceinline__ uint32_t sr_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void sr_mbar_init(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(sr_smem_u32(mbar)), "r"(count));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#else
    (void)mbar;
    (void)count;
#endif
}

__device__ __forceinline__ void sr_mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n"
        :: "r"(sr_smem_u32(mbar)), "r"(bytes)
    );
#else
    (void)mbar;
    (void)bytes;
#endif
}

__device__ __forceinline__ void sr_mbar_wait_parity(uint64_t* mbar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t done = 0u;
    const uint32_t addr = sr_smem_u32(mbar);
    while (!done) {
        asm volatile(
            "{\n.reg .pred p;\n"
            "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
            "selp.u32 %0, 1, 0, p;\n}\n"
            : "=r"(done) : "r"(addr), "r"(parity)
        );
    }
#else
    (void)mbar;
    (void)parity;
#endif
}

__device__ __forceinline__ void sr_tma_load_1d(
    void* smem_dst,
    const void* gmem_src,
    uint32_t bytes,
    uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(sr_smem_u32(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(sr_smem_u32(mbar))
        : "memory"
    );
#else
    const uint8_t* src = static_cast<const uint8_t*>(gmem_src);
    uint8_t* dst = static_cast<uint8_t*>(smem_dst);
    for (uint32_t i = 0u; i < bytes; ++i) dst[i] = src[i];
    (void)mbar;
#endif
}

__device__ __forceinline__ void sr_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sr_smem_u32(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void sr_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void sr_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ unsigned sr_e2m1x2_to_f16x2(unsigned low8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
    unsigned raw = 0u;
    asm("{ .reg .b8 s; cvt.u8.u32 s, %1; cvt.rn.f16x2.e2m1x2 %0, s; }"
        : "=r"(raw) : "r"(low8));
    return raw;
#else
    const __half2 h2 = __floats2half2_rn(kSrE2m1Lut[low8 & 0xFu], kSrE2m1Lut[(low8 >> 4) & 0xFu]);
    return *reinterpret_cast<const unsigned*>(&h2);
#endif
}

__device__ __forceinline__ void sr_ldmatrix_x4(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sr_smem_u32(smem_ptr)));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void sr_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint8_t sr_rans_step(
    const uint32_t* lut,
    const uint8_t* sb_words,
    uint32_t& state,
    uint16_t& pos,
    uint16_t wc
) {
    const uint32_t slot = state & (kSrRansM - 1u);
    const uint32_t entry = lut[slot];
    const uint32_t sym = entry & 63u;
    const uint32_t freq = (entry >> 6) & 0x7FFu;
    const uint32_t bias = entry >> 17;
    state = freq * (state >> 10) + bias;
    if (state < kSrRansL && pos < wc) {
        const uint32_t w = static_cast<uint32_t>(sr_load_u16(sb_words + static_cast<size_t>(pos) * 2u));
        state = (state << 16) | w;
        ++pos;
    }
    return static_cast<uint8_t>(sym);
}

__device__ __forceinline__ void sr_decode_sb_warp(
    const uint32_t* lut,
    const uint8_t* sb_smem,
    int stages,
    uint8_t* out_tile,
    int lane
) {
    const int syms_per_lane = (stages * kSrStageSyms) / kSrLanes;
    uint32_t state = sr_load_u32(sb_smem + lane * 4);
    const uint16_t off = sr_load_u16(sb_smem + 128 + lane * 2);
    const uint16_t wc = sr_load_u16(sb_smem + 192 + lane * 2);
    const uint8_t* lane_words = sb_smem + kSrSbHdrBytes + static_cast<size_t>(off) * 2u;
    uint16_t pos = 0u;
    for (int i = 0; i < syms_per_lane; ++i) {
        const uint8_t sym = sr_rans_step(lut, lane_words, state, pos, wc);
        const int st = i >> 5;
        const int local = ((i & 31) << 5) + lane;
        out_tile[st * kSrStageSyms + local] = sym;
    }
}

__global__ void __launch_bounds__(128) sr_raw_fallback_kernel(
    int M, int N, int K,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ scale_idx,
    const float* __restrict__ palette,
    float* __restrict__ out
) {
    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (n >= N) return;
    const int half_k = K >> 1;
    const int groups_per_row = K / kSrGroup;
    const uint8_t* w_row = w_packed + static_cast<size_t>(n) * half_k;
    const uint8_t* s_row = scale_idx + static_cast<size_t>(n) * groups_per_row;
    for (int m = 0; m < M; ++m) {
        const float* x_row = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int g = 0; g < groups_per_row; ++g) {
            const float sc = palette[s_row[g] & 63u];
            const int k0 = g * kSrGroup;
            float g_acc = 0.0f;
            for (int p = 0; p < kSrGroup / 2; ++p) {
                const uint8_t b = w_row[(k0 >> 1) + p];
                g_acc += kSrE2m1Lut[b & 0x0Fu] * x_row[k0 + p * 2];
                g_acc += kSrE2m1Lut[(b >> 4) & 0x0Fu] * x_row[k0 + p * 2 + 1];
            }
            acc += g_acc * sc;
        }
        out[static_cast<size_t>(m) * N + n] = acc;
    }
}

}  // namespace

#endif  // SRANS_TMA_HELPERS_CUH
