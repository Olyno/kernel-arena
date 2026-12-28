// SM121a packed-tile NVFP4 Tensor-Core GEMM challenger (zero stack, zero spill).
// Single and multi4 projections use BN=64 256-thread activation reuse over a
// 16 KiB (at M=32) XOR-swizzled sX buffer; fused SwiGLU uses BN=32 128-thread
// swizzled tiles. Consumes the unchanged 144-uint4 tile layout.
#include "packed_tc_bn64.h"

#include <cuda_bf16.h>
#include <math.h>

namespace ptc_bn64 {

__device__ __forceinline__ int sx_col(int r, int c8) { return (c8 ^ (r & 7)) << 3; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16z(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = pred ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint64_t l2_evict_pol() {
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 ld_evict4(const uint4* p, uint64_t pol) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint2 ld_evict2(const uint2* p, uint64_t pol) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t mul_bf2(uint32_t a, uint32_t b) {
    uint32_t r = 0u;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ uint32_t e2m1x2_to_bf2(uint32_t low8) {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1302) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
    uint32_t raw = 0u;
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }" : "=r"(raw) : "r"(low8));
    return raw;
#else
    const uint32_t v = (low8 & 0xFu) | ((low8 & 0xF0u) << 12);
    const uint32_t t = ((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12);
    uint32_t raw = 0u;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(raw) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
    return raw;
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf2(uint32_t low16) {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1302) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
    uint32_t raw = 0u;
    asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.bf16x2.e4m3x2 %0, a; }" : "=r"(raw) : "r"(low16));
    return raw;
#else
    const uint32_t t = ((low16 & 0x7Fu) << 4) | ((low16 & 0x80u) << 8) | ((low16 & 0x7F00u) << 12) | ((low16 & 0x8000u) << 16);
    uint32_t raw = 0u;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(raw) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return raw;
#endif
}

__device__ __forceinline__ uint32_t pack2f(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint16_t tobf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__global__ void pack_tiles_k(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                             uint4* __restrict__ out, int N, int K) {
    const int step = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(blockIdx.y);
    const int k_steps = K >> 7;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    uint4* tile = out + (static_cast<size_t>(nb) * k_steps + step) * 144;
    const int gn = nb * 32 + warp * 8 + g;
    if (gn < N) {
        const uint8_t* row = codes + static_cast<size_t>(gn) * (K >> 1) + static_cast<size_t>(step) * 64;
        uint32_t wx = 0u, wy = 0u, wz = 0u, ww = 0u;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wx |= static_cast<uint32_t>(row[ks * 8 + t]) << (ks * 8);
            wy |= static_cast<uint32_t>(row[ks * 8 + 4 + t]) << (ks * 8);
            wz |= static_cast<uint32_t>(row[(ks + 4) * 8 + t]) << (ks * 8);
            ww |= static_cast<uint32_t>(row[(ks + 4) * 8 + 4 + t]) << (ks * 8);
        }
        tile[tid] = make_uint4(wx, wy, wz, ww);
    } else {
        tile[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 32) {
        const int gs = nb * 32 + tid;
        reinterpret_cast<uint2*>(tile + 128)[tid] = (gs < N)
            ? *reinterpret_cast<const uint2*>(scales + static_cast<size_t>(gs) * (K >> 4) + static_cast<size_t>(step) * 8)
            : make_uint2(0u, 0u);
    }
}

template <int BM>
__device__ __forceinline__ void deq_mma_step(
    const uint4& cw, const uint2& cs, int st, int a_row, int a_c8_off,
    uint16_t (*sX)[BM * 128], float (&acc)[BM / 16][4]
) {
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint32_t sh = (ks & 3) << 3;
        const uint32_t sc_bf2 = (e4m3x2_to_bf2((((ks < 4) ? cs.x : cs.y) >> sh) & 0xFFu) & 0xFFFFu) * 0x00010001u;
        const uint32_t b0 = mul_bf2(e2m1x2_to_bf2((((ks < 4) ? cw.x : cw.z) >> sh) & 0xFFu), sc_bf2);
        const uint32_t b1 = mul_bf2(e2m1x2_to_bf2((((ks < 4) ? cw.y : cw.w) >> sh) & 0xFFu), sc_bf2);
        const int a_col = sx_col(a_row, (ks << 1) + a_c8_off);
#pragma unroll
        for (int mt = 0; mt < BM / 16; ++mt) {
            uint32_t ra[4];
            ldmatrix4(ra, &sX[st][(mt * 16 + a_row) * 128 + a_col]);
            mma_bf16(acc[mt], ra[0], ra[1], ra[2], ra[3], b0, b1);
        }
    }
}

template <int BM>
__device__ __forceinline__ void single_tile_body(
    const uint16_t* __restrict__ X, const uint4* __restrict__ tiles, void* __restrict__ Y,
    int nb, int M, int N, int K, int out_bf16, float scale2, int ystride,
    uint16_t (*sX)[BM * 128], int tid, int half_ltid, bool active
) {
    constexpr int kMT = BM / 16;
    const int bn = nb * 32, warp = half_ltid >> 5, lane = half_ltid & 31, g = lane >> 2, t = lane & 3;
    const int sc_off = warp * 8 + g, k_steps = K >> 7;
    const uint4* tp = active ? (tiles + static_cast<size_t>(nb) * k_steps * 144) : tiles;
    const uint64_t w_pol = l2_evict_pol();
    auto stage_x = [&](int st, int k0) {
#pragma unroll
        for (int u = 0; u < kMT; ++u) {
            const int r = u * 16 + (tid >> 4), c8 = tid & 15;
            const bool px = (r < M);
            cp16z(&sX[st][r * 128 + sx_col(r, c8)], px ? (X + static_cast<size_t>(r) * K + k0 + (c8 << 3)) : X, px);
        }
    };
    float acc[kMT][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    stage_x(0, 0); cp_commit();
    uint4 cur_w = active ? ld_evict4(tp + half_ltid, w_pol) : make_uint4(0u, 0u, 0u, 0u);
    uint2 cur_sc = active ? ld_evict2(reinterpret_cast<const uint2*>(tp + 128) + sc_off, w_pol) : make_uint2(0u, 0u);
    const int a_row = ((lane & 8) ? 8 : 0) + (lane & 7), a_c8_off = (lane & 16) ? 1 : 0;
    for (int step = 0; step < k_steps; ++step) {
        cp_wait<0>(); __syncthreads();
        const int next = step + 1;
        uint4 nxt_w = make_uint4(0u, 0u, 0u, 0u);
        uint2 nxt_sc = make_uint2(0u, 0u);
        if (next < k_steps) {
            stage_x(next & 1, next << 7); cp_commit();
            if (active) {
                const uint4* ntp = tp + static_cast<size_t>(next) * 144;
                nxt_w = ld_evict4(ntp + half_ltid, w_pol);
                nxt_sc = ld_evict2(reinterpret_cast<const uint2*>(ntp + 128) + sc_off, w_pol);
            }
        }
        if (active) deq_mma_step<BM>(cur_w, cur_sc, step & 1, a_row, a_c8_off, sX, acc);
        cur_w = nxt_w; cur_sc = nxt_sc;
    }
    if (!active) return;
    const int c0 = bn + warp * 8 + 2 * t, c1 = c0 + 1;
    if (c0 >= N) return;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const float v0 = acc[mt][0] * scale2, v1 = acc[mt][1] * scale2;
        const float v2 = acc[mt][2] * scale2, v3 = acc[mt][3] * scale2;
        if (out_bf16 && c1 < N) {
            if (r0 < M) *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(Y) + static_cast<size_t>(r0) * ystride + c0) = pack2f(v0, v1);
            if (r1 < M) *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(Y) + static_cast<size_t>(r1) * ystride + c0) = pack2f(v2, v3);
        } else if (out_bf16) {
            if (r0 < M) static_cast<uint16_t*>(Y)[static_cast<size_t>(r0) * ystride + c0] = tobf(v0);
            if (r1 < M) static_cast<uint16_t*>(Y)[static_cast<size_t>(r1) * ystride + c0] = tobf(v2);
        } else {
            if (r0 < M && c0 < N) static_cast<float*>(Y)[static_cast<size_t>(r0) * ystride + c0] = v0;
            if (r0 < M && c1 < N) static_cast<float*>(Y)[static_cast<size_t>(r0) * ystride + c1] = v1;
            if (r1 < M && c0 < N) static_cast<float*>(Y)[static_cast<size_t>(r1) * ystride + c0] = v2;
            if (r1 < M && c1 < N) static_cast<float*>(Y)[static_cast<size_t>(r1) * ystride + c1] = v3;
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(256, (BM <= 32) ? 3 : ((BM <= 48) ? 2 : 1))
bn64_single_k(const uint16_t* __restrict__ X, const uint4* __restrict__ tiles,
              void* __restrict__ Y, int M, int N, int K, int out_bf16, float scale2, int ystride) {
    __shared__ __align__(16) uint16_t sX[2][BM * 128];
    const int tid = static_cast<int>(threadIdx.x);
    const int nb = static_cast<int>(blockIdx.x) * 2 + (tid >> 7);
    single_tile_body<BM>(X, tiles, Y, nb, M, N, K, out_bf16, scale2, ystride, sX, tid, tid & 127, (nb * 32) < N);
}

template <int BM>
__global__ void __launch_bounds__(256, (BM <= 32) ? 3 : ((BM <= 48) ? 2 : 1))
bn64_multi4_k(const uint16_t* __restrict__ X, PtcFlatMulti4 d, int M, int K) {
    __shared__ __align__(16) uint16_t sX[2][BM * 128];
    const int bx = static_cast<int>(blockIdx.x);
    const uint4* tiles = d.t0; float* Y = d.y0; float scale2 = d.s0; int N = d.r0; int b0 = 0;
    if (bx >= d.e0) {
        if (bx < d.e1) { tiles = d.t1; Y = d.y1; scale2 = d.s1; N = d.r1; b0 = d.e0; }
        else if (bx < d.e2) { tiles = d.t2; Y = d.y2; scale2 = d.s2; N = d.r2; b0 = d.e1; }
        else if (bx < d.e3) { tiles = d.t3; Y = d.y3; scale2 = d.s3; N = d.r3; b0 = d.e2; }
        else return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int nb = (bx - b0) * 2 + (tid >> 7);
    single_tile_body<BM>(X, tiles, Y, nb, M, N, K, 0, scale2, N, sX, tid, tid & 127, (nb * 32) < N);
}

template <int BM>
__global__ void __launch_bounds__(128, (BM <= 32) ? 3 : ((BM <= 48) ? 2 : 1))
swz_swiglu_k(const uint16_t* __restrict__ X, const uint4* __restrict__ g_tiles, float g_s2,
             const uint4* __restrict__ u_tiles, float u_s2, uint16_t* __restrict__ Y, int M, int N, int K) {
    constexpr int kMT = BM / 16;
    __shared__ __align__(16) uint16_t sX[2][BM * 128];
    const int nb = static_cast<int>(blockIdx.x), bn = nb * 32;
    if (bn >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int sc_off = warp * 8 + g, k_steps = K >> 7;
    const uint4* gtp = g_tiles + static_cast<size_t>(nb) * k_steps * 144;
    const uint4* utp = u_tiles + static_cast<size_t>(nb) * k_steps * 144;
    const uint64_t w_pol = l2_evict_pol();
    auto stage_x = [&](int st, int k0) {
#pragma unroll
        for (int u = 0; u < 2 * kMT; ++u) {
            const int r = u * 8 + (tid >> 4), c8 = tid & 15;
            const bool px = (r < M);
            cp16z(&sX[st][r * 128 + sx_col(r, c8)], px ? (X + static_cast<size_t>(r) * K + k0 + (c8 << 3)) : X, px);
        }
    };
    float ag[kMT][4], au[kMT][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        ag[mt][0] = ag[mt][1] = ag[mt][2] = ag[mt][3] = 0.0f;
        au[mt][0] = au[mt][1] = au[mt][2] = au[mt][3] = 0.0f;
    }
    stage_x(0, 0); cp_commit();
    uint4 cur_w = ld_evict4(gtp + tid, w_pol);
    uint2 cur_sc = ld_evict2(reinterpret_cast<const uint2*>(gtp + 128) + sc_off, w_pol);
    const int a_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int a_c8_off = (lane & 16) ? 1 : 0;
    for (int step = 0; step < k_steps; ++step) {
        cp_wait<0>(); __syncthreads();
        const uint4* ustep = utp + static_cast<size_t>(step) * 144;
        uint4 alt_w = ld_evict4(ustep + tid, w_pol);
        uint2 alt_sc = ld_evict2(reinterpret_cast<const uint2*>(ustep + 128) + sc_off, w_pol);
        const int st = step & 1;
        deq_mma_step<BM>(cur_w, cur_sc, st, a_row, a_c8_off, sX, ag);
        const int next = step + 1;
        if (next < k_steps) {
            stage_x(next & 1, next << 7); cp_commit();
            const uint4* gn = gtp + static_cast<size_t>(next) * 144;
            cur_w = ld_evict4(gn + tid, w_pol);
            cur_sc = ld_evict2(reinterpret_cast<const uint2*>(gn + 128) + sc_off, w_pol);
        }
        deq_mma_step<BM>(alt_w, alt_sc, st, a_row, a_c8_off, sX, au);
    }
    const int c0 = bn + warp * 8 + 2 * t, c1 = c0 + 1;
    if (c0 >= N) return;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const float g0 = ag[mt][0] * g_s2, g1 = ag[mt][1] * g_s2, g2 = ag[mt][2] * g_s2, g3 = ag[mt][3] * g_s2;
        const float a0 = (g0 / (1.0f + expf(-g0))) * (au[mt][0] * u_s2);
        const float a1 = (g1 / (1.0f + expf(-g1))) * (au[mt][1] * u_s2);
        const float a2 = (g2 / (1.0f + expf(-g2))) * (au[mt][2] * u_s2);
        const float a3 = (g3 / (1.0f + expf(-g3))) * (au[mt][3] * u_s2);
        if (c1 < N) {
            if (r0 < M) *reinterpret_cast<uint32_t*>(Y + static_cast<size_t>(r0) * N + c0) = pack2f(a0, a1);
            if (r1 < M) *reinterpret_cast<uint32_t*>(Y + static_cast<size_t>(r1) * N + c0) = pack2f(a2, a3);
        } else {
            if (r0 < M) Y[static_cast<size_t>(r0) * N + c0] = tobf(a0);
            if (r1 < M) Y[static_cast<size_t>(r1) * N + c0] = tobf(a2);
        }
    }
}
static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
}  // namespace ptc_bn64
extern "C" int ptc_pack_tiles(const uint8_t* codes, const uint8_t* scales, uint4* out_tiles, int rows, int cols, cudaStream_t stream) {
    if (!codes || !scales || !out_tiles || rows <= 0 || cols <= 0 || (cols & 127) != 0) return -1;
    ptc_bn64::pack_tiles_k<<<dim3(static_cast<unsigned>(cols >> 7), static_cast<unsigned>((rows + 31) / 32)), 128, 0, stream>>>(codes, scales, out_tiles, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
extern "C" int ptc_bn64_single_launch(const uint16_t* x_bf16, const uint4* tiles, float scale2, void* y_out, int m, int n, int k, int ystride, int out_bf16, cudaStream_t stream) {
    if (m <= 0 || m > 64 || n <= 0 || k <= 0 || (k & 127) != 0 || ystride < n) return -1;
    if (!x_bf16 || !tiles || !y_out || !ptc_bn64::aligned16(x_bf16) || !ptc_bn64::aligned16(tiles)) return -1;
    const unsigned blocks = static_cast<unsigned>((n + 63) / 64);
    if (m <= 16) ptc_bn64::bn64_single_k<16><<<blocks, 256, 0, stream>>>(x_bf16, tiles, y_out, m, n, k, out_bf16, scale2, ystride);
    else if (m <= 32) ptc_bn64::bn64_single_k<32><<<blocks, 256, 0, stream>>>(x_bf16, tiles, y_out, m, n, k, out_bf16, scale2, ystride);
    else if (m <= 48) ptc_bn64::bn64_single_k<48><<<blocks, 256, 0, stream>>>(x_bf16, tiles, y_out, m, n, k, out_bf16, scale2, ystride);
    else ptc_bn64::bn64_single_k<64><<<blocks, 256, 0, stream>>>(x_bf16, tiles, y_out, m, n, k, out_bf16, scale2, ystride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
extern "C" int ptc_bn64_multi4_launch(const uint16_t* x_bf16, int m, int k, int n_outs, const uint4* const* tiles, const float* scale2, const int* rows, float* const* y_out, cudaStream_t stream) {
    if (m <= 0 || m > 64 || k <= 0 || (k & 127) != 0 || n_outs <= 0 || n_outs > 4 || !ptc_bn64::aligned16(x_bf16)) return -1;
    PtcFlatMulti4 d{};
    d.n_outs = n_outs;
    int tot = 0;
    for (int i = 0; i < n_outs; ++i) {
        if (!tiles[i] || !y_out[i] || rows[i] <= 0 || !ptc_bn64::aligned16(tiles[i])) return -1;
        tot += (rows[i] + 63) / 64;
        if (i == 0) { d.t0 = tiles[0]; d.y0 = y_out[0]; d.s0 = scale2[0]; d.r0 = rows[0]; d.e0 = tot; }
        else if (i == 1) { d.t1 = tiles[1]; d.y1 = y_out[1]; d.s1 = scale2[1]; d.r1 = rows[1]; d.e1 = tot; }
        else if (i == 2) { d.t2 = tiles[2]; d.y2 = y_out[2]; d.s2 = scale2[2]; d.r2 = rows[2]; d.e2 = tot; }
        else { d.t3 = tiles[3]; d.y3 = y_out[3]; d.s3 = scale2[3]; d.r3 = rows[3]; d.e3 = tot; }
    }
    if (n_outs < 2) d.e1 = tot;
    if (n_outs < 3) d.e2 = tot;
    if (n_outs < 4) d.e3 = tot;
    const unsigned blocks = static_cast<unsigned>(tot);
    if (m <= 16) ptc_bn64::bn64_multi4_k<16><<<blocks, 256, 0, stream>>>(x_bf16, d, m, k);
    else if (m <= 32) ptc_bn64::bn64_multi4_k<32><<<blocks, 256, 0, stream>>>(x_bf16, d, m, k);
    else if (m <= 48) ptc_bn64::bn64_multi4_k<48><<<blocks, 256, 0, stream>>>(x_bf16, d, m, k);
    else ptc_bn64::bn64_multi4_k<64><<<blocks, 256, 0, stream>>>(x_bf16, d, m, k);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
extern "C" int ptc_swz_swiglu_launch(const uint16_t* x_bf16, const uint4* g_tiles, float g_scale2, const uint4* u_tiles, float u_scale2, uint16_t* y_bf16, int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || m > 64 || n <= 0 || k <= 0 || (k & 127) != 0) return -1;
    if (!x_bf16 || !g_tiles || !u_tiles || !y_bf16 || !ptc_bn64::aligned16(x_bf16) || !ptc_bn64::aligned16(g_tiles) || !ptc_bn64::aligned16(u_tiles)) return -1;
    const unsigned blocks = static_cast<unsigned>((n + 31) / 32);
    if (m <= 16) ptc_bn64::swz_swiglu_k<16><<<blocks, 128, 0, stream>>>(x_bf16, g_tiles, g_scale2, u_tiles, u_scale2, y_bf16, m, n, k);
    else if (m <= 32) ptc_bn64::swz_swiglu_k<32><<<blocks, 128, 0, stream>>>(x_bf16, g_tiles, g_scale2, u_tiles, u_scale2, y_bf16, m, n, k);
    else if (m <= 48) ptc_bn64::swz_swiglu_k<48><<<blocks, 128, 0, stream>>>(x_bf16, g_tiles, g_scale2, u_tiles, u_scale2, y_bf16, m, n, k);
    else ptc_bn64::swz_swiglu_k<64><<<blocks, 128, 0, stream>>>(x_bf16, g_tiles, g_scale2, u_tiles, u_scale2, y_bf16, m, n, k);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}
