// SM121a STQ Trellis Dense PAIR1 champion (`stq_trellis_pair1_256t`):
// One CTA per (16-token m-tile, 128-column gate/up pair block). Gate row i and
// up row i+N/2 share a single activation pass; 4-bit trellis symbols fold
// pairwise in staging (q[k] = s[k] + s[k-1] mod 16, row-start seed 0) and
// decode straight through cvt.rn.f16x2.e2m1x2 into
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 products. Gate group-16
// scales fold every k=16 step against the fresh FP32 mma fragment; up group-64
// scales fold once per 64-column slab (FP32 outer fold, dual-rate). Weight
// tiles stream with L2::evict_first; the fused variant applies
// silu(gate)*up in registers and an in-shared-memory FWHT-128 block transform
// in the same epilogue, so no intermediate SwiGLU buffer touches global
// memory. Launchers use Programmatic Dependent Launch signaling and every
// row's fold order is fixed, so output rows are bitwise identical for any
// T = 1..64.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace {

constexpr int kThreads = 256;
constexpr int kBm = 16;
constexpr int kSlab = 64;        // K columns per streamed slab
constexpr int kSlabBytes = 32;   // packed bytes per row per slab
constexpr int kNormBlocks = 8;   // 16 token rows in 2-row FWHT passes

__device__ __forceinline__ int stq_swz(int row, int hcol) {
    return hcol ^ ((row & 7) << 3);
}

/* Packed half2 E2M1 lattice bits: low half = low nibble's code. */
__device__ __forceinline__ unsigned stq_e2m1x2(unsigned byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM121_ALL)
    unsigned raw = 0u;
    asm("{ .reg .b8 s; cvt.u8.u32 s, %1; cvt.rn.f16x2.e2m1x2 %0, s; }"
        : "=r"(raw) : "r"(byte));
    return raw;
#else
    static const unsigned kH[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u
    };
    return kH[byte & 15u] | (kH[(byte >> 4) & 15u] << 16);
#endif
}

__device__ __forceinline__ uint64_t stq_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 stq_ldg_evict_first(const uint8_t* ptr, const uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 out;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(pol)
    );
    return out;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

/* Pairwise trellis fold of 16 packed symbol bytes; prev_hi is the high nibble
 * of the immediately preceding byte (0 at the row start). */
__device__ __forceinline__ uint4 stq_fold4(uint4 b, uint8_t prev_hi) {
    uint8_t in[16];
    uint8_t out[16];
    memcpy(in, &b, 16);
    uint8_t p = prev_hi;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t v = in[i];
        const uint8_t qe = static_cast<uint8_t>(((v & 15u) + p) & 15u);
        const uint8_t qo = static_cast<uint8_t>(((v >> 4) + (v & 15u)) & 15u);
        out[i] = static_cast<uint8_t>(qe | (qo << 4));
        p = static_cast<uint8_t>(v >> 4);
    }
    uint4 f;
    memcpy(&f, out, 16);
    return f;
}

__device__ __forceinline__ void stq_ldmatrix_x4(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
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

__device__ __forceinline__ void stq_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1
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

__device__ __forceinline__ unsigned stq_f2h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    unsigned u;
    memcpy(&u, &h, sizeof u);
    return u;
}

__device__ __forceinline__ float stq_silu(float g) {
    return g / (1.0f + expf(-g));
}

struct StqSmem {
    __half sX[kBm][kSlab];
    uint8_t sBg[128][kSlabBytes];
    uint8_t sBu[128][kSlabBytes];
    float sSg[4][128];
    float sSu[128];
    float sH[kBm][128];
};

template <bool FUSED>
__global__ void __launch_bounds__(kThreads) stq_pair1_kernel(
    int T, int N, int K,
    const uint8_t* __restrict__ sym, const float* __restrict__ sg,
    const float* __restrict__ su, const float* __restrict__ x,
    float* __restrict__ out
) {
    __shared__ StqSmem sm;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
#endif
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wf = tid >> 5;
    const int t4 = lane & 3;
    const int gid = lane >> 2;
    const int half = N >> 1;
    const int i0 = static_cast<int>(blockIdx.x) * 128;
    const int m0 = static_cast<int>(blockIdx.y) * kBm;
    const int halfk = K >> 1;
    const int kg16 = K >> 4;
    const int kg64 = K >> 6;
    const int nslab = K >> 6;

    const int m_id = lane >> 3;
    const int r_ld = (lane & 7) + ((m_id & 1) << 3);
    const int c_sub = (m_id >> 1) << 3;

    const uint64_t evict_pol = stq_evict_first_pol();
    float acc_g[2][4] = {};
    float acc_u[2][4] = {};

    for (int st = 0; st < nslab; ++st) {
        {
            const int rr = tid >> 1;
            const int chunk = tid & 1;
            const int rb = st * kSlabBytes + chunk * 16;
            const uint8_t* gp = sym + static_cast<size_t>(i0 + rr) * halfk + rb;
            const uint8_t* up = sym
                + static_cast<size_t>(half + i0 + rr) * halfk + rb;
            const uint8_t pg = rb ? static_cast<uint8_t>(__ldg(gp - 1) >> 4) : 0u;
            const uint8_t pu = rb ? static_cast<uint8_t>(__ldg(up - 1) >> 4) : 0u;
            *reinterpret_cast<uint4*>(&sm.sBg[rr][chunk * 16]) =
                stq_fold4(stq_ldg_evict_first(gp, evict_pol), pg);
            *reinterpret_cast<uint4*>(&sm.sBu[rr][chunk * 16]) =
                stq_fold4(stq_ldg_evict_first(up, evict_pol), pu);
        }
        if (tid < 128) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                sg + static_cast<size_t>(i0 + tid) * kg16 + st * 4));
            sm.sSg[0][tid] = v.x; sm.sSg[1][tid] = v.y;
            sm.sSg[2][tid] = v.z; sm.sSg[3][tid] = v.w;
        } else {
            const int rr = tid - 128;
            sm.sSu[rr] = __ldg(su + static_cast<size_t>(i0 + rr) * kg64 + st);
        }
        {
            const int r = tid >> 4;
            const int c4 = (tid & 15) << 2;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m0 + r < T) {
                xv = __ldg(reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(m0 + r) * K + st * kSlab + c4));
            }
            *reinterpret_cast<uint2*>(&sm.sX[r][stq_swz(r, c4)]) =
                make_uint2(stq_f2h2(xv.x, xv.y), stq_f2h2(xv.z, xv.w));
        }
        __syncthreads();

        float usum[2][4] = {};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k_off = sub * 16;
            unsigned a0, a1, a2, a3;
            stq_ldmatrix_x4(&sm.sX[r_ld][stq_swz(r_ld, k_off + c_sub)],
                            a0, a1, a2, a3);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int nloc = wf * 16 + ni * 8 + gid;
                const unsigned g0 = *reinterpret_cast<const uint32_t*>(&sm.sBg[nloc][sub * 8]);
                const unsigned g1 = *reinterpret_cast<const uint32_t*>(&sm.sBg[nloc][sub * 8 + 4]);
                const unsigned u0 = *reinterpret_cast<const uint32_t*>(&sm.sBu[nloc][sub * 8]);
                const unsigned u1 = *reinterpret_cast<const uint32_t*>(&sm.sBu[nloc][sub * 8 + 4]);
                const unsigned bg0 = stq_e2m1x2((g0 >> (t4 * 8)) & 0xFFu);
                const unsigned bg1 = stq_e2m1x2((g1 >> (t4 * 8)) & 0xFFu);
                const unsigned bu0 = stq_e2m1x2((u0 >> (t4 * 8)) & 0xFFu);
                const unsigned bu1 = stq_e2m1x2((u1 >> (t4 * 8)) & 0xFFu);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                stq_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, bg0, bg1);
                const int cbase = wf * 16 + ni * 8 + t4 * 2;
                const float2 gsc = *reinterpret_cast<const float2*>(&sm.sSg[sub][cbase]);
                acc_g[ni][0] = fmaf(d0, gsc.x, acc_g[ni][0]);
                acc_g[ni][1] = fmaf(d1, gsc.y, acc_g[ni][1]);
                acc_g[ni][2] = fmaf(d2, gsc.x, acc_g[ni][2]);
                acc_g[ni][3] = fmaf(d3, gsc.y, acc_g[ni][3]);
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                stq_mma_m16n8k16_f16(e0, e1, e2, e3, a0, a1, a2, a3, bu0, bu1);
                usum[ni][0] += e0; usum[ni][1] += e1;
                usum[ni][2] += e2; usum[ni][3] += e3;
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int cbase = wf * 16 + ni * 8 + t4 * 2;
            const float2 usc = *reinterpret_cast<const float2*>(&sm.sSu[cbase]);
            acc_u[ni][0] = fmaf(usum[ni][0], usc.x, acc_u[ni][0]);
            acc_u[ni][1] = fmaf(usum[ni][1], usc.y, acc_u[ni][1]);
            acc_u[ni][2] = fmaf(usum[ni][2], usc.x, acc_u[ni][2]);
            acc_u[ni][3] = fmaf(usum[ni][3], usc.y, acc_u[ni][3]);
        }
        __syncthreads();
    }

    if constexpr (!FUSED) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = i0 + wf * 16 + ni * 8 + t4 * 2;
            const int r0 = m0 + gid;
            const int r1 = r0 + 8;
            if (r0 < T) {
                float* o0 = out + static_cast<size_t>(r0) * N + col;
                *reinterpret_cast<float2*>(o0) =
                    make_float2(acc_g[ni][0], acc_g[ni][1]);
                *reinterpret_cast<float2*>(o0 + half) =
                    make_float2(acc_u[ni][0], acc_u[ni][1]);
            }
            if (r1 < T) {
                float* o1 = out + static_cast<size_t>(r1) * N + col;
                *reinterpret_cast<float2*>(o1) =
                    make_float2(acc_g[ni][2], acc_g[ni][3]);
                *reinterpret_cast<float2*>(o1 + half) =
                    make_float2(acc_u[ni][2], acc_u[ni][3]);
            }
        }
    } else {
        /* Fused epilogue: SwiGLU into sH, then an in-shared-memory FWHT-128 per
         * token row (two-row passes), written out without a global h buffer. */
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int cbase = wf * 16 + ni * 8 + t4 * 2;
            *reinterpret_cast<float2*>(&sm.sH[gid][cbase]) = make_float2(
                stq_silu(acc_g[ni][0]) * acc_u[ni][0],
                stq_silu(acc_g[ni][1]) * acc_u[ni][1]);
            *reinterpret_cast<float2*>(&sm.sH[gid + 8][cbase]) = make_float2(
                stq_silu(acc_g[ni][2]) * acc_u[ni][2],
                stq_silu(acc_g[ni][3]) * acc_u[ni][3]);
        }
        __syncthreads();
        const int ln = tid & 127;
        for (int pass = 0; pass < kNormBlocks; ++pass) {
            const int row = pass * 2 + (tid >> 7);
            for (int o = 1; o < 128; o <<= 1) {
                const float x0 = sm.sH[row][ln];
                const float y0 = sm.sH[row][ln ^ o];
                __syncthreads();
                if ((ln & o) == 0) {
                    sm.sH[row][ln] = x0 + y0;
                    sm.sH[row][ln | o] = x0 - y0;
                }
                __syncthreads();
            }
            const int tok = m0 + row;
            if (tok < T) {
                out[static_cast<size_t>(tok) * half + i0 + ln] =
                    sm.sH[row][ln] * 0.08838834764831845f;
            }
        }
    }
}

void stq_launch_pair1(
    bool fused, int T, int N, int K,
    const uint8_t* sym, const float* sg, const float* su,
    const float* x, float* out, cudaStream_t stream
) {
    if (T <= 0 || N <= 0 || (N % 256) != 0 || K <= 0 || (K % kSlab) != 0) {
        return;
    }
    void* fn = fused ? reinterpret_cast<void*>(&stq_pair1_kernel<true>)
                    : reinterpret_cast<void*>(&stq_pair1_kernel<false>);
    int t = T, n = N, k = K;
    const uint8_t* s = sym;
    const float* g = sg;
    const float* u = su;
    const float* xp = x;
    float* o = out;
    void* kargs[] = {&t, &n, &k, &s, &g, &u, &xp, &o};
    const dim3 grid(static_cast<unsigned>(N / 2 / 128),
                    static_cast<unsigned>((T + kBm - 1) / kBm));
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg;
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    const cudaError_t launch_err = cudaLaunchKernelExC(&cfg, fn, kargs);
    if (launch_err != cudaSuccess) {
        fprintf(stderr, "stq_launch_pair1: cudaLaunchKernelExC failed: %s\n", cudaGetErrorString(launch_err));
    }
#else
    (void)grid; (void)fn; (void)kargs; (void)stream;
#endif
}

}  // namespace

extern "C" void stq_trellis_dense_cuda_launch(
    int T, int N, int K,
    const uint8_t* sym, const float* scales_gate, const float* scales_up,
    const float* x, float* out, cudaStream_t stream
) {
    stq_launch_pair1(false, T, N, K, sym, scales_gate, scales_up, x, out, stream);
}

extern "C" void stq_trellis_gate_up_fwht_cuda_launch(
    int T, int N, int K,
    const uint8_t* sym, const float* scales_gate, const float* scales_up,
    const float* x, float* out, cudaStream_t stream
) {
    stq_launch_pair1(true, T, N, K, sym, scales_gate, scales_up, x, out, stream);
}
