// SM121a CPTC XOR-Trellis PAIR1 champion (`cxt_pair1_256t`):
// One CTA per (16-token m-tile, 128-column gate/up pair block). Gate row i and
// up row i+N/2 share a single activation pass; 2-bit branch labels stream
// through a carry-free XOR-trellis chain that spends exactly two integer
// multiplies and one 64-byte codebook lookup per weight
// (u = (s*45)&63, v = (b*53)&63, code = lut64[u^v], s' = ((u>>2)^(v<<1))&15,
// row seed (row*13+3)&15) and stage the decoded codes as FP16 operands for
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 products. Gate group-16
// scales fold every k=16 step against the fresh FP32 mma fragment; up group-64
// scales fold once per 64-column slab (FP32 outer fold, dual-rate). The
// fused variant applies silu(gate)*up in registers and writes out directly:
// the odd-multiplier computed permutation inside the trellis supplies the
// incoherence offline, so this kernel runs zero activation-rotation
// passes. Weight tiles stream with L2::evict_first and both launchers use
// Programmatic Dependent Launch signaling; every row's fold order is fixed,
// so output rows are bitwise identical for any T = 1..64.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace {

constexpr int kThreads = 256;
constexpr int kBm = 16;
constexpr int kSlab = 64;        // weights per streamed slab
constexpr int kSlabBytes = 16;   // packed label bytes per row per slab
constexpr int kRowPad = kSlab + 2; // conflict-free half store stride

/* 64-entry symmetric companded (gamma = 1.5) int8 codebook: 64 bytes. */
__constant__ int8_t kCxtLut[64] = {
    -124, -118, -112, -107, -101,  -96,  -90,  -85,
     -80,  -75,  -70,  -65,  -60,  -56,  -51,  -47,
     -43,  -39,  -35,  -31,  -27,  -24,  -21,  -17,
     -14,  -12,   -9,   -7,   -5,   -3,   -1,    0,
       0,    1,    3,    5,    7,    9,   12,   14,
      17,   21,   24,   27,   31,   35,   39,   43,
      47,   51,   56,   60,   65,   70,   75,   80,
      85,   90,   96,  101,  107,  112,  118,  124
};

__device__ __forceinline__ int cxt_swz(int row, int hcol) {
    return hcol ^ ((row & 7) << 3);
}

__device__ __forceinline__ uint64_t cxt_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 cxt_ldg_evict_first(const uint8_t* ptr, const uint64_t pol) {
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

/* Carry-free XOR-trellis state step for one branch label: two integer
 * multiplies, one codebook lookup, one XOR/shift fold. Returns the decoded
 * int8 code and advances s. */
__device__ __forceinline__ int8_t cxt_trellis_step(
    const int8_t* lut, uint32_t& s, uint32_t b)
{
    const uint32_t u = (45u * s) & 63u;
    const uint32_t v = (53u * b) & 63u;
    const int8_t code = lut[u ^ v];
    s = ((u >> 2) ^ (v << 1)) & 15u;
    return code;
}

__device__ __forceinline__ void cxt_ldmatrix_x4(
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

__device__ __forceinline__ void cxt_mma_m16n8k16_f16(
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

__device__ __forceinline__ unsigned cxt_f2h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    unsigned u;
    memcpy(&u, &h, sizeof u);
    return u;
}

__device__ __forceinline__ float cxt_silu(float g) {
    return g / (1.0f + expf(-g));
}

struct CxtSmem {
    __half sX[kBm][kSlab];
    __half sBg[128][kRowPad];
    __half sBu[128][kRowPad];
    float sSg[4][128];
    float sSu[128];
    int8_t sLut[64];
};

template <bool FUSED>
__global__ void __launch_bounds__(kThreads) cxt_pair1_kernel(
    int T, int N, int K,
    const uint8_t* __restrict__ sym, const float* __restrict__ sg,
    const float* __restrict__ su, const float* __restrict__ x,
    float* __restrict__ out
) {
    __shared__ CxtSmem sm;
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
    const int quarter = K >> 2;
    const int kg16 = K >> 4;
    const int kg64 = K >> 6;
    const int nslab = K >> 6;

    const int m_id = lane >> 3;
    const int r_ld = (lane & 7) + ((m_id & 1) << 3);
    const int c_sub = (m_id >> 1) << 3;

    /* Staging owns one row chain per thread: rows [0,128) gate, [128,256) up. */
    const int srow = (tid < 128) ? (i0 + tid) : (half + i0 + tid - 128);
    const uint8_t* sp = sym + static_cast<size_t>(srow) * quarter;
    __half* sdst = (tid < 128) ? &sm.sBg[tid][0] : &sm.sBu[tid - 128][0];
    uint32_t s_chain = (uint32_t)((srow * 13 + 3) & 15);

    sm.sLut[tid & 63] = kCxtLut[tid & 63];
    __syncthreads();

    const uint64_t evict_pol = cxt_evict_first_pol();
    float acc_g[2][4] = {};
    float acc_u[2][4] = {};

    for (int st = 0; st < nslab; ++st) {
        {
            const uint4 w = cxt_ldg_evict_first(sp + st * kSlabBytes, evict_pol);
            const uint32_t word[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < kSlab; ++j) {
                const uint32_t b = (word[j >> 4] >> ((j & 15) << 1)) & 3u;
                sdst[j] = __int2half_rn(
                    static_cast<int>(cxt_trellis_step(sm.sLut, s_chain, b)));
            }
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
            *reinterpret_cast<uint2*>(&sm.sX[r][cxt_swz(r, c4)]) =
                make_uint2(cxt_f2h2(xv.x, xv.y), cxt_f2h2(xv.z, xv.w));
        }
        __syncthreads();

        float usum[2][4] = {};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k_off = sub * 16;
            unsigned a0, a1, a2, a3;
            cxt_ldmatrix_x4(&sm.sX[r_ld][cxt_swz(r_ld, k_off + c_sub)],
                            a0, a1, a2, a3);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int nloc = wf * 16 + ni * 8 + gid;
                const unsigned bg0 = *reinterpret_cast<const uint32_t*>(
                    &sm.sBg[nloc][k_off + t4 * 2]);
                const unsigned bg1 = *reinterpret_cast<const uint32_t*>(
                    &sm.sBg[nloc][k_off + t4 * 2 + 8]);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                cxt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, bg0, bg1);
                const int cbase = wf * 16 + ni * 8 + t4 * 2;
                const float2 gsc = *reinterpret_cast<const float2*>(&sm.sSg[sub][cbase]);
                acc_g[ni][0] = fmaf(d0, gsc.x, acc_g[ni][0]);
                acc_g[ni][1] = fmaf(d1, gsc.y, acc_g[ni][1]);
                acc_g[ni][2] = fmaf(d2, gsc.x, acc_g[ni][2]);
                acc_g[ni][3] = fmaf(d3, gsc.y, acc_g[ni][3]);
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                const unsigned bu0 = *reinterpret_cast<const uint32_t*>(
                    &sm.sBu[nloc][k_off + t4 * 2]);
                const unsigned bu1 = *reinterpret_cast<const uint32_t*>(
                    &sm.sBu[nloc][k_off + t4 * 2 + 8]);
                cxt_mma_m16n8k16_f16(e0, e1, e2, e3, a0, a1, a2, a3, bu0, bu1);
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
        /* Fused epilogue: silu(gate)*up straight to out[T, N/2] in registers --
         * no transform, no intermediate global buffer, zero activation rotations. */
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = i0 + wf * 16 + ni * 8 + t4 * 2;
            const int r0 = m0 + gid;
            const int r1 = r0 + 8;
            if (r0 < T) {
                float* o0 = out + static_cast<size_t>(r0) * half + col;
                *reinterpret_cast<float2*>(o0) = make_float2(
                    cxt_silu(acc_g[ni][0]) * acc_u[ni][0],
                    cxt_silu(acc_g[ni][1]) * acc_u[ni][1]);
            }
            if (r1 < T) {
                float* o1 = out + static_cast<size_t>(r1) * half + col;
                *reinterpret_cast<float2*>(o1) = make_float2(
                    cxt_silu(acc_g[ni][2]) * acc_u[ni][2],
                    cxt_silu(acc_g[ni][3]) * acc_u[ni][3]);
            }
        }
    }
}

void cxt_launch_pair1(
    bool fused, int T, int N, int K,
    const uint8_t* sym, const float* sg, const float* su,
    const float* x, float* out, cudaStream_t stream
) {
    if (T <= 0 || N <= 0 || (N % 256) != 0 || K <= 0 || (K % kSlab) != 0) {
        return;
    }
    void* fn = fused ? reinterpret_cast<void*>(&cxt_pair1_kernel<true>)
                    : reinterpret_cast<void*>(&cxt_pair1_kernel<false>);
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
        fprintf(stderr, "cxt_launch_pair1: cudaLaunchKernelExC failed: %s\n", cudaGetErrorString(launch_err));
    }
#else
    (void)grid; (void)fn; (void)kargs; (void)stream;
#endif
}

}  // namespace

extern "C" void cptc_xor_trellis_dense_cuda_launch(
    int T, int N, int K,
    const uint8_t* sym, const float* scales_gate, const float* scales_up,
    const float* x, float* out, cudaStream_t stream
) {
    cxt_launch_pair1(false, T, N, K, sym, scales_gate, scales_up, x, out, stream);
}

extern "C" void cptc_xor_trellis_gate_up_cuda_launch(
    int T, int N, int K,
    const uint8_t* sym, const float* scales_gate, const float* scales_up,
    const float* x, float* out, cudaStream_t stream
) {
    cxt_launch_pair1(true, T, N, K, sym, scales_gate, scales_up, x, out, stream);
}
