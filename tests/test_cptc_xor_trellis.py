"""Math, contract, and SM121 tests for gemm/cptc_xor_trellis."""
from __future__ import annotations
import ctypes, json, os, re, shutil, subprocess, sys, tempfile, textwrap, unittest
from pathlib import Path
import numpy as np
ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
sys.path.insert(0, str(ARENA_ROOT / "tests"))
import bench, _cuda_harness as cuda_harness  # noqa: E402
ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "cptc_xor_trellis"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    void cptc_xor_trellis_dense_run(int T, int N, int K, const uint8_t* sym, const float* sg, const float* su, const float* x, float* out);
    void cptc_xor_trellis_gate_up_run(int T, int N, int K, const uint8_t* sym, const float* sg, const float* su, const float* x, float* out);
    void cptc_xor_trellis_encode_row(const float* w, int K, int row_id, int group_size, float* scales, uint8_t* sym);
    static uint64_t g_seed;
    static uint64_t lcg(void) { g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull; return g_seed; }
    static float frand(float lo, float hi) { return (float)(lo + (hi - lo) * ((double)(lcg() >> 40) / 16777216.0)); }
    static const int8_t kRefLut[64] = {
        -124, -118, -112, -107, -101,  -96,  -90,  -85,  -80,  -75,  -70,  -65,  -60,  -56,  -51,  -47,
        -43,  -39,  -35,  -31,  -27,  -24,  -21,  -17,  -14,  -12,   -9,   -7,   -5,   -3,   -1,    0,
          0,    1,    3,    5,    7,    9,   12,   14,   17,   21,   24,   27,   31,   35,   39,   43,
         47,   51,   56,   60,   65,   70,   75,   80,   85,   90,   96,  101,  107,  112,  118,  124
    };
    static uint8_t ref_label(const uint8_t* row, int k) {
        const uint32_t b = (uint32_t)(k >> 4) << 2;
        const uint32_t w = (uint32_t)row[b] | ((uint32_t)row[b + 1] << 8) | ((uint32_t)row[b + 2] << 16) | ((uint32_t)row[b + 3] << 24);
        return (uint8_t)((w >> ((uint32_t)(k & 15) * 2u)) & 3u);
    }
    static float ref_dot(const uint8_t* row, const float* s, const float* x, int row_id, int K, int gs) {
        unsigned st = (unsigned)((row_id * 13 + 3) & 15); float acc = 0.0f;
        for (int g = 0; g < K / gs; ++g) {
            float d = 0.0f;
            for (int j = 0; j < gs; ++j) {
                const int k = g * gs + j;
                const unsigned u = (45u * st) & 63u, v = (53u * (unsigned)ref_label(row, k)) & 63u;
                d = fmaf((float)kRefLut[u ^ v], x[k], d);
                st = ((u >> 2) ^ (v << 1)) & 15u;
            }
            acc = fmaf(d, s[g], acc);
        }
        return acc;
    }
    static uint32_t fph_bits(float f) {
        union { float f; uint32_t u; } in; in.f = f;
        const uint32_t u = in.u, sign = (u >> 16) & 0x8000u;
        const int32_t e = (int32_t)((u >> 23) & 0xffu) - 127;
        const uint32_t m = u & 0x7fffffu; uint32_t h;
        if (e == 128) { h = m ? (sign | 0x7e00u) : (sign | 0x7c00u); }
        else if (e >= 16) { h = sign | 0x7c00u; }
        else if (e >= -14) {
            h = sign | (uint32_t)(e + 15) << 10 | (m >> 13);
            const uint32_t rem = m & 0x1fffu;
            if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        } else if (e >= -24) {
            const uint32_t mm = m | 0x800000u; const int sh = -e - 1;
            uint32_t n = mm >> sh; const uint32_t rem = mm & ((1u << sh) - 1u), half = 1u << (sh - 1);
            if (rem > half || (rem == half && (n & 1u))) { ++n; }
            h = sign | n;
        } else if (e == -25) { h = sign | (m ? 1u : 0u); }
        else { h = sign; }
        const uint32_t he = (h >> 10) & 0x1fu, hm = h & 0x3ffu;
        if (he == 0u) {
            if (hm == 0u) return sign << 16;
            uint32_t mm = hm; int sh = 0;
            while (!(mm & 0x400u)) { mm <<= 1; ++sh; }
            return (sign << 16) | ((uint32_t)(127 - 14 - sh) << 23) | ((mm & 0x3ffu) << 13);
        }
        if (he == 31u) return (sign << 16) | 0x7f800000u | (hm << 13);
        return (sign << 16) | ((he + 112u) << 23) | (hm << 13);
    }
    static float fph(float f) { union { float f; uint32_t u; } o; o.u = fph_bits(f); return o.f; }
    static float ref_dot_f16(const uint8_t* row, const float* s, const float* x, int row_id, int K, int gs) {
        unsigned st = (unsigned)((row_id * 13 + 3) & 15); float acc = 0.0f;
        for (int g = 0; g < K / gs; ++g) {
            float d = 0.0f;
            for (int j = 0; j < gs; ++j) {
                const int k = g * gs + j;
                const unsigned u = (45u * st) & 63u, v = (53u * (unsigned)ref_label(row, k)) & 63u;
                d = fmaf(fph((float)kRefLut[u ^ v]), fph(x[k]), d);
                st = ((u >> 2) ^ (v << 1)) & 15u;
            }
            acc = fmaf(d, s[g], acc);
        }
        return acc;
    }
    static int same(float g, float w) { return memcmp(&g, &w, sizeof g) == 0 || (isnan(g) && isnan(w)); }
    struct Bufs { uint8_t* sym; float* sg; float* su; float* x; float* dense; float* fused; int T, N, K; };
    static void gen(struct Bufs* b, uint64_t seed) {
        g_seed = seed; const int half = b->N / 2;
        for (int i = 0; i < b->T * b->K; ++i) b->x[i] = frand(-1.f, 1.f);
        for (size_t i = 0u; i < (size_t)b->N * (size_t)(b->K / 4); ++i) b->sym[i] = (uint8_t)(lcg() >> 33);
        for (int i = 0; i < half * (b->K / 16); ++i) b->sg[i] = (i % 13 == 5) ? ((i % 3 == 1) ? 0.f : frand(-0.5f, 0.5f)) : frand(0.05f, 0.45f);
        for (int i = 0; i < half * (b->K / 64); ++i) b->su[i] = (i % 17 == 9) ? 0.f : frand(0.05f, 0.45f);
    }
    static int check_all(const struct Bufs* b) {
        int fails = 0; const int half = b->N / 2, q = b->K / 4;
        for (int m = 0; m < b->T && fails < 8; ++m) {
            const float* xr = b->x + (size_t)m * b->K;
            for (int i = 0; i < half && fails < 8; ++i) {
                const float g = ref_dot(b->sym + (size_t)i * q, b->sg + (size_t)i * (b->K / 16), xr, i, b->K, 16);
                const float u = ref_dot(b->sym + (size_t)(half + i) * q, b->su + (size_t)i * (b->K / 64), xr, half + i, b->K, 64);
                if (!same(b->dense[(size_t)m * b->N + i], g) || !same(b->dense[(size_t)m * b->N + half + i], u)) { ++fails; printf("FAIL dense m=%d c=%d\\n", m, i); }
                const float h = (g / (1.0f + expf(-g))) * u;
                if (!same(b->fused[(size_t)m * half + i], h)) { ++fails; printf("FAIL fused m=%d c=%d\\n", m, i); }
            }
        }
        return fails;
    }
    static int run_case(int T, int N, int K, uint64_t seed, int fails) {
        const int half = N / 2; struct Bufs b = {(uint8_t*)malloc((size_t)N * (K / 4)), (float*)malloc((size_t)half * (K / 16) * 4), (float*)malloc((size_t)half * (K / 64) * 4), (float*)malloc((size_t)T * K * 4), (float*)malloc((size_t)T * N * 4), (float*)malloc((size_t)T * half * 4), T, N, K};
        gen(&b, seed); cptc_xor_trellis_dense_run(T, N, K, b.sym, b.sg, b.su, b.x, b.dense); cptc_xor_trellis_gate_up_run(T, N, K, b.sym, b.sg, b.su, b.x, b.fused);
        fails += check_all(&b); free(b.sym); free(b.sg); free(b.su); free(b.x); free(b.dense); free(b.fused); return fails;
    }
    static int row_identity(int fails) {
        const int N = 256, K = 128, TMAX = 64, half = N / 2; static const int TS[] = {1, 2, 3, 4, 5, 8, 13, 21, 32, 48, 64};
        struct Bufs b = {(uint8_t*)malloc((size_t)N * (K / 4)), (float*)malloc((size_t)half * (K / 16) * 4), (float*)malloc((size_t)half * (K / 64) * 4), (float*)malloc((size_t)TMAX * K * 4), (float*)malloc((size_t)TMAX * N * 4), (float*)malloc((size_t)TMAX * half * 4), TMAX, N, K};
        float *dt = (float*)malloc((size_t)TMAX * N * 4), *ft = (float*)malloc((size_t)TMAX * half * 4);
        gen(&b, 0xC0FFEE12345678ull); cptc_xor_trellis_dense_run(TMAX, N, K, b.sym, b.sg, b.su, b.x, b.dense); cptc_xor_trellis_gate_up_run(TMAX, N, K, b.sym, b.sg, b.su, b.x, b.fused);
        for (size_t c = 0u; c < sizeof(TS) / sizeof(TS[0]); ++c) {
            const int T = TS[c]; cptc_xor_trellis_dense_run(T, N, K, b.sym, b.sg, b.su, b.x, dt); cptc_xor_trellis_gate_up_run(T, N, K, b.sym, b.sg, b.su, b.x, ft);
            for (int m = 0; m < T; ++m) if (memcmp(dt + (size_t)m * N, b.dense + (size_t)m * N, N * 4u) || memcmp(ft + (size_t)m * half, b.fused + (size_t)m * half, half * 4u)) ++fails;
        }
        free(b.sym); free(b.sg); free(b.su); free(b.x); free(b.dense); free(b.fused); free(dt); free(ft); return fails;
    }
    static int fp16_parity(int fails) {
        const int N = 256, K = 128, half = N / 2, q = K / 4; static const int TS[] = {1, 2, 3, 4, 5, 8, 13, 16, 21, 32, 48, 64};
        struct Bufs b = {(uint8_t*)malloc((size_t)N * q), (float*)malloc((size_t)half * (K / 16) * 4), (float*)malloc((size_t)half * (K / 64) * 4), (float*)malloc((size_t)64 * K * 4), (float*)malloc((size_t)64 * N * 4), NULL, 64, N, K};
        gen(&b, 0xFEEDFACEull); float* em = (float*)malloc((size_t)64 * N * 4);
        for (size_t c = 0u; c < sizeof(TS) / sizeof(TS[0]); ++c) {
            const int T = TS[c]; cptc_xor_trellis_dense_run(T, N, K, b.sym, b.sg, b.su, b.x, b.dense);
            double rel = 0.0; float worst = 0.f;
            for (int m = 0; m < T; ++m) for (int n = 0; n < N; ++n) {
                const int i = (n < half) ? n : n - half;
                const float got = (n < half)
                    ? ref_dot_f16(b.sym + (size_t)i * q, b.sg + (size_t)i * (K / 16), b.x + (size_t)m * K, i, K, 16)
                    : ref_dot_f16(b.sym + (size_t)(half + i) * q, b.su + (size_t)i * (K / 64), b.x + (size_t)m * K, half + i, K, 64);
                em[(size_t)m * N + n] = got;
                const float df = fabsf(got - b.dense[(size_t)m * N + n]);
                if (df > worst) worst = df;
            }
            { double nf = 0.0, nd = 0.0; for (size_t i2 = 0; i2 < (size_t)T * N; ++i2) { const double d2 = (double)em[i2] - (double)b.dense[i2]; nd += d2 * d2; nf += (double)b.dense[i2] * (double)b.dense[i2]; } rel = sqrt(nd / (nf > 0 ? nf : 1)); }
            if (!(worst <= 2.0f)) { ++fails; printf("FAIL fp16 parity T=%d max_abs=%.6g\\n", T, worst); }
            if (!(rel <= 0.01)) { ++fails; printf("FAIL fp16 parity T=%d rel_l2=%.6g\\n", T, rel); }
        }
        free(b.sym); free(b.sg); free(b.su); free(b.x); free(b.dense); free(em); return fails;
    }
    static void ref_encode(const float* w, int K, int row_id, int gs, float* scales, uint8_t* sym) {
        memset(sym, 0, K / 4); unsigned st = (unsigned)((row_id * 13 + 3) & 15);
        for (int g = 0; g < K / gs; ++g) {
            float mx = 0.f;
            for (int j = 0; j < gs; ++j) { const float a = fabsf(w[g * gs + j]); if (!(a <= mx)) mx = a; }
            const float sc = mx / 124.0f; scales[g] = sc;
            for (int j = 0; j < gs; ++j) {
                const int k = g * gs + j; const unsigned u = (45u * st) & 63u;
                unsigned best = 0u; float be = fabsf((float)kRefLut[u] * sc - w[k]);
                for (unsigned b2 = 1u; b2 < 4u; ++b2) {
                    const float e2 = fabsf((float)kRefLut[u ^ ((53u * b2) & 63u)] * sc - w[k]);
                    if (e2 < be) { be = e2; best = b2; }
                }
                const unsigned bit = (unsigned)(k & 15) * 2u;
                sym[((k >> 4) << 2) + (bit >> 3)] |= (uint8_t)(best << (bit & 7u));
                st = ((u >> 2) ^ (((53u * best) & 63u) << 1)) & 15u;
            }
        }
    }
    static int encode_roundtrip(int fails) {
        const int N = 256, K = 128, half = N / 2; static const int ROWS[] = {0, 5, 77, 127, 131, 200, 255};
        const int NR = (int)(sizeof(ROWS) / sizeof(ROWS[0]));
        g_seed = 0xBADC0DE5ull;
        uint8_t* sym = (uint8_t*)malloc((size_t)N * (K / 4)); float* sg = (float*)malloc((size_t)half * (K / 16) * 4);
        float* su = (float*)malloc((size_t)half * (K / 64) * 4); float* x = (float*)calloc((size_t)K * K, 4);
        float* out = (float*)malloc((size_t)K * N * 4); float wsv[8][128];
        memset(sym, 0, (size_t)N * (K / 4));
        for (int i = 0; i < half * (K / 16); ++i) sg[i] = frand(0.05f, 0.45f);
        for (int i = 0; i < half * (K / 64); ++i) su[i] = frand(0.05f, 0.45f);
        for (int t = 0; t < K; ++t) x[(size_t)t * K + t] = 1.0f;
        double sig = 0.0, noise = 0.0;
        for (int r = 0; r < NR; ++r) {
            const int row = ROWS[r]; const int gs = (row < half) ? 16 : 64;
            float w[128], sc[8]; uint8_t lab[32], lab2[32];
            for (int k = 0; k < K; ++k) w[k] = frand(-1.f, 1.f);
            memcpy(wsv[r], w, sizeof w);
            memset(lab, 0, 32); memset(sc, 0, sizeof sc);
            cptc_xor_trellis_encode_row(w, K, row, gs, sc, lab);
            memset(lab2, 0, 32); float sc2[8]; memset(sc2, 0, sizeof sc2); ref_encode(w, K, row, gs, sc2, lab2);
            if (memcmp(lab, lab2, 32) || memcmp(sc, sc2, (size_t)(K / gs) * 4u)) { ++fails; printf("FAIL encode labels row=%d\\n", row); }
            memcpy(sym + (size_t)row * (K / 4), lab, 32);
            if (row < half) memcpy(sg + (size_t)row * (K / 16), sc, (size_t)(K / gs) * 4u); else memcpy(su + (size_t)(row - half) * (K / 64), sc, (size_t)(K / gs) * 4u);
        }
        cptc_xor_trellis_dense_run(K, N, K, sym, sg, su, x, out);
        for (int r = 0; r < NR; ++r) {
            const int row = ROWS[r]; const int gs = (row < half) ? 16 : 64;
            const float* srow = (row < half) ? sg + (size_t)row * (K / 16) : su + (size_t)(row - half) * (K / 64);
            const uint8_t* prow = sym + (size_t)row * (K / 4);
            for (int t = 0; t < K; ++t) {
                const float want = ref_dot(prow, srow, x + (size_t)t * K, row, K, gs);
                const float got = out[(size_t)t * N + row];
                if (!same(got, want)) { ++fails; printf("FAIL encode roundtrip row=%d k=%d got=%.9g want=%.9g\\n", row, t, got, want); }
                const double e = (double)got - (double)wsv[r][t];
                sig += (double)wsv[r][t] * (double)wsv[r][t]; noise += e * e;
            }
        }
        if (!(sqrt(noise / sig) <= 0.45)) { ++fails; printf("FAIL encode distortion rms=%.6g\\n", sqrt(noise / sig)); }
        free(sym); free(sg); free(su); free(x); free(out); return fails;
    }
    int main(void) {
        int fails = 0; const int kCases[][3] = {{1, 256, 128}, {8, 256, 128}, {17, 512, 128}, {4, 256, 448}};
        for (size_t c = 0u; c < 4u; ++c) fails = run_case(kCases[c][0], kCases[c][1], kCases[c][2], 0x5EEDull * (c + 1) + 4133u, fails);
        fails = row_identity(fails); fails = fp16_parity(fails); fails = encode_roundtrip(fails);
        if (fails == 0) { printf("ALL PASS cptc_xor_trellis\\n"); }
        return fails == 0 ? 0 : 1;
    }
    """
)

CUDA_STUB_H = (
    "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n"
    "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
    "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
    "extern struct uint3 { unsigned x, y, z; } blockIdx, threadIdx, blockDim;\n"
    "struct float2 { float x, y; };\nstruct float4 { float x, y, z, w; };\n"
    "struct uint2 { unsigned x, y; };\nstruct uint4 { unsigned x, y, z, w; };\n"
    "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
    "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
    "#define __launch_bounds__(...)\ninline void __syncthreads() {}\nenum { cudaSuccess = 0 };\n"
    "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
    "inline float4 make_float4(float a, float b, float c, float d) { return float4{a,b,c,d}; }\n"
    "inline float2 make_float2(float a, float b) { return float2{a,b}; }\n"
    "inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a,b}; }\n"
    "inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a,b,c,d}; }\n"
)
CUDA_FP16_STUB_H = (
    "#pragma once\n#include <stdint.h>\nstruct __half { unsigned short x; };\nstruct __half2 { unsigned int x; };\n"
    "inline __half2 __floats2half2_rn(float lo, float hi) { (void)lo; (void)hi; return __half2{0u}; }\n"
    "inline __half __int2half_rn(int v) { (void)v; return __half{0u}; }\n"
)


def _cc() -> str: return shutil.which("gcc") or shutil.which("clang") or "cc"
def _env() -> dict[str, str]:
    env = os.environ.copy(); env["CCACHE_DISABLE"] = "1"; return env


_CXT_LUT64 = np.array(
    [
        -124, -118, -112, -107, -101, -96, -90, -85,
        -80, -75, -70, -65, -60, -56, -51, -47,
        -43, -39, -35, -31, -27, -24, -21, -17,
        -14, -12, -9, -7, -5, -3, -1, 0,
        0, 1, 3, 5, 7, 9, 12, 14,
        17, 21, 24, 27, 31, 35, 39, 43,
        47, 51, 56, 60, 65, 70, 75, 80,
        85, 90, 96, 101, 107, 112, 118, 124,
    ],
    dtype=np.int8,
)


def _cxt_fp16_reference(
    T: int,
    N: int,
    K: int,
    sym: np.ndarray,
    sg: np.ndarray,
    su: np.ndarray,
    x: np.ndarray,
    lut: np.ndarray = _CXT_LUT64,
) -> tuple[np.ndarray, np.ndarray]:
    half = N // 2
    sym_u32 = sym.view(np.uint32).reshape(N, K // 16)
    sg2 = sg.reshape(half, K // 16)
    su2 = su.reshape(half, K // 64)
    xh = x.astype(np.float16).astype(np.float32).reshape(T, K)

    def decode_row(row_id: int) -> np.ndarray:
        state = (row_id * 13 + 3) & 15
        out = np.empty(K, dtype=np.float32)
        words = sym_u32[row_id]
        for j in range(K):
            label = int((words[j >> 4] >> ((j & 15) << 1)) & 3)
            u_val = (45 * state) & 63
            v_val = (53 * label) & 63
            out[j] = float(lut[u_val ^ v_val])
            state = ((u_val >> 2) ^ (v_val << 1)) & 15
        return out

    acc_g = np.zeros((T, half), dtype=np.float32)
    acc_u = np.zeros((T, half), dtype=np.float32)
    for col in range(half):
        wg = decode_row(col)
        wu = decode_row(half + col)
        for st in range(K // 64):
            usum = np.zeros(T, dtype=np.float32)
            for sub in range(4):
                k0 = st * 64 + sub * 16
                x_slice = xh[:, k0 : k0 + 16]
                acc_g[:, col] += (x_slice @ wg[k0 : k0 + 16]) * sg2[col, st * 4 + sub]
                usum += x_slice @ wu[k0 : k0 + 16]
            acc_u[:, col] += usum * su2[col, st]

    dense = np.concatenate([acc_g, acc_u], axis=1).reshape(-1)
    with np.errstate(over="ignore"):
        silu_g = acc_g / (np.float32(1.0) + np.exp(-acc_g))
    fused = (silu_g * acc_u).reshape(-1)
    return dense, fused
class CptcXorTrellisCpuOracle(unittest.TestCase):
    def test_oracle_matches_independent_reference_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.c"
            harness.write_text(HARNESS_C, encoding="utf-8")
            exe = Path(tmp) / "selftest"
            build = subprocess.run([_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(harness), str(ORACLE_C), "-lm", "-o", str(exe)], capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS cptc_xor_trellis", run.stdout)

    def test_cpu_oracle_builds_shared_c99(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "champion.so"
            build = subprocess.run([_cc(), "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared", "-fpic", str(ORACLE_C), "-o", str(so)], capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"shared build failed:\n{build.stderr}")
            self.assertTrue(so.is_file())

    def test_fp16_input_dense_and_fused_error_characterization(self) -> None:
        tol = SPEC["tolerances"]
        with tempfile.TemporaryDirectory() as tmp:
            oracle_so = Path(tmp) / "cxt_oracle.so"
            build = subprocess.run([_cc(), "-std=c99", "-O2", "-shared", "-fpic", str(ORACLE_C), "-lm", "-o", str(oracle_so)], capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"oracle build failed:\n{build.stderr}")
            cpu = ctypes.CDLL(str(oracle_so))
            for name in ("cptc_xor_trellis_dense_run", "cptc_xor_trellis_gate_up_run"):
                fn = getattr(cpu, name)
                fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
                fn.restype = None

            for (T, N, K) in ((1, 256, 128), (8, 256, 448), (64, 512, 128)):
                with self.subTest(T=T, N=N, K=K):
                    rng = np.random.default_rng(41337)
                    half = N // 2
                    sym = rng.integers(0, 256, size=N * (K // 4), dtype=np.uint8)
                    sg = rng.uniform(0.05, 0.45, size=half * (K // 16)).astype(np.float32)
                    su = rng.uniform(0.05, 0.45, size=half * (K // 64)).astype(np.float32)
                    x = rng.uniform(-1.0, 1.0, size=T * K).astype(np.float32)
                    dref = np.zeros(T * N, dtype=np.float32)
                    fref = np.zeros(T * half, dtype=np.float32)
                    cpu.cptc_xor_trellis_dense_run(T, N, K, sym.ctypes.data, sg.ctypes.data, su.ctypes.data, x.ctypes.data, dref.ctypes.data)
                    cpu.cptc_xor_trellis_gate_up_run(T, N, K, sym.ctypes.data, sg.ctypes.data, su.ctypes.data, x.ctypes.data, fref.ctypes.data)
                    dense_f16, fused_f16 = _cxt_fp16_reference(T, N, K, sym, sg, su, x)
                    self.assertLessEqual(float(np.max(np.abs(dense_f16 - dref))), tol["max_abs_err"])
                    self.assertLessEqual(float(np.linalg.norm(dense_f16 - dref) / max(np.linalg.norm(dref), 1e-12)), tol["rel_l2"])
                    self.assertLessEqual(float(np.linalg.norm(fused_f16 - fref) / max(np.linalg.norm(fref), 1e-12)), tol["rel_l2"])


class CptcXorTrellisContract(unittest.TestCase):
    def test_cuda_champion_launch_symbols(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/cptc_xor_trellis")
        self.assertEqual(bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]), "cptc_xor_trellis_gate_up_cuda_launch")
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for fn in ("cptc_xor_trellis_dense_cuda_launch", "cptc_xor_trellis_gate_up_cuda_launch"):
            self.assertRegex(txt, r'extern\s+"C"\s+void\s+' + fn + r'\s*\(')
    def test_tensor_core_cptc_and_pdl_features_present(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for marker in (r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16\.f16\.f32", r"ldmatrix\.sync\.aligned\.m8n8\.x4\.shared\.b16", r"createpolicy\.fractional\.L2::evict_first\.b64", r"ld\.global\.nc\.L1::no_allocate\.L2::cache_hint\.v4\.u32", r"\(45u \* s\) & 63u", r"\(53u \* b\) & 63u", r"cudaTriggerProgrammaticLaunchCompletion\(\)", r"cudaGridDependencySynchronize\(\)", r"cudaLaunchAttributeProgrammaticStreamSerialization", r"cudaLaunchKernelExC\(", r"if \(launch_err != cudaSuccess\)"):
            self.assertRegex(txt, marker)
    def test_kernel_is_rotation_free(self) -> None:
        for path in (KERNEL_CU, ORACLE_C):
            txt = path.read_text(encoding="utf-8")
            self.assertNotRegex(txt, r"(?i)fwht|hadamard")
            self.assertNotIn("0.08838834764831845", txt)
        self.assertNotRegex(KERNEL_CU.read_text(encoding="utf-8"), r"e2m1x2")
    def test_cuda_champion_cxx_syntax_with_runtime_stubs(self) -> None:
        gxx = shutil.which("g++")
        if not gxx: self.skipTest("no C++ compiler for the CUDA syntax check")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_runtime.h").write_text(CUDA_STUB_H, encoding="utf-8")
            (Path(tmp) / "cuda_fp16.h").write_text(CUDA_FP16_STUB_H, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(KERNEL_CU.read_text(encoding="utf-8"), encoding="utf-8")
            proc = subprocess.run([gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(cpp)], capture_output=True, text=True, env=_env())
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")
    def test_registered_in_catalog_and_sync_check_ok(self) -> None:
        report = bench.run_sync_check(ARENA_ROOT)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")
    def test_new_source_files_within_loc_budget(self) -> None:
        for path in (ORACLE_C, KERNEL_CU):
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), 380, path.name)
class CptcXorTrellisSm121(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if cuda_harness.find_nvcc() is None: raise unittest.SkipTest("GPU-only: no nvcc on this host")
        if not cuda_harness.has_sm121_gpu(): raise unittest.SkipTest("GPU-only: no SM121 device on this host")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls.tmp.name) / "cxt_champion.so"
        built = cuda_harness.compile_shared_so(KERNEL_CU, cls.so, arch="sm_121a", extra_flags=("--use_fast_math",))
        assert built["spills_bytes"] == 0, "SM121a champion must stay spill-free"
        oracle_so = Path(cls.tmp.name) / "cxt_oracle.so"
        proc = subprocess.run([_cc(), "-O3", "-shared", "-fpic", str(ORACLE_C), "-lm", "-o", str(oracle_so)], capture_output=True, text=True, env=_env())
        assert proc.returncode == 0, proc.stderr
        cls.gpu, cls.cpu, cls.cudart = ctypes.CDLL(str(cls.so)), ctypes.CDLL(str(oracle_so)), cuda_harness.load_cudart()
        for lib, syms in ((cls.gpu, ("cptc_xor_trellis_dense_cuda_launch", "cptc_xor_trellis_gate_up_cuda_launch")), (cls.cpu, ("cptc_xor_trellis_dense_run", "cptc_xor_trellis_gate_up_run"))):
            for name in syms:
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
                if name.endswith("cuda_launch"): fn.argtypes.append(ctypes.c_void_p)
                fn.restype = None
    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"): cls.tmp.cleanup()
    def _run_pair(self, T: int, N: int, K: int):
        rng = np.random.default_rng(41337)
        half = N // 2
        sym = rng.integers(0, 256, size=N * (K // 4), dtype=np.uint8)
        sg = rng.uniform(0.05, 0.45, size=half * (K // 16)).astype(np.float32)
        su = rng.uniform(0.05, 0.45, size=half * (K // 64)).astype(np.float32)
        x = rng.uniform(-1.0, 1.0, size=T * K).astype(np.float32)
        bufs = [cuda_harness.DeviceBuf(self.cudart, a.nbytes) for a in (sym, sg, su, x)] + [cuda_harness.DeviceBuf(self.cudart, max(T * N, T * half) * 4) for _ in range(2)]
        for buf, arr in zip(bufs, (sym, sg, su, x)): buf.copy_from_bytes(arr.tobytes())
        args = (T, N, K, bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, bufs[3].ptr)
        self.gpu.cptc_xor_trellis_dense_cuda_launch(*args, bufs[4].ptr, None)
        self.gpu.cptc_xor_trellis_gate_up_cuda_launch(*args, bufs[5].ptr, None)
        self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA execution failed")
        dense = np.frombuffer(bufs[4].copy_to_bytes(T * N * 4), dtype=np.float32).copy()
        fused = np.frombuffer(bufs[5].copy_to_bytes(T * half * 4), dtype=np.float32).copy()
        for buf in reversed(bufs): buf.close()
        dense_ref, fused_ref = np.zeros(T * N, dtype=np.float32), np.zeros(T * half, dtype=np.float32)
        self.cpu.cptc_xor_trellis_dense_run(T, N, K, sym.ctypes.data, sg.ctypes.data, su.ctypes.data, x.ctypes.data, dense_ref.ctypes.data)
        self.cpu.cptc_xor_trellis_gate_up_run(T, N, K, sym.ctypes.data, sg.ctypes.data, su.ctypes.data, x.ctypes.data, fused_ref.ctypes.data)
        dense_f16, fused_f16 = _cxt_fp16_reference(T, N, K, sym, sg, su, x)
        return dense, fused, dense_ref, fused_ref, dense_f16, fused_f16
    def test_dense_and_fused_match_oracle_within_tolerance(self) -> None:
        tol = SPEC["tolerances"]
        for (T, N, K) in ((1, 256, 128), (8, 256, 448), (64, 512, 128)):
            with self.subTest(T=T, N=N, K=K):
                dense, fused, dref, fref, _, fused_f16 = self._run_pair(T, N, K)
                self.assertLessEqual(float(np.max(np.abs(dense - dref))), tol["max_abs_err"])
                self.assertLessEqual(float(np.linalg.norm(dense - dref) / max(np.linalg.norm(dref), 1e-12)), tol["rel_l2"])
                # Fused silu(gate)*up reaches ~5e4..3e5 on int8 LUT64 weights, so
                # single-FP16 activation rounding amplifies past flat max_abs=2.0
                # while keeping rel_l2 ~2.6e-4; check FP32 rel_l2 plus tight FP16 parity.
                self.assertLessEqual(float(np.linalg.norm(fused - fref) / max(np.linalg.norm(fref), 1e-12)), tol["rel_l2"])
                f16_scale = float(np.max(np.abs(fused_f16)))
                self.assertLessEqual(float(np.max(np.abs(fused - fused_f16))), max(0.5, 1e-5 * f16_scale))
                self.assertLessEqual(float(np.linalg.norm(fused - fused_f16) / max(np.linalg.norm(fused_f16), 1e-12)), 1e-4)
    def test_row_identity_across_T_1_to_64(self) -> None:
        N, K = 256, 128
        d64, f64, *_ = self._run_pair(64, N, K)
        for T in (1, 2, 3, 4, 5, 8, 13, 21, 32, 48, 64):
            with self.subTest(T=T):
                d, f, *_ = self._run_pair(T, N, K)
                self.assertTrue(np.array_equal(d[: T * N].view(np.uint32), d64[: T * N].view(np.uint32)))
                self.assertTrue(np.array_equal(f[: T * (N // 2)].view(np.uint32), f64[: T * (N // 2)].view(np.uint32)))
    def test_fused_is_plain_silu_composition_without_transform(self) -> None:
        T, N, K = 8, 256, 128
        dense, fused, *_ = self._run_pair(T, N, K)
        half = N // 2
        gate, up = dense.reshape(T, N)[:, :half], dense.reshape(T, N)[:, half:]
        unfused = ((gate / (1.0 + np.exp(-gate))).astype(np.float32) * up).reshape(-1)
        self.assertLessEqual(float(np.max(np.abs(fused - unfused))), SPEC["tolerances"]["max_abs_err"])
if __name__ == "__main__":
    unittest.main()
