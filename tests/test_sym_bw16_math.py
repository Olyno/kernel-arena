"""Deterministic CPU-reference math harness for the symmetric BW16 GEMV family.

Compiles the arena CPU champion together with an independent reference harness
(LSB-first absolute-bit extraction, parity-form RM(1,4) codewords, its own
SoA/packed layout formulas) at `cc -std=c99 -O2 -Wall -Wextra -Werror` and
requires bit-exact agreement for the base GEMV, the fused CSR sparse-outlier
epilogue, and the TOPK=6 grouped-expert dispatch across K = 320 (tile tail),
K = 5120 (one full 32-tile SoA block) and K = 10240 (multi-block SoA rows),
plus the sm_121 launch-symbol / C++ syntax contracts for the CUDA champion.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "sym_bw16_gemv" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "sym_bw16_gemv" / "backends" / "cuda_sm121" / "champion.cu"

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    void sym_bw16_gemv_run(int, int, const float*, const uint8_t*, const float*, float*);
    void sym_bw16_gemv_sparse_run(int, int, const float*, const uint8_t*, const float*, float*,
        const int32_t*, const int32_t*, const float*);
    void sym_bw16_topk6_sparse_run(int, int, const float*, const uint8_t*, const float*, float*,
        const int32_t*, const float*, const int32_t*, const int32_t*, const float*);

    static uint64_t g_seed;
    static uint64_t lcg(void) {
        g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
        return g_seed;
    }
    static float frand(float lo, float hi) {
        double u = (double)(lcg() >> 40) / 16777216.0;
        return (float)(lo + (hi - lo) * u);
    }

    static unsigned ref_bit(const uint8_t* p, uint32_t bit) {
        return (p[bit >> 3u] >> (bit & 7u)) & 1u;
    }
    static void set_bit(uint8_t* p, uint32_t bit, unsigned v) {
        if (v) p[bit >> 3u] |= (uint8_t)(1u << (bit & 7u));
        else p[bit >> 3u] &= (uint8_t)~(1u << (bit & 7u));
    }
    static unsigned ref_parity32(uint32_t v) {
        unsigned c = 0u;
        while (v != 0u) { c ^= v & 1u; v >>= 1; }
        return c;
    }
    /* b0[j][i]: uint16 j of the first 160 absolute LSB-first bits. */
    static unsigned ref_b0(const uint8_t* img, int j, int i) {
        return ref_bit(img, 16u * (unsigned)j + (unsigned)i);
    }
    /* m5[j]: 5-bit RM(1,4) index, words u1[1] / u1[2] of the second half. */
    static unsigned ref_m5(const uint8_t* img, int j) {
        const uint32_t base = (j < 6) ? 160u + 5u * (uint32_t)j
                                      : 192u + 5u * (uint32_t)(j - 6);
        unsigned v = 0u;
        for (unsigned b = 0u; b < 5u; ++b) v |= ref_bit(img, base + b) << b;
        return v;
    }
    static unsigned ref_s2(const uint8_t* img, unsigned k) { return ref_bit(img, 212u + k); }
    static unsigned ref_cbit(uint32_t m, unsigned i) {
        return ref_parity32((m & 15u) & i) ^ ((m >> 4) & 1u);
    }

    static uint8_t* tile_dst(uint8_t* row, int n_tiles, int t, size_t half) {
        const int blk = t >> 5;
        const int sub = t & 31;
        if ((blk + 1) * 32 <= n_tiles) {
            return row + (size_t)(blk * 64 + sub + (int)half * 32) * 16u;
        }
        return row + (size_t)t * 32u + half * 16u;
    }

    static void encode_row(uint8_t* row, int n_tiles) {
        uint8_t img[32];
        for (int t = 0; t < n_tiles; ++t) {
            memset(img, 0, sizeof img);
            for (int j = 0; j < 10; ++j) {
                for (int i = 0; i < 16; ++i) set_bit(img, 16u * (unsigned)j + (unsigned)i,
                    (unsigned)(lcg() >> 57) & 1u);
                for (int b = 0; b < 5; ++b) {
                    const uint32_t base = (j < 6) ? 160u + 5u * (unsigned)j
                                                  : 192u + 5u * (unsigned)(j - 6);
                    set_bit(img, base + (unsigned)b, (unsigned)(lcg() >> 59) & 1u);
                }
            }
            for (unsigned k = 0; k < 44u; ++k) set_bit(img, 212u + k, (unsigned)(lcg() >> 61) & 1u);
            memcpy(tile_dst(row, n_tiles, t, 0u), img, 16u);
            memcpy(tile_dst(row, n_tiles, t, 1u), img + 16u, 16u);
        }
    }

    static double ref_row_dot(int n_tiles, const uint8_t* row, const float* x) {
        double acc1 = 0.0;
        double acc2 = 0.0;
        uint8_t img[32];
        for (int t = 0; t < n_tiles; ++t) {
            memcpy(img, tile_dst((uint8_t*)row, n_tiles, t, 0u), 16u);
            memcpy(img + 16u, tile_dst((uint8_t*)row, n_tiles, t, 1u), 16u);
            unsigned pos = 0u;
            for (int j = 0; j < 10; ++j) {
                const uint32_t m = ref_m5(img, j);
                const float* xg = x + (size_t)t * 160u + j * 16;
                for (int i = 0; i < 16; ++i) {
                    const unsigned b = ref_b0(img, j, i);
                    if (ref_cbit(m, (unsigned)i)) {
                        acc1 += b ? (double)xg[i] : -(double)xg[i];
                    } else if (b) {
                        const unsigned sbit = pos < 44u ? ref_s2(img, pos) : 0u;
                        pos++;
                        acc2 += sbit ? (double)xg[i] : -(double)xg[i];
                    }
                }
            }
        }
        return acc1 + 2.0 * acc2;
    }

    static double ref_csr(int r, const int32_t* row_ptr, const int32_t* col_idx,
        const float* val, const float* x) {
        double s = 0.0;
        for (int32_t j = row_ptr[r]; j < row_ptr[r + 1]; ++j) {
            s += (double)val[j] * (double)x[col_idx[j]];
        }
        return s;
    }

    /* ~0.25% of K outliers per row (row 0 kept empty to cover the degenerate CSR row). */
    static int32_t build_csr(int R, int K, int32_t* row_ptr, int32_t* col_idx, float* val) {
        int32_t nnz = 0;
        row_ptr[0] = 0;
        for (int r = 0; r < R; ++r) {
            if (r == 0) { row_ptr[r + 1] = nnz; continue; }
            int target = K / 400;
            if (target < 1) target = 1;
            int32_t cols[64];
            int cnt = 0;
            while (cnt < target) {
                int32_t c = (int32_t)(lcg() % (uint64_t)K);
                int dup = 0;
                for (int i = 0; i < cnt; ++i) if (cols[i] == c) { dup = 1; break; }
                if (!dup) cols[cnt++] = c;
            }
            for (int i = 1; i < cnt; ++i) {
                int32_t v = cols[i];
                int jh = i - 1;
                while (jh >= 0 && cols[jh] > v) { cols[jh + 1] = cols[jh]; --jh; }
                cols[jh + 1] = v;
            }
            for (int i = 0; i < cnt; ++i) {
                col_idx[nnz + i] = cols[i];
                val[nnz + i] = frand(-2.0f, 2.0f);
            }
            nnz += cnt;
            row_ptr[r + 1] = nnz;
        }
        return nnz;
    }

    static int check(float got, float want, const char* tag, int a, int b) {
        if (memcmp(&got, &want, sizeof want) != 0) {
            printf("FAIL %s a=%d b=%d got=%.9g want=%.9g\\n", tag, a, b, got, want);
            return 1;
        }
        return 0;
    }

    struct Case { int kind, rows, K; };
    static const struct Case kCases[] = {
        {0, 5,   320}, {0, 7,  5120}, {0, 9, 10240},
        {1, 5,   320}, {1, 7,  5120}, {1, 9, 10240},
        {2, 4,   320}, {2, 3,  5120}, {2, 2, 10240},
    };

    int main(void) {
        int failures = 0;
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            const struct Case* cs = &kCases[c];
            const int n_tiles = cs->K / 160;
            const int topk = 6;
            const int R = (cs->kind == 2) ? 12 : cs->rows;
            g_seed = 0x9E3779B97F4A7C15ull ^ ((uint64_t)c * 131u + 7u);

            const size_t row_bytes = (size_t)n_tiles * 32u;
            float* x = (float*)malloc((size_t)cs->K * sizeof(float));
            uint8_t* w = (uint8_t*)malloc((size_t)R * row_bytes);
            float* sc = (float*)malloc((size_t)R * sizeof(float));
            float* out = (float*)calloc((size_t)cs->rows, sizeof(float));
            int32_t* rp = (int32_t*)malloc(((size_t)R + 1u) * sizeof(int32_t));
            const int32_t cap = (int32_t)((size_t)R * ((size_t)cs->K / 400u + 2u)) + 8;
            int32_t* ci = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
            float* vl = (float*)malloc((size_t)cap * sizeof(float));
            int32_t* er = (int32_t*)malloc((size_t)cs->rows * topk * sizeof(int32_t));
            float* rw = (float*)malloc((size_t)cs->rows * topk * sizeof(float));

            for (int i = 0; i < cs->K; ++i) x[i] = frand(-0.5f, 0.5f);
            for (int r = 0; r < R; ++r) encode_row(w + (size_t)r * row_bytes, n_tiles);
            for (int r = 0; r < R; ++r) sc[r] = frand(0.01f, 0.1f);
            (void)build_csr(R, cs->K, rp, ci, vl);
            if (cs->kind == 2) {
                for (int i = 0; i < cs->rows * topk; ++i) {
                    er[i] = (int32_t)(lcg() % (uint64_t)R);
                    rw[i] = frand(0.01f, 1.0f);
                }
            }

            if (cs->kind == 0) {
                sym_bw16_gemv_run(cs->rows, cs->K, x, w, sc, out);
                for (int r = 0; r < cs->rows; ++r) {
                    const float want = (float)ref_row_dot(n_tiles,
                        w + (size_t)r * row_bytes, x) * sc[r];
                    failures += check(out[r], want, "gemv", (int)c, r);
                }
            } else if (cs->kind == 1) {
                sym_bw16_gemv_sparse_run(cs->rows, cs->K, x, w, sc, out, rp, ci, vl);
                for (int r = 0; r < cs->rows; ++r) {
                    const double base = ref_row_dot(n_tiles, w + (size_t)r * row_bytes, x)
                        + ref_csr(r, rp, ci, vl, x);
                    const float want = (float)base * sc[r];
                    failures += check(out[r], want, "sparse", (int)c, r);
                }
            } else {
                sym_bw16_topk6_sparse_run(cs->rows, cs->K, x, w, sc, out, er, rw, rp, ci, vl);
                for (int t = 0; t < cs->rows; ++t) {
                    double acc = 0.0;
                    for (int k = 0; k < topk; ++k) {
                        const int r = er[t * topk + k];
                        const double base = ref_row_dot(n_tiles, w + (size_t)r * row_bytes, x)
                            + ref_csr(r, rp, ci, vl, x);
                        const float contrib = (float)base * sc[r];
                        acc += (double)(rw[t * topk + k] * contrib);
                    }
                    failures += check(out[t], (float)acc, "topk6", (int)c, t);
                }
            }
            printf("PASS case=%u kind=%d rows=%d K=%d\\n", c, cs->kind, cs->rows, cs->K);
            free(x); free(w); free(sc); free(out); free(rp); free(ci); free(vl); free(er); free(rw);
        }
        if (failures == 0) printf("ALL PASS sym_bw16_gemv_cpu\\n");
        return failures == 0 ? 0 : 1;
    }
    """
)


def _cc() -> str:
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _no_ccache_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    return env


class SymBw16Math(unittest.TestCase):
    def test_cpu_oracle_matches_independent_reference_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.c"
            harness.write_text(HARNESS_C, encoding="utf-8")
            exe = Path(tmp) / "selftest"
            cmd = [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                   str(harness), str(ORACLE_C), "-lm", "-o", str(exe)]
            build = subprocess.run(cmd, capture_output=True, text=True, env=_no_ccache_env())
            self.assertEqual(build.returncode, 0, f"build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS sym_bw16_gemv_cpu", run.stdout)

    def test_cuda_champion_syntax_with_stub_header(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        fp16 = (
            "#pragma once\n"
            "struct __half { unsigned short x; };\n"
            "struct half2 { __half x, y; };\n"
            "struct float2 { float x, y; };\n"
            "inline __half __float2half(float f) { __half h; h.x = (unsigned short)*(unsigned*)&f; return h; }\n"
            "inline float __half2float(__half h) { return (float)h.x; }\n"
            "inline half2 __float2half2_rn(float f) { __half h = __float2half(f); half2 r; r.x = h; r.y = h; return r; }\n"
            "inline half2 __hadd2(half2 a, half2 b) { half2 r; r.x.x = (unsigned short)(a.x.x + b.x.x); r.y.x = (unsigned short)(a.y.x + b.y.x); return r; }\n"
            "inline float2 __half22float2(half2 h) { float2 r; r.x = __half2float(h.x); r.y = __half2float(h.y); return r; }\n"
        )
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\nstruct uint4 { unsigned x, y, z, w; };\n"
            "extern struct uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "inline void __syncthreads() {}\n"
            "enum { cudaSuccess = 0 };\n"
            "enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };\n"
            "template <typename T> inline cudaError_t cudaFuncSetAttribute(T, cudaFuncAttribute, int) { return cudaSuccess; }\n"
            "template <typename T> inline T __ldcs(const T* p) { return *p; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned, unsigned = 32) { return v; }\n"
            "inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned c) { return c ? (lo >> c) | (hi << (32u - c)) : lo; }\n"
            "inline int __popc(unsigned v) { int n = 0; while (v) { n += (int)(v & 1u); v >>= 1; } return n; }\n"
            "inline int __ffs(unsigned v) { int p = 0; while (v) { if (v & 1u) return p + 1; v >>= 1; ++p; } return 0; }\n"
            "inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, sizeof f); return f; }\n"
            "inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, sizeof u); return u; }\n"
        )
        src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            (Path(tmp) / "cuda_fp16.h").write_text(fp16, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(cpp)],
                capture_output=True, text=True, env=_no_ccache_env(),
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_cuda_launch_symbols(self) -> None:
        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "moe/sym_bw16_gemv")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "sym_bw16_gemv_cuda_launch")
        exported = re.findall(
            r'extern\s+"C"\s+(?:__host__\s+)?void\s+([A-Za-z_]\w*)\s*\(',
            KERNEL_CU.read_text(encoding="utf-8"),
        )
        self.assertIn("sym_bw16_gemv_sparse_cuda_launch", exported)
        self.assertIn("sym_bw16_topk6_sparse_cuda_launch", exported)


if __name__ == "__main__":
    unittest.main()
