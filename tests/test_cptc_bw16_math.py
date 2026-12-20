"""Deterministic CPU-reference math harness for the CPTC trellis / BW16 lattice GEMV.

Compiles the arena CPU champion together with an independent reference harness
(closed-form LSB-first bit extraction plus 64-bit modular-multiply trellis math,
no shared helpers) at `cc -std=c99 -O2 -Wall -Wextra -Werror` and requires
bit-exact agreement across all three decode modes (CPTC 2.0 bpw, CPTC 1.5 bpw,
BW16) and several geometries, plus the sm_121a launch-symbol / syntax contracts
for the CUDA champion.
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

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "cptc_bw16_gemv" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "cptc_bw16_gemv" / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    void cptc_bw16_gemv_run(
        int num_tokens, int hidden, int rows, int mode,
        const float* x, const uint8_t* payload, const uint8_t* scales, float* out);

    static uint64_t g_seed;
    static uint64_t lcg(void) {
        g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
        return g_seed;
    }
    static float frand(float lo, float hi) {
        double u = (double)(lcg() >> 40) / 16777216.0;
        return (float)(lo + (hi - lo) * u);
    }

    /* The fixed 64-entry companded int8 codebook (spec data, duplicated here). */
    static const int8_t kRefLut[64] = {
        -124, -118, -112, -107, -101,  -96,  -90,  -85,
         -80,  -75,  -70,  -65,  -60,  -56,  -51,  -47,
         -43,  -39,  -35,  -31,  -27,  -24,  -21,  -17,
         -14,  -12,   -9,   -7,   -5,   -3,   -1,    0,
           0,    1,    3,    5,    7,    9,   12,   14,
          17,   21,   24,   27,   31,   35,   39,   43,
          47,   51,   56,   60,   65,   70,   75,   80,
          85,   90,   96,  101,  107,  112,  118,  124
    };

    static float ref_ue8m0(uint8_t u) {
        if (u == 0u) return ldexpf(1.0f, -127);
        if (u >= 255u) return 0.0f;
        return ldexpf(1.0f, (int)u - 127);
    }

    static unsigned ref_bit(const uint8_t* p, uint32_t bit) {
        return (p[bit >> 3u] >> (bit & 7u)) & 1u;
    }

    static unsigned ref_bits(const uint8_t* p, uint32_t bit, unsigned width) {
        unsigned v = 0u;
        for (unsigned i = 0u; i < width; ++i) v |= ref_bit(p, bit + i) << i;
        return v;
    }

    static unsigned ref_parity(uint32_t v) {
        unsigned c = 0u;
        while (v != 0u) { c ^= v & 1u; v >>= 1; }
        return c;
    }

    static float ref_row_dot(
        int row, int hidden, int mode,
        const uint8_t* rp, const float* xr, const uint8_t* row_scales
    ) {
        const uint32_t tiles = (uint32_t)hidden / 16u;
        float acc = 0.0f;
        if (mode == 2) {
            for (uint32_t blk = 0u; blk < tiles; ++blk) {
                const uint8_t* bp = rp + blk * 5u;
                const unsigned m = bp[4] & 31u;
                float dot = 0.0f;
                for (unsigned j = 0u; j < 16u; ++j) {
                    const unsigned q = ref_bits(bp, 2u * j, 2u);
                    const unsigned t = ref_parity(m & j) ^ ((m >> 4) & 1u);
                    const float n = (float)((q << 1) | t) - 3.5f;
                    dot = fmaf(n, xr[blk * 16u + j], dot);
                }
                acc = fmaf(ref_ue8m0(row_scales[blk]) * 0.25f, dot, acc);
            }
            return acc;
        }
        for (uint32_t tile = 0u; tile < tiles; ++tile) {
            const uint32_t bit0 = mode == 0 ? tile * 32u : tile * 24u;
            uint32_t s = ((uint32_t)row * 13u + tile * 7u + 3u) & 15u;
            for (unsigned j = 0u; j < 16u; ++j) {
                unsigned b;
                if (mode == 0) {
                    b = ref_bits(rp, bit0 + 2u * j, 2u);
                } else if ((j & 1u) == 0u) {
                    b = ref_bits(rp, bit0 + (j >> 1u) * 3u, 2u);
                } else {
                    b = ref_bits(rp, bit0 + (j >> 1u) * 3u + 2u, 1u);
                }
                const uint32_t u = (uint32_t)(((uint64_t)s * 45ull) % 64ull);
                const uint32_t v = (uint32_t)(((uint64_t)b * 53ull) % 64ull);
                acc = fmaf((float)kRefLut[(u ^ v) & 63u], xr[tile * 16u + j], acc);
                s = (uint32_t)((((uint64_t)u >> 2u) ^ ((uint64_t)v << 1u)) % 16ull);
            }
        }
        return acc * (ref_ue8m0(row_scales[0]) * (1.0f / 128.0f));
    }

    struct Case { int mode, hidden, rows, tokens; };
    static const struct Case kCases[] = {
        {0,  64,  4, 2}, {1,  64,  4, 2}, {2,  64,  4, 2},
        {0, 128,  8, 2}, {1, 128,  8, 2}, {2, 128,  8, 2},
        {0,  16,  3, 1}, {1,  16,  3, 1}, {2,  16,  3, 1},
        {0, 256,  5, 2}, {1, 256,  5, 2}, {2, 256,  5, 2},
    };

    int main(void) {
        int failures = 0;
        static const uint8_t kEdge[4] = { 0u, 1u, 254u, 255u };
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            const struct Case* cs = &kCases[c];
            const uint32_t h = (uint32_t)cs->hidden;
            const uint32_t p_stride = h * 5u / 16u;
            const uint32_t row_stride = cs->mode == 0 ? h / 4u
                : (cs->mode == 1 ? h * 3u / 16u : p_stride);
            g_seed = 0x9E3779B97F4A7C15ull
                ^ ((uint64_t)cs->mode * 131u + (uint64_t)h * 977u
                   + (uint64_t)cs->rows * 31u + c * 7u + 1ull);

            const size_t n_x = (size_t)cs->tokens * h;
            const size_t n_p = (size_t)cs->rows * p_stride;
            const size_t n_s = (size_t)cs->rows * (h / 16u);
            float* x = (float*)malloc(n_x * sizeof(float));
            uint8_t* pl = (uint8_t*)malloc(n_p);
            uint8_t* sc = (uint8_t*)malloc(n_s);
            float* out = (float*)calloc((size_t)cs->tokens * (size_t)cs->rows, sizeof(float));

            for (size_t i = 0u; i < n_x; ++i) x[i] = frand(-0.5f, 0.5f);
            for (size_t i = 0u; i < n_p; ++i) pl[i] = (uint8_t)(lcg() >> 33);
            for (size_t i = 0u; i < n_s; ++i) {
                sc[i] = (i % 7u == 3u) ? kEdge[lcg() % 4ull]
                                       : (uint8_t)(122u + lcg() % 5ull);
            }

            cptc_bw16_gemv_run(cs->tokens, cs->hidden, cs->rows, cs->mode, x, pl, sc, out);

            for (int t = 0; t < cs->tokens && failures < 8; ++t) {
                for (int r = 0; r < cs->rows && failures < 8; ++r) {
                    const uint8_t* rp = pl + (size_t)r * row_stride;
                    const uint8_t* rsc = cs->mode == 2 ? sc + (size_t)r * (h / 16u) : sc + r;
                    const float want = ref_row_dot(
                        r, cs->hidden, cs->mode, rp, x + (size_t)t * h, rsc);
                    const float got = out[(size_t)t * (size_t)cs->rows + (size_t)r];
                    if (memcmp(&got, &want, sizeof want) != 0) {
                        ++failures;
                        printf("FAIL case=%u t=%d r=%d got=%.9g want=%.9g\\n",
                            c, t, r, got, want);
                    }
                }
            }
            printf("PASS case=%u mode=%d hidden=%d rows=%d tokens=%d\\n",
                c, cs->mode, cs->hidden, cs->rows, cs->tokens);
            free(x); free(pl); free(sc); free(out);
        }
        if (failures == 0) printf("ALL PASS cptc_bw16_gemv\\n");
        return failures == 0 ? 0 : 1;
    }
    """
)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


class CptcBw16Math(unittest.TestCase):
    def test_cpu_oracle_matches_independent_reference_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.c"
            harness.write_text(HARNESS_C, encoding="utf-8")
            exe = Path(tmp) / "selftest"
            cmd = [_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                   str(harness), str(ORACLE_C), "-lm", "-o", str(exe)]
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            build = subprocess.run(cmd, capture_output=True, text=True, env=env)
            self.assertEqual(build.returncode, 0, f"build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS cptc_bw16_gemv", run.stdout)

    def test_cuda_champion_syntax_and_launch_symbol(self) -> None:
        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "moe/cptc_bw16_gemv")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "cptc_bw16_gemv_cuda_launch")

        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\n"
            "extern struct uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "inline void __syncthreads() {}\n"
            "enum { cudaSuccess = 0 };\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned, unsigned = 32) { return v; }\n"
            "inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }\n"
            "inline float __uint_as_float(unsigned u) "
            "{ float f; memcpy(&f, &u, sizeof f); return f; }\n"
        )
        src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "cuda_runtime.h"
            hdr.write_text(stub, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(src, encoding="utf-8")
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(cpp)],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_nvcc_ptx_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        flags = NVCC_FLAGS.split()
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [nvcc, *flags, "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    stores = int(re.search(r"(\d+) bytes spill stores", line).group(1))
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
