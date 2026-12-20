"""Deterministic CPU-reference math harness for the CoS-VQ + BARQ sub-2-bit GEMV.

Compiles the arena CPU champion together with an independent FP64 reference
(own nibble/bit dequantization, dense FP64 matvec -- no shared helpers) at
`cc -std=c99 -O2 -Wall -Wextra -Werror` and requires FP32-parity GEMV across
K = 128..5120, all-zero / all-one / structured sign-bitplanes and structured
index-and-nibble streams, plus the sm_121a launch-symbol and syntax contracts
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

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "cosvq_barq_gemv" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "cosvq_barq_gemv" / "backends" / "cuda_sm121" / "champion.cu"

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    void cosvq_barq_gemv_run(
        int N, int K, const float *x, const float *codebook, const uint8_t *idx,
        const uint8_t *gains_q, const float *row_scale, const uint8_t *res_bits,
        const float *res_alpha, float *out);

    static uint64_t g_seed;
    static uint64_t lcg(void) {
        g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
        return g_seed;
    }
    static float frand(float lo, float hi) {
        double u = (double)(lcg() >> 40) / 16777216.0;
        return (float)(lo + (hi - lo) * u);
    }

    struct Case { int n; int k; int mode; };
    static const struct Case kCases[] = {
        {8, 128, 0}, {64, 256, 0}, {64, 256, 1}, {64, 256, 2}, {64, 256, 3},
        {128, 512, 0}, {64, 5120, 0}, {2304, 5120, 3}, {2304, 5120, 0},
    };

    static uint8_t pattern_byte(size_t i, unsigned mul, unsigned add) {
        return (uint8_t)(i * (size_t)mul + (size_t)add);
    }

    static int run_case(const struct Case *cs) {
        const int N = cs->n, K = cs->k, mode = (int)cs->mode;
        const size_t svs = (size_t)K >> 4;
        const size_t grp = (size_t)K >> 7;
        const size_t nib_bytes = (size_t)N * svs / 2u;
        const size_t bit_bytes = (size_t)N * (size_t)K / 8u;

        g_seed = 0xDEADBEEFCAFEull ^ ((uint64_t)mode * 7919ull
               + (uint64_t)N * 31ull + (uint64_t)K * 7ull + 1ull);

        float *x = (float *)malloc((size_t)K * sizeof(float));
        float *cb = (float *)malloc(256u * 16u * sizeof(float));
        float *rs = (float *)malloc((size_t)N * sizeof(float));
        float *al = (float *)malloc((size_t)N * grp * sizeof(float));
        float *out = (float *)calloc((size_t)N, sizeof(float));
        uint8_t *idx = (uint8_t *)malloc((size_t)N * svs);
        uint8_t *gn = (uint8_t *)malloc(nib_bytes);
        uint8_t *rb = (uint8_t *)malloc(bit_bytes);
        for (int i = 0; i < K; ++i) x[i] = frand(-0.5f, 0.5f);
        for (int i = 0; i < 256 * 16; ++i) cb[i] = frand(-1.0f, 1.0f);
        for (int r = 0; r < N; ++r) rs[r] = frand(0.01f, 0.05f);
        for (size_t i = 0; i < (size_t)N * grp; ++i) al[i] = frand(0.01f, 0.05f);
        for (size_t i = 0; i < (size_t)N * svs; ++i)
            idx[i] = mode == 3 ? pattern_byte(i, 7u, 3u) : (uint8_t)(lcg() >> 33);
        for (size_t i = 0; i < nib_bytes; ++i)
            gn[i] = mode == 3 ? pattern_byte(i, 13u, 5u) : (uint8_t)(lcg() >> 33);
        for (size_t i = 0; i < bit_bytes; ++i) {
            if (mode == 1) rb[i] = 0x00u;
            else if (mode == 2) rb[i] = 0xFFu;
            else if (mode == 3) rb[i] = (uint8_t)(0x5Au ^ pattern_byte(i, 31u, 7u));
            else rb[i] = (uint8_t)(lcg() >> 33);
        }

        cosvq_barq_gemv_run(N, K, x, cb, idx, gn, rs, rb, al, out);

        int failures = 0;
        for (int r = 0; r < N; ++r) {
            double want = 0.0;
            for (int k = 0; k < K; ++k) {
                const size_t sv = (size_t)k >> 4;
                const size_t svg = (size_t)r * svs + sv;
                const unsigned ci = idx[svg];
                const unsigned gb = gn[svg >> 1];
                const unsigned nib = (svg & 1u) ? (gb >> 4) : (gb & 0x0Fu);
                const double gain = 0.5 + 0.25 * (double)nib;
                const size_t bit = (size_t)r * (size_t)K + (size_t)k;
                const int sb = (rb[bit >> 3] >> (bit & 7u)) & 1;
                const double alpha = (double)al[(size_t)r * grp + ((size_t)k >> 7)];
                const double w = (double)rs[r] * gain * (double)cb[ci * 16u + ((unsigned)k & 15u)]
                               + (sb ? alpha : -alpha);
                want += w * (double)x[k];
            }
            const double got = (double)out[r];
            if (fabs(got - want) > 1e-2 * (1.0 + fabs(want))) {
                ++failures;
                if (failures < 8) printf("FAIL mode=%d N=%d K=%d row=%d got=%.9g want=%.9g\\n",
                                         mode, N, K, r, got, want);
            }
        }
        free(x); free(cb); free(rs); free(al); free(out); free(idx); free(gn); free(rb);
        if (failures) return failures;
        printf("PASS mode=%d N=%d K=%d\\n", mode, N, K);
        return 0;
    }

    int main(void) {
        int failures = 0;
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            failures += run_case(&kCases[c]);
        }
        if (failures == 0) printf("ALL PASS cosvq_barq_gemv\\n");
        return failures == 0 ? 0 : 1;
    }
    """
)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


class CosvqBarqMath(unittest.TestCase):
    def test_oracle_matches_independent_reference(self) -> None:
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
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS cosvq_barq_gemv", run.stdout)

    def test_cuda_champion_syntax_and_launch_symbol(self) -> None:
        discovered = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in discovered if e["algo"] == "moe/cosvq_barq_gemv")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "cosvq_barq_gemv_cuda_launch")

        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\nstruct float4 { float x, y, z, w; };\n"
            "extern struct uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "inline void __syncthreads() {}\n"
            "enum { cudaSuccess = 0 };\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned, unsigned = 32) { return v; }\n"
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


if __name__ == "__main__":
    unittest.main()
