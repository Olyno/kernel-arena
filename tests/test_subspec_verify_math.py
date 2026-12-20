"""Offline math and contract tests for the batched speculative MXFP4 verify GEMV.

Compiles the arena C99 oracle together with an independent sequential reference
(per-token single-vector E2M1 nibble decode and UE8M0 power-of-two scaling, no
shared helpers) at `cc -std=c99 -O2 -Wall -Wextra -Werror` and requires bit-exact
agreement across token counts B = 1, 4, 8, 12, both production K values, dense,
sparse and NULL verify masks, and edge UE8M0 scale bytes. Also checks the sm_121a
champion's launch symbol and a CUDA-runtime-stubbed C++ syntax contract.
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

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "subspec_verify_gemv" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "subspec_verify_gemv" / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    void subspec_verify_gemv_run(
        int N, int K, int B,
        const float* x, const uint8_t* w_q4, const uint8_t* w_scale,
        const uint8_t* verify_mask, float* out);

    static uint64_t g_seed;
    static uint64_t lcg(void) {
        g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
        return g_seed;
    }
    static float frand(float lo, float hi) {
        double u = (double)(lcg() >> 40) / 16777216.0;
        return (float)(lo + (hi - lo) * u);
    }

    static const float kRefMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

    static float ref_weight(unsigned nib) {
        const float m = kRefMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    }

    /* UE8M0 2^(e-127); the reserved NaN byte 0xFF folds to a zero block. */
    static float ref_scale(uint8_t e) {
        return (e == 255u) ? 0.0f : ldexpf(1.0f, (int)e - 127);
    }

    /* Independent sequential reference: one standalone single-vector dot per row,
     * straight nibble arithmetic, shared with the oracle only in semantics. */
    static float ref_dot(
        int row, int K, const float* xr, const uint8_t* w_q4, const uint8_t* w_scale)
    {
        const int nblk = K / 32;
        const uint8_t* qrow = w_q4 + (size_t)row * (size_t)(K / 2);
        const uint8_t* srow = w_scale + (size_t)row * (size_t)nblk;
        float acc = 0.0f;
        for (int g = 0; g < nblk; ++g) {
            float dot = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = qrow[g * 16 + i];
                dot = fmaf(ref_weight((unsigned)(byte & 15u)), xr[g * 32 + 2 * i], dot);
                dot = fmaf(ref_weight((unsigned)(byte >> 4)), xr[g * 32 + 2 * i + 1], dot);
            }
            acc = fmaf(ref_scale(srow[g]), dot, acc);
        }
        return acc;
    }

    struct Case { int B, K, N, sparse, null_mask; };
    static const struct Case kCases[] = {
        { 1,  256, 8, 0, 0},
        { 4,  256, 8, 0, 0},
        { 8,  256, 8, 1, 0},
        {12,  256, 8, 1, 0},
        { 8,  256, 8, 1, 1},
        { 1, 5120, 6, 0, 0},
        { 4, 5120, 6, 1, 0},
        { 8, 5120, 6, 0, 0},
        {12, 5120, 6, 1, 0},
    };

    int main(void) {
        int failures = 0;
        static const uint8_t kEdge[4] = { 0u, 1u, 130u, 255u };
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            const struct Case* cs = &kCases[c];
            const int nblk = cs->K / 32;
            g_seed = 0xA5A5A5A5C3C3C3C3ull
                ^ ((uint64_t)cs->B * 131u + (uint64_t)cs->K * 977u
                   + (uint64_t)cs->N * 31u + c * 7u + 1ull);

            const size_t n_x = (size_t)cs->B * (size_t)cs->K;
            const size_t n_q = (size_t)cs->N * (size_t)(cs->K / 2);
            const size_t n_s = (size_t)cs->N * (size_t)nblk;
            float* x = (float*)malloc(n_x * sizeof(float));
            uint8_t* wq = (uint8_t*)malloc(n_q);
            uint8_t* ws = (uint8_t*)malloc(n_s);
            uint8_t* vm = (uint8_t*)malloc((size_t)cs->N);
            float* out = (float*)calloc((size_t)cs->B * (size_t)cs->N, sizeof(float));

            for (size_t i = 0u; i < n_x; ++i) x[i] = frand(-0.5f, 0.5f);
            for (size_t i = 0u; i < n_q; ++i) wq[i] = (uint8_t)(lcg() >> 33);
            for (size_t i = 0u; i < n_s; ++i) {
                ws[i] = (i % 11u == 5u) ? kEdge[lcg() % 4ull]
                                        : (uint8_t)(122u + lcg() % 5u);
            }
            for (int r = 0; r < cs->N; ++r) {
                vm[r] = (uint8_t)((cs->sparse && r % 3 == 2) ? 0u : 1u);
            }

            subspec_verify_gemv_run(
                cs->N, cs->K, cs->B, x, wq, ws, cs->null_mask ? NULL : vm, out);

            for (int b = 0; b < cs->B && failures < 8; ++b) {
                for (int r = 0; r < cs->N && failures < 8; ++r) {
                    float want;
                    if (!cs->null_mask && vm[r] == 0u) {
                        want = 0.0f;
                    } else {
                        want = ref_dot(r, cs->K, x + (size_t)b * (size_t)cs->K, wq, ws);
                    }
                    const float got = out[(size_t)b * (size_t)cs->N + (size_t)r];
                    if (memcmp(&got, &want, sizeof got) != 0) {
                        ++failures;
                        printf("FAIL case=%u b=%d r=%d got=%.9g want=%.9g\\n",
                            c, b, r, got, want);
                    }
                }
            }
            printf("PASS case=%u B=%d K=%d N=%d sparse=%d null_mask=%d\\n",
                c, cs->B, cs->K, cs->N, cs->sparse, cs->null_mask);
            free(x); free(wq); free(ws); free(vm); free(out);
        }
        if (failures == 0) printf("ALL PASS subspec_verify_gemv\\n");
        return failures == 0 ? 0 : 1;
    }
    """
)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


class SubspecVerifyMath(unittest.TestCase):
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
            self.assertIn("ALL PASS subspec_verify_gemv", run.stdout)

    def test_cuda_champion_launch_symbol(self) -> None:
        algos = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in algos if e["algo"] == "moe/subspec_verify_gemv")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "subspec_verify_gemv_cuda_launch")

    def test_cuda_champion_cxx_syntax_with_runtime_stubs(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\n"
            "struct uint4 { unsigned x, y, z, w; };\n"
            "extern struct uint3 blockIdx, threadIdx, blockDim;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "inline void __syncthreads() {}\n"
            "enum { cudaSuccess = 0 };\n"
            "enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };\n"
            "enum cudaDeviceAttr { cudaDevAttrMaxSharedMemoryPerBlockOptin = 97 };\n"
            "inline int cudaFuncSetAttribute(const void*, int, int) { return 0; }\n"
            "inline int cudaDeviceGetAttribute(int* v, int, int) { *v = 101376; return 0; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned, unsigned = 32) { return v; }\n"
            "inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }\n"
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
