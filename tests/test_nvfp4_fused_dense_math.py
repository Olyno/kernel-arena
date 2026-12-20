"""Offline math and contract tests for the fused NVFP4 dense oracle and champion.

Compiles the arena C99 oracle together with an independent sequential reference
(per-(m,row) column-loop E2M1 nibble decode, sign-magnitude table, F8_E4M3FN
block scales and one shared FP32 scale2) at `cc -std=c99 -O2 -Wall -Wextra
-Werror` and requires bit-exact agreement for M = 1, 4, 16, 33, K = 128, 320,
416 and edge E4M3FN codes (zero, subnormals, max 448, NaN). Also checks the
exact shared-library build flags, the sm_121a launch symbols and a
CUDA-runtime-stubbed C++17 syntax contract.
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

ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "nvfp4_fused_qkvg_mlp"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    void nvfp4_fused_gate_up_swiglu_run(
        int M, int N, int K, int group_size, float scale2,
        const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out);
    void nvfp4_fused_qkvg_run(
        int M, int N_tot, int K, int group_size, float scale2,
        const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out);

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

    static float ref_e2m1(unsigned nib) {
        const float m = kRefMag[nib & 7u];
        return (nib & 8u) ? -m : m;
    }

    /* F8_E4M3FN: subnormal lattice step 2^-9, exponent bias 7, max 448 (0x7E);
     * 0x7F/0xFF decode to NaN. */
    static float ref_e4m3(uint8_t c) {
        const uint32_t e = ((uint32_t)c >> 3) & 15u;
        const uint32_t m = (uint32_t)c & 7u;
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        if (e == 15u && m == 7u) return NAN;
        const float mag = (e == 0u) ? (float)m * 0x1p-9f
            : ldexpf(1.0f + 0.125f * (float)m, (int)e - 7);
        return sign * mag;
    }

    /* Independent sequential reference: straight column loop over the row,
     * sharing only the semantics with the oracle. */
    static float ref_dot(
        int row, int m, int K, int gs, float s2,
        const float* x, const uint8_t* w, const uint8_t* s)
    {
        const int ngroups = K / gs;
        const uint8_t* wrow = w + (size_t)row * (size_t)(K / 2);
        const uint8_t* srow = s + (size_t)row * (size_t)ngroups;
        const float* xr = x + (size_t)m * (size_t)K;
        float acc = 0.0f;
        for (int g = 0; g < ngroups; ++g) {
            float d = 0.0f;
            for (int j = 0; j < gs; ++j) {
                const int k = g * gs + j;
                const uint8_t byte = wrow[k >> 1];
                const unsigned nib = (k & 1) ? (unsigned)(byte >> 4) : (unsigned)(byte & 15u);
                d = fmaf(ref_e2m1(nib), xr[k], d);
            }
            acc = fmaf(d, ref_e4m3(srow[g]) * s2, acc);
        }
        return acc;
    }

    struct Case { int M, K, N, qkvg; float s2; };
    static const struct Case kCases[] = {
        {  1, 128,  8, 0, 0.03125f},
        {  4, 128,  8, 1, 0.03125f},
        { 16, 320,  8, 0, 0.021972656f},
        { 33, 320, 16, 1, 0.03125f},
        {  1, 416,  8, 1, 0.021972656f},
        {  4, 416,  8, 0, 0.03125f},
        { 16, 128, 16, 1, 0.021972656f},
        { 33, 416,  8, 0, 0.03125f},
    };

    static int same(float got, float want) {
        if (memcmp(&got, &want, sizeof got) == 0) return 1;
        return (isnan(got) && isnan(want)) ? 1 : 0;
    }

    int main(void) {
        int failures = 0;
        /* zero, subnormals, max finite (448), negative max, NaN, negative zero */
        static const uint8_t kEdge[6] = { 0u, 1u, 7u, 126u, 127u, 128u };
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            const struct Case* cs = &kCases[c];
            const int gs = 16;
            const int ngroups = cs->K / gs;
            const int nrows = cs->qkvg ? cs->N : cs->N;
            g_seed = 0x5EEDF00DBADFF00Dull
                ^ ((uint64_t)cs->M * 131u + (uint64_t)cs->K * 977u
                   + (uint64_t)cs->N * 31u + (uint64_t)cs->qkvg * 7u + c + 1ull);

            const size_t n_x = (size_t)cs->M * (size_t)cs->K;
            const size_t n_w = (size_t)nrows * (size_t)(cs->K / 2);
            const size_t n_s = (size_t)nrows * (size_t)ngroups;
            float* x = (float*)malloc(n_x * sizeof(float));
            uint8_t* w = (uint8_t*)malloc(n_w);
            uint8_t* s = (uint8_t*)malloc(n_s);
            const size_t n_out = (size_t)cs->M * (size_t)(cs->qkvg ? cs->N : cs->N / 2);
            float* out = (float*)calloc(n_out, sizeof(float));

            for (size_t i = 0u; i < n_x; ++i) x[i] = frand(-1.0f, 1.0f);
            for (size_t i = 0u; i < n_w; ++i) w[i] = (uint8_t)(lcg() >> 33);
            for (size_t i = 0u; i < n_s; ++i) {
                s[i] = (i % 9u == 4u) ? kEdge[lcg() % 6ull]
                                      : (uint8_t)(8u + lcg() % 111u);
            }

            if (cs->qkvg) {
                nvfp4_fused_qkvg_run(cs->M, cs->N, cs->K, gs, cs->s2, x, w, s, out);
                for (int m = 0; m < cs->M && failures < 8; ++m) {
                    for (int r = 0; r < cs->N && failures < 8; ++r) {
                        const float want = ref_dot(r, m, cs->K, gs, cs->s2, x, w, s);
                        const float got = out[(size_t)m * (size_t)cs->N + (size_t)r];
                        if (!same(got, want)) {
                            ++failures;
                            printf("FAIL qkvg case=%u m=%d r=%d got=%.9g want=%.9g\\n",
                                c, m, r, got, want);
                        }
                    }
                }
            } else {
                nvfp4_fused_gate_up_swiglu_run(cs->M, cs->N, cs->K, gs, cs->s2, x, w, s, out);
                const int half = cs->N / 2;
                for (int m = 0; m < cs->M && failures < 8; ++m) {
                    for (int i = 0; i < half && failures < 8; ++i) {
                        const float g = ref_dot(i, m, cs->K, gs, cs->s2, x, w, s);
                        const float u = ref_dot(i + half, m, cs->K, gs, cs->s2, x, w, s);
                        const float want = (g / (1.0f + expf(-g))) * u;
                        const float got = out[(size_t)m * (size_t)half + (size_t)i];
                        if (!same(got, want)) {
                            ++failures;
                            printf("FAIL gate_up case=%u m=%d i=%d got=%.9g want=%.9g\\n",
                                c, m, i, got, want);
                        }
                    }
                }
            }
            printf("PASS case=%u M=%d K=%d N=%d qkvg=%d\\n",
                c, cs->M, cs->K, cs->N, cs->qkvg);
            free(x); free(w); free(s); free(out);
        }
        if (failures == 0) printf("ALL PASS nvfp4_fused_dense\\n");
        return failures == 0 ? 0 : 1;
    }
    """
)

CUDA_STUB_H = (
    "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n"
    "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
    "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
    "struct uint3 { unsigned x, y, z; };\n"
    "extern struct uint3 blockIdx, threadIdx, blockDim;\n"
    "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
    "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
    "#define __launch_bounds__(...)\n"
    "inline void __syncthreads() {}\n"
    "enum { cudaSuccess = 0 };\n"
    "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
    "template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned, unsigned = 32) { return v; }\n"
    "inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, sizeof f); return f; }\n"
)


def _cc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    return env


class Nvfp4FusedDenseMath(unittest.TestCase):
    def test_cpu_oracle_matches_independent_reference_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.c"
            harness.write_text(HARNESS_C, encoding="utf-8")
            exe = Path(tmp) / "selftest"
            cmd = [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                   str(harness), str(ORACLE_C), "-lm", "-o", str(exe)]
            build = subprocess.run(cmd, capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS nvfp4_fused_dense", run.stdout)

    def test_cpu_oracle_builds_shared_c99(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "champion.so"
            cmd = [_cc(), "-std=c99", "-Wall", "-Wextra", "-Werror",
                   "-shared", "-fPIC", str(ORACLE_C), "-o", str(so)]
            build = subprocess.run(cmd, capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"shared build failed:\n{build.stderr}")
            self.assertTrue(so.is_file())

    def test_cuda_champion_launch_symbol(self) -> None:
        algos = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in algos if e["algo"] == "gemm/nvfp4_fused_qkvg_mlp")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "nvfp4_fused_gate_up_swiglu_cuda_launch")
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for fn in ("nvfp4_fused_gate_up_swiglu_cuda_launch", "nvfp4_fused_qkvg_cuda_launch"):
            self.assertIsNotNone(
                re.search(r'extern\s+"C"\s+void\s+' + fn + r'\s*\(', txt),
                f"missing extern \"C\" launch symbol {fn}",
            )

    def test_cuda_champion_cxx_syntax_with_runtime_stubs(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "cuda_runtime.h"
            hdr.write_text(CUDA_STUB_H, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(cpp)],
                capture_output=True, text=True, env=_env(),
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
