"""Deterministic CPU-reference math harness for the VeRA + KBVQ MoE output epilogue.

Compiles the arena CPU champion together with an independent naive multi-pass
reference at `gcc -O2 -Wall -Wextra -Werror` and requires agreement within 1e-5
across rotation on/off, rank-adaptive (rank == 0) guards, empty-residual (nnz == 0)
and zero-stage geometries, plus the sm_121a launch-symbol / syntax contracts for
the CUDA champion.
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

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "vera_kbvq_epilogue" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "vera_kbvq_epilogue" / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>

    void vera_kbvq_epilogue_run(
        int num_tokens, int hidden, int inter, int n_experts, int top_k, int rank,
        int nnz, int rotate, int rot_stages, const float* y, const float* x,
        const float* u, const float* v, const float* d, const float* bias,
        const float* gain, const int32_t* expert_ids, const int32_t* ot_expert,
        const int32_t* ot_row, const int32_t* ot_col, const float* ot_val,
        const float* thetas, float* out);

    static uint64_t g_seed;
    static uint64_t lcg(void) {
        g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
        return g_seed;
    }
    static float frand(float lo, float hi) {
        double u = (double)(lcg() >> 40) / 16777216.0;
        return (float)(lo + (hi - lo) * u);
    }

    static int g_failures;
    static void check(float got, float want, const char* tag, int idx) {
        float tol = 1e-5f * (1.0f + fabsf(want));
        if (!(fabsf(got - want) <= tol)) {
            ++g_failures;
            if (g_failures < 8) {
                printf("FAIL %s[%d] got=%.9g want=%.9g tol=%.3g\\n", tag, idx, got, want, tol);
            }
        }
    }

    struct Case {
        int rotate, rank, hidden, inter, experts, topk, tokens, nnz, stages;
    };
    static const struct Case kCases[] = {
        {1, 8,  64, 16, 4, 2, 2, 48, 6},
        {0, 8, 128, 32, 8, 2, 2, 64, 7},
        {1, 0,  64,  8, 2, 1, 1, 16, 6},
        {1, 4,  32,  8, 4, 2, 1,  0, 5},
        {0, 2,  32,  8, 2, 2, 2, 16, 0},
    };

    int main(void) {
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            const struct Case* cs = &kCases[c];
            g_seed = 0xA5A5A5A53C6EF35Full
                ^ ((uint64_t)cs->rotate * 131u + (uint64_t)cs->rank * 977u
                   + (uint64_t)cs->hidden * 31u + c * 7u + 3u);
            const int half = cs->hidden / 2;
            const size_t n_id = (size_t)cs->tokens * cs->topk;
            const size_t n_th = cs->stages > 0 ? (size_t)cs->stages * half : 0;
            const size_t n_out = (size_t)cs->tokens * cs->inter;

            float* y = (float*)malloc(n_out * sizeof(float));
            float* x = (float*)malloc((size_t)cs->tokens * cs->hidden * sizeof(float));
            float* u = cs->rank > 0 ? (float*)malloc((size_t)cs->inter * cs->rank * sizeof(float)) : NULL;
            float* v = cs->rank > 0 ? (float*)malloc((size_t)cs->hidden * cs->rank * sizeof(float)) : NULL;
            float* d = cs->rank > 0 ? (float*)malloc((size_t)cs->experts * cs->rank * sizeof(float)) : NULL;
            float* bias = (float*)malloc((size_t)cs->experts * cs->inter * sizeof(float));
            float* gain = (float*)malloc((size_t)cs->experts * cs->inter * sizeof(float));
            int32_t* ids = (int32_t*)malloc(n_id * sizeof(int32_t));
            int32_t* ote = cs->nnz > 0 ? (int32_t*)malloc((size_t)cs->nnz * sizeof(int32_t)) : NULL;
            int32_t* otr = cs->nnz > 0 ? (int32_t*)malloc((size_t)cs->nnz * sizeof(int32_t)) : NULL;
            int32_t* otc = cs->nnz > 0 ? (int32_t*)malloc((size_t)cs->nnz * sizeof(int32_t)) : NULL;
            float* otv = cs->nnz > 0 ? (float*)malloc((size_t)cs->nnz * sizeof(float)) : NULL;
            float* th = n_th > 0 ? (float*)malloc(n_th * sizeof(float)) : NULL;
            float* out = (float*)calloc(n_out, sizeof(float));
            float* xr = (float*)malloc((size_t)cs->hidden * sizeof(float));

            for (size_t i = 0u; i < n_out; ++i) y[i] = frand(-0.5f, 0.5f);
            for (size_t i = 0u; i < (size_t)cs->tokens * cs->hidden; ++i) x[i] = frand(-0.5f, 0.5f);
            if (u) for (size_t i = 0u; i < (size_t)cs->inter * cs->rank; ++i) u[i] = frand(-0.25f, 0.25f);
            if (v) for (size_t i = 0u; i < (size_t)cs->hidden * cs->rank; ++i) v[i] = frand(-0.25f, 0.25f);
            if (d) for (size_t i = 0u; i < (size_t)cs->experts * cs->rank; ++i) d[i] = frand(-1.0f, 1.0f);
            for (size_t i = 0u; i < (size_t)cs->experts * cs->inter; ++i) bias[i] = frand(-0.1f, 0.1f);
            for (size_t i = 0u; i < (size_t)cs->experts * cs->inter; ++i) gain[i] = frand(0.5f, 1.5f);
            for (size_t i = 0u; i < n_id; ++i) ids[i] = (int32_t)(lcg() % (uint64_t)cs->experts);
            for (int m = 0; m < cs->nnz; ++m) {
                ote[m] = (int32_t)(lcg() % (uint64_t)cs->experts);
                otr[m] = (int32_t)(lcg() % (uint64_t)cs->inter);
                otc[m] = (int32_t)(lcg() % (uint64_t)cs->hidden);
                otv[m] = frand(-0.25f, 0.25f);
            }
            for (size_t i = 0u; i < n_th; ++i) th[i] = frand(-0.6f, 0.6f);

            vera_kbvq_epilogue_run(cs->tokens, cs->hidden, cs->inter, cs->experts,
                cs->topk, cs->rank, cs->nnz, cs->rotate, cs->stages,
                y, x, u, v, d, bias, gain, ids, ote, otr, otc, otv, th, out);

            const float inv_k = 1.0f / (float)cs->topk;
            for (int t = 0; t < cs->tokens; ++t) {
                const int32_t* tids = ids + (size_t)t * cs->topk;
                for (int k = 0; k < cs->hidden; ++k) xr[k] = x[(size_t)t * cs->hidden + k];
                float pre_n = 0.0f, post_n = 0.0f;
                for (int k = 0; k < cs->hidden; ++k) pre_n += xr[k] * xr[k];
                if (cs->rotate) {
                    for (int s = 0; s < cs->stages; ++s) {
                        const int step = cs->hidden >> (s + 1);
                        if (step <= 0) break;
                        for (int p = 0; p < half; ++p) {
                            const int i = (p / step) * (2 * step) + (p % step);
                            const int j = i + step;
                            const float c = cosf(th[(size_t)s * half + p]);
                            const float sn = sinf(th[(size_t)s * half + p]);
                            const float a = xr[i], b = xr[j];
                            xr[i] = c * a - sn * b;
                            xr[j] = sn * a + c * b;
                        }
                    }
                }
                for (int k = 0; k < cs->hidden; ++k) post_n += xr[k] * xr[k];
                check(post_n, pre_n, "rotation_norm", t);

                for (int r = 0; r < cs->inter; ++r) {
                    float acc = y[(size_t)t * cs->inter + r];
                    for (int j = 0; j < cs->rank; ++j) {
                        float p = 0.0f;
                        for (int k = 0; k < cs->hidden; ++k) {
                            p += v[(size_t)k * cs->rank + j] * xr[k];
                        }
                        for (int s = 0; s < cs->topk; ++s) {
                            const int e = tids[s];
                            acc += u[(size_t)r * cs->rank + j] * d[(size_t)e * cs->rank + j] * p;
                        }
                    }
                    float gsum = 0.0f;
                    for (int s = 0; s < cs->topk; ++s) {
                        const int e = tids[s];
                        acc += bias[(size_t)e * cs->inter + r];
                        gsum += gain[(size_t)e * cs->inter + r];
                    }
                    float res = 0.0f;
                    for (int m = 0; m < cs->nnz; ++m) {
                        if (otr[m] != r) continue;
                        int active = 0;
                        for (int s = 0; s < cs->topk; ++s) {
                            if (ote[m] == tids[s]) { active = 1; break; }
                        }
                        if (active) res += otv[m] * xr[otc[m]];
                    }
                    check(out[(size_t)t * cs->inter + r], acc * (gsum * inv_k) + res, "epilogue",
                        t * cs->inter + r);
                }
            }
            printf("PASS case=%u rotate=%d rank=%d hidden=%d nnz=%d stages=%d\\n",
                c, cs->rotate, cs->rank, cs->hidden, cs->nnz, cs->stages);
            free(y); free(x); free(u); free(v); free(d); free(bias); free(gain);
            free(ids); free(ote); free(otr); free(otc); free(otv); free(th);
            free(out); free(xr);
        }
        if (g_failures == 0) printf("ALL PASS vera_kbvq_epilogue\\n");
        return g_failures == 0 ? 0 : 1;
    }
    """
)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


class VeraKbvqEpilogueMath(unittest.TestCase):
    def test_fused_epilogue_matches_naive_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.c"
            harness.write_text(HARNESS_C, encoding="utf-8")
            exe = Path(tmp) / "selftest"
            cmd = [_gcc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                   str(harness), str(ORACLE_C), "-lm", "-o", str(exe)]
            build = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, f"build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS vera_kbvq_epilogue", run.stdout)

    def test_cuda_champion_syntax_and_launch_symbol(self) -> None:
        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "moe/vera_kbvq_epilogue")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "vera_kbvq_epilogue_cuda_launch")

        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <math.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\n"
            "extern uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "inline void __syncthreads() {}\n"
            "enum { cudaSuccess = 0 };\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }\n"
            "template <typename T> inline cudaError_t cudaGetSymbolAddress(void** dst, const T& s) "
            "{ *dst = const_cast<void*>(static_cast<const void*>(&s)); return 0; }\n"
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
