"""Deterministic CPU-reference math harness for the lookup-free trellis MoE GEMV.

Compiles the arena CPU champion together with an independent reference harness
(closed-form bitstream window extraction, no shared helpers) at
`gcc -O2 -Wall -Wextra -Werror` and requires bit-exact agreement over both decoder
variants and both packings, plus the sm_121a launch-symbol / syntax contracts for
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

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "proteus_trellis_gemv" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "proteus_trellis_gemv" / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

HARNESS_C = textwrap.dedent(
    """
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>

    void proteus_trellis_gemv_run(
        int num_tokens, int hidden, int inter, int n_experts, int top_k, int groups,
        int rate2, int variant, const float* x, const uint8_t* w_bits, const float* mu,
        const float* sigma, const float* kappa, const int32_t* expert_ids,
        const float* expert_wts, float* out);

    static uint64_t g_seed;
    static uint64_t lcg(void) {
        g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
        return g_seed;
    }
    static float frand(float lo, float hi) {
        double u = (double)(lcg() >> 40) / 16777216.0;
        return (float)(lo + (hi - lo) * u);
    }

    static uint32_t bit_at(const uint8_t* row, uint32_t o) {
        return ((uint32_t)row[o >> 3u] >> (7u - (o & 7u))) & 1u;
    }

    static uint32_t ref_prefix(uint32_t weights, int rate2) {
        if (rate2 == 3) {
            return (weights & 1u) ? ((weights >> 1u) * 3u + 2u) : ((weights >> 1u) * 3u);
        }
        return weights * 2u;
    }

    static float ref_decode_row(
        const uint8_t* row, uint32_t row_bytes, const float* x_row,
        const float* mu_row, const float* sig_row, float kappa_row,
        int hidden, int groups, int rate2, int variant
    ) {
        (void)row_bytes;
        const uint32_t gsz = (uint32_t)hidden / (uint32_t)groups;
        uint32_t state = 0u;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < (uint32_t)hidden; ++k) {
            uint32_t g = k / gsz;
            if (variant == 0) {
                /* Closed-form window: state = the last up-to-4 consumed stream bits,
                   with consumption ending at prefix(k + 1). */
                uint32_t end = ref_prefix(k + 1u, rate2);
                uint32_t len = (end < 4u) ? end : 4u;
                uint32_t win = 0u;
                for (uint32_t i = 0u; i < len; ++i) {
                    win = (win << 1u) | bit_at(row, end - len + i);
                }
                state = win;
                uint32_t q = (state * 0x9E3779B9u) >> 24u;
                float v = ((float)q - 127.5f) * (1.0f / 128.0f);
                float w = mu_row[g] + sig_row[g] * v;
                acc += w * x_row[k];
            } else {
                uint32_t width = (rate2 == 3 && (k & 1u)) ? 1u : 2u;
                uint32_t bits = 0u;
                uint32_t end = ref_prefix(k + 1u, rate2);
                for (uint32_t i = 0u; i < width; ++i) {
                    bits = (bits << 1u) | bit_at(row, end - width + i);
                }
                state = ((state << width) | bits) & 15u;
                state ^= (state >> 2u) & 3u;
                uint32_t parity = (state ^ (state >> 1u) ^ (state >> 2u) ^ (state >> 3u)) & 1u;
                float m = ((float)(state & 7u) + 0.5f) * (1.0f / 8.0f);
                float w = kappa_row * (parity ? -m : m);
                acc += w * x_row[k];
            }
        }
        return acc;
    }

    struct Case { int variant, rate2, hidden, inter, groups, tokens, experts, topk; };
    static const struct Case kCases[] = {
        {0, 4, 128, 32, 4, 2, 8, 2},
        {1, 3, 128, 32, 4, 2, 8, 2},
        {0, 3,  64, 16, 2, 2, 4, 2},
        {1, 4,  64, 16, 2, 1, 4, 1},
        {0, 4,  32,  8, 2, 1, 2, 1},
        {1, 3,  32,  8, 2, 1, 2, 1},
    };

    int main(void) {
        int failures = 0;
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            const struct Case* cs = &kCases[c];
            const int row_bytes = cs->hidden * cs->rate2 / 16;
            g_seed = 0x9E3779B97F4A7C15ull
                ^ ((uint64_t)cs->variant * 131u + (uint64_t)cs->rate2 * 977u
                   + (uint64_t)cs->hidden * 31u + c * 7u + 1u);

            const size_t n_x = (size_t)cs->tokens * cs->hidden;
            const size_t n_w = (size_t)cs->experts * cs->inter * row_bytes;
            const size_t n_g = (size_t)cs->experts * cs->inter * cs->groups;
            const size_t n_k = (size_t)cs->experts * cs->inter;
            const size_t n_id = (size_t)cs->tokens * cs->topk;
            float* x = (float*)malloc(n_x * sizeof(float));
            uint8_t* wb = (uint8_t*)malloc(n_w);
            float* mu = (float*)malloc(n_g * sizeof(float));
            float* sig = (float*)malloc(n_g * sizeof(float));
            float* kap = (float*)malloc(n_k * sizeof(float));
            int32_t* ids = (int32_t*)malloc(n_id * sizeof(int32_t));
            float* wts = (float*)malloc(n_id * sizeof(float));
            float* out = (float*)calloc((size_t)cs->tokens * cs->inter, sizeof(float));

            for (size_t i = 0u; i < n_x; ++i) x[i] = frand(-0.5f, 0.5f);
            for (size_t i = 0u; i < n_w; ++i) wb[i] = (uint8_t)(lcg() >> 33);
            for (size_t i = 0u; i < n_g; ++i) mu[i] = frand(-1.0f, 1.0f);
            for (size_t i = 0u; i < n_g; ++i) sig[i] = frand(0.05f, 1.0f);
            for (size_t i = 0u; i < n_k; ++i) kap[i] = frand(0.25f, 1.5f);
            for (size_t i = 0u; i < n_id; ++i) ids[i] = (int32_t)(lcg() % (uint64_t)cs->experts);
            for (size_t i = 0u; i < n_id; ++i) wts[i] = frand(0.05f, 0.4f);

            proteus_trellis_gemv_run(cs->tokens, cs->hidden, cs->inter, cs->experts,
                cs->topk, cs->groups, cs->rate2, cs->variant, x, wb, mu, sig, kap, ids, wts, out);

            for (int t = 0; t < cs->tokens && failures < 8; ++t) {
                for (int r = 0; r < cs->inter && failures < 8; ++r) {
                    float want = 0.0f;
                    for (int s = 0; s < cs->topk; ++s) {
                        const int32_t e = ids[(size_t)t * cs->topk + s];
                        const float wt = wts[(size_t)t * cs->topk + s];
                        const uint8_t* row = wb + ((size_t)e * cs->inter + r) * row_bytes;
                        const float* mu_row = mu + ((size_t)e * cs->inter + r) * cs->groups;
                        const float* sig_row = sig + ((size_t)e * cs->inter + r) * cs->groups;
                        const float acc = ref_decode_row(row, (uint32_t)row_bytes,
                            x + (size_t)t * cs->hidden, mu_row, sig_row,
                            kap[(size_t)e * cs->inter + r],
                            cs->hidden, cs->groups, cs->rate2, cs->variant);
                        want += wt * acc;
                    }
                    if (out[(size_t)t * cs->inter + r] != want) {
                        ++failures;
                        printf("FAIL case=%u t=%d r=%d got=%.9g want=%.9g\\n",
                            c, t, r, out[(size_t)t * cs->inter + r], want);
                    }
                }
            }
            printf("PASS case=%u variant=%d rate2=%d hidden=%d groups=%d\\n",
                c, cs->variant, cs->rate2, cs->hidden, cs->groups);
            free(x); free(wb); free(mu); free(sig); free(kap); free(ids); free(wts); free(out);
        }
        if (failures == 0) printf("ALL PASS proteus_trellis_gemv\\n");
        return failures == 0 ? 0 : 1;
    }
    """
)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


class ProteusTrellisMath(unittest.TestCase):
    def test_cpu_oracle_matches_independent_reference_bit_exact(self) -> None:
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
            self.assertIn("ALL PASS proteus_trellis_gemv", run.stdout)

    def test_cuda_champion_syntax_and_launch_symbol(self) -> None:
        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "moe/proteus_trellis_gemv")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "proteus_trellis_gemv_cuda_launch")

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
            "template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned, unsigned = 32) { return v; }\n"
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
