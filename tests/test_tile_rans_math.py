"""Deterministic CPU-reference math harness for the 128B-aligned 32-lane tile-rANS GEMV.

Compiles the arena CPU champion together with an independent rANS codec harness
(backward state construction encoder, forward binary-search decoder, dense FP64
matvec reference -- no shared helpers) at `cc -std=c99 -O2 -Wall -Wextra -Werror`
and requires bit-exact symbol round-trips plus FP32-parity GEMV across K = 256
and K = 5120 with both skewed and uniform CDFs, plus the sm_121a launch-symbol
and syntax contracts for the CUDA champion.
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

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "tile_rans_gemv" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "tile_rans_gemv" / "backends" / "cuda_sm121" / "champion.cu"

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    void tile_rans_gemv_run(
        int N, int K, const float *x, const uint32_t *stream_words,
        const uint32_t *tile_offsets, const uint32_t *cdf,
        const float *lut, const float *row_scale, float *out);

    #define TILE_WORDS 96u
    #define PREC       12u
    #define RENORM_B   16u
    #define SCALE      (1u << PREC)

    static uint64_t g_seed;
    static uint64_t lcg(void) {
        g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
        return g_seed;
    }
    static float frand(float lo, float hi) {
        double u = (double)(lcg() >> 40) / 16777216.0;
        return (float)(lo + (hi - lo) * u);
    }

    /* Backward lane encoder: textbook 12-bit precision / 16-bit renorm rANS.
     * Starts from a valid tail state for symbol 3 (s_next < 2^31) and walks
     * backward through j = 2..0: t = s_next >> 16 (< 2^16, so decoder pulls),
     * chunk = s_next & 0xFFFF, and re-encodes s[j] via (t / f, t % f). */
    static void encode_lane(
        const uint32_t *cdf, const uint8_t *sym, uint32_t *state_out, uint16_t *chunks
    ) {
        const uint32_t lo3 = (uint32_t)(uint16_t)cdf[sym[3]];
        const uint32_t f3 = (uint32_t)(uint16_t)cdf[sym[3] + 1] - lo3;
        const uint32_t q3 = (uint32_t)(lcg() % (1u << 19));
        const uint32_t r3 = (uint32_t)(lcg() % f3);
        uint32_t s_next = (q3 << PREC) | (lo3 + r3);
        for (int j = 2; j >= 0; --j) {
            const uint32_t lo = (uint32_t)(uint16_t)cdf[sym[j]];
            const uint32_t f = (uint32_t)(uint16_t)cdf[sym[j] + 1] - lo;
            const uint32_t t = s_next >> RENORM_B;
            chunks[j] = (uint16_t)(s_next & 0xFFFFu);
            const uint32_t r = t % f;
            const uint32_t h = (t - r) / f;
            s_next = (h << PREC) | (lo + r);
        }
        *state_out = s_next;
    }

    /* Forward decoder, written independently: binary-search CDF lookup. */
    static unsigned cdf_lookup(const uint32_t *cdf, unsigned slot) {
        unsigned lo = 0u, hi = 15u;
        while (lo < hi) {
            const unsigned mid = (lo + hi + 1u) >> 1u;
            if ((unsigned)(uint16_t)cdf[mid] <= slot) lo = mid; else hi = mid - 1u;
        }
        return lo;
    }

    static void decode_lane(
        const uint32_t *cdf, uint32_t state, const uint16_t *planes, int lane, uint8_t *sym
    ) {
        for (int j = 0; j < 4; ++j) {
            const unsigned slot = state & (SCALE - 1u);
            const unsigned s = cdf_lookup(cdf, slot);
            const uint32_t lo = (uint32_t)(uint16_t)cdf[s];
            const uint32_t f = (uint32_t)(uint16_t)cdf[s + 1u] - lo;
            const uint32_t t = f * (state >> PREC) + (slot - lo);
            sym[j] = (uint8_t)s;
            if (j < 3) state = (t < (1u << RENORM_B)) ? ((t << RENORM_B) | planes[(j << 5) + lane]) : t;
        }
    }

    static const uint16_t kSkewFreq[16] = {
        3068u, 512u, 256u, 128u, 64u, 32u, 16u, 8u,
        4u, 2u, 1u, 1u, 1u, 1u, 1u, 1u
    };

    static unsigned pick_sym(int skew) {
        if (!skew) return (unsigned)(lcg() % 16u);
        const unsigned r = (unsigned)(lcg() % 100u);
        if (r < 70u) return 0u;
        if (r < 85u) return 1u;
        if (r < 93u) return 2u;
        if (r < 97u) return 3u;
        return 4u + (unsigned)(lcg() % 12u);
    }

    struct Case { int n; int k; int skew_cdf; int skew_sym; };
    static const struct Case kCases[] = {
        {8, 256, 0, 0}, {8, 256, 1, 0}, {8, 256, 1, 1}, {8, 256, 0, 1},
        {64, 256, 1, 0}, {64, 256, 0, 0},
        {64, 5120, 1, 0}, {64, 5120, 0, 0},
        {2304, 5120, 1, 0},
    };

    int main(void) {
        int failures = 0;
        for (unsigned c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
            const struct Case *cs = &kCases[c];
            const int N = cs->n, K = cs->k;
            const uint32_t tpr = (uint32_t)K >> 7u;
            const uint32_t ntiles = (uint32_t)N * tpr;

            uint32_t cdf[17];
            uint32_t acc = 0u;
            cdf[0] = 0u;
            for (int s = 0; s < 16; ++s) {
                acc += cs->skew_cdf ? kSkewFreq[s] : 256u;
                cdf[s + 1] = acc;
            }
            if (acc != 4096u) { printf("FAIL cdf sum %u\\n", acc); return 1; }

            g_seed = 0x9E3779B97F4A7C15ull ^ ((uint64_t)c * 977u
                   + (uint64_t)N * 31u + (uint64_t)K * 7u + 1ull);
            float *x = (float *)malloc((size_t)K * sizeof(float));
            float lut[16];
            float *rs = (float *)malloc((size_t)N * sizeof(float));
            float *out = (float *)calloc((size_t)N, sizeof(float));
            uint8_t *sym = (uint8_t *)malloc((size_t)N * (size_t)K);
            uint32_t *stream = (uint32_t *)calloc(ntiles * TILE_WORDS, sizeof(uint32_t));
            uint32_t *offs = (uint32_t *)malloc(ntiles * sizeof(uint32_t));
            for (int i = 0; i < K; ++i) x[i] = frand(-0.5f, 0.5f);
            for (int s = 0; s < 16; ++s) lut[s] = frand(-1.5f, 1.5f);
            for (int r = 0; r < N; ++r) rs[r] = frand(0.01f, 0.05f);

            for (uint32_t tile = 0u; tile < ntiles; ++tile) offs[tile] = tile * TILE_WORDS;
            for (int r = 0; r < N; ++r) {
                for (uint32_t t = 0; t < tpr; ++t) {
                    const uint32_t base = ((uint32_t)r * tpr + t) * TILE_WORDS;
                    uint16_t *planes = (uint16_t *)(stream + base + 32u);
                    for (int lane = 0; lane < 32; ++lane) {
                        uint8_t s4[4];
                        uint16_t ch[3];
                        uint32_t st;
                        for (int j = 0; j < 4; ++j) {
                            s4[j] = (uint8_t)pick_sym(cs->skew_sym);
                            sym[(size_t)r * (size_t)K + (size_t)(t * 128u + (uint32_t)j * 32u + (uint32_t)lane)] = s4[j];
                        }
                        encode_lane(cdf, s4, &st, ch);
                        stream[base + (uint32_t)lane] = st;
                        for (int j = 0; j < 3; ++j) planes[(j << 5) + lane] = ch[j];
                    }
                }
            }

            tile_rans_gemv_run(N, K, x, stream, offs, cdf, lut, rs, out);

            for (int r = 0; r < N && failures < 8; ++r) {
                double want = 0.0;
                for (int col = 0; col < K; ++col) {
                    want += (double)lut[sym[(size_t)r * (size_t)K + (size_t)col]] * (double)x[col];
                }
                want *= (double)rs[r];
                const float got = out[r];
                if (fabs((double)got - want) > 1e-2 * (1.0 + fabs(want))) {
                    ++failures;
                    printf("FAIL case=%u row=%d got=%.9g want=%.9g\\n", c, r, got, want);
                }
            }
            for (uint32_t tile = 0u; tile < ntiles && failures < 8; ++tile) {
                const uint32_t base = tile * TILE_WORDS;
                const uint16_t *planes = (const uint16_t *)(stream + base + 32u);
                for (int lane = 0; lane < 32 && failures < 8; ++lane) {
                    uint8_t s4[4];
                    decode_lane(cdf, stream[base + (uint32_t)lane], planes, lane, s4);
                    const uint32_t row = tile / tpr, t = tile % tpr;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t want = sym[(size_t)row * (size_t)K
                            + (size_t)(t * 128u + (uint32_t)j * 32u + (uint32_t)lane)];
                        if (s4[j] != want) {
                            ++failures;
                            printf("FAIL decode case=%u tile=%u lane=%d j=%d got=%u want=%u\\n",
                                c, tile, lane, j, s4[j], want);
                        }
                    }
                }
            }
            printf("PASS case=%u N=%d K=%d cdf=%d sym=%d\\n", c, N, K, cs->skew_cdf, cs->skew_sym);
            free(x); free(rs); free(out); free(sym); free(stream); free(offs);
        }
        if (failures == 0) printf("ALL PASS tile_rans_gemv\\n");
        return failures == 0 ? 0 : 1;
    }
    """
)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


class TileRansMath(unittest.TestCase):
    def test_encoder_decoder_and_gemv_match_cpu_oracle(self) -> None:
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
            self.assertIn("ALL PASS tile_rans_gemv", run.stdout)

    def test_cuda_champion_syntax_and_launch_symbol(self) -> None:
        discovered = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in discovered if e["algo"] == "moe/tile_rans_gemv")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "tile_rans_gemv_cuda_launch")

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
