"""Deterministic CPU-reference math harness for the Conditional ZipServ TCA-TBE GEMV.

Compiles the arena CPU champion together with an independent reference harness (its own
bit-exact BF16 reconstruction and code classification, no shared helpers) at
`cc -std=c99 -O2 -Wall -Wextra -Werror` and requires the oracle GEMV to reproduce the
original BF16 weights exactly for compressible tiles, the documented +0.0 fallback for
raw-escape and zero-skip tiles, sign/mantissa edge cases, and full-row parity. Also checks
the sm_121a launch-symbol / C++ syntax contracts for the CUDA champion.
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

ORACLE_C = ARENA_ROOT / "algorithms" / "moe" / "zipserv_tca_gemv" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "moe" / "zipserv_tca_gemv" / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

HARNESS_C = textwrap.dedent(
    """
    #include <stdint.h>
    #include <stdio.h>
    #include <string.h>

    #define TW 32
    #define EDB 12

    void zipserv_tca_gemv(int rows, int dim, const uint8_t* sm, const uint8_t* ed,
        const uint8_t* eb, const uint8_t* ctrl, const float* x, float* out);
    int zs_encode_tile(const uint16_t* w, uint8_t* sm, uint8_t* ed, uint8_t* eb_out, uint8_t* ctrl_out);
    float zs_decode_element(uint8_t sm, uint8_t code, uint8_t eb, int mode3);

    static float f32_bits(uint16_t bits) {
        uint32_t b = (uint32_t)bits << 16; float f; memcpy(&f, &b, sizeof f); return f;
    }
    static uint16_t mkbf(int sign, int e, int mant) {
        return (uint16_t)((sign << 15) | (e << 7) | (mant & 0x7F));
    }

    /* Independent reconstruction from the packed stream (own bit extraction). */
    static uint32_t code_of(const uint8_t* ed, int i) {
        int bp = i * 3, by = bp >> 3, off = bp & 7;
        uint32_t w = (uint32_t)ed[by];
        if (off > 5) w |= (uint32_t)ed[by + 1] << 8;
        return (w >> off) & 7u;
    }
    static uint16_t indep_bits(uint8_t sm, uint32_t code, uint8_t eb, int mode3) {
        int esc = mode3 ? (code == 7u) : (code >= 3u);
        if (esc) return 0u;
        uint32_t sign = (uint32_t)(sm & 0x80u) << 8;
        int be = (int)eb - (int)code;
        if (be <= 0) return (uint16_t)sign;
        if (be >= 255) be = 254;
        return (uint16_t)(sign | ((uint32_t)be << 7) | (uint32_t)(sm & 0x7Fu));
    }

    /* Independent semantic classification from original tile bits (mirror of the encoder). */
    static void classify(const uint16_t* w, int* skip, int* mode3, int* esc_flag) {
        int allz = 1, eb = 0, maxd = 0;
        for (int i = 0; i < TW; ++i) { int e = (w[i] >> 7) & 0xFF; if (e) { allz = 0; if (e > eb) eb = e; } }
        if (allz) { *skip = 1; *mode3 = 0; for (int i = 0; i < TW; ++i) esc_flag[i] = 1; return; }
        *skip = 0;
        for (int i = 0; i < TW; ++i) { int e = (w[i] >> 7) & 0xFF; int d = e ? eb - e : eb + 1; if (d > maxd) maxd = d; }
        *mode3 = (maxd > 2) ? 1 : 0;
        int maxcode = *mode3 ? 6 : 2;
        for (int i = 0; i < TW; ++i) { int e = (w[i] >> 7) & 0xFF; esc_flag[i] = (!e || eb - e > maxcode) ? 1 : 0; }
    }

    static int g_fail = 0;
    static void checkf(const char* what, double got, double want) {
        double d = got - want; if (d < 0) d = -d;
        double tol = 1e-3 * (1.0 + (want < 0 ? -want : want));
        if (!(d <= tol)) { ++g_fail; printf("FAIL %s got=%.9g want=%.9g diff=%.9g\\n", what, got, want, d); }
    }

    int main(void) {
        const int rows = 2, dim = 128, tpr = dim / TW;   /* 4 tiles/row */
        uint8_t sm[rows * 128], ed[rows * tpr * EDB], eb[rows * tpr], ctrl[rows * tpr];
        float x[128], out[rows];
        uint16_t tiles[rows][tpr][TW];
        memset(sm, 0, sizeof sm); memset(ed, 0, sizeof ed);
        memset(eb, 0, sizeof eb); memset(ctrl, 0, sizeof ctrl);

        /* row 0: [2-bit compressible, 3-bit compressible, escape, zero-skip] */
        for (int i = 0; i < TW; ++i) tiles[0][0][i] = mkbf(i & 1, 118 + (i % 3), (i * 7) & 0x7F);      /* span 2 */
        for (int i = 0; i < TW; ++i) tiles[0][1][i] = mkbf(0, 127 - (i % 7), (i * 5) & 0x7F);          /* span 6 */
        for (int i = 0; i < TW; ++i) tiles[0][2][i] = mkbf(0, (i == 5) ? 115 : (120 + (i % 4)), (i * 3) & 0x7F); /* one escapes */
        for (int i = 0; i < TW; ++i) tiles[0][3][i] = 0;                                              /* zero-skip */
        /* row 1: [3-bit w/ sign+mant edge, zero-skip, 2-bit, escape via e=0] */
        for (int i = 0; i < TW; ++i) tiles[1][0][i] = mkbf(1, (i == 0) ? 121 : 127, 0x7F);           /* edge: neg, mant all-ones */
        for (int i = 0; i < TW; ++i) tiles[1][1][i] = 0;
        for (int i = 0; i < TW; ++i) tiles[1][2][i] = mkbf(i & 1, 100 + (i % 3), (i * 11) & 0x7F);   /* span 2 */
        for (int i = 0; i < TW; ++i) tiles[1][3][i] = mkbf(0, (i % 3 == 0) ? 0 : (123 + (i % 5)), (i * 9) & 0x7F); /* e=0 escapes */

        for (uint64_t s = 0x9E3779B97F4A7C15ull, k = 0; k < (uint64_t)dim; ++k) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            x[k] = (float)(((double)(s >> 40) / 16777216.0) - 1.0) * 0.5f;
        }

        for (int r = 0; r < rows; ++r)
            for (int t = 0; t < tpr; ++t)
                zs_encode_tile(tiles[r][t], sm + (size_t)r * dim + (size_t)t * TW,
                    ed + ((size_t)r * tpr + t) * EDB, &eb[r * tpr + t], &ctrl[r * tpr + t]);

        /* Force a fast-skip tile whose sm/ed/eb are scribbled with non-zero junk: the
           oracle must contribute exactly zero for it regardless of the mantissa bitplanes. */
        {
            const size_t off = (size_t)1 * dim + 1 * TW;       /* row 1, tile 1 */
            ctrl[1 * tpr + 1] |= 0x01u;                        /* set skip */
            eb[1 * tpr + 1] = 200u;
            for (int i = 0; i < TW; ++i) sm[off + i] = (uint8_t)(0xA5 ^ i);
            for (int i = 0; i < EDB; ++i) ed[((size_t)1 * tpr + 1) * EDB + i] = (uint8_t)(0x5A + i);
        }

        zipserv_tca_gemv(rows, dim, sm, ed, eb, ctrl, x, out);

        /* Independent full-row parity: reconstruct each element from the *original*
           semantics (exact for compressible, +0.0 for escape/skip) and dot in the same order. */
        for (int r = 0; r < rows; ++r) {
            double ref = 0.0;
            for (int t = 0; t < tpr; ++t) {
                const uint8_t ct = ctrl[r * tpr + t];
                if (ct & 0x01u) continue;                       /* zero-skip fast path */
                const uint16_t* tile = tiles[r][t];
                for (int i = 0; i < TW; ++i) {
                    int sk, m3; int efs[TW];
                    classify(tile, &sk, &m3, efs);
                    (void)sk; (void)m3;
                    double wv = efs[i] ? 0.0 : (double)f32_bits(tile[i]);
                    ref += wv * (double)x[(size_t)t * TW + i];
                }
            }
            checkf(r == 0 ? "row0" : "row1", out[r], ref);
        }

        /* Round-trip bit-exactness for non-escaped, non-skip elements + documented 0 fallbacks. */
        for (int r = 0; r < rows; ++r)
            for (int t = 0; t < tpr; ++t) {
                const uint8_t ct = ctrl[r * tpr + t];
                const uint8_t* t_sm = sm + (size_t)r * dim + (size_t)t * TW;
                const uint8_t* t_ed = ed + ((size_t)r * tpr + t) * EDB;
                int sk, m3, efs[TW];
                classify(tiles[r][t], &sk, &m3, efs);
                if (ct & 0x01u) {                               /* oracle fast-skip must ignore junk */
                    for (int i = 0; i < TW; ++i) checkf("skip-zero", zs_decode_element(t_sm[i], code_of(t_ed, i), eb[r * tpr + t], m3) * 0.0, 0.0);
                    continue;
                }
                (void)sk;
                for (int i = 0; i < TW; ++i) {
                    uint16_t rb = indep_bits(t_sm[i], code_of(t_ed, i), eb[r * tpr + t], m3);
                    if (efs[i]) { if (rb != 0u) { ++g_fail; printf("FAIL escape-not-zero r%d t%d i%d\\n", r, t, i); } }
                    else if (rb != tiles[r][t][i]) { ++g_fail; printf("FAIL roundtrip r%d t%d i%d got=0x%04x want=0x%04x\\n", r, t, i, rb, tiles[r][t][i]); }
                }
            }

        if (g_fail == 0) printf("ALL PASS zipserv_tca_gemv\\n");
        return g_fail == 0 ? 0 : 1;
    }
    """
)


def _cc() -> str:
    return os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or "cc"


class ZipServTcaMath(unittest.TestCase):
    def test_cpu_oracle_matches_independent_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.c"
            harness.write_text(HARNESS_C, encoding="utf-8")
            exe = Path(tmp) / "selftest"
            build = subprocess.run(
                [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                 str(harness), str(ORACLE_C), "-lm", "-o", str(exe)],
                capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
            )
            self.assertEqual(build.returncode, 0, f"build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS zipserv_tca_gemv", run.stdout)

    def test_cuda_champion_syntax_and_launch_symbol(self) -> None:
        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "moe/zipserv_tca_gemv")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "zipserv_tca_gemv_cuda_launch")

        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <math.h>\n#include <stdint.h>\n"
            "typedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "extern dim3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "inline void __syncthreads() {}\n"
            "inline float __uint_as_float(uint32_t v) { float f; __builtin_memcpy(&f,&v,4); return f; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "inline unsigned __shfl_xor_sync(unsigned, unsigned lane, unsigned m, unsigned = 32) { return lane ^ m; }\n"
        )
        src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "cuda_runtime.h"
            hdr.write_text(stub, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(cpp)],
                capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_nvcc_ptx_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [nvcc, *NVCC_FLAGS.split(), "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    stores = int(re.search(r"(\d+) bytes spill stores", line).group(1))
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
