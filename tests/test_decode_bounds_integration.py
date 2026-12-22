"""Integrated SM121 decode-bounds proof for ``qsa_decode``.

Companion to ``tests/test_decode_bounds.py`` (which owns the nvcc + Compute Sanitizer
runner and the single-binary bounds sweep). This module keeps the *whole* comparison
chain real - the live SM121 champion, the frozen pre-bounds-fix champion read straight
from the immutable revision below, the untouched C99 oracle and an independent scalar
reference - and adds what the sibling test does not check:

* **Bit-for-bit parity on the previously-valid domain.** Every case whose head dimension
  was already inside the pre-fix register budget (``D <= 128``) is executed by both the
  live and the frozen kernel with identical inputs, device, flags and toolchain, and the
  raw output bit patterns must match exactly: exact IDs, exact ties, exact intermediate
  rounding, exact per-output reduction order and exact carried split state.
* **A trusted reference on the previously-undefined domain.** For ``D > 128`` the pre-fix
  fallback kernel indexed past its ``qv[4]``/``acc[4]`` register arrays, so its outputs
  were never a valid baseline; those cases are therefore proved against two references
  that are independent of the kernel (the unchanged C99 oracle and a double-precision
  scalar reference), never against a pre-fix read.
* **Guard domain.** Out-of-contract geometry (``D == 0``, ``D > 256``, ``KV_heads == 0``,
  ``Q_heads < KV_heads``) must leave the output buffer byte-identical to its sentinel
  fill while staying memcheck-clean - the absence of an invalid read is asserted, not
  assumed.
* **No silent skips.** The matrix size, the device identity (SM121 / compute 12.1), the
  ptxas spill report and the Compute Sanitizer summary are all asserted; under
  ``ARENA_STRICT_PTX=1`` a missing CUDA host is a failure, never a skip.
* **Carried state.** Every case is launched twice back-to-back into a freshly
  sentinel-filled output; identical bits across the two launches prove the device-side
  ``g_dec_done`` / ``g_dec_m`` / ``g_dec_l`` / ``g_dec_o`` combine state is fully reset
  and that no split contribution or combine ordering is lost between runs.

Nothing here measures performance; every case in the matrix is a correctness check and
none may be skipped.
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
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import test_decode_bounds as bounds  # noqa: E402  (reused nvcc + compute-sanitizer runner)

# Pre-bounds-fix champion: fallback/combine kernels sized their register arrays for
# D <= 128, so every D > 128 fallback result was undefined there.
FROZEN_REV = "190486dd0990f741f58f5fbb5a91ac601050058a"
KERNEL_REL = "algorithms/attention/qsa_decode/backends/cuda_sm121/champion.cu"
ORACLE_REL = "algorithms/attention/qsa_decode/backends/cpu/champion.c"
FROZEN_PRE_FIX_MARKER = "float qv[4]"

# Relative-to-output-scale tolerances. The MMA path quantises Q/K and P/V to half and
# reduces with tensor-core fragments, so it carries more rounding than the fallback's
# plain-float path. Measured worst cases on GB10 / nvcc 13.0 over the matrix below are
# 9.6e-4 (MMA) and 6.0e-7 (fallback) against both references; the caps keep a 5x/16x
# margin for toolchain drift and are still orders of magnitude below any structural
# error (a truncated head, a dropped split or a mis-scaled combine is O(1e-2..1e+0)).
MMA_SCALAR_REL_CAP = 5.0e-3
MMA_ORACLE_REL_CAP = 5.0e-3
FALLBACK_SCALAR_REL_CAP = 1.0e-5
FALLBACK_ORACLE_REL_CAP = 1.0e-5

# (name, B, Q_heads, KV_heads, D, seq_len, mode, domain); mode "launch" exercises the
# champion's own dispatch, "fallback" misaligns q so the fallback kernel is entered
# directly. domain "valid" = inside the pre-fix register budget (bit-parity baseline),
# "undefined" = the pre-fix kernel indexed out of bounds, "guard" = rejected geometry.
CASES: list[tuple[str, int, int, int, int, int, str, str]] = [
    ("d128_mma_gqa4_seq37_b2", 2, 4, 1, 128, 37, "launch", "valid"),
    ("d128_mma_gqa8_seq257_tail", 1, 8, 1, 128, 257, "launch", "valid"),
    ("d128_mma_gqa8_seq1024_s12", 1, 4, 1, 128, 1024, "launch", "valid"),
    ("d128_mma_gqa4_seq1039_wave48", 2, 8, 2, 128, 1039, "launch", "valid"),
    ("d128_forced_gqa8_seq37", 1, 8, 1, 128, 37, "fallback", "valid"),
    ("d128_forced_gqa1_seq1", 1, 1, 1, 128, 1, "fallback", "valid"),
    ("d128_forced_gqa12_seq41", 1, 12, 1, 128, 41, "fallback", "valid"),
    ("d32_mma_gqa4_seq63", 2, 4, 1, 32, 63, "launch", "valid"),
    ("d32_mma_gqa8_seq1039", 1, 8, 1, 32, 1039, "launch", "valid"),
    ("d33_oddD_seq33", 1, 8, 1, 33, 33, "launch", "valid"),
    ("d96_seq255_tail", 1, 8, 1, 96, 255, "launch", "valid"),
    ("d127_oddD_seq33", 1, 8, 1, 127, 33, "launch", "valid"),
    ("d129_gqa12_seq37", 1, 12, 1, 129, 37, "launch", "undefined"),
    ("d129_forced_gqa8_seq37", 1, 8, 1, 129, 37, "fallback", "undefined"),
    ("d129_gqa8_seq257_tail", 1, 8, 1, 129, 257, "launch", "undefined"),
    ("d192_gqa12_seq41", 1, 12, 1, 192, 41, "launch", "undefined"),
    ("d192_gqa6_seq255_tail", 1, 6, 1, 192, 255, "launch", "undefined"),
    ("d192_forced_gqa8_seq33", 1, 8, 1, 192, 33, "fallback", "undefined"),
    ("d193_oddD_forced_seq17", 1, 4, 1, 193, 17, "fallback", "undefined"),
    ("d255_oddD_forced_seq19", 1, 4, 1, 255, 19, "fallback", "undefined"),
    ("d256_gqa10_seq33", 1, 10, 1, 256, 33, "launch", "undefined"),
    ("d256_gqa8_seq257_tail", 1, 4, 1, 256, 257, "launch", "undefined"),
    ("d256_forced_gqa8_seq41", 1, 8, 1, 256, 41, "fallback", "undefined"),
    ("d0_forced_seq8", 1, 4, 1, 0, 8, "fallback", "guard"),
    ("d512_forced_seq8", 1, 4, 1, 512, 8, "fallback", "guard"),
    ("d128_kv0_forced_seq8", 1, 4, 0, 128, 8, "fallback", "guard"),
    ("d128_qltokv_forced_seq8", 1, 2, 4, 128, 8, "fallback", "guard"),
]

DOMAIN_CODE = {"valid": 0, "undefined": 1, "guard": 2}
MODE_CODE = {"launch": 0, "fallback": 1}
CASE_BY_NAME = {case[0]: case for case in CASES}
EXPECTED = {
    "all": len(CASES),
    "valid": sum(1 for c in CASES if c[7] == "valid"),
}
EXPECTED_GUARD_OK = sum(1 for c in CASES if c[7] == "guard")
VALID_NAMES = [c[0] for c in CASES if c[7] == "valid"]
UNDEFINED_NAMES = [c[0] for c in CASES if c[7] == "undefined"]
GUARD_NAMES = [c[0] for c in CASES if c[7] == "guard"]


def _case_elements(b: int, q_heads: int, d: int) -> int:
    return b * q_heads * d


def _is_mma_path(b: int, q_heads: int, kv_heads: int, d: int, mode: str) -> bool:
    """Mirror of the champion dispatch: which cases reach the tensor-core kernel."""
    if mode != "launch":
        return False
    gqa = q_heads // kv_heads if kv_heads > 0 else 0
    return d in (32, 128) and gqa <= 8 and b * q_heads <= 128


def _is_mma_case(name: str) -> bool:
    _, b, q_heads, kv_heads, d, _seq, mode, _domain = CASE_BY_NAME[name]
    return _is_mma_path(b, q_heads, kv_heads, d, mode)


def _check_row_geometry(test: unittest.TestCase, name: str, row: dict[str, str]) -> None:
    """The parsed harness row must describe the shape the table asked for."""
    _, b, q_heads, kv_heads, d, seq, mode, domain = CASE_BY_NAME[name]
    test.assertEqual(int(row["q"]), q_heads, msg=f"{name}: Q_heads drifted")
    test.assertEqual(int(row["kv"]), kv_heads, msg=f"{name}: KV_heads drifted")
    test.assertEqual(int(row["d"]), d, msg=f"{name}: head dimension drifted")
    test.assertEqual(int(row["seq"]), seq, msg=f"{name}: sequence length drifted")
    test.assertEqual(int(row["mode"]), MODE_CODE[mode], msg=f"{name}: launch mode drifted")
    test.assertEqual(int(row["domain"]), DOMAIN_CODE[domain], msg=f"{name}: domain drifted")
    test.assertEqual(int(row["n"]), _case_elements(b, q_heads, d), msg=f"{name}: output size drifted")


def _git_blob(rev: str, rel: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ARENA_ROOT), "show", f"{rev}:{rel}"],
        capture_output=True,
        check=True,
    ).stdout


_HARNESS_TEMPLATE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "champion.cu"

/* ---- Unchanged C99 reference oracle, spliced verbatim by the test driver ---- */
__ORACLE_SRC__

static const uint32_t kSentinelBits = 0x42F4A66Cu;

static int g_valid_only = 0;
static int g_cases = 0;
static int g_cuda_err = 0;
static int g_nonfinite = 0;
static int g_guard_ok = 0;
static int g_guard_bad = 0;
static int g_repeat_bad = 0;

static uint32_t f2b(float f) { uint32_t u; memcpy(&u, &f, sizeof(u)); return u; }
static float b2f(uint32_t u) { float f; memcpy(&f, &u, sizeof(f)); return f; }

static void print_bits(const char* name, const float* p, size_t n) {
    printf("BITS %s ", name);
    for (size_t i = 0; i < n; ++i) printf("%08x", f2b(p[i]));
    printf("\n");
}

/* Independent scalar reference: double precision, online max/rescale, every token
   contribution kept, per-output accumulation in ascending d and tokens in ascending t.
   Shares no code, no lane layout and no reduction tree with the CUDA kernels. */
static void scalar_ref(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_sc, const float* v_sc, double* out
) {
    const int gqa = Q_heads / KV_heads;
    const double inv_sqrt_d = 1.0 / sqrt((double)D);
    for (int b = 0; b < B; ++b) {
        for (int qh = 0; qh < Q_heads; ++qh) {
            const int kvh = qh / gqa;
            const int kv_base = b * KV_heads + kvh;
            const size_t obase = ((size_t)b * Q_heads + qh) * (size_t)D;
            double m = -1e300, s = 0.0;
            for (int d = 0; d < D; ++d) out[obase + d] = 0.0;
            for (int t = 0; t < seq_len; ++t) {
                const size_t s_idx = (size_t)kv_base * (size_t)seq_len + (size_t)t;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += (double)q[obase + d] * (double)k_q[s_idx * (size_t)D + (size_t)d];
                }
                const double sc = dot * (double)k_sc[s_idx] * inv_sqrt_d;
                const double m_new = (sc > m) ? sc : m;
                const double alpha = (s > 0.0) ? exp(m - m_new) : 0.0;
                const double p = exp(sc - m_new);
                s = s * alpha + p;
                m = m_new;
                for (int d = 0; d < D; ++d) {
                    const size_t idx = s_idx * (size_t)D + (size_t)d;
                    out[obase + d] = out[obase + d] * alpha
                        + p * ((double)v_q[idx] * (double)v_sc[s_idx]);
                }
            }
            const double inv_s = (s > 0.0) ? (1.0 / s) : 0.0;
            for (int d = 0; d < D; ++d) out[obase + d] *= inv_s;
        }
    }
}

static void free_host(
    float* q, int8_t* k, int8_t* v, float* ks, float* vs,
    float* r0, float* r1, float* sent, float* orc, double* scl
) {
    free(q); free(k); free(v); free(ks); free(vs);
    free(r0); free(r1); free(sent); free(orc); free(scl);
}

static int run_case(
    const char* name, int B, int Q_heads, int KV_heads, int D, int seq_len,
    int mode, int domain
) {
    if (g_valid_only && domain != 0) return 0;
    ++g_cases;

    const size_t q_n = (size_t)B * (size_t)Q_heads * (size_t)D;
    const size_t kv_n = (size_t)B * (size_t)KV_heads * (size_t)seq_len * (size_t)D;
    const size_t sc_n = (size_t)B * (size_t)KV_heads * (size_t)seq_len;

    float* h_q = (float*)malloc(q_n * sizeof(float) + 16);
    int8_t* h_k = (int8_t*)malloc(kv_n + 16);
    int8_t* h_v = (int8_t*)malloc(kv_n + 16);
    float* h_ks = (float*)malloc(sc_n * sizeof(float) + 16);
    float* h_vs = (float*)malloc(sc_n * sizeof(float) + 16);
    float* h_r0 = (float*)malloc(q_n * sizeof(float) + 16);
    float* h_r1 = (float*)malloc(q_n * sizeof(float) + 16);
    float* h_sent = (float*)malloc(q_n * sizeof(float) + 16);
    float* h_orc = (float*)malloc(q_n * sizeof(float) + 16);
    double* h_scl = (double*)malloc(q_n * sizeof(double) + 16);
    if (!h_q || !h_k || !h_v || !h_ks || !h_vs || !h_r0 || !h_r1 || !h_sent || !h_orc || !h_scl) {
        printf("ALLOC_FAIL %s\n", name);
        free_host(h_q, h_k, h_v, h_ks, h_vs, h_r0, h_r1, h_sent, h_orc, h_scl);
        ++g_cuda_err;
        return 1;
    }

    for (size_t i = 0; i < q_n; ++i) {
        h_q[i] = sinf((float)(i * 17 + 3) * 0.013f);
        h_sent[i] = b2f(kSentinelBits);
    }
    for (size_t i = 0; i < kv_n; ++i) {
        h_k[i] = (int8_t)((int)(i * 29 + 7) % 127 - 63);
        h_v[i] = (int8_t)((int)(i * 31 + 11) % 127 - 63);
    }
    for (size_t i = 0; i < sc_n; ++i) {
        h_ks[i] = 0.05f + 0.01f * (float)(i % 5);
        h_vs[i] = 0.04f + 0.01f * (float)(i % 7);
    }

    float *d_q = NULL, *d_ks = NULL, *d_vs = NULL, *d_out = NULL;
    int8_t *d_k = NULL, *d_v = NULL;
    const size_t shift = (mode == 1) ? 1u : 0u; /* misaligning q forces the fallback kernel */
    cudaMalloc(&d_q, q_n * sizeof(float) + 128);
    cudaMalloc(&d_k, kv_n + 128);
    cudaMalloc(&d_v, kv_n + 128);
    cudaMalloc(&d_ks, sc_n * sizeof(float) + 128);
    cudaMalloc(&d_vs, sc_n * sizeof(float) + 128);
    cudaMalloc(&d_out, q_n * sizeof(float) + 128);
    cudaMemcpy(d_q + shift, h_q, q_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k, kv_n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, kv_n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ks, h_ks, sc_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vs, h_vs, sc_n * sizeof(float), cudaMemcpyHostToDevice);

    int launch_err = 0;
    for (int rep = 0; rep < 2; ++rep) {
        cudaMemcpy(d_out, h_sent, q_n * sizeof(float), cudaMemcpyHostToDevice);
        if (mode == 0) {
            qsa_decode_cuda_launch(B, Q_heads, KV_heads, D, seq_len, d_q, d_k, d_v, d_ks, d_vs, d_out, 0);
        } else {
            qsa_decode_fallback_kernel<<<B * Q_heads, 32>>>(
                B, Q_heads, KV_heads, D, seq_len, d_q + shift, d_k, d_v, d_ks, d_vs, d_out);
        }
        const cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("CUDA_ERR %s rep=%d %s\n", name, rep, cudaGetErrorString(err));
            ++g_cuda_err;
            launch_err = 1;
            break;
        }
        float* dst = (rep == 0) ? h_r0 : h_r1;
        cudaMemcpy(dst, d_out, q_n * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (launch_err) {
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_out);
        free_host(h_q, h_k, h_v, h_ks, h_vs, h_r0, h_r1, h_sent, h_orc, h_scl);
        return 2;
    }

    const int stable = (q_n == 0) || (memcmp(h_r0, h_r1, q_n * sizeof(float)) == 0);
    if (!stable) ++g_repeat_bad;

    if (domain == 2) {
        size_t untouched = 0;
        for (size_t i = 0; i < q_n; ++i) {
            if (f2b(h_r0[i]) == kSentinelBits) ++untouched;
        }
        if (untouched == q_n) ++g_guard_ok; else ++g_guard_bad;
        printf("GUARD %s D=%d Q=%d KV=%d seq=%d untouched=%zu of=%zu stable=%d\n",
               name, D, Q_heads, KV_heads, seq_len, untouched, q_n, stable);
        print_bits(name, h_r0, q_n);
    } else {
        int finite = 1;
        for (size_t i = 0; i < q_n; ++i) {
            if (!isfinite(h_r0[i])) finite = 0;
        }
        if (!finite) ++g_nonfinite;
        qsa_decode_run(B, Q_heads, KV_heads, D, seq_len, h_q, h_k, h_v, h_ks, h_vs, h_orc);
        scalar_ref(B, Q_heads, KV_heads, D, seq_len, h_q, h_k, h_v, h_ks, h_vs, h_scl);
        double ref_scale = 0.0, max_oracle = 0.0, max_scalar = 0.0;
        for (size_t i = 0; i < q_n; ++i) {
            const double ref = h_scl[i];
            const double a = fabs(ref);
            if (a > ref_scale) ref_scale = a;
            const double d_orc = fabs((double)h_r0[i] - (double)h_orc[i]);
            if (d_orc > max_oracle) max_oracle = d_orc;
            const double d_scl = fabs((double)h_r0[i] - ref);
            if (d_scl > max_scalar) max_scalar = d_scl;
        }
        const double denom = (ref_scale > 1.0) ? ref_scale : 1.0;
        printf("CASE %s D=%d Q=%d KV=%d seq=%d mode=%d domain=%d n=%zu ref_scale=%.6e "
               "oracle_abs=%.6e scalar_abs=%.6e oracle_rel=%.6e scalar_rel=%.6e finite=%d stable=%d\n",
               name, D, Q_heads, KV_heads, seq_len, mode, domain, q_n, ref_scale,
               max_oracle, max_scalar, max_oracle / denom, max_scalar / denom, finite, stable);
        print_bits(name, h_r0, q_n);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_out);
    free_host(h_q, h_k, h_v, h_ks, h_vs, h_r0, h_r1, h_sent, h_orc, h_scl);
    return 0;
}

int main(int argc, char** argv) {
    g_valid_only = (argc > 1 && strcmp(argv[1], "valid") == 0);
    cudaDeviceProp prop;
    const cudaError_t derr = cudaGetDeviceProperties(&prop, 0);
    if (derr != cudaSuccess) {
        printf("NO_DEVICE %s\n", cudaGetErrorString(derr));
        return 5;
    }
    printf("SM121_EVIDENCE name=%s cc=%d.%d sms=%d cc_ver=%d.%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
    int rt_ver = 0;
    if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess) {
        printf("RUNTIME_EVIDENCE cuda_runtime=%d\n", rt_ver);
    }
__CASE_TABLE__
    printf("SUMMARY subset=%s cases=%d cuda_err=%d nonfinite=%d guard_ok=%d guard_bad=%d repeat_bad=%d\n",
           g_valid_only ? "valid" : "all", g_cases, g_cuda_err, g_nonfinite,
           g_guard_ok, g_guard_bad, g_repeat_bad);
    if (g_cuda_err == 0 && g_nonfinite == 0 && g_guard_bad == 0 && g_repeat_bad == 0) {
        printf("DECODE_INTEGRATION_PASS subset=%s cases=%d\n", g_valid_only ? "valid" : "all", g_cases);
    }
    return 0;
}
"""


def _build_harness() -> str:
    oracle = (ARENA_ROOT / ORACLE_REL).read_text(encoding="utf-8")
    table = "\n".join(
        '    run_case("{name}", {b}, {q}, {kv}, {d}, {seq}, {mode}, {domain});'.format(
            name=name,
            b=b,
            q=q_heads,
            kv=kv_heads,
            d=d,
            seq=seq,
            mode=MODE_CODE[mode],
            domain=DOMAIN_CODE[domain],
        )
        for (name, b, q_heads, kv_heads, d, seq, mode, domain) in CASES
    )
    return textwrap.dedent(_HARNESS_TEMPLATE).replace("__ORACLE_SRC__", oracle).replace(
        "__CASE_TABLE__", table
    )


def _run_subset(subset: str, champion_cu: Path, harness: str) -> str:
    """Compile + memcheck one harness build against ``champion_cu``; return its output."""
    original = bounds.CHAMPION_CU
    bounds.CHAMPION_CU = champion_cu
    try:
        proc = bounds._run_cuda_test(harness, [subset])
    finally:
        bounds.CHAMPION_CU = original
    return proc.stdout + proc.stderr


_CASE_RE = re.compile(
    r"^CASE (?P<name>\S+) D=(?P<d>-?\d+) Q=(?P<q>\d+) KV=(?P<kv>\d+) seq=(?P<seq>\d+) "
    r"mode=(?P<mode>\d+) domain=(?P<domain>\d+) n=(?P<n>\d+) ref_scale=(?P<ref_scale>[0-9.eE+-]+) "
    r"oracle_abs=(?P<oracle_abs>[0-9.eE+-]+) scalar_abs=(?P<scalar_abs>[0-9.eE+-]+) "
    r"oracle_rel=(?P<oracle_rel>[0-9.eE+-]+) scalar_rel=(?P<scalar_rel>[0-9.eE+-]+) "
    r"finite=(?P<finite>\d+) stable=(?P<stable>\d+)$",
    re.MULTILINE,
)
_BITS_RE = re.compile(r"^BITS (?P<name>\S+) (?P<words>[0-9a-f]*)$", re.MULTILINE)
_SUMMARY_RE = re.compile(
    r"^SUMMARY subset=(?P<subset>\S+) cases=(?P<cases>\d+) cuda_err=(?P<cuda_err>\d+) "
    r"nonfinite=(?P<nonfinite>\d+) guard_ok=(?P<guard_ok>\d+) guard_bad=(?P<guard_bad>\d+) "
    r"repeat_bad=(?P<repeat_bad>\d+)$",
    re.MULTILINE,
)
_DEVICE_RE = re.compile(
    r"^SM121_EVIDENCE name=(?P<name>.+?) cc=(?P<cc>\d+\.\d+) sms=(?P<sms>\d+) "
    r"cc_ver=(?P<cc_ver>\d+\.\d+)$",
    re.MULTILINE,
)
_RUNTIME_RE = re.compile(r"^RUNTIME_EVIDENCE cuda_runtime=(?P<rt>\d+)$", re.MULTILINE)
_SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)")


def _parse_cases(text: str) -> dict[str, dict[str, str]]:
    return {m.group("name"): m.groupdict() for m in _CASE_RE.finditer(text)}


def _parse_bits(text: str) -> dict[str, str]:
    return {m.group("name"): m.group("words") for m in _BITS_RE.finditer(text)}


def _parse_summary(text: str) -> dict[str, str]:
    m = _SUMMARY_RE.search(text)
    if m is None:
        raise AssertionError(f"no SUMMARY line in harness output:\n{text[-4000:]}")
    return m.groupdict()


class _HarnessRun:
    def __init__(self, subset: str, text: str) -> None:
        self.subset = subset
        self.text = text
        self.cases = _parse_cases(text)
        self.bits = _parse_bits(text)
        self.summary = _parse_summary(text)
        match = _DEVICE_RE.search(text)
        self.device = match.groupdict() if match else None
        runtime = _RUNTIME_RE.search(text)
        self.runtime = runtime.group("rt") if runtime else None
        self.spills = [int(x) for x in _SPILL_RE.findall(text)]


class TestDecodeBoundsIntegration(unittest.TestCase):
    """Frozen-champion bit parity + C99 oracle + independent scalar reference on SM121."""

    @classmethod
    def setUpClass(cls) -> None:
        if os.environ.get("ARENA_STRICT_PTX", "0") == "1":
            local_cuda = bool(shutil.which("nvcc") and shutil.which("compute-sanitizer"))
            if not local_cuda and not os.environ.get("ARENA_GPU_HOST", "").strip():
                raise cls.failureException(
                    "ARENA_STRICT_PTX=1 forbids skipping GPU cases: no local nvcc/"
                    "compute-sanitizer and no ARENA_GPU_HOST configured."
                )
        frozen_kernel = _git_blob(FROZEN_REV, KERNEL_REL)
        cls.frozen_kernel_text = frozen_kernel.decode("utf-8")
        cls.oracle_bytes = (ARENA_ROOT / ORACLE_REL).read_bytes()
        harness = _build_harness()
        with tempfile.TemporaryDirectory() as td:
            frozen_dir = Path(td) / "frozen"
            frozen_dir.mkdir()
            frozen_cu = frozen_dir / "champion.cu"
            frozen_cu.write_bytes(frozen_kernel)
            # Both builds happen while the temp tree exists: the runner rsyncs the
            # champion file by path, so it must outlive each call.
            cls.current = _HarnessRun("all", _run_subset("all", bounds.CHAMPION_CU, harness))
            cls.frozen = _HarnessRun("valid", _run_subset("valid", frozen_cu, harness))

    def test_c99_oracle_and_kernel_are_pinned(self) -> None:
        """The comparison baselines are the untouched revisions, not local edits."""
        self.assertEqual(
            self.oracle_bytes,
            _git_blob(FROZEN_REV, ORACLE_REL),
            msg="C99 oracle changed after the pinned revision; it must stay untouched",
        )
        self.assertIn(FROZEN_PRE_FIX_MARKER, self.frozen_kernel_text)
        self.assertNotIn(FROZEN_PRE_FIX_MARKER, bounds.CHAMPION_CU.read_text(encoding="utf-8"))
        live_kernel = (ARENA_ROOT / KERNEL_REL).read_bytes()
        self.assertNotEqual(live_kernel, _git_blob(FROZEN_REV, KERNEL_REL))

    def test_matrix_runs_completely_without_skips(self) -> None:
        for run, expected in ((self.current, EXPECTED["all"]), (self.frozen, EXPECTED["valid"])):
            self.assertEqual(
                int(run.summary["cases"]),
                expected,
                msg=f"{run.subset}: harness ran {run.summary['cases']} of {expected} cases",
            )
            self.assertEqual(run.summary["subset"], run.subset)
            self.assertNotIn("NO_DEVICE", run.text)
            self.assertNotIn("CUDA_ERR", run.text)
            self.assertNotIn("ALLOC_FAIL", run.text)
            self.assertNotIn("SKIP", run.text)
        for name in VALID_NAMES + UNDEFINED_NAMES:
            self.assertIn(name, self.current.cases, msg="missing reference case")
            self.assertIn(name, self.current.bits, msg="missing bit dump")
        guard_lines = re.findall(r"^GUARD (\S+) ", self.current.text, re.MULTILINE)
        self.assertEqual(sorted(guard_lines), sorted(GUARD_NAMES))
        for name in VALID_NAMES:
            self.assertIn(name, self.frozen.cases, msg="frozen build skipped a valid-domain case")
            self.assertIn(name, self.frozen.bits)
        self.assertNotIn("GUARD ", self.frozen.text)
        for name in UNDEFINED_NAMES:
            self.assertNotIn(name, self.frozen.cases)

    def test_real_sm121_device_and_ptx_spill_evidence(self) -> None:
        for run in (self.current, self.frozen):
            self.assertIsNotNone(run.device, msg=f"{run.subset}: no device evidence line")
            assert run.device is not None
            self.assertEqual(run.device["cc"], "12.1", msg=f"{run.subset} is not SM121")
            self.assertIn("GB10", run.device["name"])
            self.assertGreater(int(run.device["sms"]), 0)
            self.assertGreater(len(run.spills), 0, msg=f"{run.subset}: ptxas -v reported no kernels")
            self.assertEqual(sum(run.spills), 0, msg=f"{run.subset}: PTX register spills detected")
        assert self.current.device is not None and self.frozen.device is not None
        self.assertEqual(self.current.device["cc_ver"], self.frozen.device["cc_ver"])
        self.assertEqual(self.current.device["name"], self.frozen.device["name"])
        self.assertIsNotNone(self.current.runtime)
        self.assertEqual(self.current.runtime, self.frozen.runtime)

    def test_compute_sanitizer_reports_zero_errors(self) -> None:
        for run in (self.current, self.frozen):
            self.assertIn("ERROR SUMMARY: 0 errors", run.text, msg=f"{run.subset} memcheck failed")
            self.assertNotIn("ERROR SUMMARY: 1", run.text)
            self.assertNotRegex(run.text, r"ERROR SUMMARY: [1-9]\d* errors")
            self.assertEqual(int(run.summary["cuda_err"]), 0)
            self.assertEqual(int(run.summary["nonfinite"]), 0)
            self.assertEqual(int(run.summary["repeat_bad"]), 0)

    def test_frozen_champion_matches_bit_for_bit_on_valid_domain(self) -> None:
        for name in VALID_NAMES:
            _check_row_geometry(self, name, self.current.cases[name])
            _check_row_geometry(self, name, self.frozen.cases[name])
            cur = self.current.bits[name]
            old = self.frozen.bits[name]
            n_out = int(self.current.cases[name]["n"])
            self.assertEqual(len(cur), 8 * n_out, msg=f"{name}: truncated bit dump")
            self.assertEqual(len(old), 8 * n_out, msg=f"{name}: truncated frozen dump")
            self.assertEqual(
                cur,
                old,
                msg=f"{name}: live kernel diverged from the frozen pre-fix champion bit-wise",
            )
        self.assertIn(
            f"DECODE_INTEGRATION_PASS subset=valid cases={EXPECTED['valid']}",
            self.frozen.text,
        )

    def test_previously_undefined_domain_matches_trusted_references(self) -> None:
        worst = {"scalar": 0.0, "oracle": 0.0}
        for name in UNDEFINED_NAMES:
            row = self.current.cases[name]
            _check_row_geometry(self, name, row)
            scalar_rel = float(row["scalar_rel"])
            oracle_rel = float(row["oracle_rel"])
            scalar_cap = MMA_SCALAR_REL_CAP if _is_mma_case(name) else FALLBACK_SCALAR_REL_CAP
            oracle_cap = MMA_ORACLE_REL_CAP if _is_mma_case(name) else FALLBACK_ORACLE_REL_CAP
            self.assertEqual(row["finite"], "1", msg=f"{name}: non-finite output")
            self.assertEqual(row["stable"], "1", msg=f"{name}: repeated launch changed bits")
            self.assertLess(scalar_rel, scalar_cap, msg=f"{name}: vs independent scalar reference")
            self.assertLess(oracle_rel, oracle_cap, msg=f"{name}: vs unchanged C99 oracle")
            self.assertGreater(int(row["n"]), 0)
            self.assertGreater(float(row["ref_scale"]), 0.0, msg=f"{name}: degenerate reference")
            worst["scalar"] = max(worst["scalar"], scalar_rel)
            worst["oracle"] = max(worst["oracle"], oracle_rel)
        print(
            f"[decode-integration] previously-undefined domain: worst scalar rel={worst['scalar']:.3e} "
            f"worst C99-oracle rel={worst['oracle']:.3e}"
        )

    def test_valid_domain_also_matches_trusted_references(self) -> None:
        for name in VALID_NAMES:
            row = self.current.cases[name]
            _check_row_geometry(self, name, row)
            scalar_cap = MMA_SCALAR_REL_CAP if _is_mma_case(name) else FALLBACK_SCALAR_REL_CAP
            oracle_cap = MMA_ORACLE_REL_CAP if _is_mma_case(name) else FALLBACK_ORACLE_REL_CAP
            self.assertLess(float(row["scalar_rel"]), scalar_cap, msg=name)
            self.assertLess(float(row["oracle_rel"]), oracle_cap, msg=name)
            self.assertEqual(row["finite"], "1", msg=name)
            self.assertEqual(row["stable"], "1", msg=name)

    def test_guard_domain_writes_nothing(self) -> None:
        self.assertEqual(int(self.current.summary["guard_ok"]), EXPECTED_GUARD_OK)
        self.assertEqual(int(self.current.summary["guard_bad"]), 0)
        for name in GUARD_NAMES:
            line = re.search(rf"^GUARD {name} .*$", self.current.text, re.MULTILINE)
            self.assertIsNotNone(line, msg=f"{name}: guard case did not report")
            assert line is not None
            m = re.search(r"untouched=(\d+) of=(\d+)", line.group(0))
            assert m is not None
            untouched, total = int(m.group(1)), int(m.group(2))
            self.assertEqual(untouched, total, msg=f"{name}: rejected geometry wrote output bytes")
            if total == 0:
                self.assertEqual(
                    self.current.bits[name], "", msg=f"{name}: unexpected output words"
                )

    def test_carried_split_state_is_reset_between_launches(self) -> None:
        """Every case re-launches into a sentinel-filled buffer and must reproduce bits."""
        for run in (self.current, self.frozen):
            self.assertEqual(int(run.summary["repeat_bad"]), 0, msg=run.text[-4000:])
            for name, row in run.cases.items():
                self.assertEqual(row["stable"], "1", msg=f"{run.subset}/{name} not reproducible")
        # Split-combining shapes (seq >= 256 on the MMA path) are the ones that carry
        # g_dec_m / g_dec_l / g_dec_o / g_dec_done across launches.
        combining = [
            n for n in VALID_NAMES
            if int(self.current.cases[n]["seq"]) >= 256 and _is_mma_case(n)
        ]
        self.assertGreaterEqual(len(combining), 3, msg="no split-combining case executed")


if __name__ == "__main__":
    unittest.main()
