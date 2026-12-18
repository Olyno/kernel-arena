"""SM121 integration proof for the qsa_verify fallback bounds fix.

Three complementary gates on previously undefined fallback shapes (D>128,
more than 8 query tokens, partial last pages) and the unchanged valid ones:

1. The frozen pre-fix implementation (rev 190486dd0990f741f58f5fbb5a91ac601050058a,
   compiled in the same TU, same device, same flags) must match the current
   champion bit for bit on every shape where the frozen code was well defined
   (D=128, incl. the split-combine fast path and the >8-query-token fallback).
2. On shapes where the frozen code overflowed its 4-entry lane registers (UB,
   so its output is NOT a baseline), the current kernel must match a trusted
   ordered device reference exactly: warp-per-output, lane d = lane + i*32 in
   ascending stride order, shfl_xor butterfly 16..1, per-output reduction
   order and carried (m, l, acc) state preserved exactly as the C99 oracle's
   ordered algorithm maps onto lanes.
3. The unchanged C99 oracle (backends/cpu/champion.c) tolerance check stays as
   a necessary (not sufficient) sanity gate on every case.

Runs under compute-sanitizer memcheck (0 errors), requires zero PTX spills,
SM121 device evidence, all cases executed (a skipped case is a failure).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_verify_bounds import CHAMPION_CU, ARENA_ROOT  # reuse the existing suite's anchors

FROZEN_REV = "190486dd0990f741f58f5fbb5a91ac601050058a"
KERNEL_REL = "algorithms/attention/qsa_verify_sparse/backends/cuda_sm121/champion.cu"
CPU_ORACLE_REL = "algorithms/attention/qsa_verify_sparse/backends/cpu/champion.c"
CPU_ORACLE_CU = ARENA_ROOT / CPU_ORACLE_REL

_EXPECTED_CASES = 6


def _frozen_champion_src() -> str:
    """Whole frozen champion inside a named namespace so its launcher binds the
    frozen kernels, not the identically-named current ones (the unnamed
    namespace of champion.cu leaks those names into the TU). Bodies unchanged;
    only the exported C symbol is renamed (extern "C" ignores namespaces)."""
    src = subprocess.run(
        ["git", "-C", str(ARENA_ROOT), "show", f"{FROZEN_REV}:{KERNEL_REL}"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert src.count('extern "C" void qsa_verify_sparse_cuda_launch(') == 1, "frozen launcher layout changed"
    src = src.replace(
        'extern "C" void qsa_verify_sparse_cuda_launch(',
        'extern "C" void frozen_qsa_verify_sparse_cuda_launch(',
        1,
    )
    # Top-of-file headers are already processed via champion.cu (include
    # guards), so wrapping the whole file adds no declarations to the namespace.
    return "namespace frozen_pre_fix {\n" + src + "\n}  // namespace frozen_pre_fix\n"


def _run_cuda_harness(src: str, extra_files: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Same flow as tests/test_verify_bounds.py::_run_cuda_test, with extra sources."""
    remote = os.environ.get("ARENA_GPU_HOST", "").strip()
    if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
        with tempfile.TemporaryDirectory() as td:
            cu_path = Path(td) / "test_verify_bounds_integration.cu"
            bin_path = Path(td) / "test_verify_bounds_integration"
            cu_path.write_text(src, encoding="utf-8")
            for name, body in extra_files.items():
                (Path(td) / name).write_text(body, encoding="utf-8")
            shutil.copy(CHAMPION_CU, Path(td) / "champion.cu")
            comp = subprocess.run(
                ["nvcc", "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v",
                 str(cu_path), "-o", str(bin_path)],
                capture_output=True, text=True, check=True,
            )
            spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", comp.stderr)]
            assert sum(spills) == 0, f"PTX spills detected: {comp.stderr}"
            return subprocess.run(
                ["compute-sanitizer", "--tool", "memcheck", str(bin_path)],
                capture_output=True, text=True, check=True,
            )
    if not remote:
        raise unittest.SkipTest("Set ARENA_GPU_HOST or run on a CUDA host")

    with tempfile.TemporaryDirectory() as td:
        cu_local = Path(td) / "test_verify_bounds_integration.cu"
        cu_local.write_text(src, encoding="utf-8")
        for name, body in extra_files.items():
            (Path(td) / name).write_text(body, encoding="utf-8")
        rdir = f"/tmp/arena_test_verify_bounds_integration_{os.getpid()}"
        subprocess.run(["ssh", remote, f"mkdir -p '{rdir}'"], check=True)
        try:
            subprocess.run(["rsync", "-az", f"{td}/", f"{remote}:{rdir}/"], check=True)
            subprocess.run(["rsync", "-az", str(CHAMPION_CU), f"{remote}:{rdir}/"], check=True)
            cmd = (
                f"export PATH=/usr/local/cuda/bin:$PATH && "
                f"nvcc -O3 --use_fast_math -arch=sm_121a -Xptxas -v '{rdir}/test_verify_bounds_integration.cu' -o '{rdir}/test_bin' 2>&1 && "
                f"compute-sanitizer --tool memcheck '{rdir}/test_bin'"
            )
            return subprocess.run(["ssh", remote, cmd], capture_output=True, text=True, check=True)
        finally:
            subprocess.run(["ssh", remote, f"rm -rf '{rdir}'"], capture_output=True)


HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "champion.cu"
/* First declaration of the wrapped frozen launcher at global scope (C
   linkage); the namespaced definition in frozen_champion.cu binds to it. */
extern "C" void frozen_qsa_verify_sparse_cuda_launch(
    int q_tokens, int Q_heads, int KV_heads, int D, int n_pages, int page_tokens, int n_sel_pages,
    const float* q, const float* k_pages, const float* v_pages, const int32_t* sel_pages,
    float* out, cudaStream_t stream);
#include "frozen_champion.cu"
#include "c99_oracle.c"

/* Trusted ordered reference: re-derivation of the C99 oracle's ordered softmax
 * mapped to the documented warp layout (lane owns d = lane + i*32, ascending
 * i; shfl_xor butterfly off=16..1). Same TU, same flags -> bit-exact for the
 * well-defined lane semantics of the fallback kernel. */
__global__ void __launch_bounds__(128, 2) ref_ordered_fallback(
    int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages,
    const float* __restrict__ q,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    const int32_t* __restrict__ sel_pages,
    float* __restrict__ out
) {
    const int qt = static_cast<int>(blockIdx.x) / Q_heads;
    const int qh = static_cast<int>(blockIdx.x) % Q_heads;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int kvh = qh / (Q_heads / KV_heads);
    const int vpl = (D + 31) >> 5;
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    const size_t page_kv_stride = static_cast<size_t>(KV_heads) * page_tokens * D;
    float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = qp[d]; }
    float m = -1e30f, l = 0.0f;
    for (int sp = 0; sp < n_sel_pages; ++sp) {
        const int pg = sel_pages[kvh * n_sel_pages + sp];
        const size_t pg_base = static_cast<size_t>(pg) * page_kv_stride + static_cast<size_t>(kvh) * page_tokens * D;
        for (int pt = 0; pt < page_tokens; ++pt) {
            const size_t tok_off = pg_base + static_cast<size_t>(pt) * D;
            float dot = 0.0f;
            for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) dot += qv[i] * k_pages[tok_off + d]; }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float sc = dot * scale;
            const float m_new = fmaxf(m, sc);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l = l * alpha + p; m = m_new;
            for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) acc[i] = acc[i] * alpha + p * v_pages[tok_off + d]; }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) op[d] = acc[i] * inv_l; }
}

static int bits_diff(const float* a, const float* b, size_t n, const char* tag, const char* name) {
    const uint32_t* ua = reinterpret_cast<const uint32_t*>(a);
    const uint32_t* ub = reinterpret_cast<const uint32_t*>(b);
    int diff = 0, shown = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ua[i] != ub[i]) {
            ++diff;
            if (shown < 8) {
                printf("BITDIFF %s case=%s idx=%zu new=%08x other=%08x\n", tag, name, i, ua[i], ub[i]);
                ++shown;
            }
        }
    }
    return diff;
}

static int g_cases_run = 0;

/* legacy_valid: frozen code is well defined here (D<=128 fallback / fast path),
 * so new-vs-frozen must be bit-exact. ref_expected: ordered reference applies
 * (fallback lane mapping). Fast MMA path is fp16-ex2: tolerance-only vs C99. */
static int run_case(const char* name, int q_tokens, int Q_heads, int KV_heads, int D,
                    int n_pages, int page_tokens, int n_sel_pages, int legacy_valid, int ref_expected) {
    size_t q_n = (size_t)q_tokens * Q_heads * D;
    size_t kv_n = (size_t)n_pages * KV_heads * page_tokens * D;
    size_t sel_n = (size_t)KV_heads * n_sel_pages;

    float* h_q = (float*)malloc(q_n * sizeof(float));
    float* h_k = (float*)malloc(kv_n * sizeof(float));
    float* h_v = (float*)malloc(kv_n * sizeof(float));
    int32_t* h_sel = (int32_t*)malloc(sel_n * sizeof(int32_t));
    float* h_new = (float*)calloc(q_n, sizeof(float));
    float* h_ref = (float*)calloc(q_n, sizeof(float));
    float* h_leg = (float*)calloc(q_n, sizeof(float));
    float* h_c99 = (float*)calloc(q_n, sizeof(float));

    for (size_t i = 0; i < q_n; ++i) h_q[i] = sinf((float)(i + 1) * 0.021f);
    for (size_t i = 0; i < kv_n; ++i) {
        h_k[i] = cosf((float)(i + 5) * 0.017f);
        h_v[i] = sinf((float)(i + 9) * 0.019f);
    }
    for (int kvh = 0; kvh < KV_heads; ++kvh)
        for (int sp = 0; sp < n_sel_pages; ++sp)
            h_sel[kvh * n_sel_pages + sp] = (kvh * 3 + sp) % n_pages;

    float *d_q, *d_k, *d_v, *d_new, *d_ref = NULL, *d_leg = NULL;
    int32_t* d_sel;
    cudaMalloc(&d_q, q_n * sizeof(float));
    cudaMalloc(&d_k, kv_n * sizeof(float));
    cudaMalloc(&d_v, kv_n * sizeof(float));
    cudaMalloc(&d_sel, sel_n * sizeof(int32_t));
    cudaMalloc(&d_new, q_n * sizeof(float));
    if (ref_expected) cudaMalloc(&d_ref, q_n * sizeof(float));
    if (legacy_valid) cudaMalloc(&d_leg, q_n * sizeof(float));
    cudaMemcpy(d_q, h_q, q_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k, kv_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, kv_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sel, h_sel, sel_n * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_new, 0, q_n * sizeof(float));
    if (d_ref) cudaMemset(d_ref, 0, q_n * sizeof(float));
    if (d_leg) cudaMemset(d_leg, 0, q_n * sizeof(float));

    qsa_verify_sparse_cuda_launch(q_tokens, Q_heads, KV_heads, D, n_pages, page_tokens, n_sel_pages,
                                  d_q, d_k, d_v, d_sel, d_new, 0);
    if (ref_expected) {
        ref_ordered_fallback<<<dim3(q_tokens * Q_heads), 32>>>(
            q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, d_q, d_k, d_v, d_sel, d_ref);
    }
    if (legacy_valid) {
        frozen_qsa_verify_sparse_cuda_launch(q_tokens, Q_heads, KV_heads, D, n_pages, page_tokens, n_sel_pages,
                                             d_q, d_k, d_v, d_sel, d_leg, 0);
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA ERR case=%s: %s\n", name, cudaGetErrorString(err)); return 2; }
    cudaMemcpy(h_new, d_new, q_n * sizeof(float), cudaMemcpyDeviceToHost);
    if (d_ref) cudaMemcpy(h_ref, d_ref, q_n * sizeof(float), cudaMemcpyDeviceToHost);
    if (d_leg) cudaMemcpy(h_leg, d_leg, q_n * sizeof(float), cudaMemcpyDeviceToHost);

    /* Unchanged C99 oracle: necessary tolerance gate on every case. */
    qsa_verify_sparse_run(q_tokens, Q_heads, KV_heads, D, n_pages, page_tokens, n_sel_pages,
                          h_q, h_k, h_v, h_sel, h_c99);
    float max_err = 0.0f;
    for (size_t i = 0; i < q_n; ++i) {
        if (!isfinite(h_new[i])) { printf("NONFINITE case=%s idx=%zu\n", name, i); return 3; }
        float d = fabsf(h_new[i] - h_c99[i]);
        if (d > max_err) max_err = d;
    }
    /* fp16-MMA fast path is legitimately looser vs the fp32 oracle than the
     * scalar fallback; gate at the task spec's max_abs_err (5e-4). Strictness
     * comes from the bit-exact gates below, not from tightening this. */
    if (max_err > 5e-4f) { printf("C99_ORACLE_FAIL case=%s max_err=%.6e\n", name, max_err); return 4; }

    int refdiff = -1, legdiff = -1;
    if (ref_expected) {
        refdiff = bits_diff(h_new, h_ref, q_n, "REF", name);
        if (refdiff != 0) { printf("REF_BITDIFF case=%s count=%d\n", name, refdiff); return 5; }
    }
    if (legacy_valid) {
        legdiff = bits_diff(h_new, h_leg, q_n, "FROZEN", name);
        if (legdiff != 0) { printf("FROZEN_BITDIFF case=%s count=%d\n", name, legdiff); return 6; }
    } else {
        printf("FROZEN_NOT_RUN_INVALID case=%s D=%d\n", name, D);
    }
    printf("C99_ORACLE_OK case=%s max_err=%.6e ref_bitdiff=%d frozen_bitdiff=%d\n", name, max_err, refdiff, legdiff);
    ++g_cases_run;

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_sel);
    cudaFree(d_new); if (d_ref) cudaFree(d_ref); if (d_leg) cudaFree(d_leg);
    free(h_q); free(h_k); free(h_v); free(h_sel);
    free(h_new); free(h_ref); free(h_leg); free(h_c99);
    return 0;
}

int main() {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { printf("NO_GPU\n"); return 8; }
    printf("SM121_GPU major=%d minor=%d name=%s\n", prop.major, prop.minor, prop.name);

    /* Split-combine fast path, partial last tile, ties via shared page reuse:
       frozen bits must be unchanged (kernels + float4 combine untouched). */
    if (run_case("fast_d128_s3", 8, 8, 2, 128, 6, 13, 3, 1, 0)) return 1;
    if (run_case("fast_d128_s12", 8, 8, 2, 128, 16, 13, 12, 1, 0)) return 1;
    /* >8 query tokens -> warp fallback; D=128 valid before the fix: triple
       bit-exact (frozen == new == ordered reference). */
    if (run_case("fb_q10_d128_pp13", 10, 8, 2, 128, 6, 13, 3, 1, 1)) return 1;
    /* D>128: frozen lane registers overflowed (UB) - ordered reference only. */
    if (run_case("fb_q9_d129_pp11", 9, 8, 2, 129, 5, 11, 3, 0, 1)) return 1;
    if (run_case("fb_q10_d192", 10, 4, 1, 192, 5, 16, 4, 0, 1)) return 1;
    if (run_case("fb_q10_d256_pp19", 10, 4, 1, 256, 4, 19, 3, 0, 1)) return 1;

    if (g_cases_run != 6) { printf("CASE_COUNT_MISMATCH %d\n", g_cases_run); return 7; }
    printf("ALL_VERIFY_BOUNDS_INTEGRATION_PASS\n");
    return 0;
}
"""


class TestVerifyBoundsIntegration(unittest.TestCase):
    def test_qsa_verify_fallback_bit_parity_and_lane_order_sm121(self) -> None:
        proc = _run_cuda_harness(
            HARNESS,
            {
                "frozen_champion.cu": _frozen_champion_src(),
                "c99_oracle.c": CPU_ORACLE_CU.read_text(encoding="utf-8"),
            },
        )
        combined = proc.stdout + proc.stderr
        self.assertIn("SM121_GPU major=12 minor=1", combined, msg=combined)
        self.assertEqual(combined.count("C99_ORACLE_OK"), _EXPECTED_CASES, msg=combined)
        self.assertEqual(combined.count("frozen_bitdiff=0"), 3, msg=combined)
        self.assertEqual(combined.count("ref_bitdiff=0"), 4, msg=combined)
        self.assertEqual(combined.count("FROZEN_NOT_RUN_INVALID"), 3, msg=combined)
        self.assertIn("ERROR SUMMARY: 0 errors", combined, msg=combined)
        spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", combined)]
        self.assertGreater(len(spills), 0, msg=combined)
        self.assertEqual(sum(spills), 0, msg=combined)
        # Lasting binding guard: the frozen kernels must compile as separate
        # named PTX entries under frozen_pre_fix; without them the frozen
        # launcher would (mis)bind to the identically-named current kernels
        # and the bit-parity gates above would be vacuous.
        frozen_entries = re.findall(
            r"Compiling entry function '([^']*frozen_pre_fix[^']*)'", combined)
        self.assertGreaterEqual(len(frozen_entries), 4, msg=combined)
        for kernel in ("qsa_verify_fallback_kernel", "qsa_verify_combine_ex2_kernel",
                       "qsa_verify_mma_qt8_overlap_kernel"):
            self.assertTrue(
                any(kernel in name for name in frozen_entries),
                msg=f"no separately compiled frozen entry for {kernel}: {frozen_entries}",
            )
        self.assertIn("ALL_VERIFY_BOUNDS_INTEGRATION_PASS", combined, msg=combined)


if __name__ == "__main__":
    unittest.main()
