"""Integrated SM121 topk_router bounds regression: frozen-kernel bit identity + memcheck.

Companion to tests/test_router_bounds.py (vectorized-champion vs C99-style tolerance
reference). This module pins the bounds fix from three independent angles in one GPU
session:

1. Same-path bit-for-bit identity against the frozen pre-fix kernel (``git show`` at
   an immutable revision, kernel body untouched) - identical inputs, device and
   compiler settings. The float4 and scalar paths distribute a row across lanes
   differently, so the softmax normalization groups sums differently and the two
   paths legitimately differ by up to one ULP; bit identity is therefore demanded
   per path. The frozen float4 path's unguarded load is only in bounds at full
   width 128, so short aligned widths run it against an owned in-bounds tail (its
   out-of-row lanes are masked to -1e30f and provably never contribute a bit), and
   the trusted scalar path (guarded on both kernels, byte-identical source below
   the load) anchors every other width end to end.
2. The unchanged C99 oracle (backends/cpu/champion.c, compiled verbatim) for exact
   selected IDs, tie order and bounded weight agreement - tolerances alone never
   certify a result here; the bit lattice above does.
3. compute-sanitizer memcheck over single and last rows at experts {4,60,64,124,128}
   and non-vector widths {63,127}, with exact-size (no-slop) allocations, plus zero
   PTX spills on the compiled suite.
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
sys.path.insert(0, str(ARENA_ROOT / "tests"))

from test_router_bounds import CHAMPION_CU  # noqa: E402

FROZEN_REV = "190486dd0990f741f58f5fbb5a91ac601050058a"
KERNEL_RELPATH = "algorithms/moe/topk_router/backends/cuda_sm121/champion.cu"
ORACLE_RELPATH = "algorithms/moe/topk_router/backends/cpu/champion.c"

NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"


def _git_show(rev: str, relpath: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(ARENA_ROOT), "show", f"{rev}:{relpath}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def frozen_legacy_source() -> str:
    """Immutable frozen kernel with a renamed launcher plus a scalar-path test launcher.

    The kernel body stays exactly as frozen; only the extern "C" launcher is renamed
    (to coexist with the current champion in one binary) and a scalar-only launcher is
    appended so the trusted guarded scalar path can be entered at any width.
    """
    src = _git_show(FROZEN_REV, KERNEL_RELPATH)
    assert "topk_router_opt_kernel" in src and "const float4 v4 = __ldg(reinterpret_cast<const float4*>(row_logits) + lane);" in src, (
        "frozen revision does not carry the expected pre-fix unguarded float4 load"
    )
    src = src.replace("topk_router_cuda_launch", "legacy_topk_router_cuda_launch")
    scalar_launcher = textwrap.dedent(
        """
        // Test scaffolding appended to the frozen source (kernel body untouched):
        // enters the frozen kernel's guarded scalar path directly at any width.
        extern "C" void legacy_topk_router_scalar_launch(
            int num_tokens, int num_experts, int top_k,
            const float* logits, float* out, cudaStream_t stream
        ) {
            const int grid = (num_tokens + 1) / 2;
            if (num_experts <= 128 && top_k <= 32) {
                topk_router_opt_kernel<4, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
            } else if (num_experts <= 256 && top_k <= 32) {
                topk_router_opt_kernel<8, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
            } else {
                topk_router_opt_kernel<16, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
            }
        }
        """
    )
    return src + scalar_launcher


HARNESS_CU = textwrap.dedent(
    """
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include <stdint.h>
    #include <math.h>
    #include "champion.cu"

    extern "C" void legacy_topk_router_cuda_launch(int, int, int, const float*, float*, cudaStream_t);
    extern "C" void legacy_topk_router_scalar_launch(int, int, int, const float*, float*, cudaStream_t);
    extern "C" void topk_router_run(int, int, int, const float*, float*);  // unchanged C99 oracle TU

    // Test scaffolding: enters the current kernel's scalar path directly (same
    // template, NE choice mirrored from the champion launcher).
    extern "C" void current_topk_router_scalar_launch(
        int num_tokens, int num_experts, int top_k,
        const float* logits, float* out, cudaStream_t stream
    ) {
        const int grid = (num_tokens + 1) / 2;
        if (num_experts <= 128 && top_k <= 32) {
            topk_router_opt_kernel<4, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
        } else if (num_experts <= 256 && top_k <= 32) {
            topk_router_opt_kernel<8, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
        } else {
            topk_router_opt_kernel<16, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);
        }
    }

    #define CHECK_CU(call) do { cudaError_t e_ = (call); \\
        if (e_ != cudaSuccess) { printf("CUDA ERR %s = %d: %s\\n", #call, e_, cudaGetErrorString(e_)); return 5; } } while (0)

    static int bits_identical(const float* a, const float* b, size_t n, int t, int e, const char* pair) {
        if (memcmp(a, b, n * sizeof(float)) == 0) return 0;
        for (size_t i = 0; i < n; ++i) {
            if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                uint32_t ba, bb;
                memcpy(&ba, &a[i], 4); memcpy(&bb, &b[i], 4);
                printf("BITDIFF pair=%s T=%d E=%d out=%d(=row %zu) got=0x%08X want=0x%08X\\n",
                       pair, t, e, (int)i, i / ((size_t)((e >= 6) ? 6 : 2) * 2), ba, bb);
                return 3;
            }
        }
        return 1;
    }

    static int c99_parity(const float* gpu, const float* ref, int t, int k, int e, const char* tag) {
        float max_w_err = 0.0f;
        for (int r = 0; r < t; ++r) {
            for (int j = 0; j < k; ++j) {
                const size_t o = ((size_t)r * k + j) * 2;
                const int gi = (int)gpu[o];
                const int ri = (int)ref[o];
                if (gi != ri) {
                    printf("ID MISMATCH %s T=%d E=%d row=%d k=%d gpu=%d c99=%d\\n", tag, t, e, r, j, gi, ri);
                    return 4;
                }
                const float dw = fabsf(gpu[o + 1] - ref[o + 1]);
                if (dw > max_w_err) max_w_err = dw;
            }
        }
        if (max_w_err > 1e-5f) {
            printf("WEIGHT ERR %s T=%d E=%d max_w_err=%.6e\\n", tag, t, e, max_w_err);
            return 4;
        }
        return 0;
    }

    static int run_case(int t, int e, int k) {
        const size_t in_n = (size_t)t * e;
        const size_t out_n = (size_t)t * k * 2;
        // The frozen float4 path reads whole quads past short rows; giving it an
        // owned in-bounds tail keeps those (masked-away, never contributing) reads
        // defined so its per-path outputs stay comparable bit-for-bit. The current
        // kernel and both scalar paths run against the exact-size buffer.
        const size_t slop_n = in_n + 128;
        float* h_in = (float*)malloc(in_n * sizeof(float));
        float* h_a = (float*)malloc(out_n * sizeof(float));
        float* h_b = (float*)malloc(out_n * sizeof(float));
        float* h_c = (float*)malloc(out_n * sizeof(float));
        float* h_d = (float*)malloc(out_n * sizeof(float));
        float* h_ref = (float*)malloc(out_n * sizeof(float));
        float *d_in, *d_in_slop, *d_a, *d_b, *d_c, *d_d;
        CHECK_CU(cudaMalloc(&d_in, in_n * sizeof(float)));
        CHECK_CU(cudaMalloc(&d_in_slop, slop_n * sizeof(float)));
        CHECK_CU(cudaMalloc(&d_a, out_n * sizeof(float)));
        CHECK_CU(cudaMalloc(&d_b, out_n * sizeof(float)));
        CHECK_CU(cudaMalloc(&d_c, out_n * sizeof(float)));
        CHECK_CU(cudaMalloc(&d_d, out_n * sizeof(float)));

        for (size_t i = 0; i < in_n; ++i) h_in[i] = sinf((float)(i % 19) * 0.25f);
        h_in[0] = 2.0f; h_in[2] = 2.0f;                       // first-row tie: lowest idx must win
        size_t lo = (size_t)(t - 1) * (size_t)e;              // last row (buffer edge) ties
        h_in[lo + e - 1] = 1.5f; h_in[lo + e - 3] = 1.5f;
        if (e >= 8) { h_in[lo + 3] = 1.7f; h_in[lo + 4] = 1.7f; }  // tie crossing float4 quads

        CHECK_CU(cudaMemcpy(d_in, h_in, in_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemcpy(d_in_slop, h_in, in_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemset(d_in_slop + in_n, 0x5A, 128 * sizeof(float)));  // garbage the mask must discard

        CHECK_CU(cudaMemset(d_a, 0xFF, out_n * sizeof(float)));
        CHECK_CU(cudaMemset(d_b, 0xFF, out_n * sizeof(float)));
        CHECK_CU(cudaMemset(d_c, 0xFF, out_n * sizeof(float)));
        CHECK_CU(cudaMemset(d_d, 0xFF, out_n * sizeof(float)));

        // Identical logical inputs, device, flags: current dispatch, current scalar
        // path, frozen scalar path, frozen float4 path (owned-tail buffer only).
        topk_router_cuda_launch(t, e, k, d_in, d_a, 0);                 // current champion dispatch
        current_topk_router_scalar_launch(t, e, k, d_in, d_b, 0);       // current scalar path
        legacy_topk_router_scalar_launch(t, e, k, d_in, d_c, 0);        // frozen scalar path (trusted)
        const int frozen_f4_valid = (e <= 128) && ((e & 3) == 0);
        if (frozen_f4_valid) {
            legacy_topk_router_cuda_launch(t, e, k, d_in_slop, d_d, 0); // frozen float4 path
        }
        CHECK_CU(cudaDeviceSynchronize());
        CHECK_CU(cudaMemcpy(h_a, d_a, out_n * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(h_b, d_b, out_n * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(h_c, d_c, out_n * sizeof(float), cudaMemcpyDeviceToHost));
        if (frozen_f4_valid) {
            CHECK_CU(cudaMemcpy(h_d, d_d, out_n * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CHECK_CU(cudaFree(d_in)); CHECK_CU(cudaFree(d_in_slop));
        CHECK_CU(cudaFree(d_a)); CHECK_CU(cudaFree(d_b));
        CHECK_CU(cudaFree(d_c)); CHECK_CU(cudaFree(d_d));

        // Same-path bit identity: the bounds fix must not move any bit.
        if (bits_identical(h_b, h_c, out_n, t, e, "cur_scalar_vs_frozen_scalar")) return 3;
        if (frozen_f4_valid) {
            // The frozen float4 path consumed identical quad values (masked lanes
            // never contribute) into an identical reduction: every short-row bit
            // that the old kernel produced from in-bounds data must be unchanged.
            if (bits_identical(h_a, h_d, out_n, t, e, "cur_f4_vs_frozen_f4")) return 3;
        }
        // Non-vector widths dispatch to the scalar path on both kernels: the real
        // consumer-visible output must be bit-exact end to end.
        if (!frozen_f4_valid) {
            if (bits_identical(h_a, h_b, out_n, t, e, "cur_dispatch_vs_cur_scalar")) return 3;
            if (bits_identical(h_a, h_c, out_n, t, e, "cur_dispatch_vs_frozen_scalar")) return 3;
        }
        free(h_d);

        topk_router_run(t, e, k, h_in, h_ref);  // unchanged C99 oracle
        if (c99_parity(h_a, h_ref, t, k, e, "dispatch")) return 4;
        if (c99_parity(h_b, h_ref, t, k, e, "cur_scalar")) return 4;
        free(h_in); free(h_a); free(h_b); free(h_c); free(h_ref);
        printf("ROUTER INT CASE T=%d E=%d K=%d path_identity=EXACT c99_ids=EXACT\\n", t, e, k);
        return 0;
    }

    int main() {
        const int experts[] = {4, 60, 64, 124, 128, 127, 63};
        for (int i = 0; i < 7; ++i) {
            const int e = experts[i];
            const int k = (e >= 6) ? 6 : 2;
            if (run_case(1, e, k)) return 1;   // single row == last row at buffer edge
            if (run_case(65, e, k)) return 1;  // odd grid: last row in a half-active block
        }
        printf("ALL_ROUTER_INTEGRATION_PASS\\n");
        return 0;
    }
    """
)


def _compile_and_memcheck(files: dict[str, str], sources_order: list[str]) -> subprocess.CompletedProcess[str]:
    """Compile the suite with identical settings and run it under compute-sanitizer.

    Prefers a local CUDA toolchain; otherwise ships the scratch to ``ARENA_GPU_HOST``.
    Raises ``unittest.SkipTest`` only when neither is available (never silently).
    """
    remote = os.environ.get("ARENA_GPU_HOST", "").strip()
    if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
        with tempfile.TemporaryDirectory() as td:
            for name, body in files.items():
                (Path(td) / name).write_text(body, encoding="utf-8")
            comp = subprocess.run(
                ["nvcc", *NVCC_FLAGS.split(), *sources_order, "-o", "test_bin"],
                capture_output=True, text=True, cwd=td,
            )
            if comp.returncode != 0:
                raise AssertionError(f"local compile failed:\n{comp.stdout}\n{comp.stderr}")
            run = subprocess.run(
                ["compute-sanitizer", "--tool", "memcheck", "./test_bin"],
                capture_output=True, text=True, cwd=td,
            )
            return subprocess.CompletedProcess(
                args=["memcheck"], returncode=run.returncode,
                stdout=comp.stdout + comp.stderr + run.stdout + run.stderr, stderr="",
            )
    if not remote:
        raise unittest.SkipTest("Set ARENA_GPU_HOST or run on a CUDA host")

    with tempfile.TemporaryDirectory() as td:
        rdir = f"/tmp/arena_test_router_bounds_integration_{os.getpid()}"
        for name, body in files.items():
            (Path(td) / name).write_text(body, encoding="utf-8")
        subprocess.run(["ssh", remote, f"mkdir -p '{rdir}'"], check=True)
        try:
            paths = [str(Path(td) / n) for n in files] + [str(CHAMPION_CU)]
            subprocess.run(["rsync", "-az", *paths, f"{remote}:{rdir}/"], check=True)
            cmd = (
                f"export PATH=/usr/local/cuda/bin:$PATH && "
                f"cd '{rdir}' && "
                f"nvcc {NVCC_FLAGS} {' '.join(sources_order)} -o test_bin 2>&1 && "
                f"compute-sanitizer --tool memcheck ./test_bin"
            )
            return subprocess.run(["ssh", remote, cmd], capture_output=True, text=True)
        finally:
            subprocess.run(["ssh", remote, f"rm -rf '{rdir}'"], capture_output=True)


class TestRouterBoundsIntegration(unittest.TestCase):
    @staticmethod
    def _build_files() -> tuple[dict[str, str], list[str]]:
        files = {
            "router_bounds_integration.cu": HARNESS_CU,
            "legacy_router.cu": frozen_legacy_source(),
            "topk_router_oracle.c": _git_show("HEAD", ORACLE_RELPATH),
        }
        # champion.cu travels separately and is #included by the harness.
        order = ["router_bounds_integration.cu", "legacy_router.cu", "topk_router_oracle.c"]
        return files, order

    def test_frozen_kernel_pin_carries_pre_fix_load(self) -> None:
        src = _git_show(FROZEN_REV, KERNEL_RELPATH)
        self.assertIn(
            "const float4 v4 = __ldg(reinterpret_cast<const float4*>(row_logits) + lane);",
            src,
            "pinned revision must be the pre-fix kernel with the unguarded float4 load",
        )
        current = CHAMPION_CU.read_text(encoding="utf-8")
        self.assertIn("if (base + 3 < num_experts) {", current)
        self.assertNotIn(
            "const float4 v4 = __ldg(reinterpret_cast<const float4*>(row_logits) + lane);\n        const int base",
            current,
            "current kernel must not regress to the unguarded float4 load",
        )
        renamed = frozen_legacy_source()
        self.assertIn("legacy_topk_router_cuda_launch", renamed)
        self.assertIn("legacy_topk_router_scalar_launch", renamed)

    def test_router_bit_identity_ids_and_memcheck_sm121(self) -> None:
        files, order = self._build_files()
        proc = _compile_and_memcheck(files, order)
        combined = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, msg=combined)
        self.assertIn("ALL_ROUTER_INTEGRATION_PASS", combined, msg=combined)
        self.assertIn("ERROR SUMMARY: 0 errors", combined, msg=combined)
        for e in (4, 60, 64, 124, 128, 127, 63):
            for t in (1, 65):
                self.assertIn(f"ROUTER INT CASE T={t} E={e} ", combined, msg=combined)
        spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", combined)]
        self.assertGreater(len(spills), 0, msg="ptxas spill report missing:\n" + combined)
        self.assertEqual(sum(spills), 0, msg=combined)


if __name__ == "__main__":
    unittest.main()
