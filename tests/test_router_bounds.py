"""SM121 bounds & memcheck tests for topk_router_opt_kernel."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent
CHAMPION_CU = ARENA_ROOT / "algorithms" / "moe" / "topk_router" / "backends" / "cuda_sm121" / "champion.cu"


def _run_cuda_test(src: str) -> subprocess.CompletedProcess[str]:
    remote = os.environ.get("ARENA_GPU_HOST", "").strip()
    if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
        with tempfile.TemporaryDirectory() as td:
            cu_path = Path(td) / "test_router.cu"
            bin_path = Path(td) / "test_router"
            cu_path.write_text(src, encoding="utf-8")
            comp = subprocess.run(
                ["nvcc", "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v", str(cu_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", comp.stderr)]
            assert sum(spills) == 0, f"PTX spills detected: {comp.stderr}"
            return subprocess.run(
                ["compute-sanitizer", "--tool", "memcheck", str(bin_path)],
                capture_output=True,
                text=True,
                check=True,
            )
    if not remote:
        raise unittest.SkipTest("Set ARENA_GPU_HOST or run on a CUDA host")

    with tempfile.TemporaryDirectory() as td:
        cu_local = Path(td) / "test_router_bounds.cu"
        cu_local.write_text(src, encoding="utf-8")
        rdir = f"/tmp/arena_test_router_bounds_{os.getpid()}"
        subprocess.run(["ssh", remote, f"mkdir -p '{rdir}'"], check=True)
        try:
            subprocess.run(["rsync", "-az", str(cu_local), str(CHAMPION_CU), f"{remote}:{rdir}/"], check=True)
            cmd = (
                f"export PATH=/usr/local/cuda/bin:$PATH && "
                f"nvcc -O3 --use_fast_math -arch=sm_121a -Xptxas -v '{rdir}/test_router_bounds.cu' -o '{rdir}/test_bin' 2>&1 && "
                f"compute-sanitizer --tool memcheck '{rdir}/test_bin'"
            )
            return subprocess.run(["ssh", remote, cmd], capture_output=True, text=True, check=True)
        finally:
            subprocess.run(["ssh", remote, f"rm -rf '{rdir}'"], capture_output=True)


class TestRouterBounds(unittest.TestCase):
    def test_topk_router_exact_bounds_and_parity_sm121(self) -> None:
        harness = textwrap.dedent(
            """
            #include <stdio.h>
            #include <stdlib.h>
            #include <math.h>
            #include "champion.cu"

            static void cpu_ref(int num_tokens, int num_experts, int top_k, const float* logits, float* out) {
                for (int r = 0; r < num_tokens; ++r) {
                    const float* row = logits + (size_t)r * num_experts;
                    float mx = -1e30f;
                    for (int e = 0; e < num_experts; ++e) mx = fmaxf(mx, row[e]);
                    float* probs = (float*)malloc((size_t)num_experts * sizeof(float));
                    float sum = 0.0f;
                    for (int e = 0; e < num_experts; ++e) {
                        probs[e] = expf(row[e] - mx);
                        sum += probs[e];
                    }
                    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                    for (int e = 0; e < num_experts; ++e) probs[e] *= inv_sum;

                    int* idxs = (int*)malloc((size_t)top_k * sizeof(int));
                    float* vals = (float*)malloc((size_t)top_k * sizeof(float));
                    float top_sum = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        float bv = -1.0f;
                        int bi = 0x7fffffff;
                        for (int e = 0; e < num_experts; ++e) {
                            if (probs[e] > bv || (probs[e] == bv && e < bi)) {
                                bv = probs[e];
                                bi = e;
                            }
                        }
                        idxs[k] = bi;
                        vals[k] = bv;
                        top_sum += bv;
                        probs[bi] = -1.0f;
                    }
                    float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
                    float* op = out + (size_t)r * top_k * 2;
                    for (int k = 0; k < top_k; ++k) {
                        op[k * 2] = (float)idxs[k];
                        op[k * 2 + 1] = vals[k] * inv_top;
                    }
                    free(probs); free(idxs); free(vals);
                }
            }

            static int run_case(int num_tokens, int num_experts, int top_k) {
                size_t in_n = (size_t)num_tokens * num_experts;
                size_t out_n = (size_t)num_tokens * top_k * 2;
                float* h_in = (float*)malloc(in_n * sizeof(float));
                float* h_out = (float*)malloc(out_n * sizeof(float));
                float* h_ref = (float*)malloc(out_n * sizeof(float));

                for (size_t i = 0; i < in_n; ++i) h_in[i] = sinf((float)(i % 19) * 0.25f);
                // Force ties to test exact lowest-index determinism
                if (num_experts >= 4) { h_in[0] = 2.0f; h_in[2] = 2.0f; }

                float *d_in, *d_out;
                cudaMalloc(&d_in, in_n * sizeof(float));
                cudaMalloc(&d_out, out_n * sizeof(float));
                cudaMemcpy(d_in, h_in, in_n * sizeof(float), cudaMemcpyHostToDevice);

                topk_router_cuda_launch(num_tokens, num_experts, top_k, d_in, d_out, 0);
                cudaError_t err = cudaDeviceSynchronize();
                if (err != cudaSuccess) { printf("CUDA ERR E=%d: %s\\n", num_experts, cudaGetErrorString(err)); return 2; }
                cudaMemcpy(h_out, d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost);

                cpu_ref(num_tokens, num_experts, top_k, h_in, h_ref);
                float max_w_err = 0.0f;
                for (int r = 0; r < num_tokens; ++r) {
                    for (int k = 0; k < top_k; ++k) {
                        int gi = (int)h_out[(r * top_k + k) * 2];
                        int ri = (int)h_ref[(r * top_k + k) * 2];
                        if (gi != ri) {
                            printf("ID MISMATCH T=%d E=%d row=%d k=%d gpu=%d ref=%d\\n", num_tokens, num_experts, r, k, gi, ri);
                            return 3;
                        }
                        float dw = fabsf(h_out[(r * top_k + k) * 2 + 1] - h_ref[(r * top_k + k) * 2 + 1]);
                        if (dw > max_w_err) max_w_err = dw;
                    }
                }
                printf("ROUTER CASE T=%d E=%d K=%d max_w_err=%.6e\\n", num_tokens, num_experts, top_k, max_w_err);
                cudaFree(d_in); cudaFree(d_out);
                free(h_in); free(h_out); free(h_ref);
                return (max_w_err > 1e-5f) ? 4 : 0;
            }

            int main() {
                int experts[] = {4, 60, 63, 64, 124, 127, 128};
                for (int i = 0; i < 7; ++i) {
                    int e = experts[i];
                    int k = (e >= 6) ? 6 : 2;
                    if (run_case(1, e, k)) return 1;
                    if (run_case(7, e, k)) return 1;
                }
                printf("ALL_ROUTER_BOUNDS_PASS\\n");
                return 0;
            }
            """
        )
        proc = _run_cuda_test(harness)
        combined = proc.stdout + proc.stderr
        self.assertIn("ALL_ROUTER_BOUNDS_PASS", combined, msg=combined)
        self.assertIn("ERROR SUMMARY: 0 errors", combined)
        spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", combined)]
        self.assertGreater(len(spills), 0, msg=combined)
        self.assertEqual(sum(spills), 0, msg=combined)


if __name__ == "__main__":
    unittest.main()
