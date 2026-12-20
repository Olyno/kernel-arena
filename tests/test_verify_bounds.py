"""SM121 bounds & parity tests for qsa_verify_fallback_kernel."""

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
CHAMPION_CU = ARENA_ROOT / "algorithms" / "attention" / "qsa_verify_sparse" / "backends" / "cuda_sm121" / "champion.cu"


def _run_cuda_test(src: str) -> subprocess.CompletedProcess[str]:
    remote = os.environ.get("ARENA_GPU_HOST", "").strip()
    if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
        with tempfile.TemporaryDirectory() as td:
            cu_path = Path(td) / "test_verify.cu"
            bin_path = Path(td) / "test_verify"
            cu_path.write_text(src, encoding="utf-8")
            shutil.copy(CHAMPION_CU, Path(td) / "champion.cu")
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
        cu_local = Path(td) / "test_verify_bounds.cu"
        cu_local.write_text(src, encoding="utf-8")
        rdir = f"/tmp/arena_test_verify_bounds_{os.getpid()}"
        subprocess.run(["ssh", remote, f"mkdir -p '{rdir}'"], check=True)
        try:
            subprocess.run(["rsync", "-az", str(cu_local), str(CHAMPION_CU), f"{remote}:{rdir}/"], check=True)
            cmd = (
                f"export PATH=/usr/local/cuda/bin:$PATH && "
                f"nvcc -O3 --use_fast_math -arch=sm_121a -Xptxas -v '{rdir}/test_verify_bounds.cu' -o '{rdir}/test_bin' 2>&1 && "
                f"compute-sanitizer --tool memcheck '{rdir}/test_bin'"
            )
            return subprocess.run(["ssh", remote, cmd], capture_output=True, text=True, check=True)
        finally:
            subprocess.run(["ssh", remote, f"rm -rf '{rdir}'"], capture_output=True)


class TestVerifyBounds(unittest.TestCase):
    def test_qsa_verify_bounds_and_parity_sm121(self) -> None:
        harness = textwrap.dedent(
            """
            #include <stdio.h>
            #include <stdlib.h>
            #include <math.h>
            #include <stdint.h>
            #include "champion.cu"

            static void cpu_ref(
                int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages,
                const float* q, const float* k_pages, const float* v_pages, const int32_t* sel_pages, float* out
            ) {
                const int gqa = Q_heads / KV_heads;
                const float scale = 1.0f / sqrtf((float)D);
                const size_t pg_stride = (size_t)KV_heads * page_tokens * D;
                for (int qt = 0; qt < q_tokens; ++qt) {
                    for (int qh = 0; qh < Q_heads; ++qh) {
                        int kvh = qh / gqa;
                        const float* qp = q + ((size_t)qt * Q_heads + qh) * D;
                        float* acc = (float*)calloc((size_t)D, sizeof(float));
                        float m = -1e30f, l = 0.0f;
                        for (int sp = 0; sp < n_sel_pages; ++sp) {
                            int pg = sel_pages[kvh * n_sel_pages + sp];
                            size_t base = (size_t)pg * pg_stride + (size_t)kvh * page_tokens * D;
                            for (int pt = 0; pt < page_tokens; ++pt) {
                                size_t off = base + (size_t)pt * D;
                                float dot = 0.0f;
                                for (int d = 0; d < D; ++d) dot += qp[d] * k_pages[off + d];
                                float sc = dot * scale;
                                float m_new = fmaxf(m, sc);
                                float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                                float p = expf(sc - m_new);
                                l = l * alpha + p;
                                m = m_new;
                                for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * v_pages[off + d];
                            }
                        }
                        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                        float* op = out + ((size_t)qt * Q_heads + qh) * D;
                        for (int d = 0; d < D; ++d) op[d] = acc[d] * inv_l;
                        free(acc);
                    }
                }
            }

            static int run_case(int q_tokens, int Q_heads, int KV_heads, int D, int n_pages, int page_tokens, int n_sel_pages) {
                size_t q_n = (size_t)q_tokens * Q_heads * D;
                size_t kv_n = (size_t)n_pages * KV_heads * page_tokens * D;
                size_t sel_n = (size_t)KV_heads * n_sel_pages;

                float* h_q = (float*)malloc(q_n * sizeof(float));
                float* h_k = (float*)malloc(kv_n * sizeof(float));
                float* h_v = (float*)malloc(kv_n * sizeof(float));
                int32_t* h_sel = (int32_t*)malloc(sel_n * sizeof(int32_t));
                float* h_out = (float*)calloc(q_n, sizeof(float));
                float* h_ref = (float*)calloc(q_n, sizeof(float));

                for (size_t i = 0; i < q_n; ++i) h_q[i] = sinf((float)(i + 1) * 0.021f);
                for (size_t i = 0; i < kv_n; ++i) {
                    h_k[i] = cosf((float)(i + 5) * 0.017f);
                    h_v[i] = sinf((float)(i + 9) * 0.019f);
                }
                for (int kvh = 0; kvh < KV_heads; ++kvh) {
                    for (int sp = 0; sp < n_sel_pages; ++sp) {
                        h_sel[kvh * n_sel_pages + sp] = (kvh * 3 + sp) % n_pages;
                    }
                }

                float *d_q, *d_k, *d_v, *d_out;
                int32_t *d_sel;
                cudaMalloc(&d_q, q_n * sizeof(float));
                cudaMalloc(&d_k, kv_n * sizeof(float));
                cudaMalloc(&d_v, kv_n * sizeof(float));
                cudaMalloc(&d_sel, sel_n * sizeof(int32_t));
                cudaMalloc(&d_out, q_n * sizeof(float));

                cudaMemcpy(d_q, h_q, q_n * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_k, h_k, kv_n * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_v, h_v, kv_n * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_sel, h_sel, sel_n * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemset(d_out, 0, q_n * sizeof(float));

                qsa_verify_sparse_cuda_launch(q_tokens, Q_heads, KV_heads, D, n_pages, page_tokens, n_sel_pages, d_q, d_k, d_v, d_sel, d_out, 0);
                cudaError_t err = cudaDeviceSynchronize();
                if (err != cudaSuccess) { printf("CUDA ERR D=%d: %s\\n", D, cudaGetErrorString(err)); return 2; }
                cudaMemcpy(h_out, d_out, q_n * sizeof(float), cudaMemcpyDeviceToHost);

                cpu_ref(q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, h_q, h_k, h_v, h_sel, h_ref);
                float max_err = 0.0f;
                for (size_t i = 0; i < q_n; ++i) {
                    float diff = fabsf(h_out[i] - h_ref[i]);
                    if (!isfinite(h_out[i])) { printf("NONFINITE at %zu D=%d\\n", i, D); return 3; }
                    if (diff > max_err) max_err = diff;
                }
                printf("VERIFY CASE q=%d D=%d page_tokens=%d max_err=%.6e\\n", q_tokens, D, page_tokens, max_err);
                cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_sel); cudaFree(d_out);
                free(h_q); free(h_k); free(h_v); free(h_sel); free(h_out); free(h_ref);
                return (max_err > 1e-4f) ? 4 : 0;
            }

            int main() {
                if (run_case(10, 8, 2, 128, 6, 13, 3)) return 1;  // >8 query tokens, partial page_tokens=13
                if (run_case(9,  8, 2, 129, 5, 11, 3)) return 1;  // D=129 >8 qt
                if (run_case(10, 4, 1, 192, 5, 16, 4)) return 1;  // D=192 >8 qt
                if (run_case(10, 4, 1, 256, 4, 19, 3)) return 1;  // D=256 partial page
                printf("ALL_VERIFY_BOUNDS_PASS\\n");
                return 0;
            }
            """
        )
        proc = _run_cuda_test(harness)
        combined = proc.stdout + proc.stderr
        self.assertIn("ALL_VERIFY_BOUNDS_PASS", combined, msg=combined)
        self.assertIn("ERROR SUMMARY: 0 errors", combined)
        spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", combined)]
        self.assertGreater(len(spills), 0, msg=combined)
        self.assertEqual(sum(spills), 0, msg=combined)


if __name__ == "__main__":
    unittest.main()
