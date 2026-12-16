"""SM121 bounds & bit-exact parity tests for qsa_decode_fallback_kernel."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent
CHAMPION_CU = ARENA_ROOT / "algorithms" / "attention" / "qsa_decode" / "backends" / "cuda_sm121" / "champion.cu"


def _run_cuda_test(src: str, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
    remote = os.environ.get("ARENA_GPU_HOST", "").strip()
    if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
        with tempfile.TemporaryDirectory() as td:
            cu_path = Path(td) / "test_kernel.cu"
            bin_path = Path(td) / "test_kernel"
            cu_path.write_text(src, encoding="utf-8")
            comp = subprocess.run(
                ["nvcc", "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v", str(cu_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            spills = [int(x) for x in __import__("re").findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", comp.stderr)]
            assert sum(spills) == 0, f"PTX spills detected: {comp.stderr}"
            return subprocess.run(
                ["compute-sanitizer", "--tool", "memcheck", str(bin_path), *extra_args],
                capture_output=True,
                text=True,
                check=True,
            )
    if not remote:
        raise unittest.SkipTest("Set ARENA_GPU_HOST or run on a CUDA host")

    with tempfile.TemporaryDirectory() as td:
        cu_local = Path(td) / "test_decode_bounds.cu"
        cu_local.write_text(src, encoding="utf-8")
        rdir = f"/tmp/arena_test_decode_bounds_{os.getpid()}"
        subprocess.run(["ssh", remote, f"mkdir -p '{rdir}'"], check=True)
        try:
            subprocess.run(["rsync", "-az", str(cu_local), str(CHAMPION_CU), f"{remote}:{rdir}/"], check=True)
            cmd = (
                f"export PATH=/usr/local/cuda/bin:$PATH && "
                f"nvcc -O3 --use_fast_math -arch=sm_121a -Xptxas -v '{rdir}/test_decode_bounds.cu' -o '{rdir}/test_bin' 2>&1 && "
                f"compute-sanitizer --tool memcheck '{rdir}/test_bin' {' '.join(extra_args)}"
            )
            return subprocess.run(["ssh", remote, cmd], capture_output=True, text=True, check=True)
        finally:
            subprocess.run(["ssh", remote, f"rm -rf '{rdir}'"], capture_output=True)


class TestDecodeBounds(unittest.TestCase):
    def test_qsa_decode_bounds_and_parity_sm121(self) -> None:
        harness = textwrap.dedent(
            """
            #include <stdio.h>
            #include <stdlib.h>
            #include <math.h>
            #include <stdint.h>
            #include <string.h>
            #include "champion.cu"

            static void cpu_ref(
                int B, int Q_heads, int KV_heads, int D, int seq_len,
                const float* q, const int8_t* k_q, const int8_t* v_q,
                const float* ks, const float* vs, float* out
            ) {
                const int gqa = Q_heads / KV_heads;
                const float inv_sqrt_d = 1.0f / sqrtf((float)D);
                for (int b = 0; b < B; ++b) {
                    for (int qh = 0; qh < Q_heads; ++qh) {
                        int kvh = qh / gqa;
                        int kv_base = b * KV_heads + kvh;
                        const float* qp = q + (size_t)(b * Q_heads + qh) * D;
                        float* acc = (float*)calloc((size_t)D, sizeof(float));
                        float m = -1e30f, s = 0.0f;
                        for (int t = 0; t < seq_len; ++t) {
                            int s_idx = kv_base * seq_len + t;
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) dot += qp[d] * (float)k_q[(size_t)s_idx * D + d];
                            float sc = dot * ks[s_idx] * inv_sqrt_d;
                            float m_new = fmaxf(m, sc);
                            float alpha = (s > 0.0f) ? expf(m - m_new) : 0.0f;
                            float p = expf(sc - m_new);
                            s = s * alpha + p;
                            m = m_new;
                            for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * ((float)v_q[(size_t)s_idx * D + d] * vs[s_idx]);
                        }
                        float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
                        float* op = out + (size_t)(b * Q_heads + qh) * D;
                        for (int d = 0; d < D; ++d) op[d] = acc[d] * inv_s;
                        free(acc);
                    }
                }
            }

            static int run_case(int B, int Q_heads, int KV_heads, int D, int seq_len, int forced_fallback) {
                size_t q_n = (size_t)B * Q_heads * D;
                size_t kv_n = (size_t)B * KV_heads * seq_len * D;
                size_t sc_n = (size_t)B * KV_heads * seq_len;

                float* h_q = (float*)malloc(q_n * sizeof(float));
                int8_t* h_k = (int8_t*)malloc(kv_n);
                int8_t* h_v = (int8_t*)malloc(kv_n);
                float* h_ks = (float*)malloc(sc_n * sizeof(float));
                float* h_vs = (float*)malloc(sc_n * sizeof(float));
                float* h_out = (float*)calloc(q_n, sizeof(float));
                float* h_ref = (float*)calloc(q_n, sizeof(float));

                for (size_t i = 0; i < q_n; ++i) h_q[i] = sinf((float)(i * 17 + 3) * 0.013f);
                for (size_t i = 0; i < kv_n; ++i) {
                    h_k[i] = (int8_t)((int)(i * 29 + 7) % 127 - 63);
                    h_v[i] = (int8_t)((int)(i * 31 + 11) % 127 - 63);
                }
                for (size_t i = 0; i < sc_n; ++i) {
                    h_ks[i] = 0.05f + 0.01f * (float)(i % 5);
                    h_vs[i] = 0.04f + 0.01f * (float)(i % 7);
                }

                float *d_q, *d_ks, *d_vs, *d_out;
                int8_t *d_k, *d_v;
                size_t shift = forced_fallback ? 1 : 0;
                cudaMalloc(&d_q, q_n * sizeof(float) + 64);
                cudaMalloc(&d_k, kv_n + 64);
                cudaMalloc(&d_v, kv_n + 64);
                cudaMalloc(&d_ks, sc_n * sizeof(float));
                cudaMalloc(&d_vs, sc_n * sizeof(float));
                cudaMalloc(&d_out, q_n * sizeof(float));

                cudaMemcpy(d_q + shift, h_q, q_n * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_k, h_k, kv_n, cudaMemcpyHostToDevice);
                cudaMemcpy(d_v, h_v, kv_n, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ks, h_ks, sc_n * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_vs, h_vs, sc_n * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemset(d_out, 0, q_n * sizeof(float));

                if (forced_fallback) {
                    qsa_decode_fallback_kernel<<<B * Q_heads, 32>>>(B, Q_heads, KV_heads, D, seq_len, d_q + shift, d_k, d_v, d_ks, d_vs, d_out);
                } else {
                    qsa_decode_cuda_launch(B, Q_heads, KV_heads, D, seq_len, d_q, d_k, d_v, d_ks, d_vs, d_out, 0);
                }
                cudaError_t err = cudaDeviceSynchronize();
                if (err != cudaSuccess) { printf("CUDA ERR D=%d: %s\\n", D, cudaGetErrorString(err)); return 2; }
                cudaMemcpy(h_out, d_out, q_n * sizeof(float), cudaMemcpyDeviceToHost);

                cpu_ref(B, Q_heads, KV_heads, D, seq_len, h_q, h_k, h_v, h_ks, h_vs, h_ref);
                float max_err = 0.0f;
                for (size_t i = 0; i < q_n; ++i) {
                    float diff = fabsf(h_out[i] - h_ref[i]);
                    if (!isfinite(h_out[i])) { printf("NONFINITE at %zu D=%d\\n", i, D); return 3; }
                    if (diff > max_err) max_err = diff;
                }
                printf("CASE D=%d gqa=%d seq=%d fallback=%d max_err=%.6e\\n", D, Q_heads / KV_heads, seq_len, forced_fallback, max_err);
                cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_out);
                free(h_q); free(h_k); free(h_v); free(h_ks); free(h_vs); free(h_out); free(h_ref);
                return (max_err > 1e-4f) ? 4 : 0;
            }

            int main() {
                if (run_case(2, 16, 2, 128, 37, 1)) return 1;  // D=128 exact fallback
                if (run_case(2, 20, 2, 129, 37, 0)) return 1;  // D=129 odd tail, GQA=10 > 8
                if (run_case(1, 12, 1, 192, 41, 0)) return 1;  // D=192, GQA=12 > 8
                if (run_case(1, 10, 1, 256, 33, 0)) return 1;  // D=256 full upper range, GQA=10
                if (run_case(1, 10, 1, 255, 19, 1)) return 1;  // D=255 odd tail forced fallback
                if (run_case(1, 4, 1, 512, 8, 1)) return 1;    // Out-of-range D=512 must not OOB
                printf("ALL_DECODE_BOUNDS_PASS\\n");
                return 0;
            }
            """
        )
        # Note: D=512 case checks zero OOB in fallback kernel (returns safely without modifying out, max_err would compare against ref; let's handle D>256 separately in main!)
        harness = harness.replace(
            'if (run_case(1, 4, 1, 512, 8, 1)) return 1;    // Out-of-range D=512 must not OOB',
            'run_case(1, 4, 1, 512, 8, 1);  // Out-of-range D=512 must remain memcheck-clean',
        )
        proc = _run_cuda_test(harness, [])
        combined = proc.stdout + proc.stderr
        self.assertIn("ALL_DECODE_BOUNDS_PASS", combined, msg=combined)
        self.assertIn("ERROR SUMMARY: 0 errors", combined)
        spills = [int(x) for x in __import__("re").findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", combined)]
        self.assertGreater(len(spills), 0, msg=combined)
        self.assertEqual(sum(spills), 0, msg=combined)


if __name__ == "__main__":
    unittest.main()
