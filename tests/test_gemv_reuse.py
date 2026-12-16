"""SM121 bounds & bit-exact parity tests for bf16_gemv_gemm gemv_reuse challenger."""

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
CHAMPION_CU = ARENA_ROOT / "algorithms" / "gemm" / "bf16_gemv_gemm" / "backends" / "cuda_sm121" / "champion.cu"
CHALLENGER_CU = (
    ARENA_ROOT / "submissions" / "gemm" / "bf16_gemv_gemm" / "cuda_sm121" / "gemv_reuse" / "challenger.cu"
)


def _run_cuda_test(src: str) -> subprocess.CompletedProcess[str]:
    remote = os.environ.get("ARENA_GPU_HOST", "").strip()
    if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cu_path = td_path / "test_gemv_reuse.cu"
            (td_path / "champ.cu").write_text(
                CHAMPION_CU.read_text(encoding="utf-8").replace(
                    "bf16_gemv_gemm_cuda_launch", "bf16_gemv_gemm_champ_launch"
                ),
                encoding="utf-8",
            )
            (td_path / "chall.cu").write_text(
                CHALLENGER_CU.read_text(encoding="utf-8").replace(
                    "bf16_gemv_gemm_cuda_launch", "bf16_gemv_gemm_chall_launch"
                ),
                encoding="utf-8",
            )
            cu_path.write_text(src, encoding="utf-8")
            bin_path = td_path / "test_gemv_reuse"
            comp = subprocess.run(
                [
                    "nvcc",
                    "-O3",
                    "--use_fast_math",
                    "-arch=sm_121a",
                    "-Xptxas",
                    "-v",
                    str(cu_path),
                    str(td_path / "champ.cu"),
                    str(td_path / "chall.cu"),
                    "-o",
                    str(bin_path),
                ],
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
        td_path = Path(td)
        cu_local = td_path / "test_gemv_reuse.cu"
        champ_local = td_path / "champ.cu"
        chall_local = td_path / "chall.cu"
        cu_local.write_text(src, encoding="utf-8")
        champ_local.write_text(
            CHAMPION_CU.read_text(encoding="utf-8").replace(
                "bf16_gemv_gemm_cuda_launch", "bf16_gemv_gemm_champ_launch"
            ),
            encoding="utf-8",
        )
        chall_local.write_text(
            CHALLENGER_CU.read_text(encoding="utf-8").replace(
                "bf16_gemv_gemm_cuda_launch", "bf16_gemv_gemm_chall_launch"
            ),
            encoding="utf-8",
        )
        rdir = f"/tmp/arena_test_gemv_reuse_{os.getpid()}"
        subprocess.run(["ssh", remote, f"mkdir -p '{rdir}'"], check=True)
        try:
            subprocess.run(
                ["rsync", "-az", str(cu_local), str(champ_local), str(chall_local), f"{remote}:{rdir}/"],
                check=True,
            )
            cmd = (
                f"export PATH=/usr/local/cuda/bin:$PATH && "
                f"nvcc -O3 --use_fast_math -arch=sm_121a -Xptxas -v '{rdir}/test_gemv_reuse.cu' '{rdir}/champ.cu' '{rdir}/chall.cu' -o '{rdir}/test_bin' 2>&1 && "
                f"compute-sanitizer --tool memcheck '{rdir}/test_bin'"
            )
            res = subprocess.run(["ssh", remote, cmd], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Remote failed rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            return res
        finally:
            subprocess.run(["ssh", remote, f"rm -rf '{rdir}'"], capture_output=True)


class TestGemvReuse(unittest.TestCase):
    def test_four_row_gemv_reuse_bit_exact_and_memcheck_sm121(self) -> None:
        harness = textwrap.dedent(
            """
            #include <cuda_runtime.h>
            #include <math.h>
            #include <stdint.h>
            #include <stdio.h>
            #include <stdlib.h>
            #include <string.h>

            extern "C" void bf16_gemv_gemm_champ_launch(
                int M, int N, int K, const float* a, const float* w, float* out, cudaStream_t stream
            );
            extern "C" void bf16_gemv_gemm_chall_launch(
                int M, int N, int K, const float* a, const float* w, float* out, cudaStream_t stream
            );

            static float round_to_bf16_f32(float v) {
                uint32_t u = 0;
                memcpy(&u, &v, sizeof(u));
                const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
                u = (u + bias) & 0xFFFF0000u;
                float out = 0.0f;
                memcpy(&out, &u, sizeof(out));
                return out;
            }

            static void cpu_ref(int M, int N, int K, const float* a, const float* w, float* out) {
                for (int m = 0; m < M; ++m) {
                    const float* ar = a + (size_t)m * K;
                    for (int n = 0; n < N; ++n) {
                        const float* wr = w + (size_t)n * K;
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            acc += round_to_bf16_f32(ar[k]) * round_to_bf16_f32(wr[k]);
                        }
                        out[(size_t)m * N + n] = acc;
                    }
                }
            }

            int main() {
                struct Case { int M; int N; int K; };
                const Case cases[] = {
                    {1, 65, 128},
                    {3, 63, 256},
                    {4, 61, 128},
                    {4, 63, 512},
                    {4, 64, 128},
                    {4, 65, 512},
                    {4, 4096, 4096},
                    {5, 65, 256},
                    {16, 65, 128},
                };
                for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
                    const int M = cases[ci].M;
                    const int N = cases[ci].N;
                    const int K = cases[ci].K;
                    float* h_a = (float*)malloc((size_t)M * K * sizeof(float));
                    float* h_w = (float*)malloc((size_t)N * K * sizeof(float));
                    float* h_champ = (float*)malloc((size_t)M * N * sizeof(float));
                    float* h_chall = (float*)malloc((size_t)M * N * sizeof(float));
                    for (size_t i = 0; i < (size_t)M * K; ++i) {
                        h_a[i] = sinf((float)(i * 0.013f + ci)) * 0.5f;
                    }
                    for (size_t i = 0; i < (size_t)N * K; ++i) {
                        h_w[i] = cosf((float)(i * 0.007f + 1.0f)) * 0.5f;
                    }
                    float *d_a = nullptr, *d_w = nullptr, *d_champ = nullptr, *d_chall = nullptr;
                    cudaMalloc(&d_a, (size_t)M * K * sizeof(float));
                    cudaMalloc(&d_w, (size_t)N * K * sizeof(float));
                    cudaMalloc(&d_champ, (size_t)M * N * sizeof(float));
                    cudaMalloc(&d_chall, (size_t)M * N * sizeof(float));
                    cudaMemcpy(d_a, h_a, (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_w, h_w, (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice);
                    bf16_gemv_gemm_champ_launch(M, N, K, d_a, d_w, d_champ, 0);
                    bf16_gemv_gemm_chall_launch(M, N, K, d_a, d_w, d_chall, 0);
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_champ, d_champ, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_chall, d_chall, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost);

                    size_t bit_mismatches = 0;
                    for (size_t i = 0; i < (size_t)M * N; ++i) {
                        uint32_t u0 = 0, u1 = 0;
                        memcpy(&u0, &h_champ[i], sizeof(u0));
                        memcpy(&u1, &h_chall[i], sizeof(u1));
                        if (u0 != u1) {
                            ++bit_mismatches;
                            if (bit_mismatches <= 3) {
                                fprintf(stderr, "BIT_MISMATCH M=%d N=%d K=%d idx=%zu champ=%.8f chall=%.8f\\n",
                                        M, N, K, i, h_champ[i], h_chall[i]);
                            }
                        }
                    }
                    if (bit_mismatches > 0) return 2;

                    if (N <= 128 && K <= 512) {
                        float* h_ref = (float*)malloc((size_t)M * N * sizeof(float));
                        cpu_ref(M, N, K, h_a, h_w, h_ref);
                        double max_err = 0.0;
                        for (size_t i = 0; i < (size_t)M * N; ++i) {
                            double d = fabs((double)h_chall[i] - (double)h_ref[i]);
                            if (d > max_err) max_err = d;
                        }
                        free(h_ref);
                        if (max_err > 0.05) {
                            fprintf(stderr, "CPU_ERR_TOO_LARGE M=%d N=%d K=%d err=%g\\n", M, N, K, max_err);
                            return 3;
                        }
                    }

                    cudaFree(d_a);
                    cudaFree(d_w);
                    cudaFree(d_champ);
                    cudaFree(d_chall);
                    free(h_a);
                    free(h_w);
                    free(h_champ);
                    free(h_chall);
                }
                printf("ALL_GEMV_REUSE_PASS\\n");
                return 0;
            }
            """
        )
        res = _run_cuda_test(harness)
        self.assertIn("ALL_GEMV_REUSE_PASS", res.stdout)
        spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", res.stdout)]
        self.assertEqual(sum(spills), 0, f"PTX spills detected:\n{res.stdout}")
        self.assertIn("ERROR SUMMARY: 0 errors", res.stdout)


if __name__ == "__main__":
    unittest.main()
