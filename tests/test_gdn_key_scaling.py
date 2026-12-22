"""Regression and parity suite for single-pass key-decay prefill recurrence."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
CHAL_DIR = (
    ARENA_ROOT
    / "submissions"
    / "recurrence"
    / "gdn_prefill_flashqla"
    / "cuda_sm121"
    / "gdn_key_scaling"
)
CHAL_CU = CHAL_DIR / "challenger.cu"
PREP_CUH = CHAL_DIR / "gdn_prep_keydecay.cuh"
PIPE_CUH = CHAL_DIR / "gdn_recur_pipe.cuh"
BASE_CU = (
    ARENA_ROOT
    / "algorithms"
    / "recurrence"
    / "gdn_prefill_flashqla"
    / "backends"
    / "cuda_sm121"
    / "champion.cu"
)
ORACLE_C = (
    ARENA_ROOT
    / "algorithms"
    / "recurrence"
    / "gdn_prefill_flashqla"
    / "backends"
    / "cpu"
    / "champion.c"
)
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a"]
F32P = ctypes.POINTER(ctypes.c_float)

CUDA_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>

typedef void (*LaunchFn)(int, int, int, const float*, const float*, const float*,
                         const float*, const float*, const float*, float*, cudaStream_t);

static float det_val(size_t i, float s, float bias) {
    return sinf((float)i * 0.017f + bias) * s + cosf((float)i * 0.011f - bias) * s * 0.5f;
}

static int check_case(LaunchFn f_base, LaunchFn f_chal, const char* name,
                      int seq, int H, int D, int decay_mode) {
    std::vector<float> s0((size_t)H * D * D, 0.0f);
    std::vector<float> q((size_t)seq * H * D), k(q.size()), v(q.size());
    std::vector<float> alpha((size_t)seq * H), beta((size_t)seq * H);
    std::vector<float> ob(q.size(), 0.0f), oc(q.size(), 0.0f);
    for (size_t i = 0; i < s0.size(); ++i) s0[i] = det_val(i, 0.02f, 0.3f);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = det_val(i, 0.12f, 0.0f);
        k[i] = det_val(i, 0.12f, 1.1f);
        v[i] = det_val(i, 0.12f, 2.2f);
    }
    for (size_t i = 0; i < alpha.size(); ++i) {
        if (decay_mode == 1) {
            alpha[i] = (i & 1u) ? 0.05f : 0.9999f;
        } else {
            alpha[i] = 0.85f + 0.14f * fabsf(sinf((float)i * 0.13f));
        }
        beta[i] = 0.15f + 0.25f * fabsf(cosf((float)i * 0.07f));
    }
    float *ds0, *dq, *dk, *dv, *da, *db, *dob, *doc;
    cudaMalloc(&ds0, s0.size() * 4); cudaMemcpy(ds0, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dk, k.size() * 4); cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dv, v.size() * 4); cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&da, alpha.size() * 4); cudaMemcpy(da, alpha.data(), alpha.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&db, beta.size() * 4); cudaMemcpy(db, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dob, ob.size() * 4); cudaMemset(dob, 0, ob.size() * 4);
    cudaMalloc(&doc, oc.size() * 4); cudaMemset(doc, 0, oc.size() * 4);
    f_base(seq, H, D, ds0, dq, dk, dv, da, db, dob, 0);
    f_chal(seq, H, D, ds0, dq, dk, dv, da, db, doc, 0);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "FAIL %s cuda error: %s\n", name, cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(ob.data(), dob, ob.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(oc.data(), doc, oc.size() * 4, cudaMemcpyDeviceToHost);
    size_t bitdiff = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < ob.size(); ++i) {
        uint32_t ub, uc;
        memcpy(&ub, &ob[i], 4);
        memcpy(&uc, &oc[i], 4);
        if (ub != uc) bitdiff++;
        max_abs = fmax(max_abs, fabs((double)ob[i] - (double)oc[i]));
    }
    cudaFree(ds0); cudaFree(dq); cudaFree(dk); cudaFree(dv);
    cudaFree(da); cudaFree(db); cudaFree(dob); cudaFree(doc);
    printf("PARITY %s seq=%d H=%d D=%d bitdiff=%zu/%zu max_abs=%.3e\n",
           name, seq, H, D, bitdiff, ob.size(), max_abs);
    return (bitdiff == 0) ? 0 : 1;
}

static void bench_interleaved(LaunchFn f_base, LaunchFn f_chal, int seq, int H, int D, int iters) {
    std::vector<float> s0((size_t)H * D * D, 0.0f);
    std::vector<float> q((size_t)seq * H * D, 0.05f), k(q.size(), 0.05f), v(q.size(), 0.05f);
    std::vector<float> alpha((size_t)seq * H, 0.92f), beta((size_t)seq * H, 0.25f);
    float *ds0, *dq, *dk, *dv, *da, *db, *do1, *do2;
    cudaMalloc(&ds0, s0.size() * 4); cudaMemcpy(ds0, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dk, k.size() * 4); cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dv, v.size() * 4); cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&da, alpha.size() * 4); cudaMemcpy(da, alpha.data(), alpha.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&db, beta.size() * 4); cudaMemcpy(db, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&do1, q.size() * 4); cudaMalloc(&do2, q.size() * 4);
    for (int i = 0; i < 4; ++i) {
        f_base(seq, H, D, ds0, dq, dk, dv, da, db, do1, 0);
        f_chal(seq, H, D, ds0, dq, dk, dv, da, db, do2, 0);
    }
    cudaDeviceSynchronize();
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    std::vector<float> tb, tc;
    tb.reserve(iters); tc.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        float ms = 0.0f;
        cudaEventRecord(t0); f_base(seq, H, D, ds0, dq, dk, dv, da, db, do1, 0); cudaEventRecord(t1);
        cudaEventSynchronize(t1); cudaEventElapsedTime(&ms, t0, t1); tb.push_back(ms * 1000.0f);
        cudaEventRecord(t0); f_chal(seq, H, D, ds0, dq, dk, dv, da, db, do2, 0); cudaEventRecord(t1);
        cudaEventSynchronize(t1); cudaEventElapsedTime(&ms, t0, t1); tc.push_back(ms * 1000.0f);
    }
    std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
    int p95 = (int)((iters - 1) * 0.95);
    float mb = tb[iters / 2], mc = tc[iters / 2];
    printf("BENCH seq=%d H=%d D=%d base_med=%.2f base_p95=%.2f chal_med=%.2f chal_p95=%.2f speedup=%.3fx\n",
           seq, H, D, mb, tb[p95], mc, tc[p95], mb / mc);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(ds0); cudaFree(dq); cudaFree(dk); cudaFree(dv);
    cudaFree(da); cudaFree(db); cudaFree(do1); cudaFree(do2);
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    void* hb = dlopen(argv[1], RTLD_NOW);
    void* hc = dlopen(argv[2], RTLD_NOW);
    if (!hb || !hc) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    LaunchFn fb = (LaunchFn)dlsym(hb, "gdn_prefill_flashqla_cuda_launch");
    LaunchFn fc = (LaunchFn)dlsym(hc, "gdn_prefill_flashqla_cuda_launch");
    if (!fb || !fc) { fprintf(stderr, "dlsym failed\n"); return 1; }
    int rc = 0;
    rc |= check_case(fb, fc, "partial", 37, 4, 128, 0);
    rc |= check_case(fb, fc, "extreme_decay", 96, 4, 128, 1);
    rc |= check_case(fb, fc, "target_1024", 1024, 16, 128, 0);
    rc |= check_case(fb, fc, "wide_2048", 2048, 32, 128, 0);
    rc |= check_case(fb, fc, "d32_fast", 64, 4, 32, 0);
    if (rc == 0) {
        bench_interleaved(fb, fc, 1024, 16, 128, 16);
        bench_interleaved(fb, fc, 2048, 32, 128, 16);
    }
    return rc;
}
"""


class GdnKeyScalingTest(unittest.TestCase):
    def test_source_contract_and_single_decay_write(self) -> None:
        chal = CHAL_CU.read_text(encoding="utf-8")
        prep = PREP_CUH.read_text(encoding="utf-8")
        pipe = PIPE_CUH.read_text(encoding="utf-8")
        self.assertRegex(chal, r'extern\s+"C"\s+void\s+gdn_prefill_flashqla_cuda_launch\s*\(')
        self.assertIn("fq_kd", prep)
        self.assertIn("__float2half_rn(fg_ex2(smem.s_cg[len] - smem.s_cg[r + 1]))", prep)
        self.assertIn("fq_kd", pipe)
        self.assertNotIn("s_cg[len] - smem.s_cg[", pipe)

    def test_cpu_oracle_compiles_clean(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        self.assertIsNotNone(cc)
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "oracle.so"
            proc = subprocess.run(
                [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                 str(ORACLE_C), "-lm", "-o", str(so)],
                capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lib = ctypes.CDLL(str(so))
            fn = lib.gdn_prefill_flashqla_run
            fn.argtypes = [ctypes.c_int] * 3 + [F32P] * 7
            seq, H, D = 5, 2, 4
            s0 = np.zeros((H, D, D), dtype=np.float32)
            rng = np.random.default_rng(7)
            q = rng.standard_normal((seq, H, D)).astype(np.float32) * 0.2
            k = rng.standard_normal((seq, H, D)).astype(np.float32) * 0.2
            v = rng.standard_normal((seq, H, D)).astype(np.float32) * 0.2
            a = np.full((seq, H), 0.9, dtype=np.float32)
            b = np.full((seq, H), 0.3, dtype=np.float32)
            out = np.zeros_like(q)
            fn(seq, H, D, s0.ctypes.data_as(F32P), q.ctypes.data_as(F32P),
               k.ctypes.data_as(F32P), v.ctypes.data_as(F32P), a.ctypes.data_as(F32P),
               b.ctypes.data_as(F32P), out.ctypes.data_as(F32P))
            self.assertTrue(np.isfinite(out).all())

    def test_sm121a_spills_bit_exact_and_speed(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            if os.environ.get("ARENA_STRICT_PTX") == "1":
                self.fail("ARENA_STRICT_PTX=1 requires nvcc for sm_121a verification")
            self.skipTest("nvcc not installed on this host")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            obj = tmp_p / "chal.o"
            ptx = subprocess.run(
                [nvcc, *NVCC_FLAGS, "-Xptxas", "-v", "-c", str(CHAL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(ptx.returncode, 0, ptx.stderr)
            for line in ptx.stderr.splitlines():
                if "spill stores" in line or "spill loads" in line or "stack frame" in line:
                    for pat in (r"(\d+) bytes stack frame", r"(\d+) bytes spill stores", r"(\d+) bytes spill loads"):
                        m = re.search(pat, line)
                        if m:
                            self.assertEqual(int(m.group(1)), 0, f"spills detected: {line}")
            base_so = tmp_p / "libbase.so"
            chal_so = tmp_p / "libchal.so"
            for src, so in ((BASE_CU, base_so), (CHAL_CU, chal_so)):
                r = subprocess.run(
                    [nvcc, *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
            bench_cu = tmp_p / "bench.cu"
            bench_bin = tmp_p / "bench"
            bench_cu.write_text(CUDA_BENCH_SRC, encoding="utf-8")
            rb = subprocess.run(
                [nvcc, "-O3", str(bench_cu), "-ldl", "-o", str(bench_bin)],
                capture_output=True, text=True,
            )
            self.assertEqual(rb.returncode, 0, rb.stderr)
            rr = subprocess.run(
                [str(bench_bin), str(base_so), str(chal_so)],
                capture_output=True, text=True,
            )
            print("\n" + rr.stdout.strip())
            self.assertEqual(rr.returncode, 0, rr.stderr + "\n" + rr.stdout)
            ratios = [float(x) for x in re.findall(r"speedup=([0-9.]+)x", rr.stdout)]
            self.assertEqual(len(ratios), 2, rr.stdout)
            for r in ratios:
                self.assertGreaterEqual(r, 0.95, f"regression detected:\n{rr.stdout}")


if __name__ == "__main__":
    unittest.main()
