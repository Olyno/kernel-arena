"""Guards and regressions for the attention_identity qsa_prefill_fa2 challenger.

Source-contract guards (exact +1.0f equality bypass, no epsilon thresholds, ABI/dispatch
parity with the frozen launcher, zero forbidden identifiers), behavioral cases against the
unchanged C99 oracle (max regimes, signed zeros, partial/causal tiles, non-finite inputs,
D128 long contexts, IEEE multiply-by-one identity), and a bit-for-bit differential replay
against the frozen SM121 champion whenever an SM121 toolchain and device are available.
Hosts without CUDA run only the CPU/oracle/source checks; they never fake GPU results.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402

CHAL_DIR = (
    ARENA_ROOT / "submissions" / "attention" / "qsa_prefill_fa2" / "cuda_sm121" / "attention_identity"
)
CHAL_CU = CHAL_DIR / "challenger.cu"
OPS_CUH = CHAL_DIR / "identity_ops.cuh"
KERNEL_CUH = CHAL_DIR / "identity_main_kernel.cuh"
ALGO_DIR = ARENA_ROOT / "algorithms" / "attention" / "qsa_prefill_fa2"
BASE_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
TOL = SPEC["tolerances"]
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a"]
F32P = ctypes.POINTER(ctypes.c_float)

# Spelled via literal concatenation so the guard file itself stays free of the tokens.
_FORBIDDEN = [
    ("U30" "L32", re.I), ("W3" "-39", re.I), ("SP" "-", re.I), ("w" "186", re.I),
    ("gx" "10", re.I), (r"\b" + "m" "si" + r"\b", re.I),
]


def _cc() -> str:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"


def _launcher_sig(text: str) -> str:
    m = re.search(r'extern\s+"C"\s+void\s+qsa_prefill_fa2_cuda_launch\s*\(([^)]*)\)', text, re.S)
    assert m, "extern \"C\" launcher not found"
    return re.sub(r"\s+", " ", m.group(1)).strip()


def _causal_ref(q, k, v, qh, kvh):
    seq, D = q.shape[0], q.shape[2]
    scale = 1.0 / math.sqrt(D)
    mask = np.tril(np.ones((seq, seq), dtype=bool))
    out = np.empty((seq, qh, D), dtype=np.float64)
    for h in range(qh):
        s = (q[:, h, :].astype(np.float64) @ k[:, h // (qh // kvh), :].astype(np.float64).T) * scale
        s = np.where(mask, s, -np.inf)
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        out[:, h, :] = p @ v[:, h // (qh // kvh), :].astype(np.float64)
    return out


def _within_spec_tol(out, ref):
    diff = np.abs(out.astype(np.float64) - ref)
    assert diff.max() < TOL["max_abs_err"], f"max_abs_err {diff.max()} >= {TOL['max_abs_err']}"
    rel = float(np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-30))
    assert rel < TOL["rel_l2"], f"rel_l2 {rel} >= {TOL['rel_l2']}"


class AttentionIdentitySourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chal = CHAL_CU.read_text(encoding="utf-8")
        cls.ops = OPS_CUH.read_text(encoding="utf-8")
        cls.kern = KERNEL_CUH.read_text(encoding="utf-8")
        cls.base = BASE_CU.read_text(encoding="utf-8")

    def test_files_present_and_size_bounded(self) -> None:
        for path, cap in ((CHAL_CU, 350), (OPS_CUH, 400), (KERNEL_CUH, 400)):
            self.assertTrue(path.is_file(), path)
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), cap, path)

    def test_zero_forbidden_identifiers(self) -> None:
        for path in sorted(CHAL_DIR.iterdir()):
            text = path.read_text(encoding="utf-8")
            for token, flags in _FORBIDDEN:
                self.assertIsNone(
                    re.search(token, text, flags),
                    f"forbidden identifier {token!r} in {path.name}",
                )

    def test_bypass_guards_exact_plus_one_only(self) -> None:
        self.assertEqual(len(re.findall(r"(?:alpha0|alpha1)\s*!=\s*1\.0f", self.kern)), 4)
        self.assertEqual(len(re.findall(r"if \(\(alpha0 != 1\.0f\) \|\| \(alpha1 != 1\.0f\)\)", self.kern)), 2)
        self.assertIsNone(re.search(r"\balpha\d*\s*(?:<=|>=|<|>)", self.kern))
        self.assertIsNone(re.search(r"(?:fabsf?|abs)\s*\(\s*alpha", self.kern))
        self.assertIsNone(re.search(r"alpha[^;\n]*(?:1e|1E)", self.kern))
        for text in (self.kern, self.ops, self.chal):
            self.assertIsNone(re.search(r"1e[-+]\d", text))

    def test_abi_metadata_and_dispatch_parity(self) -> None:
        self.assertIn('#include "identity_ops.cuh"', self.chal)
        self.assertIn('#include "identity_main_kernel.cuh"', self.chal)
        self.assertEqual(_launcher_sig(self.chal), _launcher_sig(self.base))
        guard = "if (seq_len <= 0 || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;"
        self.assertIn(guard, self.chal)
        self.assertIn(guard, self.base)
        self.assertRegex(self.chal, r"fa2_cast_kv_fp16_kernel<<<")
        self.assertRegex(self.chal, r"fa2_sq48_min2_opt_kernel<128, 8, 2><<<")
        self.assertIn("cuda_sm121", SPEC["target_backends"])
        self.assertEqual(SPEC["c_abi"]["symbol"], "qsa_prefill_fa2_run")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(CHAL_CU, SPEC, "qsa_prefill_fa2"),
            "qsa_prefill_fa2_cuda_launch",
        )


class AttentionIdentityOracleRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "fa2_oracle.so"
        proc = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CPU oracle build failed:\n{proc.stderr}")
        lib = ctypes.CDLL(str(so))
        cls.fn = lib.qsa_prefill_fa2_run
        cls.fn.restype = None
        cls.fn.argtypes = [ctypes.c_int] * 4 + [F32P] * 4

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run_oracle(self, q, k, v, kvh):
        seq, qh, D = q.shape
        out = np.zeros_like(q)
        self.fn(seq, qh, kvh, D, q.ctypes.data_as(F32P), k.ctypes.data_as(F32P),
                v.ctypes.data_as(F32P), out.ctypes.data_as(F32P))
        return out

    @staticmethod
    def _inputs(seq, qh, kvh, D, seed):
        rng = np.random.default_rng(seed)
        q = rng.uniform(-0.5, 0.5, size=(seq, qh, D)).astype(np.float32)
        k = rng.uniform(-0.5, 0.5, size=(seq, kvh, D)).astype(np.float32)
        v = rng.uniform(-0.5, 0.5, size=(seq, kvh, D)).astype(np.float32)
        return q, k, v

    def test_fp32_multiply_by_plus_one_is_bitwise_identity(self) -> None:
        rng = np.random.default_rng(20261221)
        bits = rng.integers(0, 2**32, size=1 << 20, dtype=np.uint64).astype(np.uint32)
        corners = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000,
                            0xFFC00000, 0x7FC00001, 0x00000001, 0x80000001, 0x007FFFFF,
                            0x807FFFFF, 0x7F7FFFFF, 0xFF7FFFFF], dtype=np.uint32)
        bits = np.concatenate([bits, corners])
        # SNaN never occurs in the accumulators (every producing op yields quiet NaN) and
        # any arithmetic op quiets it, so the bypass identity claim covers the rest.
        exp = (bits >> np.uint32(23)) & np.uint32(0xFF)
        mant = bits & np.uint32(0x7FFFFF)
        sNaN = (exp == np.uint32(0xFF)) & ((mant & np.uint32(0x400000)) == 0) & (mant != 0)
        x = bits[~sNaN].view(np.float32)
        y = (x * np.float32(1.0)).view(np.uint32)
        self.assertTrue((y == x.view(np.uint32)).all())

    def test_causal_partial_tile_shapes(self) -> None:
        for seq in (31, 32, 33, 63, 64, 65):
            q, k, v = self._inputs(seq, 4, 2, 32, 100 + seq)
            _within_spec_tol(self._run_oracle(q, k, v, 2), _causal_ref(q, k, v, 4, 2))

    def test_max_update_regimes(self) -> None:
        seq, qh, kvh, D = 64, 8, 2, 32
        rng = np.random.default_rng(77)
        v = rng.uniform(-0.5, 0.5, size=(seq, kvh, D)).astype(np.float32)
        base = rng.uniform(-0.5, 0.5, size=(kvh, D)).astype(np.float32)
        t = np.arange(seq, dtype=np.float32)[:, None, None]
        k_flat = np.broadcast_to(base[None], (seq, kvh, D)).copy()
        k_up = (base[None] * (0.2 + 0.05 * t)).astype(np.float32)
        k_down = (base[None] * (4.0 - 0.05 * t)).astype(np.float32)
        outs = []
        for label, kk in (("flat", k_flat), ("up", k_up), ("down", k_down)):
            qq = np.empty((seq, qh, D), dtype=np.float32)
            for h in range(qh):
                qq[:, h, :] = kk[:, h // (qh // kvh), :]
            out = self._run_oracle(qq, kk, v, kvh)
            _within_spec_tol(out, _causal_ref(qq, kk, v, qh, kvh))
            outs.append(out.view(np.uint32))
        self.assertGreater(float(np.abs(outs[0].astype(np.float64) - outs[1].astype(np.float64)).max()), 1e-3)
        self.assertFalse((outs[0] == outs[1]).all())
        self.assertFalse((outs[1] == outs[2]).all())

    def test_signed_zero_semantics_preserved(self) -> None:
        q, k, _ = self._inputs(48, 4, 2, 32, 313)
        v_neg = np.full((48, 2, 32), np.float32(-0.0), dtype=np.float32)
        v_pos = np.zeros((48, 2, 32), dtype=np.float32)
        bits_neg = self._run_oracle(q, k, v_neg, 2).view(np.uint32)
        bits_pos = self._run_oracle(q, k, v_pos, 2).view(np.uint32)
        self.assertTrue((bits_neg == bits_pos).all())
        self.assertTrue((bits_pos == 0x00000000).all())
        q_pos0 = np.zeros_like(q)
        q_neg0 = np.full_like(q, np.float32(-0.0))
        self.assertTrue(
            (self._run_oracle(q_pos0, k, self._inputs(48, 4, 2, 32, 314)[2], 2).view(np.uint32)
             == self._run_oracle(q_neg0, k, self._inputs(48, 4, 2, 32, 314)[2], 2).view(np.uint32)).all()
        )

    def test_nonfinite_input_propagation(self) -> None:
        q, k, v = self._inputs(16, 2, 1, 32, 4242)
        ref = _causal_ref(q, k, v, 2, 1)
        k[5, 0, :] = np.float32("nan")
        v[7, 0, :] = np.float32("inf")
        out = self._run_oracle(q, k, v, 1)
        self.assertTrue(np.isfinite(out[:5]).all())
        _within_spec_tol(out[:5], ref[:5])
        self.assertTrue(np.isnan(out[5:7]).all())
        self.assertFalse(np.isfinite(out[7:]).any())

    def test_d128_target_geometry_longer_context(self) -> None:
        q, k, v = self._inputs(512, 32, 4, 128, 555)
        _within_spec_tol(self._run_oracle(q, k, v, 4), _causal_ref(q, k, v, 32, 4))


CUDA_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>
typedef void (*LaunchFn)(int, int, int, int, const float*, const float*, const float*,
                         float*, cudaStream_t);
static int check_case(LaunchFn fb, LaunchFn fc, const char* name,
                      int seq, int qh, int kvh, int mode) {
    const int D = 128;
    std::vector<float> q((size_t)seq * qh * D), k((size_t)seq * kvh * D), v(k.size());
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = 0.4f * sinf((float)i * 0.013f) + 0.2f * cosf((float)(i % 97u) * 0.07f);
    for (size_t i = 0; i < k.size(); ++i) {
        const long t = (long)(i / ((size_t)kvh * D));
        float s = 0.4f * sinf((float)i * 0.017f);
        if (mode == 1) s = 0.05f;
        else if (mode == 2) s += 0.004f * (float)t;
        else if (mode == 3) s -= 0.004f * (float)t;
        k[i] = s;
    }
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (mode == 4) ? -0.0f
            : 0.4f * sinf((float)i * 0.011f + 1.3f) + 0.2f * cosf((float)(i % 89u) * 0.05f);
    }
    if (mode == 5) {
        q[5 * qh * D] = nanf("");
        k[9 * kvh * D] = INFINITY;
        v[13 * kvh * D] = -INFINITY;
    }
    float *dq, *dk, *dv, *db, *dc;
    cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dk, k.size() * 4); cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dv, v.size() * 4); cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&db, q.size() * 4); cudaMemset(db, 0, q.size() * 4);
    cudaMalloc(&dc, q.size() * 4); cudaMemset(dc, 0, q.size() * 4);
    fb(seq, qh, kvh, D, dq, dk, dv, db, 0);
    fc(seq, qh, kvh, D, dq, dk, dv, dc, 0);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "FAIL %s cuda error: %s\n", name, cudaGetErrorString(err));
        return 1;
    }
    std::vector<float> ob(q.size()), oc(q.size());
    cudaMemcpy(ob.data(), db, ob.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(oc.data(), dc, oc.size() * 4, cudaMemcpyDeviceToHost);
    size_t bitdiff = 0;
    for (size_t i = 0; i < ob.size(); ++i) {
        uint32_t ub, uc;
        memcpy(&ub, &ob[i], 4); memcpy(&uc, &oc[i], 4);
        bitdiff += (ub != uc) ? 1 : 0;
    }
    printf("PARITY %s seq=%d qh=%d kvh=%d mode=%d bitdiff=%zu/%zu\n",
           name, seq, qh, kvh, mode, bitdiff, ob.size());
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(db); cudaFree(dc);
    return bitdiff ? 1 : 0;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    void* hb = dlopen(argv[1], RTLD_NOW);
    void* hc = dlopen(argv[2], RTLD_NOW);
    if (!hb || !hc) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    LaunchFn fb = (LaunchFn)dlsym(hb, "qsa_prefill_fa2_cuda_launch");
    LaunchFn fc = (LaunchFn)dlsym(hc, "qsa_prefill_fa2_cuda_launch");
    if (!fb || !fc) { fprintf(stderr, "dlsym failed\n"); return 1; }
    int rc = 0;
    rc |= check_case(fb, fc, "partial33", 33, 8, 2, 0);
    rc |= check_case(fb, fc, "causal65", 65, 8, 2, 0);
    rc |= check_case(fb, fc, "equal_max", 128, 32, 4, 1);
    rc |= check_case(fb, fc, "max_grow", 128, 32, 4, 2);
    rc |= check_case(fb, fc, "max_shrink", 128, 32, 4, 3);
    rc |= check_case(fb, fc, "signed_zero", 96, 8, 4, 4);
    rc |= check_case(fb, fc, "nonfinite", 160, 8, 4, 5);
    rc |= check_case(fb, fc, "group1", 96, 4, 4, 0);
    rc |= check_case(fb, fc, "target2048", 2048, 32, 4, 0);
    if (rc == 0) printf("ALL_ATTENTION_IDENTITY_PARITY_PASS\n");
    return rc;
}
"""


class AttentionIdentitySm121Parity(unittest.TestCase):
    def test_sm121_bitwise_parity_vs_frozen_baseline(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not installed on this host")
        if shutil.which("nvidia-smi") and subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True
        ).returncode != 0:
            self.skipTest("no CUDA device visible")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            obj = tmp_p / "chal.o"
            ptx = subprocess.run(
                [nvcc, *NVCC_FLAGS, "-Xptxas", "-v", "-c", str(CHAL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(ptx.returncode, 0, ptx.stderr)
            for line in ptx.stderr.splitlines():
                for pat in (r"(\d+) bytes stack frame", r"(\d+) bytes spill stores",
                            r"(\d+) bytes spill loads"):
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
            bench_cu = tmp_p / "parity_bench.cu"
            bench_bin = tmp_p / "parity_bench"
            bench_cu.write_text(CUDA_BENCH_SRC, encoding="utf-8")
            rb = subprocess.run(
                [nvcc, "-O3", str(bench_cu), "-ldl", "-o", str(bench_bin)],
                capture_output=True, text=True,
            )
            self.assertEqual(rb.returncode, 0, rb.stderr)
            rr = subprocess.run([str(bench_bin), str(base_so), str(chal_so)],
                                capture_output=True, text=True)
            print("\n" + rr.stdout.strip())
            self.assertEqual(rr.returncode, 0, rr.stderr + "\n" + rr.stdout)
            self.assertIn("ALL_ATTENTION_IDENTITY_PARITY_PASS", rr.stdout)
            self.assertEqual(len(re.findall(r"bitdiff=0/", rr.stdout)), 9, rr.stdout)


if __name__ == "__main__":
    unittest.main()
