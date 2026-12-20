"""Parity and CUDA contract tests for adaptive early-exit / layer-skip router gate."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parents[1]
ALGO_DIR = ARENA_ROOT / "algorithms" / "norms" / "adaptive_layer_gate"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"

sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402


class AdaptiveLayerGateMath(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    _lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "libalg.so"
        env = os.environ.copy()
        env["CCACHE_DISABLE"] = "1"
        proc = subprocess.run(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        cls._lib = ctypes.CDLL(str(so))
        fp = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        cls._lib.adaptive_layer_gate_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            fp, fp, fp, i32p, i32p, i32p, fp,
        ]
        cls._lib.adaptive_layer_scatter_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_float, i32p, fp, fp,
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _check_gate(self, B: int, H: int, K_cap: int, thresh: float, bias: float) -> None:
        rng = np.random.default_rng(4501 + B + H + K_cap)
        h = rng.uniform(-1.0, 1.0, size=(B, H)).astype(np.float32)
        w = rng.uniform(-0.1, 0.1, size=(H,)).astype(np.float32)
        conf = np.zeros((B,), dtype=np.float32)
        keep = np.zeros((B,), dtype=np.int32)
        idx = np.full((max(K_cap, 1),), -9, dtype=np.int32)
        cnt = np.zeros((1,), dtype=np.int32)
        act = np.zeros((max(K_cap, 1), H), dtype=np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        self._lib.adaptive_layer_gate_run(
            B, H, K_cap, thresh, bias,
            h.ctypes.data_as(fp), w.ctypes.data_as(fp),
            conf.ctypes.data_as(fp), keep.ctypes.data_as(i32p),
            idx.ctypes.data_as(i32p), cnt.ctypes.data_as(i32p),
            act.ctypes.data_as(fp),
        )
        logits = (h.astype(np.float64) @ w.astype(np.float64)) + bias
        ref_conf = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
        self.assertLess(float(np.max(np.abs(conf - ref_conf))), 1e-6)
        elig = [b for b in range(B) if float(conf[b]) < thresh]
        self.assertEqual(list(keep), [1 if b in elig else 0 for b in range(B)])
        chosen = sorted(sorted(elig, key=lambda b: (float(conf[b]), b))[:K_cap])
        self.assertEqual(int(cnt[0]), len(chosen))
        self.assertEqual(list(idx[: len(chosen)]), chosen)
        for k, b in enumerate(chosen):
            self.assertTrue(np.array_equal(act[k], h[b]))

    def test_gate_thresholds_and_capacity_cap(self) -> None:
        self._check_gate(16, 256, 8, 1.0, 0.0)   # all-keep capped
        self._check_gate(16, 256, 8, 0.0, 0.0)   # all-skip
        self._check_gate(16, 256, 6, 0.55, 0.1)  # mixed + cap

    def test_scatter_preserves_skipped_rows_bit_exact(self) -> None:
        rng = np.random.default_rng(77)
        B, H = 8, 128
        h = rng.uniform(-1.0, 1.0, size=(B, H)).astype(np.float32)
        orig = h.copy()
        idx = np.array([1, 4, 6], dtype=np.int32)
        sub = rng.uniform(-0.5, 0.5, size=(3, H)).astype(np.float32)
        alpha = np.float32(0.75)
        self._lib.adaptive_layer_scatter_run(
            3, H, float(alpha),
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        for b in range(B):
            if b in (1, 4, 6):
                k = [1, 4, 6].index(b)
                self.assertTrue(np.allclose(h[b], orig[b] + alpha * sub[k], atol=1e-6))
            else:
                self.assertTrue(np.array_equal(h[b], orig[b]))


class AdaptiveLayerGateCudaContract(unittest.TestCase):
    def test_cuda_launch_symbols_and_stub_syntax(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for sym in ("adaptive_layer_gate_cuda_launch", "adaptive_layer_scatter_cuda_launch"):
            self.assertRegex(txt, r'extern\s+"C"\s+void\s+' + sym + r"\s*\(")
        self.assertNotRegex(txt, r"atomicAdd|atomicExch|atomicCAS|atomicMin|atomicMax")
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "norms/adaptive_layer_gate")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "adaptive_layer_gate_cuda_launch",
        )
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")
        stub = (
            "#pragma once\n#include <stdint.h>\n#include <math.h>\n#include <stddef.h>\n"
            "using cudaStream_t = void*; using cudaError_t = int;\n"
            "struct _T { int x,y,z; }; inline _T threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1};\n"
            "#define __global__\n#define __device__\n#define __shared__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...) \n#define __restrict__\n"
            "inline unsigned long long __double_as_longlong(double v) { return (unsigned long long)(v==0); }\n"
            "inline double __longlong_as_double(unsigned long long b) { return (double)b; }\n"
            "inline unsigned long long __shfl_down_sync(unsigned, unsigned long long v, unsigned) { return v; }\n"
            "inline void __syncthreads() {}\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", txt)
            (tp / "champion_syntax.cpp").write_text(src, encoding="utf-8")
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tp), str(tp / "champion_syntax.cpp")],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_nvcc_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [nvcc, "-O3", "-arch=sm_121a", "-Xptxas", "-v", "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    stores = int(re.search(r"(\d+) bytes spill stores", line).group(1))
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
