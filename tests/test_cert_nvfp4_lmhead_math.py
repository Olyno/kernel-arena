"""Exact top-K certification, softcap parity, and CUDA contract tests for cert_nvfp4_lmhead."""

from __future__ import annotations

import ctypes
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

ARENA_ROOT = Path(__file__).resolve().parents[1]
ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "cert_nvfp4_lmhead"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"

sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402


def _e2m1_lut() -> np.ndarray:
    m = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    return np.concatenate([m, -m])


def _e4m3_lut() -> np.ndarray:
    out = np.zeros(256, dtype=np.float64)
    for c in range(256):
        e = (c >> 3) & 0xF
        m = c & 0x7
        sgn = -1.0 if (c & 0x80) else 1.0
        if e == 15 and m == 7:
            out[c] = math.nan
        elif e == 0:
            out[c] = sgn * m * (2.0 ** -9)
        else:
            out[c] = sgn * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return out


_E2 = _e2m1_lut()
_E4 = _e4m3_lut()


def _decode_w(wp: np.ndarray, ws: np.ndarray, V: int, K: int, gs: int, s2: float) -> np.ndarray:
    b = wp.reshape(V, K // 2)
    w = np.empty((V, K), dtype=np.float64)
    w[:, 0::2] = _E2[b & 0x0F]
    w[:, 1::2] = _E2[b >> 4]
    sc = _E4[ws.reshape(V, K // gs)] * float(s2)
    return (w.reshape(V, K // gs, gs) * sc[:, :, None]).reshape(V, K)


class CertNvfp4LmheadMath(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    _lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "libclm.so"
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
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        cls._lib.cert_nvfp4_lmhead_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, fp, u8p, u8p, fp, i32p, fp,
        ]
        cls._lib.softcap_mul_tanh_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, fp,
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_certified_screening_exact_topk(self) -> None:
        rng = np.random.default_rng(4601)
        B, V, K, gs, topk = 3, 256, 128, 16, 16
        s2 = np.float32(0.03125)
        for softcap in (0.0, 30.0):
            x = rng.uniform(-0.5, 0.5, size=(B, K)).astype(np.float32)
            wp = rng.integers(0, 256, size=(V * K // 2,), dtype=np.uint8)
            ws = rng.integers(8, 96, size=(V * K // gs,), dtype=np.uint8)
            w_f64 = _decode_w(wp, ws, V, K, gs, float(s2))
            row_l2 = (np.linalg.norm(w_f64, axis=1) * 1.001 + 1e-4).astype(np.float32)
            logits = x.astype(np.float64) @ w_f64.T
            if softcap > 0.0:
                logits = softcap * np.tanh(logits / softcap)
            ids_s = np.zeros((B, topk), dtype=np.int32)
            vals_s = np.zeros((B, topk), dtype=np.float32)
            ids_u = np.zeros((B, topk), dtype=np.int32)
            vals_u = np.zeros((B, topk), dtype=np.float32)
            fp = ctypes.POINTER(ctypes.c_float)
            u8p = ctypes.POINTER(ctypes.c_uint8)
            i32p = ctypes.POINTER(ctypes.c_int32)
            self._lib.cert_nvfp4_lmhead_run(
                B, V, K, gs, topk, float(s2), softcap,
                x.ctypes.data_as(fp), wp.ctypes.data_as(u8p), ws.ctypes.data_as(u8p),
                row_l2.ctypes.data_as(fp), ids_s.ctypes.data_as(i32p), vals_s.ctypes.data_as(fp),
            )
            self._lib.cert_nvfp4_lmhead_run(
                B, V, K, gs, topk, float(s2), softcap,
                x.ctypes.data_as(fp), wp.ctypes.data_as(u8p), ws.ctypes.data_as(u8p),
                fp(), ids_u.ctypes.data_as(i32p), vals_u.ctypes.data_as(fp),
            )
            self.assertTrue(np.array_equal(ids_s, ids_u))
            self.assertTrue(np.array_equal(vals_s, vals_u))
            for b in range(B):
                order = sorted(range(V), key=lambda v: (-float(logits[b, v]), v))[:topk]
                self.assertEqual(int(ids_s[b, 0]), order[0])
                self.assertEqual(list(ids_s[b]), order)

    def test_softcap_mul_tanh_parity(self) -> None:
        rng = np.random.default_rng(77)
        x = rng.uniform(-50.0, 50.0, size=(4, 512)).astype(np.float32)
        got = x.copy()
        self._lib.softcap_mul_tanh_run(4, 512, 0.5, 30.0, got.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        want = (30.0 * np.tanh((x.astype(np.float64) * 0.5) / 30.0)).astype(np.float32)
        self.assertLess(float(np.max(np.abs(got - want))), 1e-5)


class CertNvfp4LmheadCudaContract(unittest.TestCase):
    def test_cuda_launch_symbols_and_stub_syntax(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for sym in ("cert_nvfp4_lmhead_cuda_launch", "softcap_mul_tanh_cuda_launch"):
            self.assertRegex(txt, r'extern\s+"C"\s+void\s+' + sym + r"\s*\(")
        self.assertNotRegex(txt, r"atomicAdd|atomicExch|atomicCAS|atomicMin|atomicMax")
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/cert_nvfp4_lmhead")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "cert_nvfp4_lmhead_cuda_launch",
        )
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")
        stub = (
            "#pragma once\n#include <stdint.h>\n#include <math.h>\n#include <stddef.h>\n#include <stdlib.h>\n"
            "using cudaStream_t = void*; using cudaError_t = int;\n"
            "constexpr cudaError_t cudaSuccess = 0;\n"
            "struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct _T { int x,y,z; }; inline _T threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};\n"
            "#define __global__\n#define __device__\n#define __shared__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...) \n#define __restrict__\n"
            "inline float __uint_as_float(uint32_t u) { float f=0; __builtin_memcpy(&f,&u,4); return f; }\n"
            "inline float __shfl_xor_sync(unsigned, float v, unsigned) { return v; }\n"
            "inline unsigned __syncwarp(unsigned mask = 0xffffffffu) { return mask; }\n"
            "inline void __syncthreads() {}\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline cudaError_t cudaMalloc(T** p, size_t s) { *p = static_cast<T*>(calloc(1, s)); return cudaSuccess; }\n"
            "inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }\n"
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
