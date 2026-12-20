"""Offline math and CUDA contract harness for dflash2_nvfp4_block trio."""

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

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

ORACLE_C = ARENA_ROOT / "algorithms" / "spec" / "dflash2_nvfp4_block" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "spec" / "dflash2_nvfp4_block" / "backends" / "cuda_sm121" / "champion.cu"
E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)
F32P = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)
I32P = ctypes.POINTER(ctypes.c_int32)


def _e4m3fn_decode(arr: np.ndarray) -> np.ndarray:
    u = arr.astype(np.uint32)
    sgn = np.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 15
    mant = u & 7
    out = np.empty_like(sgn, dtype=np.float64)
    sub = exp == 0
    nan = (exp == 15) & (mant == 7)
    nrm = (~sub) & (~nan)
    out[sub] = sgn[sub] * (mant[sub].astype(np.float64) * (2.0**-9))
    out[nrm] = sgn[nrm] * np.ldexp((8 + mant[nrm]).astype(np.float64), exp[nrm].astype(np.int32) - 10)
    out[nan] = np.nan
    return out


def _dequant_nvfp4(w_q: np.ndarray, w_scale: np.ndarray, K: int, gs: int, s2: float) -> np.ndarray:
    lo = E2M1[w_q & 15]
    hi = E2M1[w_q >> 4]
    w = np.empty((w_q.shape[0], K), dtype=np.float64)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    sc = _e4m3fn_decode(w_scale)
    cols = np.arange(K) // gs
    return w * sc[:, cols] * float(s2)


def _cc() -> str:
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


class DFlash2Nvfp4Math(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "df2_nvfp4.so"
        proc = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
        )
        if proc.returncode != 0:
            raise AssertionError(f"oracle compile failed:\n{proc.stderr}")
        cls.lib = ctypes.CDLL(str(so))
        cls.gemm = cls.lib.dflash2_nvfp4_block_gemm_run
        cls.gemm.argtypes = [ctypes.c_int] * 4 + [F32P, U8P, U8P, ctypes.c_float, F32P]
        cls.conv = cls.lib.dflash2_grouped_dyn_conv_run
        cls.conv.argtypes = [ctypes.c_int] * 4 + [F32P] * 5
        cls.head = cls.lib.dflash2_sparse_nvfp4_head_run
        cls.head.argtypes = [ctypes.c_int] * 4 + [U8P, U8P, ctypes.c_float, F32P, I32P, ctypes.c_float, F32P]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_block_gemm_batches_and_edge_scales(self) -> None:
        rng = np.random.default_rng(701)
        for B, N, K, gs in ((1, 32, 64, 16), (4, 64, 128, 16), (16, 24, 96, 16), (19, 16, 80, 16)):
            ng = (K + gs - 1) // gs
            x = rng.uniform(-0.5, 0.5, (B, K)).astype(np.float32)
            w_q = rng.integers(0, 256, (N, K // 2), dtype=np.uint8)
            w_sc = rng.integers(0, 127, (N, ng), dtype=np.uint8)
            w_sc[0, 0] = 0x00
            w_sc[0, 1] = 0x01
            w_sc[0, 2] = 0x7E
            s2 = np.float32(0.0005)
            out = np.zeros((B, N), dtype=np.float32)
            self.gemm(
                B, N, K, gs,
                x.ctypes.data_as(F32P), w_q.ctypes.data_as(U8P), w_sc.ctypes.data_as(U8P),
                ctypes.c_float(s2), out.ctypes.data_as(F32P),
            )
            w_ref = _dequant_nvfp4(w_q, w_sc, K, gs, float(s2))
            ref = x.astype(np.float64) @ w_ref.T
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

    def test_grouped_dyn_conv_with_and_without_history(self) -> None:
        rng = np.random.default_rng(702)
        for B, H, taps, gs, use_prev in ((16, 64, 2, 16, False), (5, 48, 3, 16, True)):
            ng = H // gs
            x = rng.standard_normal((B, H)).astype(np.float32)
            base_k = rng.standard_normal((taps, H)).astype(np.float32)
            dyn_w = rng.standard_normal((B, taps, ng)).astype(np.float32)
            prev = rng.standard_normal((taps - 1, H)).astype(np.float32) if use_prev else None
            out = np.zeros((B, H), dtype=np.float32)
            self.conv(
                B, H, taps, gs,
                x.ctypes.data_as(F32P), base_k.ctypes.data_as(F32P), dyn_w.ctypes.data_as(F32P),
                prev.ctypes.data_as(F32P) if prev is not None else None,
                out.ctypes.data_as(F32P),
            )
            ref = np.zeros((B, H), dtype=np.float64)
            for b in range(B):
                for h in range(H):
                    gc = h // gs
                    acc = 0.0
                    for t in range(taps):
                        bt = b - (taps - 1 - t)
                        if bt >= 0:
                            rv = float(x[bt, h])
                        elif prev is not None and t < taps - 1:
                            rv = float(prev[t, h])
                        else:
                            continue
                        acc += (float(base_k[t, h]) + float(dyn_w[b, t, gc])) * rv
                    ref[b, h] = acc
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

    def test_sparse_head_softcap_and_padding(self) -> None:
        rng = np.random.default_rng(703)
        V, H, gs, B, Kc = 128, 64, 16, 3, 6
        hq = rng.integers(0, 256, (V, H // 2), dtype=np.uint8)
        hsc = rng.integers(100, 126, (V, H // gs), dtype=np.uint8)
        x = rng.uniform(-0.8, 0.8, (B, H)).astype(np.float32)
        cids = rng.integers(0, V, (B, Kc), dtype=np.int32)
        cids[1, -1] = -1
        s2 = np.float32(0.01)
        w_ref = _dequant_nvfp4(hq, hsc, H, gs, float(s2))
        for cap in (0.0, 20.0):
            out = np.full((B, Kc), -99.0, dtype=np.float32)
            self.head(
                B, Kc, H, gs,
                hq.ctypes.data_as(U8P), hsc.ctypes.data_as(U8P), ctypes.c_float(s2),
                x.ctypes.data_as(F32P), cids.ctypes.data_as(I32P), ctypes.c_float(cap),
                out.ctypes.data_as(F32P),
            )
            ref = np.zeros((B, Kc), dtype=np.float64)
            for b in range(B):
                for c in range(Kc):
                    cid = int(cids[b, c])
                    if cid < 0:
                        ref[b, c] = 0.0
                    else:
                        v = float(x[b].astype(np.float64) @ w_ref[cid])
                        ref[b, c] = cap * np.tanh(v / cap) if cap > 0.0 else v
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


CUDA_STUB = (
    "#pragma once\n#include <stddef.h>\n#include <math.h>\n#include <stdint.h>\n"
    "typedef struct CUstream_st* cudaStream_t;\n"
    "struct float2 { float x, y; };\n"
    "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
    "struct uint3 { unsigned x, y, z; };\n"
    "extern uint3 blockIdx, threadIdx;\n"
    "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
    "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
    "#define __launch_bounds__(...)\n"
    "inline void __syncthreads() {}\n"
    "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
    "template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned) { return v; }\n"
)


class DFlash2Nvfp4CudaContract(unittest.TestCase):
    def test_cuda_syntax_and_symbols(self) -> None:
        src = KERNEL_CU.read_text(encoding="utf-8")
        for sym in (
            "dflash2_nvfp4_block_gemm_cuda_launch",
            "dflash2_grouped_dyn_conv_cuda_launch",
            "dflash2_sparse_nvfp4_head_cuda_launch",
        ):
            self.assertRegex(src, rf'extern\s+"C"\s+void\s+{sym}\s*\(')
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no g++ available")
        stripped = re.sub(r"<<<[^>]+>>>", "", src)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_runtime.h").write_text(CUDA_STUB, encoding="utf-8")
            cpp = Path(tmp) / "df2_syntax.cpp"
            cpp.write_text(stripped, encoding="utf-8")
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", tmp, str(cpp)],
                capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
