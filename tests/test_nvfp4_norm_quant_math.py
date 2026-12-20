"""Bit-exact FP64-reference parity and CUDA contract checks for fused RMSNorm + NVFP4 quant."""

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
ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "nvfp4_gemm"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
HELPER_CUH = ALGO_DIR / "backends" / "cuda_sm121" / "nvfp4_rmsnorm_fp4.cuh"

sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402


def _e4m3_mag(c: int) -> float:
    if c < 8:
        return c * 0.001953125
    eb = c >> 3
    m = float(8 + (c & 7))
    return m * float(1 << (eb - 10)) if eb >= 10 else m / float(1 << (10 - eb))


_E4M3_MAGS = [_e4m3_mag(c) for c in range(127)]


def _f64_to_e4m3(v: float) -> int:
    best = 0
    best_d = -1.0
    for c in range(127):
        d = abs(v - _E4M3_MAGS[c])
        if best_d < 0.0 or d < best_d or (d == best_d and (best & 1) != 0):
            best_d = d
            best = c
    return best


def _e2m1_mag(a: float) -> int:
    if a <= 0.25:
        return 0
    if a < 0.75:
        return 1
    if a <= 1.25:
        return 2
    if a < 1.75:
        return 3
    if a <= 2.5:
        return 4
    if a < 3.5:
        return 5
    if a <= 5.0:
        return 6
    return 7


def _ref_rmsnorm_nvfp4(
    x: np.ndarray, weight: np.ndarray | None, eps: float, unit_offset: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m_rows, k_cols = x.shape
    groups = k_cols // 16
    packed = np.zeros((m_rows, k_cols // 2), dtype=np.uint8)
    scales = np.zeros((m_rows, groups), dtype=np.uint8)
    scale2 = np.zeros((m_rows,), dtype=np.float32)

    for m in range(m_rows):
        xr = x[m].astype(np.float64)
        ssq = float(np.sum(xr * xr))
        denom = ssq / float(k_cols) + float(np.float32(eps))
        inv = 1.0 / math.sqrt(denom) if denom > 0.0 else 0.0
        if weight is None:
            wv = np.ones(k_cols, dtype=np.float64)
        else:
            wv = weight.astype(np.float64)
            if unit_offset != 0:
                wv = 1.0 + wv
        normed = xr * inv * wv
        gmax = np.max(np.abs(normed.reshape(groups, 16)), axis=1)
        row_amax = float(np.max(gmax))
        s2d = max(row_amax / 2688.0, 1e-12)
        scale2[m] = np.float32(s2d)
        for g in range(groups):
            v = min(max(float(gmax[g]) / (6.0 * s2d), 0.001953125), 448.0)
            sc = _f64_to_e4m3(v)
            scales[m, g] = sc
            u = _E4M3_MAGS[sc] * s2d
            for p in range(8):
                i0 = g * 16 + 2 * p
                q0 = min(max(float(normed[i0]) / u, -6.0), 6.0)
                q1 = min(max(float(normed[i0 + 1]) / u, -6.0), 6.0)
                n0 = _e2m1_mag(abs(q0)) | (8 if q0 < 0.0 else 0)
                n1 = _e2m1_mag(abs(q1)) | (8 if q1 < 0.0 else 0)
                packed[m, g * 8 + p] = n0 | (n1 << 4)
    return packed, scales, scale2


class Nvfp4NormQuantMath(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        so_path = Path(cls._tmpdir.name) / "libnvfp4_norm.so"
        env = os.environ.copy()
        env["CCACHE_DISABLE"] = "1"
        proc = subprocess.run(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(so_path)],
            capture_output=True, text=True, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CPU oracle compile failed:\n{proc.stderr}")
        cls._lib = ctypes.CDLL(str(so_path))
        fp = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        cls._lib.rmsnorm_nvfp4_quant_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            fp, fp, u8p, u8p, fp,
        ]
        cls._lib.rmsnorm_nvfp4_quant_run.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _check_case(
        self, m_rows: int, k_cols: int, unit_offset: int, with_weight: bool, zeros: bool = False
    ) -> None:
        rng = np.random.default_rng(17 + m_rows * 31 + k_cols * 7 + unit_offset * 3)
        if zeros:
            x = np.zeros((m_rows, k_cols), dtype=np.float32)
        else:
            x = rng.uniform(-3.0, 3.0, size=(m_rows, k_cols)).astype(np.float32)
        w = rng.uniform(-1.5, 1.5, size=(k_cols,)).astype(np.float32) if with_weight else None
        eps = 1e-6
        pk_ref, sc_ref, s2_ref = _ref_rmsnorm_nvfp4(x, w, eps, unit_offset)
        pk_out = np.zeros_like(pk_ref)
        sc_out = np.zeros_like(sc_ref)
        s2_out = np.zeros_like(s2_ref)
        fp = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        self._lib.rmsnorm_nvfp4_quant_run(
            m_rows, k_cols, eps, unit_offset,
            x.ctypes.data_as(fp),
            w.ctypes.data_as(fp) if w is not None else fp(),
            pk_out.ctypes.data_as(u8p),
            sc_out.ctypes.data_as(u8p),
            s2_out.ctypes.data_as(fp),
        )
        self.assertTrue(np.array_equal(pk_out, pk_ref), f"packed mismatch ({m_rows},{k_cols})")
        self.assertTrue(np.array_equal(sc_out, sc_ref), f"scales mismatch ({m_rows},{k_cols})")
        self.assertTrue(np.array_equal(s2_out, s2_ref), f"scale2 mismatch ({m_rows},{k_cols})")

    def test_matches_fp64_reference_grid(self) -> None:
        for m_rows, k_cols in ((1, 16), (4, 64), (3, 512), (2, 4096)):
            for uo in (0, 1):
                for ww in (False, True):
                    with self.subTest(M=m_rows, K=k_cols, unit_offset=uo, weight=ww):
                        self._check_case(m_rows, k_cols, uo, ww)

    def test_all_zero_rows(self) -> None:
        self._check_case(3, 64, 0, True, zeros=True)
        self._check_case(2, 16, 1, False, zeros=True)


class Nvfp4NormQuantCudaContract(unittest.TestCase):
    def test_cuda_launch_symbols(self) -> None:
        cu_txt = KERNEL_CU.read_text(encoding="utf-8")
        cuh_txt = HELPER_CUH.read_text(encoding="utf-8")
        joined = cu_txt + "\n" + cuh_txt
        for sym in ("nvfp4_gemm_cuda_launch", "rmsnorm_nvfp4_quant_cuda_launch"):
            self.assertRegex(joined, r'extern\s+"C"\s+void\s+' + sym + r"\s*\(")
        self.assertNotRegex(cuh_txt, r"atomicAdd|atomicExch|atomicCAS|atomicMin|atomicMax")
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/nvfp4_gemm")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "nvfp4_gemm_cuda_launch",
        )

    def test_cuda_stub_syntax(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")
        stub = (
            "#pragma once\n#include <stdint.h>\n#include <math.h>\n#include <stddef.h>\n"
            "using cudaStream_t = void*; using cudaError_t = int; constexpr cudaError_t cudaSuccess = 0;\n"
            "inline cudaError_t cudaMalloc(void*, size_t) { return 0; }\n"
            "inline cudaError_t cudaFree(void*) { return 0; }\n"
            "inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }\n"
            "struct __half { uint16_t v; };\n"
            "struct __half2 { uint32_t v; };\n"
            "inline __half2 __floats2half2_rn(float, float) { return {0}; }\n"
            "struct uint4 { unsigned x,y,z,w; }; struct uint2 { unsigned x,y; };\n"
            "struct float2 { float x,y; }; struct float4 { float x,y,z,w; };\n"
            "inline uint2 make_uint2(unsigned x, unsigned y) { return {x,y}; }\n"
            "inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x,y,z,w}; }\n"
            "inline float2 make_float2(float x, float y) { return {x,y}; }\n"
            "inline float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }\n"
            "struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct _T { int x,y,z; }; inline _T threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};\n"
            "#define __global__\n#define __device__\n#define __shared__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...) \n#define __restrict__\n#define __align__(n) alignas(n)\n"
            "inline unsigned long long __double_as_longlong(double v) { return (unsigned long long)(v==0); }\n"
            "inline double __longlong_as_double(unsigned long long b) { return (double)b; }\n"
            "inline unsigned long long __shfl_down_sync(unsigned, unsigned long long v, unsigned) { return v; }\n"
            "inline float __shfl_down_sync(unsigned, float v, unsigned) { return v; }\n"
            "inline void __syncthreads() {}\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            (tp / "cuda_fp16.h").write_text("#pragma once\n", encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
            cuh = re.sub(r"<<<[^>]+>>>", "", HELPER_CUH.read_text(encoding="utf-8"))
            (tp / HELPER_CUH.name).write_text(cuh, encoding="utf-8")
            (tp / "champion_syntax.cpp").write_text(src, encoding="utf-8")
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tp), str(tp / "champion_syntax.cpp")],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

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
