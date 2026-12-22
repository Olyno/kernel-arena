"""Parity and CUDA contract tests for compressed latent page-KV decode and certified selector."""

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
ALGO_DIR = ARENA_ROOT / "algorithms" / "attention" / "loom_aqua_kv"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"

sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402


def _decode_group16(nib: np.ndarray, scale: np.ndarray, zp: np.ndarray, D: int) -> np.ndarray:
    lo = (nib & 0x0F).astype(np.float64)
    hi = (nib >> 4).astype(np.float64)
    raw = np.empty(nib.shape[:-1] + (D,), dtype=np.float64)
    raw[..., 0::2] = lo
    raw[..., 1::2] = hi
    raw = raw.reshape(nib.shape[:-1] + (D // 16, 16))
    return ((raw - zp[..., None].astype(np.float64)) * scale[..., None].astype(np.float64)).reshape(
        nib.shape[:-1] + (D,)
    )


def _ref_decode(
    B: int, H_q: int, H_kv: int, D: int, P: int, page_size: int, K_sel: int,
    q: np.ndarray, k_nib: np.ndarray, k_sc: np.ndarray, k_zp: np.ndarray,
    v_nib: np.ndarray, v_sc: np.ndarray, v_zp: np.ndarray,
    res: np.ndarray | None, sel: np.ndarray,
) -> np.ndarray:
    kd = _decode_group16(k_nib.reshape(P, H_kv, page_size, D // 2),
                         k_sc.reshape(P, H_kv, page_size, D // 16),
                         k_zp.reshape(P, H_kv, page_size, D // 16), D)
    vd = _decode_group16(v_nib.reshape(P, H_kv, page_size, D // 2),
                         v_sc.reshape(P, H_kv, page_size, D // 16),
                         v_zp.reshape(P, H_kv, page_size, D // 16), D)
    if res is not None:
        r = res.reshape(P, H_kv, 1, D).astype(np.float64)
        kd = kd + r
        vd = vd + r
    out = np.zeros((B, H_q, D), dtype=np.float64)
    for b in range(B):
        pages = [int(p) for p in sel[b] if 0 <= int(p) < P]
        if not pages or page_size == 0:
            continue
        for h in range(H_q):
            kvh = (h * H_kv) // H_q
            ks = np.concatenate([kd[p, kvh] for p in pages], axis=0)
            vs = np.concatenate([vd[p, kvh] for p in pages], axis=0)
            scores = ks @ q[b, h].astype(np.float64)
            m = np.max(scores)
            ex = np.exp(scores - m)
            out[b, h] = (ex[:, None] * vs).sum(axis=0) / ex.sum()
    return out.astype(np.float32)


def _ref_select(
    B: int, H_q: int, H_kv: int, D: int, P: int, K_sel: int,
    q: np.ndarray, mean: np.ndarray, radius: np.ndarray,
) -> np.ndarray:
    out = np.full((B, K_sel), -1, dtype=np.int32)
    for b in range(B):
        scores = np.full((P,), -math.inf, dtype=np.float64)
        for p in range(P):
            best = -math.inf
            for g in range(H_kv):
                heads = [h for h in range(H_q) if (h * H_kv) // H_q == g]
                if not heads:
                    continue
                gdot = sum(float(np.dot(q[b, h].astype(np.float64), mean[p, g].astype(np.float64))) for h in heads)
                gsq = sum(float(np.dot(q[b, h].astype(np.float64), q[b, h].astype(np.float64))) for h in heads)
                cand = gdot + math.sqrt(gsq) * float(radius[p, g])
                if cand > best:
                    best = cand
            scores[p] = best
        order = sorted(range(P), key=lambda p: (-scores[p], p))
        for k in range(min(K_sel, P)):
            out[b, k] = order[k]
    return out


class LoomAquaKvMath(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        so = Path(cls._tmpdir.name) / "libloom.so"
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
        cls._lib.loom_aqua_kv_decode_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            fp, u8p, fp, fp, u8p, fp, fp, fp, i32p, fp,
        ]
        cls._lib.loom_aqua_kv_page_select_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            fp, fp, fp, i32p,
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _run_decode(self, B: int, H_q: int, H_kv: int, D: int, P: int, ps: int, K: int, use_res: bool, sel: np.ndarray) -> None:
        rng = np.random.default_rng(4312 + B + D + P)
        q = rng.uniform(-0.4, 0.4, size=(B, H_q, D)).astype(np.float32)
        k_nib = rng.integers(0, 256, size=(P * H_kv * ps * D // 2,), dtype=np.uint8)
        v_nib = rng.integers(0, 256, size=(P * H_kv * ps * D // 2,), dtype=np.uint8)
        k_sc = rng.uniform(0.004, 0.015, size=(P * H_kv * ps * D // 16,)).astype(np.float32)
        v_sc = rng.uniform(0.004, 0.015, size=(P * H_kv * ps * D // 16,)).astype(np.float32)
        k_zp = rng.uniform(0.0, 15.0, size=(P * H_kv * ps * D // 16,)).astype(np.float32)
        v_zp = rng.uniform(0.0, 15.0, size=(P * H_kv * ps * D // 16,)).astype(np.float32)
        res = rng.uniform(-0.1, 0.1, size=(P * H_kv * D,)).astype(np.float32) if use_res else None
        out = np.zeros((B, H_q, D), dtype=np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        self._lib.loom_aqua_kv_decode_run(
            B, H_q, H_kv, D, P, ps, K,
            q.ctypes.data_as(fp),
            k_nib.ctypes.data_as(u8p), k_sc.ctypes.data_as(fp), k_zp.ctypes.data_as(fp),
            v_nib.ctypes.data_as(u8p), v_sc.ctypes.data_as(fp), v_zp.ctypes.data_as(fp),
            res.ctypes.data_as(fp) if res is not None else fp(),
            sel.ctypes.data_as(i32p), out.ctypes.data_as(fp),
        )
        ref = _ref_decode(B, H_q, H_kv, D, P, ps, K, q, k_nib, k_sc, k_zp, v_nib, v_sc, v_zp, res, sel)
        err = float(np.max(np.abs(out - ref)))
        self.assertLess(err, 1e-5, f"decode err={err}")

    def test_decode_parity_with_and_without_residual(self) -> None:
        sel = np.array([[0, 3, 5], [7, -1, 2]], dtype=np.int32)
        self._run_decode(2, 8, 2, 64, 8, 4, 3, True, sel)
        self._run_decode(2, 8, 2, 128, 8, 4, 3, False, sel)
        self._run_decode(2, 8, 2, 64, 8, 4, 3, True, np.full((2, 3), -1, dtype=np.int32))

    def test_certified_select_ties_and_padding(self) -> None:
        B, H_q, H_kv, D, P, K = 2, 8, 2, 32, 4, 6
        rng = np.random.default_rng(7)
        q = rng.uniform(-0.5, 0.5, size=(B, H_q, D)).astype(np.float32)
        mean = np.zeros((P, H_kv, D), dtype=np.float32)
        radius = np.ones((P, H_kv), dtype=np.float32)
        out = np.zeros((B, K), dtype=np.int32)
        fp = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        self._lib.loom_aqua_kv_page_select_run(
            B, H_q, H_kv, D, P, K,
            q.ctypes.data_as(fp), mean.ctypes.data_as(fp), radius.ctypes.data_as(fp),
            out.ctypes.data_as(i32p),
        )
        ref = _ref_select(B, H_q, H_kv, D, P, K, q, mean, radius)
        self.assertTrue(np.array_equal(out, ref))
        self.assertEqual(list(out[0]), [0, 1, 2, 3, -1, -1])


class LoomAquaKvCudaContract(unittest.TestCase):
    def test_cuda_launch_symbols(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for sym in ("loom_aqua_kv_decode_cuda_launch", "loom_aqua_kv_page_select_cuda_launch"):
            self.assertRegex(txt, r'extern\s+"C"\s+void\s+' + sym + r"\s*\(")
        self.assertNotRegex(txt, r"atomicAdd|atomicExch|atomicCAS|atomicMin|atomicMax")

    def test_cuda_stub_syntax(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")
        stub = (
            "#pragma once\n#include <stdint.h>\n#include <math.h>\n#include <stddef.h>\n"
            "using cudaStream_t = void*; using cudaError_t = int;\n"
            "struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct _T { int x,y,z; }; inline _T threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1};\n"
            "#define __global__\n#define __device__\n#define __shared__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...) \n#define __restrict__\n"
            "inline float __shfl_xor_sync(unsigned, float v, unsigned) { return v; }\n"
            "inline void __syncthreads() {}\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "cuda_runtime.h").write_text(stub, encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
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
