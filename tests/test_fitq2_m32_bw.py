"""SM121a parity, hygiene, and rotating-buffer benchmark tests for M=32 fq3 FITQ 2.0."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
SUB_DIR = (
    ARENA_ROOT
    / "submissions"
    / "gemm"
    / "fitq_trellis_gemm"
    / "cuda_sm121"
    / "fitq2_m32_bw"
)
HDR_PATH = SUB_DIR / "fitq2_m32_bw.h"
SW_CUH_PATH = SUB_DIR / "fitq2_m32_swiglu.cuh"
TC_CUH_PATH = SUB_DIR / "fitq2_m32_tc.cuh"
CU_PATH = SUB_DIR / "challenger.cu"

_FORBIDDEN_RE = re.compile(
    r"\b("
    + "|".join(
        (
            "gem" + "ma",
            "qw" + "en",
            "deep" + "seek",
            "mis" + "tral",
            "lla" + "ma",
            "glim" + "mer",
            "clau" + "de",
            "dfl" + "ash",
            "m" + "si",
            "gx" + "10",
            r"ARENA_" + r"[A-Z0-9_]+01",
            r"SP-" + r"[0-9]+",
        )
    )
    + r")\b",
    re.IGNORECASE,
)

_UNIT_FQ3 = 0.14904826879501343
_SWIGLU_SHAPE = (19968, 6656)
_TC_SHAPES = (
    ("down", 6656, 19968, 4, 6, 1),
    ("proj_q", 4096, 6656, 2, 3, 1),
    ("proj_o", 6656, 4096, 2, 2, 0),
    ("proj_kv", 256, 6656, 4, 12, 0),
)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref.ravel()))
    return float(np.linalg.norm((got - ref).ravel()) / (denom + 1e-12))


def _load_libcudart() -> ctypes.CDLL:
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("libcudart not found")
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.cudaMemset.restype = ctypes.c_int
    lib.cudaMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.cudaMemcpy.restype = ctypes.c_int
    lib.cudaDeviceSynchronize.argtypes = []
    lib.cudaDeviceSynchronize.restype = ctypes.c_int
    return lib


def _dalloc(rt: ctypes.CDLL, nbytes: int) -> ctypes.c_void_p:
    ptr = ctypes.c_void_p()
    rc = rt.cudaMalloc(ctypes.byref(ptr), nbytes)
    assert rc == 0, f"cudaMalloc({nbytes}) failed: {rc}"
    return ptr


def _to_dev(rt: ctypes.CDLL, arr: np.ndarray) -> ctypes.c_void_p:
    ptr = _dalloc(rt, arr.nbytes)
    rc = rt.cudaMemcpy(ptr, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1)
    assert rc == 0, f"cudaMemcpy H2D failed: {rc}"
    return ptr


def _from_dev(rt: ctypes.CDLL, ptr: ctypes.c_void_p, shape: tuple[int, ...], dtype) -> np.ndarray:
    out = np.empty(shape, dtype=dtype)
    rc = rt.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p), ptr, out.nbytes, 2)
    assert rc == 0, f"cudaMemcpy D2H failed: {rc}"
    return out


class TestFitq2M32Bw(unittest.TestCase):
    def test_source_hygiene_and_loc(self) -> None:
        for path in (HDR_PATH, SW_CUH_PATH, TC_CUH_PATH, CU_PATH, Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertLessEqual(len(lines), 380, f"{path.name} exceeds 380 LoC: {len(lines)}")
            self.assertIsNone(_FORBIDDEN_RE.search(text), f"forbidden token in {path.name}")

    @unittest.skipUnless(shutil.which("nvcc") is not None, "nvcc unavailable locally")
    def test_sm121_strict_parity_and_bench(self) -> None:
        nvcc = shutil.which("nvcc")
        cuobjdump = shutil.which("cuobjdump")
        assert nvcc is not None
        with tempfile.TemporaryDirectory(prefix="fitq2_m32_") as tmp:
            so_path = Path(tmp) / "libfitq2_m32.so"
            cmd = [
                nvcc, "-O3", "-shared", "-arch=sm_121a",
                "-Xcompiler", "-fPIC,-Wall,-Wextra,-Werror",
                "-Xptxas", "-v,-warn-spills",
                str(CU_PATH), "-o", str(so_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
            ptxas = res.stdout + "\n" + res.stderr
            self.assertNotIn("warning:", ptxas.lower())
            self.assertEqual(len(re.findall(r"([1-9][0-9]*) bytes spill", ptxas)), 0, ptxas)
            self.assertEqual(len(re.findall(r"([1-9][0-9]*) bytes stack", ptxas)), 0, ptxas)
            if cuobjdump is not None:
                sass = subprocess.run(
                    [cuobjdump, "-sass", str(so_path)], capture_output=True, text=True, check=True
                ).stdout
                odd_ur = re.findall(r"desc\[UR(?:[13579]|[1-5][13579])\]", sass)
                print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={len(odd_ur)}")
                self.assertEqual(len(odd_ur), 0, f"ODD_UR_DESCRIPTOR_COUNT={len(odd_ur)}")
            for line in ptxas.splitlines():
                if "Function properties" in line or "Used " in line or "spill" in line:
                    print(line)

            lib = ctypes.CDLL(str(so_path))
            lib.fitq2_m32_swiglu_baseline_launch.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.fitq2_m32_swiglu_opt_launch.argtypes = lib.fitq2_m32_swiglu_baseline_launch.argtypes
            lib.fitq2_m32_tc_baseline_launch.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.fitq2_m32_tc_opt_launch.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.fitq2_m32_prep_x_rot_baseline_launch.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.fitq2_m32_prep_x_rot_opt_launch.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.fitq2_m32_bench_rotating_us.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
            ]
            lib.fitq2_m32_select_split_k.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.fitq2_m32_select_split_k.restype = ctypes.c_int

            self.assertEqual(lib.fitq2_m32_select_split_k(416, 312, 4, 48), 6)
            self.assertEqual(lib.fitq2_m32_select_split_k(256, 104, 4, 48), 3)
            self.assertEqual(lib.fitq2_m32_select_split_k(16, 104, 4, 48), 12)

            rt = _load_libcudart()
            rng = np.random.default_rng(4801)
            self._verify_parity(rt, lib, rng)
            self._run_bench(rt, lib)

    def _verify_parity(self, rt: ctypes.CDLL, lib: ctypes.CDLL, rng: np.random.Generator) -> None:
        # 1. Prep-x-rot parity (bit-exact across two repeated calls to verify counter reset).
        for m, k in ((24, 4096), (32, 6656), (32, 19968)):
            x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
            dx = _to_dev(rt, x)
            xh_b = _dalloc(rt, m * k * 2)
            xh_o = _dalloc(rt, m * k * 2)
            part = _dalloc(rt, m * 64 * 4)
            sx_b = _dalloc(rt, m * 4)
            sx_o = _dalloc(rt, m * 4)
            cnt = _dalloc(rt, m * 4)
            rt.cudaMemset(cnt, 0, m * 4)
            self.assertEqual(lib.fitq2_m32_prep_x_rot_baseline_launch(m, k, 128, None, None, dx, xh_b, part, sx_b, None), 0)
            for _ in range(2):
                self.assertEqual(lib.fitq2_m32_prep_x_rot_opt_launch(m, k, 128, None, None, dx, xh_o, part, cnt, sx_o, None), 0)
            rt.cudaDeviceSynchronize()
            sb = _from_dev(rt, sx_b, (m,), np.float32)
            so = _from_dev(rt, sx_o, (m,), np.float32)
            self.assertEqual(float(np.max(np.abs(sb - so))), 0.0)
            hb = _from_dev(rt, xh_b, (m, k), np.float16)
            ho = _from_dev(rt, xh_o, (m, k), np.float16)
            self.assertTrue(np.array_equal(hb.view(np.uint16), ho.view(np.uint16)))
            for p in (dx, xh_b, xh_o, part, sx_b, sx_o, cnt):
                rt.cudaFree(p)

        # 2. SwiGLU parity (DUAL_X=0/1, incl. partial M=24 & non-mul-64 N=208).
        for m, n, k, dx_flag in ((24, 208, 256, 1), (32, 512, 1024, 0), (32, 512, 1024, 1)):
            w_len = (k // 16) * (n // 16) * 24
            wg = rng.integers(0, 0x7FFFFFFF, size=(w_len,), dtype=np.uint32)
            wu = rng.integers(0, 0x7FFFFFFF, size=(w_len,), dtype=np.uint32)
            sr = rng.uniform(0.02, 0.25, size=(n,)).astype(np.float32)
            xg = rng.uniform(-0.5, 0.5, size=(m, k)).astype(np.float16)
            xu = rng.uniform(-0.5, 0.5, size=(m, k)).astype(np.float16)
            sxg = xg.astype(np.float32).sum(axis=1)
            sxu = xu.astype(np.float32).sum(axis=1)
            dwg, dwu, dsr = _to_dev(rt, wg), _to_dev(rt, wu), _to_dev(rt, sr)
            dxg, dxu = _to_dev(rt, xg), _to_dev(rt, xu)
            dsxg, dsxu = _to_dev(rt, sxg), _to_dev(rt, sxu)
            ob, oo = _dalloc(rt, m * n * 4), _dalloc(rt, m * n * 4)
            self.assertEqual(lib.fitq2_m32_swiglu_baseline_launch(m, n, k, _UNIT_FQ3, _UNIT_FQ3, dx_flag, dwg, dwu, dsr, dsr, dxg, dxu, dsxg, dsxu, ob, None), 0)
            self.assertEqual(lib.fitq2_m32_swiglu_opt_launch(m, n, k, _UNIT_FQ3, _UNIT_FQ3, dx_flag, dwg, dwu, dsr, dsr, dxg, dxu, dsxg, dsxu, oo, None), 0)
            rt.cudaDeviceSynchronize()
            rb = _from_dev(rt, ob, (m, n), np.float32)
            ro = _from_dev(rt, oo, (m, n), np.float32)
            err = _rel_l2(ro, rb)
            max_abs = float(np.max(np.abs(ro - rb)))
            print(f"PARITY SWIGLU M={m} N={n} K={k} DX={dx_flag}: rel_l2={err:.3e} max_abs={max_abs:.3e}")
            self.assertLess(err, 1e-4)
            for p in (dwg, dwu, dsr, dxg, dxu, dsxg, dsxu, ob, oo):
                rt.cudaFree(p)

        # 3. TC GEMM parity (atomicAdd and float4 reduce vs baseline, incl. K=19968-scale reduction!).
        for m, n, k, sk_b, sk_o, atom in ((24, 208, 384, 2, 3, 1), (32, 256, 6656, 4, 12, 0), (32, 512, 19968, 4, 6, 1)):
            w_len = (k // 16) * (n // 16) * 24
            w = rng.integers(0, 0x7FFFFFFF, size=(w_len,), dtype=np.uint32)
            sr = rng.uniform(0.02, 0.25, size=(n,)).astype(np.float32)
            xh = rng.uniform(-0.5, 0.5, size=(m, k)).astype(np.float16)
            sx = xh.astype(np.float32).sum(axis=1)
            dw, dsr, dxh, dsx = _to_dev(rt, w), _to_dev(rt, sr), _to_dev(rt, xh), _to_dev(rt, sx)
            dp = _dalloc(rt, max(sk_b, sk_o) * m * n * 4)
            ob, oo = _dalloc(rt, m * n * 4), _dalloc(rt, m * n * 4)
            self.assertEqual(lib.fitq2_m32_tc_baseline_launch(m, n, k, _UNIT_FQ3, sk_b, dw, dsr, dxh, dsx, dp, ob, None), 0)
            self.assertEqual(lib.fitq2_m32_tc_opt_launch(m, n, k, _UNIT_FQ3, sk_o, atom, dw, dsr, dxh, dsx, dp, oo, None), 0)
            rt.cudaDeviceSynchronize()
            rb = _from_dev(rt, ob, (m, n), np.float32)
            ro = _from_dev(rt, oo, (m, n), np.float32)
            err = _rel_l2(ro, rb)
            max_abs = float(np.max(np.abs(ro - rb)))
            print(f"PARITY TC M={m} N={n} K={k} sk={sk_o} atom={atom}: rel_l2={err:.3e} max_abs={max_abs:.3e}")
            self.assertLess(err, 2e-3)
            self.assertLess(max_abs, 0.05)
            for p in (dw, dsr, dxh, dsx, dp, ob, oo):
                rt.cudaFree(p)

    def _run_bench(self, rt: ctypes.CDLL, lib: ctypes.CDLL) -> None:
        m = 32
        sw_n, sw_k = _SWIGLU_SHAPE
        sw_words = 2 * (sw_n // 16) * (sw_k // 16) * 24
        u_off = ctypes.c_uint32(sw_words // 2)
        n_bufs = 4
        bufs = [_dalloc(rt, sw_words * 4) for _ in range(n_bufs)]
        for i, b in enumerate(bufs):
            rt.cudaMemset(b, 0x33 + i, sw_words * 4)
        ptr_arr = (ctypes.c_void_p * n_bufs)(*bufs)
        dsr = _dalloc(rt, sw_n * 4)
        dxg, dxu = _dalloc(rt, m * sw_n * 2), _dalloc(rt, m * sw_n * 2)
        dsx, dx32 = _dalloc(rt, m * 4), _dalloc(rt, m * sw_n * 4)
        dp, do = _dalloc(rt, 16 * m * sw_n * 4), _dalloc(rt, m * sw_n * 4)
        dcnt = _dalloc(rt, m * 4)
        for p, nb in ((dsr, sw_n * 4), (dxg, m * sw_n * 2), (dxu, m * sw_n * 2), (dsx, m * 4), (dx32, m * sw_n * 4), (dcnt, m * 4)):
            rt.cudaMemset(p, 0, nb)

        def _time(kind: int, n: int, k: int, sk: int, atom: int, dx: int, iters: int = 24) -> float:
            out_us = ctypes.c_float(0.0)
            rc = lib.fitq2_m32_bench_rotating_us(
                kind, m, n, k, sk, atom, dx, n_bufs, ptr_arr, ctypes.byref(u_off),
                dsr, dxg, dxu, dsx, dx32, dp, dcnt, do, 4, iters, ctypes.byref(out_us), None,
            )
            self.assertEqual(rc, 0)
            return float(out_us.value)

        sw_bytes = 2.0 * (sw_n // 16) * (sw_k // 16) * 96.0
        sw_b = _time(0, sw_n, sw_k, 1, 0, 1)
        sw_o = _time(1, sw_n, sw_k, 1, 0, 1)
        print(f"BENCH swiglu_dx1: base={sw_b:.2f}us ({sw_bytes/(sw_b*1e3):.1f}GB/s) opt={sw_o:.2f}us ({sw_bytes/(sw_o*1e3):.1f}GB/s) speedup={sw_b/sw_o:.3f}x")
        total_b = 52.0 * sw_b
        total_o = 52.0 * sw_o
        for name, n, k, sk_b, sk_o, atom in _TC_SHAPES:
            wb = float((n // 16) * (k // 16) * 96)
            ub = _time(2, n, k, sk_b, 0, 0)
            uo = _time(3, n, k, sk_o, atom, 0)
            mult = 104.0 if name in ("proj_q", "proj_kv") else 52.0
            total_b += mult * ub
            total_o += mult * uo
            print(f"BENCH {name:8s}: base={ub:.2f}us ({wb/(ub*1e3):.1f}GB/s) opt={uo:.2f}us ({wb/(uo*1e3):.1f}GB/s) speedup={ub/uo:.3f}x")

        for k, mult in ((6656, 312.0), (19968, 52.0), (4096, 52.0)):
            ub = _time(4, 0, k, 1, 0, 0, iters=40)
            uo = _time(5, 0, k, 1, 0, 0, iters=40)
            total_b += mult * ub
            total_o += mult * uo
            print(f"BENCH prep_{k:5d}: base={ub:.2f}us opt={uo:.2f}us speedup={ub/uo:.3f}x")

        total_bytes = 52.0 * (sw_bytes + 49.84e6 + 3.0 * 10.22e6 + 2.0 * 0.64e6)
        print(f"TOTAL 52L: base={total_b/1e3:.2f}ms ({total_bytes/(total_b*1e3):.1f}GB/s) opt={total_o/1e3:.2f}ms ({total_bytes/(total_o*1e3):.1f}GB/s) saved={(total_b-total_o)/1e3:.2f}ms/r")
        for p in (*bufs, dsr, dxg, dxu, dsx, dx32, dp, do, dcnt):
            rt.cudaFree(p)


if __name__ == "__main__":
    unittest.main()
