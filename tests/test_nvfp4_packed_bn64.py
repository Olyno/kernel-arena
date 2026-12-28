"""SM121a parity, zero-stack/zero-spill, and boundary tests for packed_tc_bn64."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SUB_DIR = ROOT_DIR / "submissions" / "gemm" / "nvfp4_gemm" / "cuda_sm121" / "packed_tc_bn64"
HDR_PATH = SUB_DIR / "packed_tc_bn64.h"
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
            "ink" + "2",
            "m" + "si",
            "gx" + "10",
            r"n" + r"ie_",
            r"N" + r"IE_",
            r"SP-" + r"[0-9]+",
        )
    )
    + r")\b",
    re.IGNORECASE,
)

_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _e4m3_to_f32(codes: np.ndarray) -> np.ndarray:
    c = codes.astype(np.uint32)
    exp = (c >> 3) & 0xF
    man = c & 0x7
    sgn = np.where((c & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    sub = sgn * (man.astype(np.float32) / 512.0)
    norm = sgn * np.ldexp(1.0 + man.astype(np.float32) / 8.0, exp.astype(np.int32) - 7)
    return np.where((exp == 15) & (man == 7), 0.0, np.where(exp == 0, sub, norm)).astype(np.float32)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _bf16_u16_to_f32(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


def _deq_nvfp4(packed: np.ndarray, scales: np.ndarray, scale2: float) -> np.ndarray:
    n, hk = packed.shape
    nibs = np.empty((n, hk * 2), dtype=np.uint8)
    nibs[:, 0::2] = packed & 0xF
    nibs[:, 1::2] = (packed >> 4) & 0xF
    w = _E2M1[nibs].reshape(n, hk * 2 // 16, 16)
    sc = _e4m3_to_f32(scales).reshape(n, hk * 2 // 16, 1)
    return (w * sc * np.float32(scale2)).reshape(n, hk * 2)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm((got - ref).ravel()) / (np.linalg.norm(ref.ravel()) + 1e-12))


def _load_cudart() -> ctypes.CDLL:
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("libcudart not found")
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaDeviceSynchronize.argtypes = []
    lib.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    return lib


def _to_dev(rt: ctypes.CDLL, arr: np.ndarray) -> ctypes.c_void_p:
    p = ctypes.c_void_p()
    assert rt.cudaMalloc(ctypes.byref(p), arr.nbytes) == 0
    assert rt.cudaMemcpy(p, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1) == 0
    return p


def _from_dev(rt: ctypes.CDLL, ptr: ctypes.c_void_p, shape: tuple[int, ...], dtype) -> np.ndarray:
    out = np.empty(shape, dtype=dtype)
    assert rt.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p), ptr, out.nbytes, 2) == 0
    return out


class TestNvfp4PackedBn64(unittest.TestCase):
    def test_source_hygiene_and_loc(self) -> None:
        for path in (HDR_PATH, CU_PATH, Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 380, f"{path.name}: {len(text.splitlines())} LoC")
            self.assertIsNone(_FORBIDDEN_RE.search(text), f"forbidden token in {path.name}")
        hdr = HDR_PATH.read_text(encoding="utf-8")
        self.assertIn("PtcFlatMulti4", hdr)
        self.assertIn("ptc_bn64_multi4_launch", hdr)
        self.assertIn("ptc_swz_swiglu_launch", hdr)

    @unittest.skipUnless(shutil.which("nvcc") is not None, "nvcc unavailable locally")
    def test_sm121_strict_parity_and_boundary_matrix(self) -> None:
        nvcc, cuobjdump = shutil.which("nvcc"), shutil.which("cuobjdump")
        assert nvcc is not None
        with tempfile.TemporaryDirectory(prefix="ptc_bn64_") as tmp:
            so = Path(tmp) / "libptc_bn64.so"
            res = subprocess.run(
                [nvcc, "-O3", "-shared", "-arch=sm_121a", "-Xcompiler", "-fPIC,-Wall,-Wextra,-Werror",
                 "-Xptxas", "-v,-warn-spills", str(CU_PATH), "-o", str(so)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
            ptxas = res.stdout + "\n" + res.stderr
            self.assertNotIn("warning:", ptxas.lower())
            self.assertEqual(len(re.findall(r"([1-9][0-9]*) bytes spill", ptxas)), 0, ptxas)
            self.assertEqual(len(re.findall(r"([1-9][0-9]*) bytes stack", ptxas)), 0, ptxas)
            if cuobjdump is not None:
                sass = subprocess.run([cuobjdump, "-sass", str(so)], capture_output=True, text=True, check=True).stdout
                odd_ur = re.findall(r"desc\[UR(?:[13579]|[1-5][13579])\]", sass)
                print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={len(odd_ur)}")
                self.assertEqual(len(odd_ur), 0)
            for line in ptxas.splitlines():
                if "Function properties" in line or "Used " in line or "spill" in line:
                    print(line)

            lib = ctypes.CDLL(str(so))
            lib.ptc_pack_tiles.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            lib.ptc_bn64_single_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p] + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            lib.ptc_bn64_multi4_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 5
            lib.ptc_swz_swiglu_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p]

            rt = _load_cudart()
            rng = np.random.default_rng(2026)

            def pack_gpu(n: int, k: int):
                pk = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
                sc = rng.integers(48, 72, (n, k // 16), dtype=np.uint8)
                dp, ds = _to_dev(rt, pk), _to_dev(rt, sc)
                nb, ks = (n + 31) // 32, k // 128
                dt = ctypes.c_void_p()
                assert rt.cudaMalloc(ctypes.byref(dt), nb * ks * 144 * 16) == 0
                self.assertEqual(lib.ptc_pack_tiles(dp, ds, dt, n, k, None), 0)
                rt.cudaDeviceSynchronize()
                rt.cudaFree(dp); rt.cudaFree(ds)
                return dt, _deq_nvfp4(pk, sc, 0.01)

            for m, n, k, out_bf16 in (
                (1, 32, 128, 0), (16, 96, 256, 1), (17, 64, 256, 0),
                (32, 96, 256, 0), (33, 256, 128, 1), (48, 96, 256, 0), (64, 64, 256, 1),
            ):
                x = rng.uniform(-0.5, 0.5, (m, k)).astype(np.float32)
                xb = _f32_to_bf16_u16(x)
                dx = _to_dev(rt, xb)
                dt, w = pack_gpu(n, k)
                ref = _bf16_u16_to_f32(xb) @ w.T
                dy = ctypes.c_void_p()
                assert rt.cudaMalloc(ctypes.byref(dy), m * n * (2 if out_bf16 else 4)) == 0
                self.assertEqual(lib.ptc_bn64_single_launch(dx, dt, 0.01, dy, m, n, k, n, out_bf16, None), 0)
                rt.cudaDeviceSynchronize()
                got = _bf16_u16_to_f32(_from_dev(rt, dy, (m, n), np.uint16)) if out_bf16 else _from_dev(rt, dy, (m, n), np.float32)
                err = _rel_l2(got, ref)
                print(f"SINGLE m={m:2d} n={n:3d} k={k:3d} bf16={out_bf16}: rel_l2={err:.3e}")
                self.assertLess(err, 8e-3 if out_bf16 else 2e-3)
                rt.cudaFree(dx); rt.cudaFree(dt); rt.cudaFree(dy)

            # Multi4 with odd tile count (96 = 3x32) and both n_outs=3 and 4
            for n_outs in (3, 4):
                m, k = 32, 256
                rows_list = [96, 32, 64, 96][:n_outs]
                xb = _f32_to_bf16_u16(rng.uniform(-0.5, 0.5, (m, k)).astype(np.float32))
                dx = _to_dev(rt, xb)
                ts, ws, ys, s2s = [], [], [], []
                for rn in rows_list:
                    dt, w = pack_gpu(rn, k)
                    dy = ctypes.c_void_p()
                    assert rt.cudaMalloc(ctypes.byref(dy), m * rn * 4) == 0
                    ts.append(dt.value); ws.append(w); ys.append(dy.value); s2s.append(0.01)
                c_ts = (ctypes.c_void_p * n_outs)(*ts)
                c_ys = (ctypes.c_void_p * n_outs)(*ys)
                c_rs = (ctypes.c_int * n_outs)(*rows_list)
                c_s2 = (ctypes.c_float * n_outs)(*s2s)
                self.assertEqual(lib.ptc_bn64_multi4_launch(dx, m, k, n_outs, c_ts, c_s2, c_rs, c_ys, None), 0)
                rt.cudaDeviceSynchronize()
                for i, rn in enumerate(rows_list):
                    ref = _bf16_u16_to_f32(xb) @ ws[i].T
                    got = _from_dev(rt, ctypes.c_void_p(ys[i]), (m, rn), np.float32)
                    err = _rel_l2(got, ref)
                    self.assertLess(err, 2e-3)
                print(f"MULTI4 n_outs={n_outs} rows={rows_list}: PASS")
                rt.cudaFree(dx)
                for p in ts + ys:
                    rt.cudaFree(ctypes.c_void_p(p))

            # SwiGLU parity (m=1, 16, 32, 48, 64, odd n=96)
            for m, n, k in ((1, 96, 128), (16, 96, 256), (32, 96, 256), (48, 64, 256), (64, 96, 256)):
                xb = _f32_to_bf16_u16(rng.uniform(-0.5, 0.5, (m, k)).astype(np.float32))
                dx = _to_dev(rt, xb)
                dg, wg = pack_gpu(n, k)
                du, wu = pack_gpu(n, k)
                dy = ctypes.c_void_p()
                assert rt.cudaMalloc(ctypes.byref(dy), m * n * 2) == 0
                self.assertEqual(lib.ptc_swz_swiglu_launch(dx, dg, 0.01, du, 0.01, dy, m, n, k, None), 0)
                rt.cudaDeviceSynchronize()
                xf = _bf16_u16_to_f32(xb)
                g_ref = xf @ wg.T
                ref = (g_ref / (1.0 + np.exp(-g_ref))) * (xf @ wu.T)
                got = _bf16_u16_to_f32(_from_dev(rt, dy, (m, n), np.uint16))
                err = _rel_l2(got, ref)
                print(f"SWIGLU m={m:2d} n={n:3d} k={k:3d}: rel_l2={err:.3e}")
                self.assertLess(err, 8e-3)
                for p in (dx, dg, du, dy):
                    rt.cudaFree(p)


if __name__ == "__main__":
    unittest.main()
