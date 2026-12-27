"""Test suite for kv/kv8_affine (8.5-bit affine KV8, UseStepU32/0x4B000000, tanh.approx SwiGLU)."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

SUB_DIR = ROOT / "submissions" / "kv" / "kv8_affine" / "cuda_sm121" / "kv8_affine_opt"
HEADER_H = SUB_DIR / "kv8_affine_opt.h"
OPS_CUH = SUB_DIR / "kv8_affine_opt.cuh"
CUDA_CU = SUB_DIR / "challenger.cu"
_MAX_LOC = 380
_MODEL_RE = re.compile(
    r"\b("
    + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma"))
    + r")\b",
    re.I,
)


def ref_kv8_quant_dequant(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, dim = x.shape
    g = x.reshape(rows, dim // 64, 64).astype(np.float32)
    lo = np.min(g, axis=-1).astype(np.float16)
    hi = np.max(g, axis=-1).astype(np.float32)
    scale = np.where(hi > lo.astype(np.float32), (hi - lo.astype(np.float32)) / 255.0, 0.0).astype(np.float16)
    lo_f = lo.astype(np.float32)[..., None]
    sc_f = scale.astype(np.float32)[..., None]
    inv = np.where(sc_f > 0.0, 1.0 / sc_f, 0.0)
    codes = np.clip(np.rint((g - lo_f) * inv), 0.0, 255.0).astype(np.uint8)
    deq = codes.astype(np.float32) * sc_f + lo_f
    return codes.reshape(rows, dim), np.stack([lo, scale], axis=-1), deq.reshape(rows, dim)


def _alloc(cudart: ctypes.CDLL, arr: np.ndarray) -> DeviceBuf:
    raw = np.ascontiguousarray(arr).tobytes()
    buf = DeviceBuf(cudart, len(raw))
    buf.copy_from_bytes(raw)
    return buf


def _read(buf: DeviceBuf, dtype: np.dtype) -> np.ndarray:
    return np.frombuffer(buf.copy_to_bytes(), dtype=dtype).copy()


def _bind_events(cudart: ctypes.CDLL) -> None:
    for name, args in (
        ("cudaDeviceSynchronize", []),
        ("cudaEventCreate", [ctypes.POINTER(ctypes.c_void_p)]),
        ("cudaEventDestroy", [ctypes.c_void_p]),
        ("cudaEventRecord", [ctypes.c_void_p, ctypes.c_void_p]),
        ("cudaEventSynchronize", [ctypes.c_void_p]),
        ("cudaEventElapsedTime", [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]),
    ):
        fn = getattr(cudart, name)
        fn.argtypes, fn.restype = args, ctypes.c_int


def _time_gpu(cudart: ctypes.CDLL, fn, warmup: int = 20, iters: int = 200) -> float:
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    cudart.cudaEventCreate(ctypes.byref(ev0))
    cudart.cudaEventCreate(ctypes.byref(ev1))
    try:
        for _ in range(warmup):
            fn()
        cudart.cudaDeviceSynchronize()
        cudart.cudaEventRecord(ev0, None)
        for _ in range(iters):
            fn()
        cudart.cudaEventRecord(ev1, None)
        cudart.cudaEventSynchronize(ev1)
        ms = ctypes.c_float(0.0)
        cudart.cudaEventElapsedTime(ctypes.byref(ms), ev0, ev1)
        return (ms.value * 1000.0) / float(iters)
    finally:
        cudart.cudaEventDestroy(ev0)
        cudart.cudaEventDestroy(ev1)


class TestKv8AffineStatic(unittest.TestCase):
    def test_loc_hygiene_and_header(self) -> None:
        for path in (HEADER_H, OPS_CUH, CUDA_CU):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, f"{path.name} > {_MAX_LOC}")
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        gcc = shutil.which("gcc")
        if gcc is not None:
            proc = subprocess.run(
                [gcc, "-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", str(HEADER_H)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_magic_u8_bit_exact_and_bpw(self) -> None:
        # Prove 0x4B000000 | q - 8388608.0f is bit-exact for all 256 bytes.
        q = np.arange(256, dtype=np.uint32)
        magic = (np.uint32(0x4B000000) | q).view(np.float32) - np.float32(8388608.0)
        np.testing.assert_array_equal(magic, q.astype(np.float32))
        rng = np.random.default_rng(7)
        x = rng.standard_normal((16, 128), dtype=np.float32) * np.float32(2.0)
        codes, meta, deq = ref_kv8_quant_dequant(x)
        bpw = (codes.nbytes + meta.nbytes) * 8.0 / float(x.size)
        err = float(np.max(np.abs(deq - x)))
        print(f"KV8_REF bpw={bpw:.2f} max_quant_err={err:.4e}")
        self.assertAlmostEqual(bpw, 8.5, places=6)
        self.assertLess(err, 0.1)


class TestKv8AffineCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.strict = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        cls.nvcc = find_nvcc()
        if not (cls.nvcc is not None and has_sm121_gpu()):
            if cls.strict:
                raise AssertionError("ARENA_STRICT_PTX=1 requires nvcc and SM121a GPU")
            cls.skipTest(cls, "SM121a GPU / nvcc unavailable locally")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls._tmp.name) / "libkv8_affine_opt.so"
        proc = subprocess.run(
            [cls.nvcc, "-O3", "-arch=sm_121a", "-std=c++17", "--shared",
             "-Xcompiler", "-fPIC,-Wall,-Wextra,-Werror", "-Xptxas", "-v,-warn-spills",
             "-o", str(cls.so), str(CUDA_CU)],
            capture_output=True, text=True, check=False,
        )
        cls.ptxas_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            raise AssertionError(cls.ptxas_log)
        cls.lib = ctypes.CDLL(str(cls.so))
        cls.cudart = load_cudart()
        _bind_events(cls.cudart)

        cls.q_fn = cls.lib.kv8_affine_quant_launch
        cls.q_fn.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4
        cls.q_fn.restype = ctypes.c_int
        cls.dq_fn = cls.lib.kv8_affine_dequant_launch
        cls.dq_fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
        cls.dq_fn.restype = ctypes.c_int
        cls.sc_fn = cls.lib.kv8_affine_scores_launch
        cls.sc_fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
        cls.sc_fn.restype = ctypes.c_int
        cls.sw_fn = cls.lib.swiglu_opt_launch
        cls.sw_fn.argtypes = [ctypes.c_int64, ctypes.c_int] + [ctypes.c_void_p] * 4
        cls.sw_fn.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def test_zero_spills_warnings_odd_ur_and_i2f(self) -> None:
        self.assertNotRegex(self.ptxas_log, re.compile(r"warning", re.I), self.ptxas_log)
        for m in re.finditer(r"(\d+)\s+bytes\s+(stack frame|spill stores|spill loads)", self.ptxas_log):
            self.assertEqual(int(m.group(1)), 0, m.group(0))
        cuobjdump = shutil.which("cuobjdump")
        if cuobjdump is not None:
            sass = subprocess.run([cuobjdump, "-sass", str(self.so)], capture_output=True, text=True, check=False).stdout
            pat = re.compile(r"\bUR([13579]|[1-5][13579])\b")
            odd = sum(1 for ln in sass.splitlines() if "DESC[" in ln and pat.search(ln))
            print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={odd}")
            self.assertEqual(odd, 0)

    def test_kv8_parity_and_bench(self) -> None:
        rng = np.random.default_rng(42)
        seq_len, head_dim = 4096, 128
        k_src = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * np.float32(1.5)
        q_vec = rng.standard_normal((head_dim,), dtype=np.float32) * np.float32(0.5)
        _, _, ref_deq = ref_kv8_quant_dequant(k_src)
        ref_scores = ref_deq @ q_vec

        d_src = _alloc(self.cudart, k_src)
        d_q = _alloc(self.cudart, q_vec)
        d_codes = DeviceBuf(self.cudart, seq_len * head_dim)
        d_meta = DeviceBuf(self.cudart, seq_len * (head_dim // 64) * 4)
        d_deq0 = DeviceBuf(self.cudart, seq_len * head_dim * 4)
        d_deq1 = DeviceBuf(self.cudart, seq_len * head_dim * 4)
        d_sc0 = DeviceBuf(self.cudart, seq_len * 4)
        d_sc1 = DeviceBuf(self.cudart, seq_len * 4)
        try:
            self.assertEqual(self.q_fn(seq_len, head_dim, d_src.ptr, d_codes.ptr, d_meta.ptr, None), 0)
            self.assertEqual(self.dq_fn(seq_len, head_dim, 0, d_codes.ptr, d_meta.ptr, d_deq0.ptr, None), 0)
            self.assertEqual(self.dq_fn(seq_len, head_dim, 1, d_codes.ptr, d_meta.ptr, d_deq1.ptr, None), 0)
            self.assertEqual(self.sc_fn(seq_len, head_dim, 0, d_q.ptr, d_codes.ptr, d_meta.ptr, d_sc0.ptr, None), 0)
            self.assertEqual(self.sc_fn(seq_len, head_dim, 1, d_q.ptr, d_codes.ptr, d_meta.ptr, d_sc1.ptr, None), 0)
            self.cudart.cudaDeviceSynchronize()

            deq0 = _read(d_deq0, np.float32).reshape(seq_len, head_dim)
            deq1 = _read(d_deq1, np.float32).reshape(seq_len, head_dim)
            sc0 = _read(d_sc0, np.float32)
            sc1 = _read(d_sc1, np.float32)

            # Magic zero-I2F dequant must be BIT-EXACT against scalar I2F baseline.
            np.testing.assert_array_equal(deq1, deq0)
            dq_err = float(np.max(np.abs(deq1 - k_src)))
            sc_diff = float(np.max(np.abs(sc1 - sc0)))
            sc_exact_err = float(np.max(np.abs(sc1 - (deq1 @ q_vec))))
            sc_ref_err = float(np.max(np.abs(sc1 - ref_scores)))
            self.assertLess(dq_err, 0.08)
            self.assertLess(sc_diff, 1e-4)
            self.assertLess(sc_exact_err, 1e-4)
            self.assertLess(sc_ref_err, 0.2)

            t_dq0 = _time_gpu(self.cudart, lambda: self.dq_fn(seq_len, head_dim, 0, d_codes.ptr, d_meta.ptr, d_deq0.ptr, None))
            t_dq1 = _time_gpu(self.cudart, lambda: self.dq_fn(seq_len, head_dim, 1, d_codes.ptr, d_meta.ptr, d_deq1.ptr, None))
            t_sc0 = _time_gpu(self.cudart, lambda: self.sc_fn(seq_len, head_dim, 0, d_q.ptr, d_codes.ptr, d_meta.ptr, d_sc0.ptr, None))
            t_sc1 = _time_gpu(self.cudart, lambda: self.sc_fn(seq_len, head_dim, 1, d_q.ptr, d_codes.ptr, d_meta.ptr, d_sc1.ptr, None))
            print(f"KV8_DEQ seq={seq_len} d={head_dim}: base={t_dq0:.2f}us magic_u32={t_dq1:.2f}us speedup={t_dq0/t_dq1:.2f}x quant_max_err={dq_err:.4e}")
            print(f"KV8_SCORES seq={seq_len} d={head_dim}: base={t_sc0:.2f}us magic_u32={t_sc1:.2f}us speedup={t_sc0/t_sc1:.2f}x max_diff={sc_diff:.3e} exact_err={sc_exact_err:.3e} ref_err={sc_ref_err:.3e}")
        finally:
            for b in (d_src, d_q, d_codes, d_meta, d_deq0, d_deq1, d_sc0, d_sc1):
                b.close()

    def test_swiglu_tanh_approx_parity_and_bench(self) -> None:
        rng = np.random.default_rng(13)
        count = 4 * 1024 * 1024
        gate = rng.standard_normal((count,), dtype=np.float32) * np.float32(3.0)
        up = rng.standard_normal((count,), dtype=np.float32) * np.float32(1.0)
        d_g = _alloc(self.cudart, gate)
        d_u = _alloc(self.cudart, up)
        d_o0 = DeviceBuf(self.cudart, count * 4)
        d_o1 = DeviceBuf(self.cudart, count * 4)
        try:
            self.assertEqual(self.sw_fn(count, 0, d_g.ptr, d_u.ptr, d_o0.ptr, None), 0)
            self.assertEqual(self.sw_fn(count, 1, d_g.ptr, d_u.ptr, d_o1.ptr, None), 0)
            self.cudart.cudaDeviceSynchronize()
            o0 = _read(d_o0, np.float32)
            o1 = _read(d_o1, np.float32)
            max_abs = float(np.max(np.abs(o1 - o0)))
            rel_l2 = float(np.linalg.norm(o1 - o0) / np.linalg.norm(o0))
            self.assertLess(max_abs, 5e-4)
            self.assertLess(rel_l2, 5e-5)

            t0 = _time_gpu(self.cudart, lambda: self.sw_fn(count, 0, d_g.ptr, d_u.ptr, d_o0.ptr, None), warmup=10, iters=100)
            t1 = _time_gpu(self.cudart, lambda: self.sw_fn(count, 1, d_g.ptr, d_u.ptr, d_o1.ptr, None), warmup=10, iters=100)
            print(f"SWIGLU_TANH count={count}: base={t0:.2f}us tanh_approx={t1:.2f}us speedup={t0/t1:.2f}x max_abs={max_abs:.3e} rel_l2={rel_l2:.3e}")
        finally:
            for b in (d_g, d_u, d_o0, d_o1):
                b.close()


if __name__ == "__main__":
    unittest.main()
