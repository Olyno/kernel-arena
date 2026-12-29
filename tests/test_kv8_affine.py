"""Test suite for quantization/kv8_affine (8.5-bit affine KV8, mode-1 zero-I2F magic, SwiGLU)."""

from __future__ import annotations

import ctypes
import json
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
sys.path.insert(0, str(ROOT / "scripts"))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402
import bench  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "quantization" / "kv8_affine"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
HEADER_H = CUDA_DIR / "kv8_affine_opt.h"
OPS_CUH = CUDA_DIR / "kv8_affine_opt.cuh"
CUDA_CU = CUDA_DIR / "champion.cu"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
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
    lo_raw = np.min(g, axis=-1).astype(np.float32)
    hi = np.max(g, axis=-1).astype(np.float32)
    lo = lo_raw.astype(np.float16)
    scale = np.where(hi > lo_raw, (hi - lo_raw) / 255.0, 0.0).astype(np.float16)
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
    def test_loc_hygiene_header_and_provenance(self) -> None:
        for path in (HEADER_H, OPS_CUH, CUDA_CU, CPU_C):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, f"{path.name} > {_MAX_LOC}")
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        for path in (HEADER_H, OPS_CUH, CUDA_CU, CPU_C):
            text = path.read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIn("ROCm/plasm", text)
        gcc = shutil.which("gcc")
        if gcc is not None:
            proc = subprocess.run(
                [gcc, "-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", str(HEADER_H)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_spec_metadata_registration_and_lineage(self) -> None:
        self.assertEqual(SPEC["id"], "kv8_affine")
        self.assertEqual(SPEC["category"], "quantization")
        self.assertEqual(SPEC["priority"], "sm121_priority")
        self.assertEqual(SPEC["target_backends"], ["cuda_sm121", "cpu"])
        summary = SPEC["summary"]
        self.assertIn("8.5 bpw", summary)
        self.assertIn("MIT", summary)
        self.assertIn("ROCm/plasm", summary)
        self.assertNotIn("Ult", summary)
        self.assertLessEqual(SPEC["tolerances"]["max_abs_err"], 0.1)
        abi = SPEC["c_abi"]
        self.assertEqual(abi["symbol"], "kv8_affine_run")
        self.assertEqual(abi["cuda_symbol"], "kv8_affine_cuda_launch")
        self.assertEqual([a["name"] for a in abi["args"]], ["rows", "head_dim", "mode", "k_src", "out"])
        for shape_key in ("target", "verify"):
            shape = SPEC["shapes"][shape_key]
            for name in ("rows", "head_dim", "mode"):
                self.assertIn(name, shape)
            self.assertEqual(shape["head_dim"] % 64, 0)
        self.assertEqual(bench.logical_bytes_moved(SPEC), SPEC["bytes_moved_target"])
        self.assertEqual(SPEC["bytes_moved_target"], 2 * 4096 * 128 * 4)
        self.assertEqual(
            bench.cuda_workspace_requirement(SPEC, SPEC["shapes"]["target"]),
            {"declared": 1, "bytes": 4096 * 128 + 4096 * 128 // 16, "alignment": 256},
        )
        algos = {e["algo"]: e for e in bench.discover_algorithms(ROOT)}
        self.assertIn("quantization/kv8_affine", algos)
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(CUDA_CU, SPEC, "kv8_affine"), "kv8_affine_cuda_launch"
        )

    def test_source_contract_metadata_prefetch_hoist(self) -> None:
        cu = CUDA_CU.read_text(encoding="utf-8")
        cuh = OPS_CUH.read_text(encoding="utf-8")
        self.assertRegex(
            cu,
            r'extern\s+"C"\s+void\s+kv8_affine_cuda_launch\s*\([^)]*void\* ws[^)]*'
            r'unsigned long long ws_bytes[^)]*cudaStream_t stream',
        )
        self.assertIn("pack_meta_h2", cuh)
        self.assertIn("unpack_meta_h2", cuh)
        self.assertIn("0x4B000000u", cuh)
        # Hoisted affine metadata: unpack group meta once, then apply scale*lo to
        # the warp dot/sum outside the lane<16 prefetch block.
        sc = cu[cu.index("kv8_scores_magic_u32_k"):]
        sc = sc[: sc.index("\n}\n")]
        self.assertLess(sc.index("unpack_meta_h2(__ldg(row_m + g))"), sc.index("if (lane < 16)"))
        self.assertLess(sc.index("__ldg(row_u32 + step)"), sc.index("dot_q = fmaf"))
        self.assertLess(sc.index("__ldg(q4_ptr + step)"), sc.index("dot_q = fmaf"))
        self.assertIn("fmaf(meta.y, dot_q, fmaf(meta.x, sum_q, acc))", sc)
        # Optimized dequant prefetches the packed u32 before the magic decode chain.
        dq = cu[cu.index("kv8_dequant_magic_u32_k"):]
        dq = dq[: dq.index("\n}\n")]
        self.assertLess(dq.index("const uint32_t packed = __ldg("), dq.index("out4.x = fmaf"))
        self.assertIn("u8_to_f32_magic(packed)", dq)

    def test_magic_u8_bit_exact_and_bpw(self) -> None:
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


class TestKv8AffineCpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        gcc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if gcc is None:
            raise unittest.SkipTest("no C compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "kv8_cpu.so"
        proc = subprocess.run(
            [gcc, "-std=c99", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
             str(CPU_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(proc.stderr)
        cls.lib = ctypes.CDLL(str(so))
        cls.fn = cls.lib.kv8_affine_run
        cls.fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        cls.fn.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _run(self, x: np.ndarray, mode: int) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty_like(x)
        self.fn(x.shape[0], x.shape[1], mode,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return out

    def test_oracle_odd_shapes_modes_bpw_and_tolerance(self) -> None:
        rng = np.random.default_rng(123)
        for rows, head_dim in ((1, 64), (3, 64), (7, 192), (17, 256), (65, 192)):
            x = rng.uniform(-1.5, 1.5, (rows, head_dim)).astype(np.float32)
            out0 = self._run(x, 0)
            out1 = self._run(x, 1)
            np.testing.assert_array_equal(out0, out1)
            codes, meta, ref_deq = ref_kv8_quant_dequant(x)
            bpw = (codes.nbytes + meta.nbytes) * 8.0 / float(x.size)
            self.assertAlmostEqual(bpw, 8.5, places=6)
            self.assertLess(float(np.max(np.abs(out1 - ref_deq))), 1e-4)
            self.assertLess(float(np.max(np.abs(out1 - x))), 0.1)
            self.assertTrue(np.all(np.isfinite(out1)))

    def test_oracle_constant_and_full_range_groups(self) -> None:
        x = np.zeros((3, 128), dtype=np.float32)
        x[0, :64] = 0.25
        x[0, 64:] = 0.0
        x[1, 0] = -1.5
        x[1, 63] = 1.5
        x[2] = np.linspace(-1.5, 1.5, 128, dtype=np.float32)
        out = self._run(x, 1)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLess(float(np.max(np.abs(out - x))), 0.1)
        np.testing.assert_allclose(out[0, :64], 0.25, atol=1e-3)
        np.testing.assert_array_equal(out[0, 64:], 0.0)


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
        cls.so = Path(cls._tmp.name) / "libkv8_affine.so"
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

        cls.abi_fn = cls.lib.kv8_affine_cuda_launch
        cls.abi_fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_ulonglong, ctypes.c_void_p]
        cls.abi_fn.restype = None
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

    def test_arena_abi_parity_modes_and_odd_shapes(self) -> None:
        rng = np.random.default_rng(99)
        for rows, head_dim in ((1, 64), (3, 192), (7, 64), (17, 256), (65, 128)):
            x = rng.uniform(-1.5, 1.5, (rows, head_dim)).astype(np.float32)
            _, _, ref_deq = ref_kv8_quant_dequant(x)
            need = rows * head_dim + rows * (head_dim // 64) * 4
            d_src = _alloc(self.cudart, x)
            d_out = [DeviceBuf(self.cudart, rows * head_dim * 4) for _ in range(2)]
            d_ws = DeviceBuf(self.cudart, need)
            try:
                self.abi_fn(rows, head_dim, 0, d_src.ptr, d_out[0].ptr, d_ws.ptr, need, None)
                self.abi_fn(rows, head_dim, 1, d_src.ptr, d_out[1].ptr, d_ws.ptr, need, None)
                self.cudart.cudaDeviceSynchronize()
                o0 = _read(d_out[0], np.float32).reshape(rows, head_dim)
                o1 = _read(d_out[1], np.float32).reshape(rows, head_dim)
                np.testing.assert_array_equal(o1, o0)
                self.assertLess(float(np.max(np.abs(o1 - ref_deq))), 1e-4)
                self.assertLess(float(np.max(np.abs(o1 - x))), 0.1)
                print(f"KV8_ARENA rows={rows} d={head_dim} mode0==mode1 bit-exact max_err={float(np.max(np.abs(o1 - x))):.4e}")
            finally:
                d_src.close()
                d_ws.close()
                for buf in d_out:
                    buf.close()

    def test_scores_hoisted_metadata_odd_shapes(self) -> None:
        rng = np.random.default_rng(17)
        for seq_len, head_dim in ((1, 64), (5, 192), (33, 320)):
            k_src = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * np.float32(1.5)
            q_vec = rng.standard_normal((head_dim,), dtype=np.float32) * np.float32(0.5)
            _, _, ref_deq = ref_kv8_quant_dequant(k_src)
            ref_scores = ref_deq @ q_vec
            d_src = _alloc(self.cudart, k_src)
            d_q = _alloc(self.cudart, q_vec)
            d_codes = DeviceBuf(self.cudart, seq_len * head_dim)
            d_meta = DeviceBuf(self.cudart, seq_len * (head_dim // 64) * 4)
            d_sc = [DeviceBuf(self.cudart, seq_len * 4) for _ in range(2)]
            try:
                self.assertEqual(self.q_fn(seq_len, head_dim, d_src.ptr, d_codes.ptr, d_meta.ptr, None), 0)
                for mode in (0, 1):
                    self.assertEqual(
                        self.sc_fn(seq_len, head_dim, mode, d_q.ptr, d_codes.ptr, d_meta.ptr, d_sc[mode].ptr, None), 0
                    )
                self.cudart.cudaDeviceSynchronize()
                sc0 = _read(d_sc[0], np.float32)
                sc1 = _read(d_sc[1], np.float32)
                self.assertLess(float(np.max(np.abs(sc1 - sc0))), 1e-3)
                self.assertLess(float(np.max(np.abs(sc1 - (ref_deq @ q_vec)))), 1e-2)
                self.assertLess(float(np.max(np.abs(sc1 - ref_scores))), 0.2)
            finally:
                for buf in (d_src, d_q, d_codes, d_meta, *d_sc):
                    buf.close()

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
