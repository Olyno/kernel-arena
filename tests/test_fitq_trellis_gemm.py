"""Math, contract, and SM121a tests for gemm/fitq_trellis_gemm."""

from __future__ import annotations

import ctypes
import hashlib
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

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
sys.path.insert(0, str(ARENA_ROOT / "tests"))
import _cuda_harness as cuda_harness  # noqa: E402
import bench  # noqa: E402

ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "fitq_trellis_gemm"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
KERNEL_CU = CUDA_DIR / "champion.cu"
DECODE_CUH = CUDA_DIR / "fitq_decode.cuh"
GEMM_TC_CUH = CUDA_DIR / "fitq_gemm_tc.cuh"
GEMV_GEMM_CUH = CUDA_DIR / "fitq_gemv_gemm.cuh"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))

K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

MODES = (
    (0, "fq2", 8, 16, 0, 22.5, 0.1252448558807373),
    (1, "fq2p5", 10, 20, 0, 22.5, 0.13025465607643127),
    (2, "fq3", 8, 16, 8, 19.0, 0.14904826879501343),
)

_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")


def _cc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    return env


def _py_decode_tile(mode: int, words: np.ndarray) -> np.ndarray:
    """Independent Python FITQ 2.0 decoder for one 16x16 tile (64 steps, V=4)."""
    _, _, ks_c, w_c, w_f, _, _ = MODES[mode]
    total_bits = w_c * 32
    out = np.empty((16, 16), dtype=np.uint8)
    for t in range(64):
        s0 = ((t + 1) * ks_c - 32) % total_bits
        j, off = s0 // 32, s0 % 32
        hi = int(words[j])
        if off == 0:
            st = hi
        else:
            lo = int(words[(j + 1) % w_c])
            st = ((hi << off) | (lo >> (32 - off))) & 0xFFFFFFFF
        ph = t & 3
        a = (st * K0[ph]) & 0xFFFFFFFF
        q2 = (a - 15 * ((a >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
        if w_f > 0:
            fw = int(words[w_c + (t >> 3)])
            fb = (fw >> (t & 7)) & 0x01010101
            cw = (q2 + (fb << 3)) & 0xFFFFFFFF
        else:
            b = (st * K1[ph]) & 0xFFFFFFFF
            cw = (q2 + (b & 0x0F0F0F0F)) & 0xFFFFFFFF
        r, c = t >> 2, (t & 3) * 4
        for e in range(4):
            out[r, c + e] = (cw >> (8 * e)) & 0xFF
    return out


def _py_decode_matrix(mode: int, streams: np.ndarray, n: int, k: int) -> np.ndarray:
    w = 16 + 4 * mode
    nt, kt = n // 16, k // 16
    tiles = streams.view(np.uint32).reshape(kt, nt, w)
    mat = np.empty((n, k), dtype=np.uint8)
    for ki in range(kt):
        for ni in range(nt):
            mat[ni * 16 : (ni + 1) * 16, ki * 16 : (ki + 1) * 16] = _py_decode_tile(mode, tiles[ki, ni])
    return mat


def _det_streams(mode: int, n: int, k: int, seed: int) -> np.ndarray:
    w = 16 + 4 * mode
    count = (k // 16) * (n // 16) * w
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 32, size=count, dtype=np.uint32).view(np.int32)


def _bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


class FitqTrellisCpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls.tmp.name) / "fitq_oracle.so"
        proc = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(cls.so)],
            capture_output=True,
            text=True,
            env=_env(),
        )
        assert proc.returncode == 0, f"C oracle build failed:\n{proc.stderr}"
        cls.lib = ctypes.CDLL(str(cls.so))
        cls.lib.fitq_trellis_decode_tile_q.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        cls.lib.fitq_trellis_decode_tile_q.restype = None
        cls.lib.fitq_trellis_gemm_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.fitq_trellis_gemm_run.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_decode_tile_bit_exact_all_modes(self) -> None:
        for mode, name, _, w_c, w_f, _, _ in MODES:
            w = w_c + w_f
            vectors = [
                np.zeros(w, dtype=np.uint32),
                np.full(w, 0xFFFFFFFF, dtype=np.uint32),
                np.array(
                    [int.from_bytes(hashlib.sha256(f"fitq20-golden:{name}:256:{i}".encode()).digest()[:4], "little") for i in range(w)],
                    dtype=np.uint32,
                ),
            ]
            for idx, words in enumerate(vectors):
                with self.subTest(mode=name, vec=idx):
                    got = np.zeros(256, dtype=np.uint8)
                    self.lib.fitq_trellis_decode_tile_q(mode, words.ctypes.data, got.ctypes.data)
                    want = _py_decode_tile(mode, words).reshape(-1)
                    self.assertTrue(np.array_equal(got, want))
                    if idx == 0:
                        self.assertTrue(np.all(got == 0))

    def test_oracle_gemm_matches_python_reference(self) -> None:
        for mode, name, _, _, _, centre, unit in MODES:
            for m, n, k in ((1, 64, 128), (4, 64, 128), (32, 64, 64)):
                with self.subTest(mode=name, M=m, N=n, K=k):
                    rng = np.random.default_rng(4801 + mode * 17 + m)
                    streams = _det_streams(mode, n, k, 9001 + mode * 31 + m)
                    s_row = rng.uniform(0.02, 0.25, size=n).astype(np.float32)
                    x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
                    out = np.zeros((m, n), dtype=np.float32)
                    self.lib.fitq_trellis_gemm_run(
                        m, n, k, mode, ctypes.c_float(unit),
                        streams.ctypes.data, s_row.ctypes.data, x.ctypes.data, out.ctypes.data,
                    )
                    q = _py_decode_matrix(mode, streams, n, k).astype(np.float32)
                    w_fp32 = ((q - np.float32(centre)) * np.float32(unit)) * s_row[:, None]
                    want = x @ w_fp32.T
                    max_abs = float(np.max(np.abs(out - want)))
                    rel_l2 = float(np.linalg.norm(out - want) / max(np.linalg.norm(want), 1e-12))
                    self.assertLessEqual(max_abs, 1e-4)
                    self.assertLessEqual(rel_l2, 1e-5)


class FitqTrellisContract(unittest.TestCase):
    def test_files_within_loc_budget(self) -> None:
        for path in (ORACLE_C, KERNEL_CU, DECODE_CUH, GEMM_TC_CUH, GEMV_GEMM_CUH):
            lines = len(path.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(lines, 380, f"{path.name}: {lines} lines > 380")

    def test_launch_symbols_and_sync_check(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/fitq_trellis_gemm")
        self.assertEqual(bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]), "fitq_trellis_gemm_cuda_launch")
        txt = KERNEL_CU.read_text(encoding="utf-8")
        self.assertRegex(txt, r'extern\s+"C"\s+void\s+fitq_trellis_gemm_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+void\s+fitq_trellis_gemm_bf16_cuda_launch\s*\(')
        report = bench.run_sync_check(ARENA_ROOT)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")

    def test_spec_and_logical_bytes_match(self) -> None:
        self.assertEqual(bench.logical_bytes_moved(SPEC), int(SPEC["bytes_moved_target"]))


class FitqTrellisSm121(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if cuda_harness.find_nvcc() is None:
            raise unittest.SkipTest("GPU-only: no nvcc on this host")
        if not cuda_harness.has_sm121_gpu():
            raise unittest.SkipTest("GPU-only: no SM121 device on this host")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls.tmp.name) / "fitq_champion.so"
        built = cuda_harness.compile_shared_so(KERNEL_CU, cls.so, arch="sm_121a", strict_ptx=True)
        cls.ptx_log = built["log"]
        assert built["spills_bytes"] == 0, f"spills detected: {built['spills_bytes']}"
        stack_bytes = sum(int(m.group(1)) for m in _STACK_RE.finditer(cls.ptx_log))
        assert stack_bytes == 0, f"stack bytes detected: {stack_bytes}\n{cls.ptx_log}"

        oracle_so = Path(cls.tmp.name) / "fitq_oracle.so"
        proc = subprocess.run(
            [_cc(), "-O3", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(oracle_so)],
            capture_output=True, text=True, env=_env(),
        )
        assert proc.returncode == 0, proc.stderr
        cls.gpu = ctypes.CDLL(str(cls.so))
        cls.cpu = ctypes.CDLL(str(oracle_so))
        cls.cudart = cuda_harness.load_cudart()
        for sym in ("fitq_trellis_gemm_cuda_launch", "fitq_trellis_gemm_bf16_cuda_launch"):
            fn = getattr(cls.gpu, sym)
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            fn.restype = None
        cls.cpu.fitq_trellis_gemm_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.cpu.fitq_trellis_gemm_run.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def _run_case(self, m: int, n: int, k: int, mode: int, unit: float, *, bf16: bool = False):
        rng = np.random.default_rng(4801 + mode * 101 + m * 7 + k)
        streams = _det_streams(mode, n, k, 7701 + mode * 41 + m)
        s_row = rng.uniform(0.02, 0.25, size=n).astype(np.float32)
        x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
        out_bytes = m * n * (2 if bf16 else 4)
        bufs = [cuda_harness.DeviceBuf(self.cudart, a.nbytes) for a in (streams, s_row, x)]
        out_buf = cuda_harness.DeviceBuf(self.cudart, out_bytes)
        for buf, arr in zip(bufs, (streams, s_row, x)):
            buf.copy_from_bytes(arr.tobytes())
        fn = self.gpu.fitq_trellis_gemm_bf16_cuda_launch if bf16 else self.gpu.fitq_trellis_gemm_cuda_launch
        fn(m, n, k, mode, ctypes.c_float(unit), bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, out_buf.ptr, None)
        self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA execution failed")
        raw = out_buf.copy_to_bytes(out_bytes)
        out_buf.close()
        for buf in reversed(bufs):
            buf.close()
        got = _bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).copy()) if bf16 else np.frombuffer(raw, dtype=np.float32).copy()
        ref = np.zeros(m * n, dtype=np.float32)
        self.cpu.fitq_trellis_gemm_run(
            m, n, k, mode, ctypes.c_float(unit),
            streams.ctypes.data, s_row.ctypes.data, x.ctypes.data, ref.ctypes.data,
        )
        return got, ref

    def test_parity_fp32_all_modes_and_batches(self) -> None:
        tol = SPEC["tolerances"]
        for mode, name, _, _, _, _, unit in MODES:
            for m, n, k in ((1, 256, 256), (32, 256, 512), (64, 256, 512)):
                with self.subTest(mode=name, M=m, N=n, K=k):
                    got, ref = self._run_case(m, n, k, mode, unit, bf16=False)
                    max_abs = float(np.max(np.abs(got - ref)))
                    rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                    self.assertLessEqual(max_abs, tol["max_abs_err"], f"max_abs={max_abs}")
                    self.assertLessEqual(rel_l2, tol["rel_l2"], f"rel_l2={rel_l2}")

    def test_parity_bf16_epilogue_all_modes(self) -> None:
        for mode, name, _, _, _, _, unit in MODES:
            for m in (1, 32, 64):
                with self.subTest(mode=name, M=m):
                    got, ref = self._run_case(m, 128, 256, mode, unit, bf16=True)
                    rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                    self.assertLessEqual(rel_l2, 0.01, f"bf16 rel_l2={rel_l2}")

    def test_unaligned_k_fallback(self) -> None:
        for mode, name, _, _, _, _, unit in MODES:
            with self.subTest(mode=name):
                got, ref = self._run_case(8, 64, 48, mode, unit, bf16=False)
                self.assertLessEqual(float(np.max(np.abs(got - ref))), 1e-3)


if __name__ == "__main__":
    unittest.main()
