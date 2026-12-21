"""Math, codec, contract, and SM121 tests for attention/zipfusion_kv."""

from __future__ import annotations

import ctypes
import json
import os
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

ALGO_DIR = ARENA_ROOT / "algorithms" / "attention" / "zipfusion_kv"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))


def _cc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


def _bind_cpu_lib(lib: ctypes.CDLL) -> None:
    lib.zipfusion_kv_encode_run.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.zipfusion_kv_encode_run.restype = None
    lib.zipfusion_kv_oracle_run.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.zipfusion_kv_oracle_run.restype = None
    lib.zipfusion_kv_decode_run.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.zipfusion_kv_decode_run.restype = None


def _encode_pages(lib: ctypes.CDLL, H_kv: int, P: int, page_size: int, D: int,
                  k_pages: np.ndarray, v_pages: np.ndarray):
    slots = P * H_kv
    raw_bytes = slots * page_size * D * 4
    k_meta = np.zeros(slots, dtype=np.uint8)
    v_meta = np.zeros(slots, dtype=np.uint8)
    k_off = np.zeros(slots, dtype=np.int32)
    v_off = np.zeros(slots, dtype=np.int32)
    k_blob = np.zeros(raw_bytes, dtype=np.uint8)
    v_blob = np.zeros(raw_bytes, dtype=np.uint8)
    lib.zipfusion_kv_encode_run(
        H_kv, P, page_size, D,
        k_pages.ctypes.data, v_pages.ctypes.data,
        k_meta.ctypes.data, k_off.ctypes.data, k_blob.ctypes.data,
        v_meta.ctypes.data, v_off.ctypes.data, v_blob.ctypes.data,
    )
    return k_meta, k_off, k_blob, v_meta, v_off, v_blob


def _encoded_bytes(meta: np.ndarray, off: np.ndarray, nv: int) -> int:
    last_b = ((int(meta[-1]) & 7) + 2) >> 1
    return int(off[-1]) + nv * last_b


def _to_bf16_origin(arr: np.ndarray) -> np.ndarray:
    u = arr.view(np.uint32) & np.uint32(0xFFFF0000)
    return u.view(np.float32).copy()


class ZipFusionKvCpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        so = Path(cls.tmp.name) / "zipfusion_kv_oracle.so"
        env = os.environ.copy()
        env["CCACHE_DISABLE"] = "1"
        proc = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fpic", str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env=env,
        )
        assert proc.returncode == 0, f"C99 oracle build failed:\n{proc.stderr}"
        cls.lib = ctypes.CDLL(str(so))
        _bind_cpu_lib(cls.lib)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _check_roundtrip(self, B: int, H_q: int, H_kv: int, D: int, P: int,
                         page_size: int, q: np.ndarray, k: np.ndarray, v: np.ndarray,
                         expect_bf16_ratio: bool = False) -> None:
        k_meta, k_off, k_blob, v_meta, v_off, v_blob = _encode_pages(
            self.lib, H_kv, P, page_size, D, k, v
        )
        nv = page_size * D
        raw_bytes = P * H_kv * nv * 4
        kb = _encoded_bytes(k_meta, k_off, nv)
        vb = _encoded_bytes(v_meta, v_off, nv)
        self.assertLessEqual(kb, raw_bytes)
        self.assertLessEqual(vb, raw_bytes)
        if expect_bf16_ratio:
            self.assertTrue(np.all((k_meta & 7) <= 3))
            self.assertTrue(np.all((v_meta & 7) <= 3))
            self.assertLessEqual(kb, raw_bytes // 2)
            self.assertLessEqual(vb, raw_bytes // 2)

        ref = np.zeros(B * H_q * D, dtype=np.float32)
        got = np.zeros(B * H_q * D, dtype=np.float32)
        self.lib.zipfusion_kv_oracle_run(
            B, H_q, H_kv, D, P, page_size,
            q.ctypes.data, k.ctypes.data, v.ctypes.data, ref.ctypes.data,
        )
        self.lib.zipfusion_kv_decode_run(
            B, H_q, H_kv, D, P, page_size,
            q.ctypes.data,
            k_meta.ctypes.data, k_off.ctypes.data, k_blob.ctypes.data,
            v_meta.ctypes.data, v_off.ctypes.data, v_blob.ctypes.data,
            got.ctypes.data,
        )
        self.assertTrue(np.all(np.isfinite(ref)))
        self.assertTrue(np.all(np.isfinite(got)))
        self.assertTrue(np.array_equal(got.view(np.uint32), ref.view(np.uint32)))

    def test_bf16_origin_compresses_2x_and_is_bit_exact(self) -> None:
        rng = np.random.default_rng(52831)
        for (B, H_q, H_kv, D, P, ps) in ((2, 8, 2, 64, 8, 4), (2, 32, 2, 128, 4, 8)):
            with self.subTest(B=B, H_q=H_q, H_kv=H_kv, D=D, P=P, ps=ps):
                q = rng.uniform(-0.5, 0.5, size=B * H_q * D).astype(np.float32)
                k = _to_bf16_origin(rng.uniform(-2.0, 2.0, size=P * H_kv * ps * D).astype(np.float32))
                v = _to_bf16_origin(rng.uniform(-2.0, 2.0, size=P * H_kv * ps * D).astype(np.float32))
                self._check_roundtrip(B, H_q, H_kv, D, P, ps, q, k, v, expect_bf16_ratio=True)

    def test_adversarial_fp32_clamps_finite_and_is_bit_exact(self) -> None:
        rng = np.random.default_rng(9173)
        B, H_q, H_kv, D, P, ps = 2, 8, 2, 64, 8, 4
        n = P * H_kv * ps * D
        q = rng.uniform(-0.5, 0.5, size=B * H_q * D).astype(np.float32)
        k = rng.uniform(-3.0, 3.0, size=n).astype(np.float32)
        v = rng.uniform(-3.0, 3.0, size=n).astype(np.float32)
        k_u = k.view(np.uint32)
        v_u = v.view(np.uint32)
        k_u[0::37] = np.uint32(0x7F800000)  # +inf
        k_u[1::37] = np.uint32(0xFF800000)  # -inf
        k_u[2::37] = np.uint32(0x7FC01234)  # NaN
        k_u[3::37] = np.uint32(0x00000001)  # subnormal
        v_u[0::41] = np.uint32(0x7FFFFFFF)  # quiet NaN
        v_u[1::41] = np.uint32(0x00000000)  # +0.0
        v_u[2::41] = np.uint32(0x80000000)  # -0.0
        v_u[3::41] = np.uint32(0x7E000000)  # >1e30
        self._check_roundtrip(B, H_q, H_kv, D, P, ps, q, k, v, expect_bf16_ratio=False)


class ZipFusionKvContract(unittest.TestCase):
    def test_launch_symbols_and_catalog_sync(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "attention/zipfusion_kv")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "zipfusion_kv_decode_cuda_launch",
        )
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for sym in ("zipfusion_kv_decode_cuda_launch", "zipfusion_kv_oracle_cuda_launch"):
            self.assertRegex(txt, r'extern\s+"C"\s+void\s+' + sym + r'\s*\(')
        report = bench.run_sync_check(ARENA_ROOT, ARENA_ROOT.parent)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")

    def test_files_within_loc_budget(self) -> None:
        for path in (ALGO_DIR / "spec.json", ORACLE_C, KERNEL_CU, Path(__file__)):
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), 380, path.name)


class ZipFusionKvSm121(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if cuda_harness.find_nvcc() is None:
            raise unittest.SkipTest("GPU-only: no nvcc on this host")
        if not cuda_harness.has_sm121_gpu():
            raise unittest.SkipTest("GPU-only: no SM121 device on this host")
        cls.tmp = tempfile.TemporaryDirectory()
        so = Path(cls.tmp.name) / "zfz_champion.so"
        built = cuda_harness.compile_shared_so(KERNEL_CU, so, arch="sm_121a")
        assert built["spills_bytes"] == 0, "SM121a champion must stay spill-free"
        cpu_so = Path(cls.tmp.name) / "zfz_oracle.so"
        proc = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-shared", "-fpic", str(ORACLE_C), "-lm", "-o", str(cpu_so)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        cls.gpu = ctypes.CDLL(str(so))
        cls.cpu = ctypes.CDLL(str(cpu_so))
        cls.cudart = cuda_harness.load_cudart()
        _bind_cpu_lib(cls.cpu)
        cls.gpu.zipfusion_kv_decode_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.gpu.zipfusion_kv_decode_cuda_launch.restype = None
        cls.gpu.zipfusion_kv_oracle_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.gpu.zipfusion_kv_oracle_cuda_launch.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_gpu_decode_matches_gpu_and_cpu_oracle(self) -> None:
        tol = SPEC["tolerances"]
        rng = np.random.default_rng(52831)
        B, H_q, H_kv, D, P, ps = 2, 8, 2, 64, 8, 4
        q = rng.uniform(-0.5, 0.5, size=B * H_q * D).astype(np.float32)
        k = _to_bf16_origin(rng.uniform(-2.0, 2.0, size=P * H_kv * ps * D).astype(np.float32))
        v = _to_bf16_origin(rng.uniform(-2.0, 2.0, size=P * H_kv * ps * D).astype(np.float32))
        km, ko, kb, vm, vo, vb = _encode_pages(self.cpu, H_kv, P, ps, D, k, v)
        cpu_ref = np.zeros(B * H_q * D, dtype=np.float32)
        self.cpu.zipfusion_kv_oracle_run(B, H_q, H_kv, D, P, ps, q.ctypes.data, k.ctypes.data, v.ctypes.data, cpu_ref.ctypes.data)

        arrs = (q, k, v, km, ko, kb, vm, vo, vb)
        bufs = [cuda_harness.DeviceBuf(self.cudart, a.nbytes) for a in arrs]
        for b, a in zip(bufs, arrs):
            b.copy_from_bytes(a.tobytes())
        out_d = cuda_harness.DeviceBuf(self.cudart, cpu_ref.nbytes)
        out_o = cuda_harness.DeviceBuf(self.cudart, cpu_ref.nbytes)
        self.gpu.zipfusion_kv_decode_cuda_launch(
            B, H_q, H_kv, D, P, ps, bufs[0].ptr,
            bufs[3].ptr, bufs[4].ptr, bufs[5].ptr,
            bufs[6].ptr, bufs[7].ptr, bufs[8].ptr,
            out_d.ptr, None,
        )
        self.gpu.zipfusion_kv_oracle_cuda_launch(
            B, H_q, H_kv, D, P, ps, bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, out_o.ptr, None
        )
        self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0)
        got_d = np.frombuffer(out_d.copy_to_bytes(cpu_ref.nbytes), dtype=np.float32).copy()
        got_o = np.frombuffer(out_o.copy_to_bytes(cpu_ref.nbytes), dtype=np.float32).copy()
        for b in (*bufs, out_d, out_o):
            b.close()
        self.assertTrue(np.array_equal(got_d.view(np.uint32), got_o.view(np.uint32)))
        self.assertLessEqual(float(np.max(np.abs(got_d - cpu_ref))), tol["max_abs_err"])
        self.assertLessEqual(float(np.linalg.norm(got_d - cpu_ref) / max(np.linalg.norm(cpu_ref), 1e-12)), tol["rel_l2"])


if __name__ == "__main__":
    unittest.main()
