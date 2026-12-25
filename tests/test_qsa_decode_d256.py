"""D=256 verification tests for attention/qsa_decode (CPU oracle + SM121 dynamic 68 KiB SMEM)."""

from __future__ import annotations

import ctypes
import itertools
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "attention" / "qsa_decode"
BACKEND = ALGO_DIR / "backends" / "cuda_sm121"
CPU_ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"


def _make_case(b: int, qh_n: int, kv_n: int, d: int, seq: int, seed: int):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1.0, 1.0, b * qh_n * d).astype(np.float32)
    k = rng.integers(-120, 121, b * kv_n * seq * d, dtype=np.int8)
    v = rng.integers(-120, 121, b * kv_n * seq * d, dtype=np.int8)
    ks = rng.uniform(0.004, 0.015, b * kv_n * seq).astype(np.float32)
    vs = rng.uniform(0.004, 0.015, b * kv_n * seq).astype(np.float32)
    return q, k, v, ks, vs


def _oracle_np(q, k, v, ks, vs, b: int, qh_n: int, kv_n: int, d: int, seq: int) -> np.ndarray:
    out = np.empty((b, qh_n, d), dtype=np.float32)
    q4, k4, v4 = q.reshape(b, qh_n, d), k.reshape(b, kv_n, seq, d), v.reshape(b, kv_n, seq, d)
    ks4, vs4 = ks.reshape(b, kv_n, seq), vs.reshape(b, kv_n, seq)
    for bi, qh in itertools.product(range(b), range(qh_n)):
        kvh = qh // (qh_n // kv_n)
        s = (q4[bi, qh] @ k4[bi, kvh].T.astype(np.float32)) * ks4[bi, kvh] / np.sqrt(np.float32(d))
        p = np.exp(s - s.max(), dtype=np.float64)
        out[bi, qh] = (p / p.sum()).astype(np.float32) @ (v4[bi, kvh].astype(np.float32) * vs4[bi, kvh][:, None])
    return out.reshape(-1)


class TestQsaDecodeD256Source(unittest.TestCase):
    def test_loc_cap_and_d256_contract(self):
        champ = (BACKEND / "champion.cu").read_text(encoding="utf-8")
        helpers = (BACKEND / "qsa_decode_helpers.cuh").read_text(encoding="utf-8")
        self.assertLessEqual(len(champ.splitlines()), 400)
        self.assertLessEqual(len(helpers.splitlines()), 400)
        self.assertIn("cudaFuncAttributeMaxDynamicSharedMemorySize", champ)
        self.assertIn("d += 128", champ)
        self.assertIn("D >= 128", helpers)


class TestQsaDecodeD256CpuOracle(unittest.TestCase):
    def test_cpu_oracle_d256(self):
        out_so = Path(tempfile.mkdtemp(prefix="qd256_cpu_")) / "cpu.so"
        subprocess.run(["cc", "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_ORACLE_C), "-o", str(out_so), "-lm"], check=True)
        lib = ctypes.CDLL(str(out_so))
        f32p, i8p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8)
        lib.qsa_decode_run.argtypes = [ctypes.c_int] * 5 + [f32p, i8p, i8p, f32p, f32p, f32p]
        for shape in ((1, 8, 2, 256, 64), (1, 8, 2, 256, 257), (1, 16, 4, 256, 1024)):
            q, k, v, ks, vs = _make_case(*shape, seed=2560 + shape[4])
            out = np.zeros(shape[0] * shape[1] * shape[3], dtype=np.float32)
            lib.qsa_decode_run(
                *shape,
                q.ctypes.data_as(f32p), k.ctypes.data_as(i8p), v.ctypes.data_as(i8p),
                ks.ctypes.data_as(f32p), vs.ctypes.data_as(f32p), out.ctypes.data_as(f32p),
            )
            self.assertTrue(np.allclose(out, _oracle_np(q, k, v, ks, vs, *shape), atol=2e-4, rtol=2e-3), msg=shape)


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestQsaDecodeD256GpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_so = Path(tempfile.mkdtemp(prefix="qd256_gpu_")) / "champion.so"
        cmd = [
            nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
            "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared",
            str(BACKEND / "champion.cu"), "-o", str(out_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BACKEND))
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{res.stdout}\n{res.stderr}")
        log = res.stdout + "\n" + res.stderr
        spills = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", log)
        assert not spills, f"PTX spills detected: {spills}\n{log}"
        sass = subprocess.run(["cuobjdump", "--dump-sass", str(out_so)], capture_output=True, text=True, check=True)
        bad_ur = re.findall(r"desc\[UR[0-9]*[13579]\]", sass.stdout)
        assert not bad_ur, f"Odd UR descriptor hazard detected: {bad_ur[:8]}"

        cls.rt = load_cudart()
        cls.lib = ctypes.CDLL(str(out_so))
        vp = ctypes.c_void_p
        cls.lib.qsa_decode_cuda_scratch_bytes.restype = ctypes.c_ulonglong
        cls.lib.qsa_decode_cuda_scratch_bytes.argtypes = [ctypes.c_int] * 5
        cls.lib.qsa_decode_cuda_launch_ws.argtypes = [ctypes.c_int] * 5 + [vp] * 7 + [ctypes.c_ulonglong, vp]

    def test_d256_splits_1_8_12_and_tail_dims(self):
        rt = self.rt
        for shape in ((1, 8, 2, 256, 64), (1, 8, 2, 256, 257), (1, 16, 4, 256, 1024), (1, 32, 4, 256, 2048)):
            q, k, v, ks, vs = _make_case(*shape, seed=7000 + shape[4])
            need = self.lib.qsa_decode_cuda_scratch_bytes(*shape)
            with (
                DeviceBuf(rt, q.nbytes) as dq,
                DeviceBuf(rt, k.nbytes) as dk,
                DeviceBuf(rt, v.nbytes) as dv,
                DeviceBuf(rt, ks.nbytes) as dks,
                DeviceBuf(rt, vs.nbytes) as dvs,
                DeviceBuf(rt, shape[0] * shape[1] * 256 * 4) as dout,
                DeviceBuf(rt, max(need, 256)) as dws,
            ):
                dq.copy_from_bytes(q.tobytes())
                dk.copy_from_bytes(k.tobytes())
                dv.copy_from_bytes(v.tobytes())
                dks.copy_from_bytes(ks.tobytes())
                dvs.copy_from_bytes(vs.tobytes())
                self.assertEqual(rt.cudaMemset(dout.ptr, 0xAB, ctypes.c_size_t(dout.nbytes)), 0)
                self.lib.qsa_decode_cuda_launch_ws(
                    *shape, dq.ptr, dk.ptr, dv.ptr, dks.ptr, dvs.ptr, dout.ptr,
                    dws.ptr if need else None, ctypes.c_ulonglong(need), None,
                )
                self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                first = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(shape[0], shape[1], 256)
                ref = _oracle_np(q, k, v, ks, vs, *shape).reshape(shape[0], shape[1], 256)
                # Explicitly check upper half d=128..255 was written and matches oracle!
                self.assertTrue(np.allclose(first[:, :, :128], ref[:, :, :128], atol=2e-2, rtol=2e-2), msg=shape)
                self.assertTrue(np.allclose(first[:, :, 128:], ref[:, :, 128:], atol=2e-2, rtol=2e-2), msg=shape)
                # Self-reproducing split counter check
                self.lib.qsa_decode_cuda_launch_ws(
                    *shape, dq.ptr, dk.ptr, dv.ptr, dks.ptr, dvs.ptr, dout.ptr,
                    dws.ptr if need else None, ctypes.c_ulonglong(need), None,
                )
                self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                second = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(shape[0], shape[1], 256)
                self.assertTrue(np.array_equal(first.view(np.uint32), second.view(np.uint32)), msg=shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)
