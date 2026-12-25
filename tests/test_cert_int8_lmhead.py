"""Test suite for sampling/cert_int8_lmhead (M=1..32 __dp4a 2-slice certified argmax)."""

from __future__ import annotations

import ctypes
import functools
import os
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

ALGO_DIR = ROOT / "algorithms" / "sampling" / "cert_int8_lmhead"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="lmhead_cpu_"))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int8)
    lib.cert_int8_lmhead_run.restype = None
    lib.cert_int8_lmhead_run.argtypes = [ctypes.c_int] * 3 + [ctypes.c_float, fp, ip, fp, fp]
    return lib


class TestSourceHygiene(unittest.TestCase):
    def test_loc_and_no_cache_hint_hazard(self):
        for path in (CUDA_CU, CUDA_DIR / "cert_int8_helpers.cuh"):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 400, path.name)
            self.assertNotIn("cp.async.cg.L2::cache_hint", text)


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_so = Path(tempfile.mkdtemp(prefix="lmhead_gpu_")) / "champion.so"
        cmd = [
            nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
            "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared",
            str(CUDA_CU), "-o", str(out_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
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
        cls.lib.cert_int8_lmhead_cuda_launch.restype = None
        cls.lib.cert_int8_lmhead_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            vp, vp, vp, vp, vp, ctypes.c_ulonglong, vp,
        ]

    def test_exact_match_m1_to_32_greedy_and_gumbel(self):
        cpu = load_cpu_lib()
        rt = self.rt
        rng = np.random.default_rng(314)
        ws_bytes = 2 * 1024 * 1024
        with DeviceBuf(rt, ws_bytes) as dws:
            for M, V, D, temp in (
                (1, 512, 128, 0.0),
                (4, 512, 256, 0.7),
                (8, 1024, 256, 0.0),
                (16, 1024, 256, 0.7),
                (32, 1024, 256, 0.0),
                (32, 1024, 256, 0.7),
            ):
                x = rng.uniform(-0.5, 0.5, (M, D)).astype(np.float32)
                qw = rng.integers(-120, 121, (V, D), dtype=np.int8)
                scale = rng.uniform(0.001, 0.01, V).astype(np.float32)
                # Force an exact tie case on greedy test when M == 8
                if M == 8 and temp == 0.0:
                    qw[7] = qw[3]
                    scale[7] = scale[3]
                ref = np.zeros((M, 2), dtype=np.float32)
                cpu.cert_int8_lmhead_run(
                    M, V, D, ctypes.c_float(temp),
                    x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    qw.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                with (
                    DeviceBuf(rt, x.nbytes) as dx,
                    DeviceBuf(rt, qw.nbytes) as dqw,
                    DeviceBuf(rt, scale.nbytes) as dsc,
                    DeviceBuf(rt, M * 8) as dout,
                ):
                    dx.copy_from_bytes(x.tobytes())
                    dqw.copy_from_bytes(qw.tobytes())
                    dsc.copy_from_bytes(scale.tobytes())
                    self.lib.cert_int8_lmhead_cuda_launch(
                        M, V, D, ctypes.c_float(temp),
                        dx.ptr, dqw.ptr, dsc.ptr, dout.ptr, dws.ptr, ws_bytes, None,
                    )
                    self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                    got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(M, 2)
                    self.assertTrue(
                        np.array_equal(got[:, 0].astype(np.int64), ref[:, 0].astype(np.int64)),
                        f"token mismatch for {(M, V, D, temp)}: got={got[:,0]} ref={ref[:,0]}",
                    )
                    self.assertTrue(
                        np.allclose(got[:, 1], ref[:, 1], atol=1e-4, rtol=1e-4),
                        f"logit mismatch for {(M, V, D, temp)}: max={np.max(np.abs(got[:,1]-ref[:,1]))}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
