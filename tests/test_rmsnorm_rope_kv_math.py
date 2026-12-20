"""Math harness for the fused single-pass QK-Norm + Partial/Full RoPE + KV-write entry.

Builds the arena CPU oracle at `-std=c99 -O2 -Wall -Wextra -Werror -shared -fPIC` and
compares `rmsnorm_rope_kv_write_run` against an independent naive float64 reference
across weighted partial/full RoPE, NoPE (rope_dim == 0), weightless norm with qk_scale,
sliding-window ring wraparound, and the value-skip path, plus bit-exact agreement with
`rmsnorm_rope_run` when weighted and qk_scale == 1.0. Also runs a g++ `-fsyntax-only`
stub contract on the sm_121a champion and requires both extern "C" launch symbols.
"""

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

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402

ORACLE_C = ARENA_ROOT / "algorithms" / "norms" / "rmsnorm_rope" / "backends" / "cpu" / "champion.c"
KERNEL_CU = ARENA_ROOT / "algorithms" / "norms" / "rmsnorm_rope" / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"
F32 = ctypes.POINTER(ctypes.c_float)
I32 = ctypes.POINTER(ctypes.c_int)


def _cc() -> str:
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _ptr(arr: np.ndarray | None) -> object:
    if arr is None:
        return None
    return arr.ctypes.data_as(F32 if arr.dtype == np.float32 else I32)


def _ref_rows(x: np.ndarray, w: np.ndarray | None, eps: float, scale: float) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(np.square(x), axis=1) + eps)
    out = x * inv[:, None] * scale
    if w is not None:
        out *= w[None, :]
    return out


def _ref_rope(rows: np.ndarray, cos_b: np.ndarray, sin_b: np.ndarray, rope_dim: int) -> np.ndarray:
    out = rows.copy()
    half = rope_dim // 2
    if half == 0:
        return out
    ev = out[:, : rope_dim : 2].copy()
    od = out[:, 1 : rope_dim : 2].copy()
    c = cos_b[None, :half]
    s = sin_b[None, :half]
    out[:, : rope_dim : 2] = ev * c - od * s
    out[:, 1 : rope_dim : 2] = ev * s + od * c
    return out


def _ref_qkv(cs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_out = np.zeros_like(cs["q"])
    k_cache = cs["k_cache0"].copy()
    v_cache = cs["v_cache0"].copy()
    half = cs["rope_dim"] // 2
    for b in range(cs["B"]):
        cos_b = (np.zeros(half) if cs["cos_tab"] is None
                 else cs["cos_tab"][b * half : (b + 1) * half].astype(np.float64))
        sin_b = (np.zeros(half) if cs["sin_tab"] is None
                 else cs["sin_tab"][b * half : (b + 1) * half].astype(np.float64))
        qs = cs["q"].reshape(cs["B"], cs["H_q"], cs["D"])[b].astype(np.float64)
        q_out.reshape(cs["B"], cs["H_q"], cs["D"])[b] = _ref_rope(
            _ref_rows(qs, cs["wq"], cs["eps"], cs["scale"]), cos_b, sin_b, cs["rope_dim"])
        ks = cs["k"].reshape(cs["B"], cs["H_kv"], cs["D"])[b].astype(np.float64)
        slot = (cs["slots"][b] % cs["ring"]) if cs["ring"] > 0 else cs["slots"][b]
        k_cache[slot] = _ref_rope(
            _ref_rows(ks, cs["wk"], cs["eps"], cs["scale"]), cos_b, sin_b, cs["rope_dim"])
        if cs["v"] is not None and cs["write_v"]:
            v_cache[slot] = cs["v"].reshape(cs["B"], cs["H_kv"], cs["D"])[b].astype(np.float64)
    return q_out, k_cache, v_cache


def _make_case(rng, B, H_q, H_kv, D, rope_dim, ring, slots, n_slots, weighted,
               scale=1.0, write_v=True) -> dict:
    eps = 1e-6
    half = rope_dim // 2
    f32 = dict(dtype=np.float32)
    cs = dict(B=B, H_q=H_q, H_kv=H_kv, D=D, rope_dim=rope_dim, ring=ring, eps=eps,
              scale=scale, slots=np.asarray(slots, dtype=np.int32), write_v=write_v,
              q=rng.standard_normal((B * H_q, D)).astype(**f32) * 0.7,
              k=rng.standard_normal((B * H_kv, D)).astype(**f32) * 0.7,
              k_cache0=rng.standard_normal((n_slots, H_kv, D)).astype(**f32),
              v_cache0=rng.standard_normal((n_slots, H_kv, D)).astype(**f32))
    cs["wq"] = rng.uniform(0.6, 1.4, D).astype(**f32) if weighted else None
    cs["wk"] = rng.uniform(0.6, 1.4, D).astype(**f32) if weighted else None
    cs["v"] = rng.standard_normal((B * H_kv, D)).astype(**f32) if write_v else None
    if half:
        ang = rng.standard_normal(B * half)
        cs["cos_tab"] = np.cos(ang).astype(**f32)
        cs["sin_tab"] = np.sin(ang).astype(**f32)
    else:
        cs["cos_tab"] = cs["sin_tab"] = None
    cs["q_out"] = np.zeros((B * H_q, D), **f32)
    cs["k_cache"] = cs["k_cache0"].copy()
    cs["v_cache"] = cs["v_cache0"].copy() if write_v else None
    return cs


class RmsnormRopeKvWriteMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cc = _cc()
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "rmsnorm_rope_kv.so"
        build = subprocess.run(
            [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"})
        if build.returncode != 0:
            raise AssertionError(f"oracle build failed:\n{build.stderr}")
        cls.lib = ctypes.CDLL(str(so))
        cls.norm_run = cls.lib.rmsnorm_rope_run
        cls.norm_run.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float, F32, F32, F32, F32, F32]
        cls.kv = cls.lib.rmsnorm_rope_kv_write_run
        cls.kv.argtypes = ([ctypes.c_int] * 6 + [ctypes.c_float, ctypes.c_float, I32]
                           + [F32] * 10)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _call_kv(self, cs: dict) -> None:
        self.kv(cs["B"], cs["H_q"], cs["H_kv"], cs["D"], cs["rope_dim"], cs["ring"],
                ctypes.c_float(cs["eps"]), ctypes.c_float(cs["scale"]), _ptr(cs["slots"]),
                _ptr(cs["q"]), _ptr(cs["k"]), _ptr(cs["v"]), _ptr(cs["wq"]), _ptr(cs["wk"]),
                _ptr(cs["cos_tab"]), _ptr(cs["sin_tab"]),
                _ptr(cs["q_out"]), _ptr(cs["k_cache"]), _ptr(cs["v_cache"]))

    def _check_case(self, cs: dict) -> None:
        self._call_kv(cs)
        q_ref, k_ref, v_ref = _ref_qkv(cs)
        np.testing.assert_allclose(cs["q_out"], q_ref, rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(cs["k_cache"], k_ref, rtol=2e-4, atol=2e-5)
        if cs["write_v"]:
            wrapped = (cs["slots"] % cs["ring"]) if cs["ring"] > 0 else cs["slots"]
            last_writer: dict[int, int] = {}
            for i, s in enumerate(wrapped.tolist()):
                last_writer[s] = i  # rows are written in batch order: last writer wins
            su = np.array(sorted(last_writer))
            lb = np.array([last_writer[s] for s in su.tolist()])
            np.testing.assert_array_equal(
                cs["v_cache"].reshape(-1, cs["H_kv"], cs["D"])[su],
                cs["v"].reshape(cs["B"], cs["H_kv"], cs["D"])[lb])
            untouched = [r for r in range(v_ref.shape[0]) if r not in last_writer]
            np.testing.assert_array_equal(
                cs["v_cache"].reshape(-1, cs["H_kv"], cs["D"])[untouched],
                cs["v_cache0"].reshape(-1, cs["H_kv"], cs["D"])[untouched])

    def test_weighted_partial_rope(self) -> None:
        cs = _make_case(np.random.default_rng(11), 3, 4, 2, 128, 64, 0, [0, 5, 2], 6, True)
        self._check_case(cs)

    def test_full_rope(self) -> None:
        cs = _make_case(np.random.default_rng(12), 2, 3, 2, 64, 64, 0, [1, 0], 2, True)
        self._check_case(cs)

    def test_nope_skips_rotation_and_tables(self) -> None:
        cs = _make_case(np.random.default_rng(13), 2, 2, 1, 128, 0, 0, [1, 0], 2, True)
        self._check_case(cs)

    def test_weightless_norm_with_qk_scale(self) -> None:
        cs = _make_case(np.random.default_rng(14), 2, 2, 2, 128, 64, 0, [0, 3], 4,
                        weighted=False, scale=3.87)
        self._check_case(cs)

    def test_swa_ring_wraparound(self) -> None:
        cs = _make_case(np.random.default_rng(15), 4, 2, 1, 64, 32, 8, [3, 9, 14, 25], 8, True)
        self._check_case(cs)
        self.assertIn(1, (cs["slots"] % 8).tolist())  # two batches collide on one ring row
        self.assertTrue(np.array_equal(cs["v_cache"].reshape(8, 1, 64)[1],
                                       cs["v"].reshape(4, 1, 64)[3]))

    def test_value_skip_path(self) -> None:
        self._check_case(_make_case(np.random.default_rng(16), 2, 2, 2, 128, 64, 0, [0, 2],
                                    3, True, write_v=False))
        cs = _make_case(np.random.default_rng(17), 2, 2, 2, 128, 64, 0, [0, 2], 3, True)
        cs["v_cache"] = None
        cs["write_v"] = False
        self._check_case(cs)  # value present but cache pointer NULL: copy skipped cleanly

    def test_bit_exact_vs_rmsnorm_rope_run(self) -> None:
        cs = _make_case(np.random.default_rng(17), 2, 3, 2, 128, 64, 0, [0, 4], 5, True)
        q_ref = np.zeros_like(cs["q"])
        k_ref = np.zeros_like(cs["k"])
        for (rows, w, out) in ((cs["q"], cs["wq"], q_ref), (cs["k"], cs["wk"], k_ref)):
            h = cs["H_q"] if out is q_ref else cs["H_kv"]
            self.norm_run(cs["B"], h, cs["D"], cs["rope_dim"], ctypes.c_float(cs["eps"]),
                     _ptr(rows), _ptr(w), _ptr(cs["cos_tab"]), _ptr(cs["sin_tab"]), _ptr(out))
        self._call_kv(cs)
        self.assertTrue(np.array_equal(cs["q_out"].view(np.uint32), q_ref.view(np.uint32)),
                        "q_out must match rmsnorm_rope_run bit-exactly at qk_scale=1.0")
        slots = cs["slots"]
        self.assertTrue(np.array_equal(
            cs["k_cache"].reshape(5, cs["H_kv"], cs["D"])[slots].view(np.uint32),
            k_ref.reshape(cs["B"], cs["H_kv"], cs["D"]).view(np.uint32)),
            "k_cache rows must match rmsnorm_rope_run bit-exactly at qk_scale=1.0")


CUDA_STUB = (
    "#pragma once\n#include <stddef.h>\n#include <math.h>\n#include <stdint.h>\n"
    "typedef struct CUstream_st* cudaStream_t;\n"
    "struct float2 { float x, y; };\n"
    "struct float4 { float x, y, z, w; };\n"
    "inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }\n"
    "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
    "struct uint3 { unsigned x, y, z; };\n"
    "extern uint3 blockIdx, threadIdx;\n"
    "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
    "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
    "#define __launch_bounds__(...)\n"
    "inline void __syncthreads() {}\n"
    "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
    "template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }\n"
)


class RmsnormRopeKvWriteCudaContract(unittest.TestCase):
    def test_cuda_champion_syntax_and_launch_symbols(self) -> None:
        entries = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in entries if e["algo"] == "norms/rmsnorm_rope")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
            "rmsnorm_rope_cuda_launch")
        src = KERNEL_CU.read_text(encoding="utf-8")
        for sym in ("rmsnorm_rope_cuda_launch", "rmsnorm_rope_kv_write_cuda_launch"):
            self.assertRegex(src, rf'extern\s+"C"\s+void\s+{sym}\s*\(')
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stripped = re.sub(r"<<<[^>]+>>>", "", src)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_runtime.h").write_text(CUDA_STUB, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(stripped, encoding="utf-8")
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", tmp, str(cpp)],
                capture_output=True, text=True,
                env={**os.environ, "CCACHE_DISABLE": "1"})
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_nvcc_ptx_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [nvcc, *NVCC_FLAGS.split(), "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    stores = int(re.search(r"(\d+) bytes spill stores", line).group(1))
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
