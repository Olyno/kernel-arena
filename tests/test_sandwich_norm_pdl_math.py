"""Deterministic math harness for the fused centered sandwich norm package.

Compiles the arena CPU champion (`cc -std=c99 -O2 -Wall -Wextra -Werror
-shared -fPIC`, ccache disabled) and verifies both entrypoints against an
independent FP64 NumPy reference across offset flags, the w_next == NULL
skip path, optional output pointers, round-to-nearest-even BF16 bit
exactness and strict row independence (B=1 vs B=16/64 bit-identical rows),
plus the sm_121a champion's C++ syntax contract and both extern "C"
programmatic-dependent-launch symbols.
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

PKG = ARENA_ROOT / "algorithms" / "norms" / "sandwich_norm_pdl"
ORACLE_C = PKG / "backends" / "cpu" / "champion.c"
KERNEL_CU = PKG / "backends" / "cuda_sm121" / "champion.cu"
NVCC_FLAGS = "-O3 --use_fast_math -arch=sm_121a -Xptxas -v"

VP = ctypes.c_void_p
FP = ctypes.POINTER(ctypes.c_float)
_I4 = ctypes.c_int
_F4 = ctypes.c_float


def _cc() -> str:
    return (
        os.environ.get("CC")
        or shutil.which("cc")
        or shutil.which("gcc")
        or shutil.which("clang")
        or "cc"
    )


def _pack(x):
    return None if x is None else x.ctypes.data_as(VP)


def bf16_bits_np(f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even BF16 bits from float32, independent NumPy impl."""
    u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    one = np.uint32(1)
    t = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & one)
    out = ((t >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16)
    exp = (u >> np.uint32(23)) & np.uint32(0xFF)
    nan = (exp == np.uint32(0xFF)) & ((u & np.uint32(0x7FFFFF)) != np.uint32(0))
    if nan.any():
        out[nan] = (((u[nan] >> np.uint32(16)) | np.uint32(0x40)) & np.uint32(0xFFFF)).astype(np.uint16)
    return out


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


class SandwichNormPdlMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "sandwich_cpu.so"
        env = os.environ.copy()
        env["CCACHE_DISABLE"] = "1"
        build = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env=env,
        )
        if build.returncode != 0:
            raise RuntimeError(f"CPU oracle build failed:\n{build.stderr}")
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.sandwich_add_norm_pack_run.restype = None
        cls.lib.sandwich_add_norm_pack_run.argtypes = [_I4, _I4, _F4, _F4, _I4, VP, VP, VP, VP, VP, VP]
        cls.lib.sandwich_ffn_end_run.restype = None
        cls.lib.sandwich_ffn_end_run.argtypes = [_I4, _I4, _F4, _F4, _I4, _I4, VP, VP, VP, VP, VP, VP]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run_pack(self, B, H, eps_p, eps_n, uo, x, y, wp, wn, obf, of):
        self.lib.sandwich_add_norm_pack_run(
            B, H, eps_p, eps_n, uo, _pack(x), _pack(y), _pack(wp), _pack(wn),
            _pack(obf), _pack(of))

    def _run_ff_end(self, B, H, eps_p, eps_n, puo, fuo, x, y, wp, wn, obf, of):
        self.lib.sandwich_ffn_end_run(
            B, H, eps_p, eps_n, puo, fuo, _pack(x), _pack(y), _pack(wp),
            _pack(wn), _pack(obf), _pack(of))

    @staticmethod
    def _inputs(B, H, seed, with_next=True):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1.0, 1.0, size=(B, H)).astype(np.float32)
        y = rng.uniform(-1.0, 1.0, size=(B, H)).astype(np.float32)
        wp = rng.uniform(-0.2, 0.2, size=H).astype(np.float32)
        wn = rng.uniform(-0.2, 0.2, size=H).astype(np.float32) if with_next else None
        return x, y, wp, wn

    @staticmethod
    def _ref(x, y, wp, wn, eps_p, eps_n, puo, fuo):
        B, H = x.shape
        yd = y.astype(np.float64)
        rstd_p = 1.0 / np.sqrt(np.sum(yd * yd, axis=1) / H + eps_p)
        eff_p = (1.0 + wp.astype(np.float64)) if puo else wp.astype(np.float64)
        x_new = x.astype(np.float64) + yd * rstd_p[:, None] * eff_p[None, :]
        if wn is None:
            return x_new, None
        xd = x_new * x_new
        rstd_n = 1.0 / np.sqrt(np.sum(xd, axis=1) / H + eps_n)
        eff_n = (1.0 + wn.astype(np.float64)) if fuo else wn.astype(np.float64)
        out = x_new * rstd_n[:, None] * eff_n[None, :]
        return x_new, out

    def _assert_close(self, got, want, tag):
        g = np.asarray(got, dtype=np.float64)
        w = np.asarray(want, dtype=np.float64)
        err = np.abs(g - w) / (1.0 + np.abs(w))
        self.assertLessEqual(float(np.max(err)), 5e-6, f"{tag}: max rel err {float(np.max(err)):g}")

    def _check_case(self, fn, B, H, eps_p, eps_n, offsets, seed):
        puo, fuo = (offsets[0], offsets[0]) if fn == "pack" else (offsets[0], offsets[1])
        with_next = len(offsets) <= 2 or bool(offsets[2])
        x, y, wp, wn = self._inputs(B, H, seed, with_next=with_next)
        xw = np.ascontiguousarray(x).copy()
        obf = np.zeros(B * H, dtype=np.uint16)
        of = np.zeros(B * H, dtype=np.float32)
        if fn == "pack":
            self._run_pack(B, H, eps_p, eps_n, puo, xw, y, wp, wn, obf, of)
        else:
            self._run_ff_end(B, H, eps_p, eps_n, puo, fuo, xw, y, wp, wn, obf, of)
        x_ref, out_ref = self._ref(x, y, wp, wn, eps_p, eps_n, puo, fuo)
        self._assert_close(xw, x_ref, f"residual B={B} H={H} offsets={offsets}")
        if out_ref is None:
            return
        self._assert_close(of.reshape(B, H), out_ref, f"out_f32 B={B} H={H} offsets={offsets}")
        want_bits = bf16_bits_np(of.reshape(B, H))
        self.assertTrue(np.array_equal(obf.reshape(B, H), want_bits),
                        f"bf16 RNE bit-exactness failed B={B} H={H} offsets={offsets}")
        err = np.abs(bf16_to_f32(obf.reshape(B, H)) - out_ref) / (1.0 + np.abs(out_ref))
        self.assertLessEqual(float(np.max(err)), 4e-3, "bf16 value vs FP64 reference")

    def test_add_norm_pack_matches_fp64_reference(self) -> None:
        for H in (128, 4096, 6656):
            for uo in (0, 1):
                self._check_case("pack", 4, H, 1e-6, 1e-5, (uo,), seed=1000 + H + uo)

    def test_ffn_end_independent_final_offset(self) -> None:
        for H in (128, 4096, 6656):
            for puo, fuo in ((1, 0), (1, 1), (0, 0)):
                self._check_case("ff", 4, H, 1e-6, 1e-5, (puo, fuo), seed=2000 + H + 7 * puo + fuo)

    def test_w_next_null_skips_second_norm_and_pack(self) -> None:
        B, H = 4, 4096
        x, y, wp, _ = self._inputs(B, H, 31337, with_next=False)
        obf = np.full(B * H, 0xBEEF, dtype=np.uint16)
        of = np.full(B * H, np.nan, dtype=np.float32)
        xw = np.ascontiguousarray(x).copy()
        for uo in (0, 1):
            xw[:] = x
            obf[:] = 0xBEEF
            of[:] = np.nan
            self._run_pack(B, H, 1e-6, 1e-5, uo, xw, y, wp, None, obf, of)
            x_ref, _ = self._ref(x, y, wp, None, 1e-6, 1e-5, uo, uo)
            self._assert_close(xw, x_ref, f"w_next NULL residual uo={uo}")
            self.assertTrue(np.array_equal(obf, np.full(B * H, 0xBEEF, dtype=np.uint16)),
                            "w_next NULL must not touch out_bf16")
            self.assertTrue(np.all(np.isnan(of)), "w_next NULL must not touch out_f32")

    def test_optional_output_pointers(self) -> None:
        B, H = 3, 1024
        x, y, wp, wn = self._inputs(B, H, 4242)
        x_ref, out_ref = self._ref(x, y, wp, wn, 1e-6, 1e-5, 1, 1)
        obf = np.zeros(B * H, dtype=np.uint16)
        of = np.zeros(B * H, dtype=np.float32)
        xw = np.ascontiguousarray(x).copy()
        self._run_pack(B, H, 1e-6, 1e-5, 1, xw, y, wp, wn, obf, None)
        self._assert_close(xw, x_ref, "out_f32 NULL residual")
        err = np.abs(bf16_to_f32(obf.reshape(B, H)) - out_ref) / (1.0 + np.abs(out_ref))
        self.assertLessEqual(float(np.max(err)), 4e-3, "out_f32 NULL: bf16 vs reference")
        obf2 = np.full(B * H, 0xBEEF, dtype=np.uint16)
        xw = np.ascontiguousarray(x).copy()
        self._run_pack(B, H, 1e-6, 1e-5, 1, xw, y, wp, wn, None, of)
        self._assert_close(of.reshape(B, H), out_ref, "out_bf16 NULL out_f32")
        self.assertTrue(np.array_equal(obf2, np.full(B * H, 0xBEEF, dtype=np.uint16)),
                        "out_bf16 NULL must stay untouched")

    def test_bf16_rne_bit_exactness_and_ties(self) -> None:
        B, H = 2, 128
        for uo, seed in ((1, 5150), (0, 5151)):
            self._check_case("pack", B, H, 1e-6, 1e-5, (uo,), seed=seed)

    def test_strict_row_independence(self) -> None:
        for H in (4096, 6656):
            for B in (16, 64):
                x, y, wp, wn = self._inputs(B, H, 9000 + H + B)
                x_full = np.ascontiguousarray(x).copy()
                obf_full = np.zeros(B * H, dtype=np.uint16)
                of_full = np.zeros(B * H, dtype=np.float32)
                self._run_ff_end(B, H, 1e-6, 1e-5, 1, 0, x_full, y, wp, wn, obf_full, of_full)
                for row in range(B):
                    x1 = np.ascontiguousarray(x[row:row + 1]).copy()
                    y1 = np.ascontiguousarray(y[row:row + 1])
                    obf1 = np.zeros(H, dtype=np.uint16)
                    of1 = np.zeros(H, dtype=np.float32)
                    self._run_ff_end(1, H, 1e-6, 1e-5, 1, 0, x1, y1, wp, wn, obf1, of1)
                    self.assertTrue(np.array_equal(
                        x1[0].view(np.uint8), x_full[row].view(np.uint8)),
                        f"row-independence residual B={B} H={H} row={row}")
                    self.assertTrue(np.array_equal(
                        of1.view(np.uint8), of_full[row * H:(row + 1) * H].view(np.uint8)),
                        f"row-independence out_f32 B={B} H={H} row={row}")
                    self.assertTrue(np.array_equal(
                        obf1.view(np.uint8), obf_full[row * H:(row + 1) * H].view(np.uint8)),
                        f"row-independence bf16 B={B} H={H} row={row}")

    def test_cuda_champion_launch_symbols(self) -> None:
        src = KERNEL_CU.read_text(encoding="utf-8")
        syms = re.findall(r'extern\s+"C"\s+void\s+([A-Za-z_]\w*)\s*\(', src)
        self.assertIn("sandwich_add_norm_pack_cuda_launch", syms)
        self.assertIn("sandwich_ffn_end_cuda_launch", syms)
        spec = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in spec if e["algo"] == "norms/sandwich_norm_pdl")
        sym = bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"])
        self.assertEqual(sym, "sandwich_add_norm_pack_cuda_launch")

    def test_cuda_champion_syntax(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        stub = (
            "#pragma once\n#include <stddef.h>\n#include <math.h>\n#include <string.h>\n"
            "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "struct uint3 { unsigned x, y, z; };\n"
            "extern uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
            "#define __launch_bounds__(...)\n"
            "inline void __syncthreads() {}\n"
            "enum { cudaSuccess = 0 };\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "inline float __shfl_down_sync(unsigned, float v, unsigned) { return v; }\n"
            "inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }\n"
            "struct float4 { float x, y, z, w; };\n"
            "inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }\n"
            "struct uint2 { unsigned x, y; };\n"
            "inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }\n"
        )
        src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "cuda_runtime.h"
            hdr.write_text(stub, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(src, encoding="utf-8")
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            proc = subprocess.run(
                [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(cpp)],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_nvcc_ptx_spill_free_sm121a(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available on this host")
        flags = NVCC_FLAGS.split()
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [nvcc, *flags, "-c", str(KERNEL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in proc.stderr.splitlines():
                if "spill stores" in line:
                    stores = int(re.search(r"(\d+) bytes spill stores", line).group(1))
                    self.assertEqual(stores, 0, f"PTX register spills: {line}")


if __name__ == "__main__":
    unittest.main()
