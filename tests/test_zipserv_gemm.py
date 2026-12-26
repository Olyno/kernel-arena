"""Unit tests and compression/accuracy verification for gemm/zipserv_gemm (ZipServ TCA-TBE)."""

from __future__ import annotations

import atexit
import ctypes
import functools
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench  # noqa: E402
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "zipserv_gemm"
CPU_H = ALGO_DIR / "backends" / "cpu" / "zipserv_tbe_cpu.h"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CODEC_CUH = CUDA_DIR / "zipserv_tbe_codec.cuh"
CUDA_CU = CUDA_DIR / "champion.cu"
CHALLENGER_CU = ARENA_ROOT / "submissions" / "gemm" / "zipserv_gemm" / "cuda_sm121" / "tca_tbe_mma" / "challenger.cu"

DTYPE_BF16 = 0
DTYPE_E4M3 = 1
DTYPE_E5M2 = 2
TILE_8X8 = 1
TILE_16X64 = 2
MAX_LOC = 380
_MODEL_RE = re.compile(r"\b(glimmer|muse|qwen|deepseek|mistral|dflash|llama)\b", re.I)

CUDA_MOCK_HEADER = """\
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef struct CUstream_st* cudaStream_t;
typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    __builtin_memcpy(d, s, n);
    return cudaSuccess;
}
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
extern dim3 blockIdx, blockDim, threadIdx;
#define __global__
#define __device__
#define __host__
#define __shared__
#define __restrict__
#define __forceinline__ inline
#define __launch_bounds__(...)
inline void __syncthreads() {}
inline float __uint_as_float(uint32_t v) { float f; __builtin_memcpy(&f, &v, 4); return f; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline uint32_t __shfl_sync(unsigned, uint32_t v, int, int = 32) { return v; }
inline uint32_t __shfl_up_sync(unsigned, uint32_t v, unsigned, int = 32) { return v; }
inline float __shfl_down_sync(unsigned, float v, int, int = 32) { return v; }
inline unsigned __popcll(unsigned long long v) { return static_cast<unsigned>(__builtin_popcountll(v)); }
"""

BF16_MOCK_HEADER = """\
#pragma once
#include <stdint.h>
struct __nv_bfloat162 { uint32_t bits; };
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    uint32_t x = 0u, y = 0u;
    __builtin_memcpy(&x, &a, 4);
    __builtin_memcpy(&y, &b, 4);
    return __nv_bfloat162{(x >> 16u) | (y & 0xFFFF0000u)};
}
"""


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    bits = arr.astype(np.float32).view(np.uint32)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def bf16_u16_to_f32(bits: np.ndarray) -> np.ndarray:
    clean = np.where((bits & 0x7F80) == 0x7F80, np.uint16(0), bits)
    return (clean.astype(np.uint32) << 16).view(np.float32)


def fp8_to_f32(raw: np.ndarray, dtype: int) -> np.ndarray:
    flat = raw.reshape(-1)
    out = np.zeros(flat.shape[0], dtype=np.float32)
    for i, byte_val in enumerate(flat.tolist()):
        sign = -1.0 if (byte_val & 0x80) else 1.0
        if dtype == DTYPE_E4M3:
            exp_val = (byte_val >> 3) & 0x0F
            mant = byte_val & 0x07
            if exp_val == 15 and mant == 7:
                out[i] = 0.0
            elif exp_val == 0:
                out[i] = np.float32(sign * mant * (2.0 ** -9))
            else:
                out[i] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp_val - 7)))
        else:
            exp_val = (byte_val >> 2) & 0x1F
            mant = byte_val & 0x03
            if exp_val == 31:
                out[i] = 0.0
            elif exp_val == 0:
                out[i] = np.float32(sign * mant * (2.0 ** -16))
            else:
                out[i] = np.float32(sign * (1.0 + mant / 4.0) * (2.0 ** (exp_val - 15)))
    return out.reshape(raw.shape)


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="zipserv_cpu_"))
    atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or "cc"
    subprocess.run(
        [cc, "-std=c99", "-O2", "-pipe", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(CPU_C), "-lm", "-o", str(out)],
        check=True,
        env={**os.environ, "CCACHE_DISABLE": "1", "TMPDIR": str(tmp)},
    )
    lib = ctypes.CDLL(str(out))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    szp = ctypes.POINTER(ctypes.c_size_t)
    lib.zipserv_encode_cpu.restype = ctypes.c_int
    lib.zipserv_encode_cpu.argtypes = [
        u8p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, u8p, ctypes.c_size_t, szp,
    ]
    lib.zipserv_decode_cpu.restype = ctypes.c_int
    lib.zipserv_decode_cpu.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_uint32, ctypes.c_uint32]
    lib.zipserv_gemm_run.restype = None
    lib.zipserv_gemm_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p, u8p, f32p]
    return lib


def encode_bytes(raw: bytes, rows: int, cols: int, dtype: int, tile_kind: int, force_cw: int = 0) -> bytes:
    lib = load_cpu_lib()
    src = (ctypes.c_uint8 * max(len(raw), 1)).from_buffer_copy(raw if raw else b"\x00")
    out_len = ctypes.c_size_t(0)
    rc = lib.zipserv_encode_cpu(src, rows, cols, dtype, tile_kind, force_cw, None, 0, ctypes.byref(out_len))
    assert rc == 0, f"encode size probe failed for {(rows, cols, dtype, tile_kind, force_cw)}"
    buf = (ctypes.c_uint8 * out_len.value)()
    rc = lib.zipserv_encode_cpu(src, rows, cols, dtype, tile_kind, force_cw, buf, out_len.value, ctypes.byref(out_len))
    assert rc == 0, f"encode failed for {(rows, cols, dtype, tile_kind, force_cw)}"
    return bytes(buf[: out_len.value])


def decode_bytes(blob: bytes, rows: int, cols: int, dtype: int) -> bytes:
    lib = load_cpu_lib()
    elem_bytes = 2 if dtype == DTYPE_BF16 else 1
    out_len = rows * cols * elem_bytes
    src = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
    dst = (ctypes.c_uint8 * max(out_len, 1))()
    rc = lib.zipserv_decode_cpu(src, len(blob), dst, rows, cols)
    assert rc == 0, f"decode failed for {(rows, cols, dtype)}"
    return bytes(dst[:out_len])


def make_skewed_bf16(rows: int, cols: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    return f32_to_bf16_u16(w)


def make_skewed_fp8(rows: int, cols: int, dtype: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(rows, cols), dtype=np.uint8)
    if dtype == DTYPE_E4M3:
        exps = rng.choice(np.array([5, 6, 7, 8, 4, 9, 0], dtype=np.uint8), size=(rows, cols),
                          p=[0.30, 0.34, 0.22, 0.08, 0.03, 0.02, 0.01])
        mant = rng.integers(0, 8, size=(rows, cols), dtype=np.uint8)
        return ((signs << 7) | (exps << 3) | mant).astype(np.uint8)
    exps = rng.choice(np.array([12, 13, 14, 15, 11, 16, 0], dtype=np.uint8), size=(rows, cols),
                      p=[0.28, 0.35, 0.22, 0.09, 0.03, 0.02, 0.01])
    mant = rng.integers(0, 4, size=(rows, cols), dtype=np.uint8)
    return ((signs << 7) | (exps << 2) | mant).astype(np.uint8)


class TestZipServHygieneAndContracts(unittest.TestCase):
    def test_loc_spdx_no_model_names_and_launch_symbol(self) -> None:
        for path in (CPU_H, CPU_C, CODEC_CUH, CUDA_CU, CHALLENGER_CU):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), MAX_LOC, f"{path.name} exceeds {MAX_LOC} LoC")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIsNone(_MODEL_RE.search(text), f"model name leak in {path.name}")
        self.assertIsNone(_MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")))

        algos = bench.discover_algorithms(ARENA_ROOT)
        entry = next(a for a in algos if a["algo"] == "gemm/zipserv_gemm")
        self.assertEqual(bench.resolve_cuda_launch_symbol(CUDA_CU, entry["spec"], entry["id"]), "zipserv_gemm_cuda_launch")
        self.assertEqual(bench.resolve_cuda_launch_symbol(CHALLENGER_CU, entry["spec"], entry["id"]), "zipserv_gemm_cuda_launch")


class TestZipServCodecAndGemm(unittest.TestCase):
    def test_bit_exact_round_trip_bf16_and_fp8_distributions(self) -> None:
        rng = np.random.default_rng(1337)
        bf16_cases = {
            "skewed": make_skewed_bf16(33, 130, 1),
            "uniform": rng.integers(0, 65536, size=(16, 64), dtype=np.uint16),
            "zeros": np.zeros((16, 64), dtype=np.uint16),
            "edges": np.array(
                [0x0000, 0x8000, 0x0001, 0x007F, 0x8001, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC1, 0xFFFF] * 94,
                dtype=np.uint16,
            )[: 16 * 64].reshape(16, 64),
        }
        for name, mat in bf16_cases.items():
            for tile_kind in (TILE_8X8, TILE_16X64):
                for force_cw in (0, 2, 3):
                    blob = encode_bytes(mat.tobytes(), mat.shape[0], mat.shape[1], DTYPE_BF16, tile_kind, force_cw)
                    got = decode_bytes(blob, mat.shape[0], mat.shape[1], DTYPE_BF16)
                    self.assertEqual(got, mat.tobytes(), f"BF16 0-ULP mismatch: {name} tk={tile_kind} cw={force_cw}")

        for dtype in (DTYPE_E4M3, DTYPE_E5M2):
            fp8_cases = {
                "skewed": make_skewed_fp8(19, 130, dtype, 7 + dtype),
                "all_256": np.arange(256, dtype=np.uint8).reshape(16, 16),
                "zeros": np.zeros((16, 64), dtype=np.uint8),
                "subnormal": np.arange(0, 8, dtype=np.uint8).repeat(128).reshape(16, 64),
            }
            for name, mat in fp8_cases.items():
                for tile_kind in (TILE_8X8, TILE_16X64):
                    for force_cw in (0, 2, 3):
                        blob = encode_bytes(mat.tobytes(), mat.shape[0], mat.shape[1], dtype, tile_kind, force_cw)
                        got = decode_bytes(blob, mat.shape[0], mat.shape[1], dtype)
                        self.assertEqual(got, mat.tobytes(), f"FP8({dtype}) mismatch: {name} tk={tile_kind} cw={force_cw}")

    def test_lossless_compression_ratios(self) -> None:
        bf16 = make_skewed_bf16(256, 256, 42)
        bf16_blob = encode_bytes(bf16.tobytes(), 256, 256, DTYPE_BF16, TILE_16X64, force_cw=3)
        bf16_saving = 1.0 - (len(bf16_blob) / bf16.nbytes)
        self.assertGreater(bf16_saving, 0.25, f"expected >25% BF16 saving, got {bf16_saving:.2%}")

        e5m2 = make_skewed_fp8(256, 256, DTYPE_E5M2, 43)
        e5m2_blob = encode_bytes(e5m2.tobytes(), 256, 256, DTYPE_E5M2, TILE_16X64, force_cw=0)
        e5m2_saving = 1.0 - (len(e5m2_blob) / e5m2.nbytes)
        self.assertGreater(e5m2_saving, 0.22, f"expected >22% E5M2 saving, got {e5m2_saving:.2%}")

        e4m3 = make_skewed_fp8(256, 256, DTYPE_E4M3, 44)
        e4m3_blob = encode_bytes(e4m3.tobytes(), 256, 256, DTYPE_E4M3, TILE_16X64, force_cw=0)
        e4m3_saving = 1.0 - (len(e4m3_blob) / e4m3.nbytes)
        self.assertGreater(e4m3_saving, 0.15, f"expected >15% E4M3 saving, got {e4m3_saving:.2%}")

    def test_cpu_gemm_matches_dense_reference_m1_to_m64(self) -> None:
        lib = load_cpu_lib()
        rng = np.random.default_rng(99)
        for num_m in (1, 7, 16, 32, 64):
            input_x = rng.uniform(-0.5, 0.5, (num_m, 128)).astype(np.float32)
            for dtype in (DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2):
                if dtype == DTYPE_BF16:
                    mat = make_skewed_bf16(64, 128, 100 + num_m)
                    ref = (input_x @ bf16_u16_to_f32(mat).T).astype(np.float32)
                else:
                    mat = make_skewed_fp8(64, 128, dtype, 200 + num_m + dtype)
                    ref = (input_x @ fp8_to_f32(mat, dtype).T).astype(np.float32)
                for tile_kind in (TILE_8X8, TILE_16X64):
                    blob = encode_bytes(mat.tobytes(), 64, 128, dtype, tile_kind)
                    out = np.zeros((num_m, 64), dtype=np.float32)
                    lib.zipserv_gemm_run(
                        num_m, 64, 128,
                        input_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )
                    self.assertTrue(np.allclose(out, ref, atol=1e-4, rtol=1e-4), msg=(num_m, dtype, tile_kind))

    def test_cuda_mock_cpp17_strict_syntax_check(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")
        launch_stub = (
            "\nstatic inline void _zs_mock_launch(dim3, unsigned, size_t = 0, cudaStream_t = nullptr) {}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "cuda_runtime.h").write_text(CUDA_MOCK_HEADER + launch_stub, encoding="utf-8")
            (td / "cuda_bf16.h").write_text(BF16_MOCK_HEADER, encoding="utf-8")
            for src_path in (CUDA_CU, CHALLENGER_CU):
                cleaned = re.sub(
                    r"(\b\w+(?:<[^>]+>)?)\s*<<<([^>]+)>>>\s*\(",
                    r"_zs_mock_launch(\2); \1(",
                    src_path.read_text(encoding="utf-8"),
                )
                cpp = td / f"{src_path.stem}_check.cpp"
                cpp.write_text(cleaned, encoding="utf-8")
                proc = subprocess.run(
                    [gxx, "-std=c++17", "-pipe", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
                     "-fsyntax-only", "-I", str(td), "-I", str(CUDA_DIR), str(cpp)],
                    capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
                )
                self.assertEqual(proc.returncode, 0, f"{src_path.name} syntax failed:\n{proc.stderr}")


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestZipServGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        nvcc = find_nvcc()
        assert nvcc is not None
        strict = os.environ.get("ARENA_STRICT_PTX", "1") != "0"
        cls.rt = load_cudart()
        cls.libs = {}
        for name, src in (("champion", CUDA_CU), ("challenger", CHALLENGER_CU)):
            out_so = Path(tempfile.mkdtemp(prefix=f"zipserv_{name}_")) / f"{name}.so"
            flags = [
                nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
                "-Xptxas=-v,-Werror" if strict else "-Xptxas=-v",
                "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", str(src), "-o", str(out_so),
            ]
            res = subprocess.run(flags, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"nvcc {name} failed:\n{res.stdout}\n{res.stderr}")
            if strict:
                spills = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", res.stdout + res.stderr)
                assert not spills, f"PTX spills in {name}: {spills}"
            lib = ctypes.CDLL(str(out_so))
            lib.zipserv_gemm_cuda_launch.restype = None
            lib.zipserv_gemm_cuda_launch.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
            cls.libs[name] = lib

    def test_gpu_decode_and_gemm_parity(self) -> None:
        rt = self.rt
        rng = np.random.default_rng(77)
        for num_m in (1, 8, 16, 32, 64):
            input_x = rng.uniform(-0.5, 0.5, (num_m, 128)).astype(np.float32)
            mat = make_skewed_bf16(64, 128, 300 + num_m)
            blob = encode_bytes(mat.tobytes(), 64, 128, DTYPE_BF16, TILE_16X64)
            ref = (input_x @ bf16_u16_to_f32(mat).T).astype(np.float32)
            with (
                DeviceBuf(rt, input_x.nbytes) as dx,
                DeviceBuf(rt, len(blob)) as db,
                DeviceBuf(rt, num_m * 64 * 4) as dout,
            ):
                dx.copy_from_bytes(input_x.tobytes())
                db.copy_from_bytes(blob)
                for name, lib in self.libs.items():
                    lib.zipserv_gemm_cuda_launch(num_m, 64, 128, dx.ptr, db.ptr, dout.ptr, None)
                    self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                    got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(num_m, 64)
                    tol = 5e-2 if name == "challenger" else 1e-3
                    self.assertTrue(np.allclose(got, ref, atol=tol, rtol=tol), msg=(name, num_m))


if __name__ == "__main__":
    unittest.main(verbosity=2)
