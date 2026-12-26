"""Unit tests and bit-exact oracle verification for ZipFusion-NVFP4."""

from __future__ import annotations

import ctypes
import functools
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZF_DIR = ROOT / "submissions" / "gemm" / "nvfp4_gemm" / "cuda_sm121" / "zipfusion"
ZF_JSON = ZF_DIR / "submission.json"
ZF_H = ZF_DIR / "zipfusion_codec.h"
ZF_C = ZF_DIR / "zipfusion_oracle.c"
ZF_CU = ZF_DIR / "challenger.cu"

FORBIDDEN_FRAGMENTS = (
    "qw" + "en",
    "deep" + "seek",
    "lla" + "ma",
    "mis" + "tral",
    "glim" + "mer",
    "gem" + "ma",
    "clau" + "de",
    "gemi" + "ni",
)

E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_LUT = np.concatenate([E2M1_POS, -E2M1_POS]).astype(np.float32)


def pack_nibbles(nibs: np.ndarray) -> np.ndarray:
    """Pack uint8 nibbles [N, K] into NVFP4 bytes [N, K/2] (low = even col)."""
    nibs_u8 = (nibs & 0x0F).astype(np.uint8)
    return np.ascontiguousarray((nibs_u8[:, 0::2] | (nibs_u8[:, 1::2] << 4)).astype(np.uint8))


def e4m3_to_f32_arr(codes: np.ndarray) -> np.ndarray:
    c = codes.astype(np.uint32)
    exp = (c >> 3) & 0x0F
    man = c & 0x07
    sgn = np.where((c & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    sub = sgn * (man.astype(np.float32) / 512.0)
    norm = sgn * np.ldexp(1.0 + man.astype(np.float32) / 8.0, exp.astype(np.int32) - 7)
    out = np.where(exp == 0, sub, norm).astype(np.float32)
    return np.where((exp == 15) & (man == 7), 0.0, out).astype(np.float32)


def make_skewed_llm_nvfp4(rng: np.random.Generator, N: int, K: int, heavy: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic skewed LLM-like E2M1 nibbles and clustered E4M3 group-16 scales."""
    if heavy:
        probs = np.array([0.28, 0.16, 0.07, 0.03, 0.015, 0.008, 0.004, 0.003,
                          0.04, 0.16, 0.07, 0.03, 0.015, 0.008, 0.004, 0.003], dtype=np.float64)
    else:
        probs = np.array([0.19, 0.17, 0.09, 0.04, 0.02, 0.01, 0.005, 0.005,
                          0.03, 0.17, 0.09, 0.04, 0.02, 0.01, 0.005, 0.005], dtype=np.float64)
    probs = probs / probs.sum()
    nibs = rng.choice(16, size=(N, K), p=probs).astype(np.uint8)
    packed = pack_nibbles(nibs)

    ng = K // 16
    row_base = rng.integers(48, 72, size=(N, 1), dtype=np.int32)
    deltas = rng.choice(np.array([-2, -1, 0, 1, 2], dtype=np.int32), size=(N, ng), p=[0.04, 0.22, 0.48, 0.22, 0.04])
    scales = np.clip(row_base + deltas, 1, 126).astype(np.uint8)
    return packed, np.ascontiguousarray(scales)


@functools.lru_cache(maxsize=1)
def load_oracle_lib() -> ctypes.CDLL:
    import atexit, shutil
    tmp = Path(tempfile.mkdtemp(prefix="zipfusion_oracle_"))
    atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
    out = tmp / "zipfusion.so"
    cc = os.environ.get("CC", "cc")
    env = {**os.environ, "CCACHE_DISABLE": "1"}
    subprocess.run(
        [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ZF_C), "-lm", "-o", str(out)],
        check=True,
        env=env,
    )
    lib = ctypes.CDLL(str(out))
    up = ctypes.POINTER(ctypes.c_uint8)
    fp = ctypes.POINTER(ctypes.c_float)
    sp = ctypes.POINTER(ctypes.c_size_t)
    lib.zipfusion_max_encoded_bytes.restype = ctypes.c_size_t
    lib.zipfusion_max_encoded_bytes.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.zipfusion_encode_nvfp4.restype = ctypes.c_int
    lib.zipfusion_encode_nvfp4.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, up, up, up, ctypes.c_size_t, sp,
    ]
    lib.zipfusion_decode_nvfp4.restype = ctypes.c_int
    lib.zipfusion_decode_nvfp4.argtypes = [up, ctypes.c_size_t, up, up]
    lib.zipfusion_effective_bpw.restype = ctypes.c_double
    lib.zipfusion_effective_bpw.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    lib.zipfusion_gemm_ref.restype = ctypes.c_int
    lib.zipfusion_gemm_ref.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, fp, up, ctypes.c_size_t, fp]
    return lib


class TestZipFusionHygiene(unittest.TestCase):
    def test_loc_and_metadata(self):
        self.assertTrue(ZF_JSON.is_file())
        meta = json.loads(ZF_JSON.read_text(encoding="utf-8"))
        self.assertEqual(meta["algo"], "gemm/nvfp4_gemm")
        self.assertEqual(meta["backend"], "cuda_sm121")
        self.assertEqual(meta["entry_point"], "challenger.cu")
        self.assertEqual(meta["symbol"], "zipfusion_nvfp4_gemm_launch")
        self.assertIn("-Xptxas=-v,-Werror", meta["compile_flags"])

        for path in (ZF_H, ZF_C, ZF_CU):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 380, path.name)
            lower = text.lower()
            for tok in FORBIDDEN_FRAGMENTS:
                self.assertNotIn(tok, lower, f"forbidden token in {path.name}")
            self.assertIsNone(re.search(r"\bmsi\b", text, re.IGNORECASE), path.name)

    def test_cuda_host_syntax_check(self):
        cu_src = ZF_CU.read_text(encoding="utf-8")
        cu_src = re.sub(r'#include\s+<cuda_[^>]+>', "", cu_src)
        cu_src = re.sub(r'<<<.*?>>>', "", cu_src, flags=re.S)
        mock_hdr = r"""
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#define __host__
#define __device__
#define __forceinline__ inline
#define __global__
#define __restrict__
#define __launch_bounds__(...)
#define __shared__
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1) : x(a), y(b), z(c) {} };
static dim3 blockIdx, gridDim, threadIdx;
typedef int cudaError_t;
static constexpr cudaError_t cudaSuccess = 0;
typedef void *cudaStream_t;
inline void __syncthreads() {}
inline float __uint_as_float(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
template <typename T> inline T __ldg(const T *p) { return *p; }
template <typename T> inline T __shfl_down_sync(unsigned, T v, int) { return v; }
inline float atomicAdd(float *p, float v) { return (*p += v) - v; }
inline cudaError_t cudaMemsetAsync(void *, int, size_t, cudaStream_t) { return 0; }
inline cudaError_t cudaGetLastError(void) { return 0; }
"""
        gxx = subprocess.run(
            [
                "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-unused-variable",
                f"-I{ZF_DIR}", "-x", "c++", "-fsyntax-only", "-",
            ],
            input=mock_hdr + cu_src,
            text=True,
            capture_output=True,
            env={**os.environ, "CCACHE_DISABLE": "1"},
        )
        self.assertEqual(gxx.returncode, 0, gxx.stderr)


class TestZipFusionOracle(unittest.TestCase):
    def _roundtrip(self, packed: np.ndarray, scales: np.ndarray, scale2: float = 0.01) -> tuple[bytes, float]:
        lib = load_oracle_lib()
        up = ctypes.POINTER(ctypes.c_uint8)
        N, K_half = packed.shape
        K = K_half * 2
        cap = lib.zipfusion_max_encoded_bytes(N, K, 16)
        buf = np.zeros(cap, dtype=np.uint8)
        out_sz = ctypes.c_size_t(0)
        rc = lib.zipfusion_encode_nvfp4(
            N, K, 16, ctypes.c_float(scale2),
            packed.ctypes.data_as(up), scales.ctypes.data_as(up),
            buf.ctypes.data_as(up), cap, ctypes.byref(out_sz),
        )
        self.assertEqual(rc, 0)
        enc_bytes = bytes(buf[: out_sz.value])
        bpw = float(lib.zipfusion_effective_bpw(out_sz.value, N, K))

        dec_p = np.zeros_like(packed)
        dec_s = np.zeros_like(scales)
        dec_buf = np.frombuffer(enc_bytes, dtype=np.uint8)
        rc = lib.zipfusion_decode_nvfp4(
            dec_buf.ctypes.data_as(up), len(enc_bytes),
            dec_p.ctypes.data_as(up), dec_s.ctypes.data_as(up),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(np.array_equal(dec_p, packed), "nibble mismatch")
        self.assertTrue(np.array_equal(dec_s, scales), "scale mismatch")
        return enc_bytes, bpw

    def test_skewed_llm_bpw_and_bit_exact(self):
        rng = np.random.default_rng(4202)
        packed, scales = make_skewed_llm_nvfp4(rng, 256, 2048, heavy=False)
        _, bpw = self._roundtrip(packed, scales)
        self.assertLessEqual(bpw, 3.60, f"skewed bpw={bpw:.4f} > 3.60")

        packed_h, scales_h = make_skewed_llm_nvfp4(rng, 256, 2048, heavy=True)
        _, bpw_h = self._roundtrip(packed_h, scales_h)
        self.assertLessEqual(bpw_h, 3.30, f"heavy skewed bpw={bpw_h:.4f} > 3.30")

    def test_uniform_and_edge_cases_bit_exact(self):
        rng = np.random.default_rng(99)
        packed_u = rng.integers(0, 256, size=(64, 512), dtype=np.uint8)
        scales_u = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        _, bpw_u = self._roundtrip(packed_u, scales_u)
        self.assertLessEqual(bpw_u, 4.70, f"uniform incompressible bpw={bpw_u:.4f}")

        # All-zero, max-edge, alternating signed zero, and single-group outlier.
        zeros_p = np.zeros((32, 64), dtype=np.uint8)
        zeros_s = np.zeros((32, 8), dtype=np.uint8)
        self._roundtrip(zeros_p, zeros_s)

        max_p = np.full((32, 64), 0xFF, dtype=np.uint8)
        max_s = np.full((32, 8), 0x7E, dtype=np.uint8)
        self._roundtrip(max_p, max_s)

        sz_p = np.full((16, 64), 0x80, dtype=np.uint8)
        sz_s = np.full((16, 8), 60, dtype=np.uint8)
        sz_s[:, 3] = 120
        self._roundtrip(sz_p, sz_s)

    def test_gemm_ref_exact_parity_verify_shape(self):
        lib = load_oracle_lib()
        rng = np.random.default_rng(777)
        M, N, K = 16, 64, 128
        scale2 = 0.02
        packed, scales = make_skewed_llm_nvfp4(rng, N, K, heavy=False)
        enc_bytes, _ = self._roundtrip(packed, scales, scale2=scale2)
        enc_arr = np.frombuffer(enc_bytes, dtype=np.uint8)
        a = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)

        # Independent NumPy reference from raw NVFP4 weights.
        lo = E2M1_LUT[packed & 0x0F]
        hi = E2M1_LUT[(packed >> 4) & 0x0F]
        w_n = np.empty((N, K), dtype=np.float32)
        w_n[:, 0::2] = lo
        w_n[:, 1::2] = hi
        sc_f = e4m3_to_f32_arr(scales) * np.float32(scale2)
        w_deq = (w_n.reshape(N, K // 16, 16) * sc_f[:, :, None]).reshape(N, K)
        ref = a @ w_deq.T

        out = np.zeros((M, N), dtype=np.float32)
        up = ctypes.POINTER(ctypes.c_uint8)
        fp = ctypes.POINTER(ctypes.c_float)
        rc = lib.zipfusion_gemm_ref(
            M, N, K, a.ctypes.data_as(fp), enc_arr.ctypes.data_as(up), len(enc_bytes), out.ctypes.data_as(fp),
        )
        self.assertEqual(rc, 0)
        max_err = float(np.max(np.abs(out - ref)))
        self.assertLess(max_err, 1e-5, f"gemm max_err={max_err}")

    def test_non_1024_multiple_shapes_and_partial_warp(self):
        rng = np.random.default_rng(1337)
        for N, K in ((64, 1536), (32, 6656), (33, 4096)):
            packed, scales = make_skewed_llm_nvfp4(rng, N, K, heavy=False)
            _, bpw = self._roundtrip(packed, scales)
            self.assertLessEqual(bpw, 3.60, f"shape {N}x{K} bpw={bpw:.4f} > 3.60")

    def test_malformed_buffer_rejected(self):
        lib = load_oracle_lib()
        up = ctypes.POINTER(ctypes.c_uint8)
        rng = np.random.default_rng(55)
        packed, scales = make_skewed_llm_nvfp4(rng, 16, 128, heavy=False)
        enc_bytes, _ = self._roundtrip(packed, scales)
        out_p = np.zeros_like(packed)
        out_s = np.zeros_like(scales)

        # Truncated payload.
        trunc = np.frombuffer(enc_bytes[:-4], dtype=np.uint8)
        self.assertNotEqual(lib.zipfusion_decode_nvfp4(trunc.ctypes.data_as(up), len(trunc), out_p.ctypes.data_as(up), out_s.ctypes.data_as(up)), 0)

        # Div-by-zero group_size = 0.
        bad_g = bytearray(enc_bytes)
        bad_g[16:20] = (0).to_bytes(4, "little")
        bg_arr = np.frombuffer(bad_g, dtype=np.uint8)
        self.assertNotEqual(lib.zipfusion_decode_nvfp4(bg_arr.ctypes.data_as(up), len(bg_arr), out_p.ctypes.data_as(up), out_s.ctypes.data_as(up)), 0)

        # Bad nib_bytes < 4 on non-bypass chunk descriptor.
        bad_cd = bytearray(enc_bytes)
        bad_cd[128 + 4:128 + 6] = (2).to_bytes(2, "little")
        bad_cd[128 + 7] = 0
        bc_arr = np.frombuffer(bad_cd, dtype=np.uint8)
        self.assertNotEqual(lib.zipfusion_decode_nvfp4(bc_arr.ctypes.data_as(up), len(bc_arr), out_p.ctypes.data_as(up), out_s.ctypes.data_as(up)), 0)

        # Scale OOB escape when payload_bytes is corrupted downward.
        bad_pl = bytearray(enc_bytes)
        bad_pl[36:40] = (4).to_bytes(4, "little")
        bp_arr = np.frombuffer(bad_pl, dtype=np.uint8)
        self.assertNotEqual(lib.zipfusion_decode_nvfp4(bp_arr.ctypes.data_as(up), len(bp_arr), out_p.ctypes.data_as(up), out_s.ctypes.data_as(up)), 0)

        # Verify CUDA kernel keeps __shfl_down_sync outside active-only early return.
        cu_src = ZF_CU.read_text(encoding="utf-8")
        self.assertIn("const bool active = cid < total_chunks;", cu_src)
        self.assertNotIn("cid >= total_chunks) return;", cu_src)


if __name__ == "__main__":
    unittest.main()
