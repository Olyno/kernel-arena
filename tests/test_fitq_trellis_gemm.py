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
ROT_PROLOGUE_CUH = CUDA_DIR / "fitq_rot_prologue.cuh"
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


def _py_largest_pow2_divisor(cols: int, max_block: int) -> int:
    if cols <= 0 or max_block <= 0 or (max_block & (max_block - 1)) != 0 or max_block > 128:
        raise ValueError(f"invalid (cols={cols}, max_block={max_block})")
    block = 1
    while block * 2 <= max_block and cols % (block * 2) == 0:
        block *= 2
    return block


def _py_hadamard(block: int) -> np.ndarray:
    mat = np.ones((1, 1), dtype=np.float64)
    inv_sqrt2 = 0.5 ** 0.5
    while mat.shape[0] < block:
        top = np.concatenate((mat, mat), axis=1)
        bot = np.concatenate((mat, -mat), axis=1)
        mat = np.concatenate((top, bot), axis=0) * inv_sqrt2
    return mat.astype(np.float32)


def _py_rotate_activations(
    x: np.ndarray,
    block_size: int,
    in_scale: np.ndarray | None,
    signs: np.ndarray | None,
) -> np.ndarray:
    cols = x.shape[-1]
    eff_block = _py_largest_pow2_divisor(cols, block_size)
    out = x.astype(np.float32).copy()
    if in_scale is not None:
        out = out / np.maximum(in_scale.astype(np.float32), np.float32(1e-8))
    if eff_block < 2:
        return out
    if signs is not None:
        out = out * signs.astype(np.float32)
    mat = _py_hadamard(eff_block)
    blocks = out.reshape(-1, cols // eff_block, eff_block)
    return (blocks @ mat.T).reshape(x.shape).astype(np.float32)


def _py_rotate_weight(
    w: np.ndarray,
    block_size: int,
    in_scale: np.ndarray | None,
    signs: np.ndarray | None,
) -> np.ndarray:
    cols = w.shape[-1]
    eff_block = _py_largest_pow2_divisor(cols, block_size)
    out = w.astype(np.float32).copy()
    if in_scale is not None:
        out = out * in_scale.astype(np.float32)[None, :]
    if eff_block < 2:
        return out
    if signs is not None:
        out = out * signs.astype(np.float32)[None, :]
    mat = _py_hadamard(eff_block)
    blocks = out.reshape(-1, cols // eff_block, eff_block)
    return (blocks @ mat.T).reshape(w.shape).astype(np.float32)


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
        cls.lib.fitq_effective_block_size.argtypes = [ctypes.c_int, ctypes.c_int]
        cls.lib.fitq_effective_block_size.restype = ctypes.c_int
        cls.lib.fitq_rotate_activations_row.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.fitq_rotate_activations_row.restype = ctypes.c_int
        cls.lib.fitq_trellis_gemm_rot_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.fitq_trellis_gemm_rot_run.restype = ctypes.c_int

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

    def test_rotation_fwht_flatquant_parity_and_fallbacks(self) -> None:
        cases = (
            (128, 2, True, True),
            (128, 4, False, True),
            (128, 8, True, False),
            (128, 16, True, True),
            (128, 32, True, False),
            (128, 64, False, True),
            (256, 128, True, True),
            (128, 128, False, False),
            (128, 1, True, True),
            (48, 128, True, True),
            (15, 128, True, True),
        )
        for cols, block_size, use_scale, use_signs in cases:
            with self.subTest(K=cols, B=block_size, scale=use_scale, signs=use_signs):
                rng = np.random.default_rng(7100 + cols + block_size)
                x_row = rng.uniform(-1.5, 1.5, size=cols).astype(np.float32)
                in_scale = rng.uniform(0.25, 4.0, size=cols).astype(np.float32) if use_scale else None
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=cols) if use_signs else None
                got = np.zeros(cols, dtype=np.float32)
                rc = self.lib.fitq_rotate_activations_row(
                    cols,
                    block_size,
                    in_scale.ctypes.data if in_scale is not None else None,
                    signs.ctypes.data if signs is not None else None,
                    x_row.ctypes.data,
                    got.ctypes.data,
                )
                self.assertEqual(rc, 0)
                want = _py_rotate_activations(x_row, block_size, in_scale, signs)
                self.assertEqual(
                    self.lib.fitq_effective_block_size(cols, block_size),
                    _py_largest_pow2_divisor(cols, block_size),
                )
                self.assertLess(float(np.max(np.abs(got - want))), 1e-4)

                # Orthogonal equivalence: X' @ W'^T == X @ W^T.
                if cols >= 16:
                    w_mat = rng.uniform(-0.5, 0.5, size=(12, cols)).astype(np.float32)
                    w_rot = _py_rotate_weight(w_mat, block_size, in_scale, signs)
                    dot_rot = got @ w_rot.T
                    dot_raw = x_row @ w_mat.T
                    self.assertLess(float(np.max(np.abs(dot_rot - dot_raw))), 1e-4)

    def test_invalid_block_size_rejected(self) -> None:
        m, n, k, mode, unit = 1, 64, 128, 1, MODES[1][6]
        streams = _det_streams(mode, n, k, 6999)
        s_row = np.ones(n, dtype=np.float32)
        x = np.ones((m, k), dtype=np.float32)
        for bad_block in (0, -16, 96, 256):
            with self.subTest(block_size=bad_block):
                self.assertEqual(self.lib.fitq_effective_block_size(k, bad_block), 0)
                rot_buf = np.full(k, -99.0, dtype=np.float32)
                self.assertEqual(
                    self.lib.fitq_rotate_activations_row(k, bad_block, None, None, x.ctypes.data, rot_buf.ctypes.data),
                    -1,
                )
                self.assertTrue(np.all(rot_buf == -99.0))
                out = np.full((m, n), -99.0, dtype=np.float32)
                self.assertEqual(
                    self.lib.fitq_trellis_gemm_rot_run(
                        m, n, k, mode, ctypes.c_float(unit), bad_block,
                        streams.ctypes.data, s_row.ctypes.data, None, None, x.ctypes.data, out.ctypes.data,
                    ),
                    -1,
                )
                self.assertTrue(np.all(out == -99.0))

    def test_oracle_rot_gemm_matches_python_reference(self) -> None:
        for mode, name, _, _, _, centre, unit in MODES:
            for m, n, k, block_size, use_scale, use_signs in (
                (1, 64, 128, 128, True, True),
                (4, 64, 128, 64, False, True),
                (8, 64, 48, 128, True, False),
                (2, 64, 64, 1, True, True),
            ):
                with self.subTest(mode=name, M=m, K=k, B=block_size):
                    rng = np.random.default_rng(5200 + mode * 29 + m + k)
                    streams = _det_streams(mode, n, k, 6100 + mode * 19 + m + k)
                    s_row = rng.uniform(0.02, 0.25, size=n).astype(np.float32)
                    in_scale = rng.uniform(0.25, 4.0, size=k).astype(np.float32) if use_scale else None
                    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k) if use_signs else None
                    x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
                    out = np.zeros((m, n), dtype=np.float32)
                    rc = self.lib.fitq_trellis_gemm_rot_run(
                        m, n, k, mode, ctypes.c_float(unit), block_size,
                        streams.ctypes.data, s_row.ctypes.data,
                        in_scale.ctypes.data if in_scale is not None else None,
                        signs.ctypes.data if signs is not None else None,
                        x.ctypes.data, out.ctypes.data,
                    )
                    self.assertEqual(rc, 0)
                    x_rot = _py_rotate_activations(x, block_size, in_scale, signs)
                    q = _py_decode_matrix(mode, streams, n, k).astype(np.float32)
                    w_fp32 = ((q - np.float32(centre)) * np.float32(unit)) * s_row[:, None]
                    want = x_rot @ w_fp32.T
                    self.assertLess(float(np.max(np.abs(out - want))), 1e-4)

    def test_warp_fwht_exact_all_blocks_and_failing_shapes(self) -> None:
        # Exact 32-lane register-only float4 FWHT simulation matching fwht_block128_warp.
        def sim_load_rot_x128_warp(
            k_base: int, cols: int, eff_block: int,
            in_scale: np.ndarray | None, signs: np.ndarray | None, x_row: np.ndarray,
        ) -> np.ndarray:
            buf = np.zeros((32, 4), dtype=np.float32)
            for lane in range(32):
                col = k_base + (lane << 2)
                if col < cols:
                    seg = x_row[col : col + 4].astype(np.float32).copy()
                    if in_scale is not None:
                        seg = seg / np.maximum(in_scale[col : col + 4].astype(np.float32), np.float32(1e-8))
                    if signs is not None and eff_block >= 2:
                        seg = seg * signs[col : col + 4].astype(np.float32)
                    buf[lane] = seg
            if eff_block <= 1:
                return buf.reshape(-1)
            # Stage 1 (offset 1, in-register).
            buf = np.stack((buf[:, 0] + buf[:, 1], buf[:, 0] - buf[:, 1], buf[:, 2] + buf[:, 3], buf[:, 2] - buf[:, 3]), axis=1)
            # Stage 2 (offset 2, in-register).
            if eff_block >= 4:
                buf = np.stack((buf[:, 0] + buf[:, 2], buf[:, 1] + buf[:, 3], buf[:, 0] - buf[:, 2], buf[:, 1] - buf[:, 3]), axis=1)
            # Stages 3..7 (offsets 4..64 -> warp-shuffle offsets 1..16).
            for off_lane in (1, 2, 4, 8, 16):
                if (off_lane << 2) < eff_block:
                    partner = buf[np.arange(32) ^ off_lane]
                    hi = ((np.arange(32) & off_lane) != 0)[:, None]
                    buf = np.where(hi, partner - buf, buf + partner)
            return (buf * np.float32(1.0 / np.sqrt(float(eff_block)))).reshape(-1)

        cases = (
            (1, 256, 128, True, True),
            (1, 192, 128, False, True),
            (32, 512, 64, True, False),
            (64, 512, 128, True, True),
            (33, 256, 32, True, True),
            (1, 128, 1, True, True),
            (1, 128, 2, True, True),
            (1, 128, 4, False, True),
            (1, 128, 8, True, False),
            (1, 128, 16, True, True),
            (1, 128, 32, True, True),
            (1, 128, 64, True, False),
            (1, 128, 128, True, True),
            (2, 48, 128, True, True),
        )
        for rows, cols, block_size, use_scale, use_signs in cases:
            with self.subTest(M=rows, K=cols, B=block_size, scale=use_scale, signs=use_signs):
                rng = np.random.default_rng(9300 + rows * 17 + cols + block_size)
                x = rng.uniform(-1.0, 1.0, size=(rows, cols)).astype(np.float32)
                in_scale = rng.uniform(0.25, 4.0, size=cols).astype(np.float32) if use_scale else None
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=cols) if use_signs else None
                eff = _py_largest_pow2_divisor(cols, block_size)
                got = np.zeros_like(x)
                for row in range(rows):
                    for k_base in range(0, cols, 128):
                        chunk = sim_load_rot_x128_warp(k_base, cols, eff, in_scale, signs, x[row])
                        take = min(128, cols - k_base)
                        got[row, k_base : k_base + take] = chunk[:take]
                want = _py_rotate_activations(x, block_size, in_scale, signs)
                self.assertTrue(np.isfinite(got).all())
                self.assertLess(float(np.max(np.abs(got - want))), 1e-4)


class FitqTrellisContract(unittest.TestCase):
    def test_files_within_loc_budget(self) -> None:
        for path in (ORACLE_C, KERNEL_CU, DECODE_CUH, GEMM_TC_CUH, GEMV_GEMM_CUH, ROT_PROLOGUE_CUH):
            lines = len(path.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(lines, 380, f"{path.name}: {lines} lines > 380")

    def test_launch_symbols_and_sync_check(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/fitq_trellis_gemm")
        self.assertEqual(bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]), "fitq_trellis_gemm_cuda_launch")
        txt = KERNEL_CU.read_text(encoding="utf-8")
        self.assertRegex(txt, r'extern\s+"C"\s+void\s+fitq_trellis_gemm_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+void\s+fitq_trellis_gemm_bf16_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_rot_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_rot_bf16_cuda_launch\s*\(')
        self.assertIn("cudaGetLastError()", txt)
        report = bench.run_sync_check(ARENA_ROOT)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")

    def test_cuda_stub_syntax_check(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("No C++ compiler available for CUDA stub syntax check")
        cuda_stub = (
            "#pragma once\n#include <stdint.h>\n#include <math.h>\n#include <stddef.h>\n"
            "using cudaStream_t = void*; using cudaError_t = int;\n"
            "constexpr cudaError_t cudaSuccess = 0;\n"
            "constexpr cudaError_t cudaErrorInvalidValue = 1;\n"
            "constexpr cudaError_t cudaErrorMemoryAllocation = 2;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned x_=1, unsigned y_=1, unsigned z_=1): x(x_), y(y_), z(z_) {} };\n"
            "struct float2 { float x, y; }; struct float4 { float x, y, z, w; };\n"
            "struct uint2 { unsigned x, y; }; struct uint4 { unsigned x, y, z, w; };\n"
            "inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }\n"
            "inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }\n"
            "inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }\n"
            "struct _T { int x, y, z; }; inline _T threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1};\n"
            "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
            "#define __forceinline__ inline\n#define __launch_bounds__(...)\n#define __restrict__\n"
            "#define __align__(x)\n"
            "inline void __syncthreads() {}\n"
            "inline unsigned __shfl_sync(unsigned, unsigned v, int) { return v; }\n"
            "inline float __shfl_xor_sync(unsigned, float v, int) { return v; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline cudaError_t cudaMalloc(T** p, size_t) { *p = nullptr; return cudaSuccess; }\n"
            "inline cudaError_t cudaFree(void*) { return cudaSuccess; }\n"
            "inline cudaError_t cudaGetLastError() { return cudaSuccess; }\n"
        )
        fp16_stub = (
            "#pragma once\n#include <stdint.h>\n#include <cuda_runtime.h>\n"
            "struct __half { uint16_t bits; };\n"
            "struct __half2 { uint32_t bits; };\n"
            "inline __half2 __floats2half2_rn(float, float) { return {0u}; }\n"
            "inline float2 __half22float2(__half2) { return {0.0f, 0.0f}; }\n"
        )
        bf16_stub = (
            "#pragma once\n#include <stdint.h>\n"
            "struct __nv_bfloat16 { uint16_t bits; };\n"
            "inline __nv_bfloat16 __float2bfloat16_rn(float) { return {0u}; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            (tp / "cuda_runtime.h").write_text(cuda_stub, encoding="utf-8")
            (tp / "cuda_fp16.h").write_text(fp16_stub, encoding="utf-8")
            (tp / "cuda_bf16.h").write_text(bf16_stub, encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
            syntax_cpp = tp / "champion_syntax.cpp"
            syntax_cpp.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [cxx, "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Wno-unused-parameter", "-fsyntax-only", "-I", str(tp), "-I", str(CUDA_DIR), str(syntax_cpp)],
                capture_output=True, text=True, env=_env(),
            )
            self.assertEqual(proc.returncode, 0, f"CUDA stub syntax check failed:\n{proc.stderr}")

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
        for sym in ("fitq_trellis_gemm_rot_cuda_launch", "fitq_trellis_gemm_rot_bf16_cuda_launch"):
            fn = getattr(cls.gpu, sym)
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
        cls.cpu.fitq_trellis_gemm_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.cpu.fitq_trellis_gemm_run.restype = None
        cls.cpu.fitq_trellis_gemm_rot_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.cpu.fitq_trellis_gemm_rot_run.restype = ctypes.c_int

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

    def _run_rot_case(
        self,
        m: int,
        n: int,
        k: int,
        mode: int,
        unit: float,
        block_size: int,
        *,
        use_scale: bool,
        use_signs: bool,
        bf16: bool = False,
        x_offset_bytes: int = 0,
    ):
        rng = np.random.default_rng(8100 + mode * 53 + m * 7 + k + block_size + x_offset_bytes)
        streams = _det_streams(mode, n, k, 8700 + mode * 41 + m + k)
        s_row = rng.uniform(0.02, 0.25, size=n).astype(np.float32)
        in_scale = rng.uniform(0.25, 4.0, size=k).astype(np.float32) if use_scale else None
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k) if use_signs else None
        x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
        out_bytes = m * n * (2 if bf16 else 4)
        streams_buf = cuda_harness.DeviceBuf(self.cudart, streams.nbytes)
        s_row_buf = cuda_harness.DeviceBuf(self.cudart, s_row.nbytes)
        x_payload = (b"\x00" * x_offset_bytes) + x.tobytes()
        x_buf = cuda_harness.DeviceBuf(self.cudart, len(x_payload))
        scale_buf = cuda_harness.DeviceBuf(self.cudart, in_scale.nbytes) if in_scale is not None else None
        signs_buf = cuda_harness.DeviceBuf(self.cudart, signs.nbytes) if signs is not None else None
        out_buf = cuda_harness.DeviceBuf(self.cudart, out_bytes)
        try:
            streams_buf.copy_from_bytes(streams.tobytes())
            s_row_buf.copy_from_bytes(s_row.tobytes())
            x_buf.copy_from_bytes(x_payload)
            if scale_buf is not None and in_scale is not None:
                scale_buf.copy_from_bytes(in_scale.tobytes())
            if signs_buf is not None and signs is not None:
                signs_buf.copy_from_bytes(signs.tobytes())
            x_ptr = ctypes.c_void_p((x_buf.ptr.value or 0) + x_offset_bytes)
            fn = self.gpu.fitq_trellis_gemm_rot_bf16_cuda_launch if bf16 else self.gpu.fitq_trellis_gemm_rot_cuda_launch
            rc = fn(
                m, n, k, mode, ctypes.c_float(unit), block_size,
                streams_buf.ptr, s_row_buf.ptr,
                scale_buf.ptr if scale_buf is not None else None,
                signs_buf.ptr if signs_buf is not None else None,
                x_ptr, out_buf.ptr, None,
            )
            self.assertEqual(rc, 0, f"CUDA launch failed: rc={rc}")
            self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA execution failed")
            raw = out_buf.copy_to_bytes(out_bytes)
        finally:
            out_buf.close()
            if signs_buf is not None:
                signs_buf.close()
            if scale_buf is not None:
                scale_buf.close()
            x_buf.close()
            s_row_buf.close()
            streams_buf.close()
        got = _bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).copy()) if bf16 else np.frombuffer(raw, dtype=np.float32).copy()
        ref = np.zeros(m * n, dtype=np.float32)
        cpu_rc = self.cpu.fitq_trellis_gemm_rot_run(
            m, n, k, mode, ctypes.c_float(unit), block_size,
            streams.ctypes.data, s_row.ctypes.data,
            in_scale.ctypes.data if in_scale is not None else None,
            signs.ctypes.data if signs is not None else None,
            x.ctypes.data, ref.ctypes.data,
        )
        self.assertEqual(cpu_rc, 0)
        return got, ref

    def test_rot_parity_and_null_variants(self) -> None:
        tol = SPEC["tolerances"]
        for mode, name, _, _, _, _, unit in MODES:
            for m, n, k, block_size, use_scale, use_signs, x_off in (
                (1, 256, 256, 128, True, True, 0),
                (1, 256, 192, 128, False, True, 0),
                (1, 48, 256, 128, True, True, 0),
                (1, 128, 256, 32, True, True, 4),
                (1, 128, 128, 2, True, True, 0),
                (1, 128, 128, 4, False, True, 0),
                (1, 128, 128, 8, True, False, 0),
                (1, 128, 128, 16, True, True, 0),
                (32, 256, 512, 64, True, False, 0),
                (33, 48, 256, 32, True, True, 4),
                (64, 256, 512, 128, True, True, 0),
                (8, 64, 48, 128, True, True, 0),
                (1, 128, 128, 1, False, False, 0),
            ):
                with self.subTest(mode=name, M=m, N=n, K=k, B=block_size, scale=use_scale, signs=use_signs, x_off=x_off):
                    got, ref = self._run_rot_case(
                        m, n, k, mode, unit, block_size,
                        use_scale=use_scale, use_signs=use_signs, bf16=False, x_offset_bytes=x_off,
                    )
                    max_abs = float(np.max(np.abs(got - ref)))
                    rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                    self.assertLessEqual(max_abs, tol["max_abs_err"], f"max_abs={max_abs}")
                    self.assertLessEqual(rel_l2, tol["rel_l2"], f"rel_l2={rel_l2}")

    def test_rot_invalid_block_size_returns_error(self) -> None:
        m, n, k, mode, unit = 1, 64, 128, 1, MODES[1][6]
        streams = _det_streams(mode, n, k, 9199)
        s_row = np.ones(n, dtype=np.float32)
        x = np.ones((m, k), dtype=np.float32)
        streams_buf = cuda_harness.DeviceBuf(self.cudart, streams.nbytes)
        s_row_buf = cuda_harness.DeviceBuf(self.cudart, s_row.nbytes)
        x_buf = cuda_harness.DeviceBuf(self.cudart, x.nbytes)
        out_buf = cuda_harness.DeviceBuf(self.cudart, m * n * 4)
        try:
            streams_buf.copy_from_bytes(streams.tobytes())
            s_row_buf.copy_from_bytes(s_row.tobytes())
            x_buf.copy_from_bytes(x.tobytes())
            for bad_block in (0, -16, 96, 256):
                with self.subTest(block_size=bad_block):
                    rc = self.gpu.fitq_trellis_gemm_rot_cuda_launch(
                        m, n, k, mode, ctypes.c_float(unit), bad_block,
                        streams_buf.ptr, s_row_buf.ptr, None, None, x_buf.ptr, out_buf.ptr, None,
                    )
                    self.assertEqual(rc, 1, f"expected cudaErrorInvalidValue (1), got {rc}")
        finally:
            out_buf.close()
            x_buf.close()
            s_row_buf.close()
            streams_buf.close()

    def test_rot_bf16_epilogue_and_timing_smoke(self) -> None:
        import time

        for mode, name, _, _, _, _, unit in MODES:
            for m in (1, 32, 64):
                with self.subTest(mode=name, M=m):
                    got, ref = self._run_rot_case(
                        m, 128, 256, mode, unit, 128, use_scale=True, use_signs=True, bf16=True
                    )
                    rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                    self.assertLessEqual(rel_l2, 0.01, f"bf16 rot rel_l2={rel_l2}")

        start = time.perf_counter()
        self._run_rot_case(1, 256, 512, 1, MODES[1][6], 128, use_scale=True, use_signs=True, bf16=False)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.assertGreater(elapsed_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
