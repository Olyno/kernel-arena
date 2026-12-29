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
ROT_TILED_CUH = CUDA_DIR / "fitq_rot_tiled.cuh"
SWIGLU_CUH = CUDA_DIR / "fitq_gemm_swiglu.cuh"
DISPATCH_CUH = CUDA_DIR / "fitq_dispatch.cuh"
CACHE_HINTS_CUH = CUDA_DIR / "fitq_cache_hints.cuh"
A8_CUH = CUDA_DIR / "fitq_a8.cuh"
A8_COMMON_CUH = CUDA_DIR / "fitq_a8_common.cuh"
A8_ORACLE_INC = ALGO_DIR / "backends" / "cpu" / "fitq_a8_oracle.inc"
M16_SWEEP_CU = CUDA_DIR / "fitq_m16_sweep.cu"
QUAD_SWEEP_CU = CUDA_DIR / "fitq_gemv_quad_sweep.cu"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))

M16_SWEEP_TC_SHAPES = (
    (19968, 6656),
    (6656, 19968),
    (6656, 6656),
    (4096, 6656),
    (1024, 6656),
)
M16_SWEEP_SWIGLU_SHAPES = (
    (19968, 6656),
    (16384, 4096),
)

BENCH_M32_FQ3_SHAPES = (
    (8192, 6656),
    (1024, 6656),
    (6656, 8192),
    (23552, 6656),
    (6656, 23552),
)

_FORBIDDEN_NAME_RE = re.compile(
    r"\b("
    + "|".join(
        (
            "gem" + "ma",
            "qw" + "en",
            "deep" + "seek",
            "mis" + "tral",
            "lla" + "ma",
            "glim" + "mer",
            "clau" + "de",
            "g" + "pt",
            "m" + "si",
            "gx" + "10",
            r"AR_[A-Z0-9_]+",
            r"SP-[0-9]+",
            r"W[0-9]+-[0-9]+",
        )
    )
    + r")\b",
    re.IGNORECASE,
)

K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

MODES = (
    (0, "fq2", 8, 16, 0, 22.5, 0.1252448558807373),
    (1, "fq2p5", 10, 20, 0, 22.5, 0.13025465607643127),
    (2, "fq3", 8, 16, 8, 19.0, 0.14904826879501343),
)

# Official FITQ 2.0 vectors_v2/e2e_256x512 fingerprints (Morrowmake/fitq @d39814e).
E2E_SHAPE = (4, 256, 512)
E2E_X_SHA256 = "b99c605592692a7cdc67fe4bc2eb84d231e8cdc36499ae99d1f532fb0a6055ff"
E2E_XQ_SHA256 = "3d42556d5aadd41d327063d69b356058dafae42e1a97cf934d744af243f8867b"
E2E_XSCALE_SHA256 = "54c97a65ffe84f9027492e812c269d318c86fe4442368ba80c6b0c8b603af75d"
E2E_XBSUM_SHA256 = "29188848715ccdf2190b552d9fe3d24a24db26d1f78466982129ebe484b6024b"
E2E_CODE_SHA256 = {
    "fq2": (
        "4016f74048450d0ec872c7968ba036a1d73a6bb15f7653f8d64a302603107f76",
        "1ca8e1fa40b8a48de875c56916dc0309339413c0da60b57cae450ac643aabd16",
    ),
    "fq2p5": (
        "8c12d26808f843ce406765151facbb42be0088fafb1046f38c3b6191cbc8fc9a",
        "d7027717d17c73bc543c430faa3c1e1c5b1d0a463a4f1e2bcc51523d64688f69",
    ),
    "fq3": (
        "8eb1ddadaf916747214b196747a66d5f213d105dc01560d0a37cf10e043b2537",
        "4912b67cbe23cb200fdf8e1981c5f8d732c21e4a677324fa3abeca51aebab911",
    ),
}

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


def _sha256_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _det_bytes(tag: str, nbytes: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(f"{tag}:{ctr}".encode("ascii")).digest())
        ctr += 1
    return bytes(out[:nbytes])


def _py_fwht64(x: np.ndarray, block: int) -> np.ndarray:
    """Exact FP64 Sylvester FWHT matching the official FITQ 2.0 vector generator."""
    m, n = x.shape
    b = int(block)
    y = x.astype(np.float64).reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / np.sqrt(float(b))


def _py_sign_vec(words: np.ndarray | None, n: int) -> np.ndarray:
    if words is None:
        return np.ones(n, dtype=np.float64)
    w = np.asarray(words, dtype=np.uint32)
    idx = np.arange(n)
    bits = (w[idx // 32] >> (idx % 32).astype(np.uint32)) & 1
    return np.where(bits != 0, -1.0, 1.0)


def _py_pow2_divisor(cols: int) -> int:
    if cols <= 0:
        raise ValueError(f"cols={cols}")
    block = 1
    while cols % (block * 2) == 0:
        block *= 2
    return block


def _py_a8_effective_block(cols: int, block_size: int) -> int:
    if block_size == 0:
        return cols
    if block_size < 16 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"invalid a8 block_size={block_size}")
    return min(block_size, _py_pow2_divisor(cols))


def _py_a8_quantize(x_rot: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, k = x_rot.shape
    eff = _py_a8_effective_block(k, block_size)
    nb = k // eff
    xb = x_rot.astype(np.float32).reshape(m, nb, eff)
    amax = np.maximum(np.abs(xb).max(axis=-1), np.float32(1e-8)).astype(np.float32)
    s_inv = (np.float32(127.0) / amax).astype(np.float32)
    scaled = (xb * s_inv[:, :, None]).astype(np.float32)
    q = np.clip(np.rint(scaled), np.float32(-127.0), np.float32(127.0)).astype(np.int8)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    bsum = q.astype(np.int32).sum(axis=-1, dtype=np.int32)
    return q.reshape(m, k), scale, bsum


def _py_a8_reference(
    m_rows: int,
    n_cols: int,
    k_cols: int,
    mode: int,
    unit: float,
    rot_in: int,
    rot_out: int,
    a8_block_size: int,
    streams: np.ndarray,
    s_row: np.ndarray,
    in_signs: np.ndarray | None,
    out_signs: np.ndarray | None,
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    centre = MODES[mode][5]
    eff_in = _py_largest_pow2_divisor(k_cols, rot_in)
    if eff_in >= 2:
        s_in = _py_sign_vec(in_signs, k_cols)
        x_rot = _py_fwht64(x.astype(np.float64) * s_in[None, :], eff_in).astype(np.float32)
    else:
        x_rot = x.astype(np.float32).copy()
    q_all, scale, bsum = _py_a8_quantize(x_rot, a8_block_size)
    a8_eff = _py_a8_effective_block(k_cols, a8_block_size)
    nb = k_cols // a8_eff
    qmat = _py_decode_matrix(mode, streams, n_cols, k_cols).astype(np.int32)
    y_rot = np.empty((m_rows, n_cols), dtype=np.float32)
    for m in range(m_rows):
        wacc = [0.0] * n_cols
        wsum = 0.0
        for b in range(nb):
            sc = float(scale[m, b])
            xblk = q_all[m, b * a8_eff : (b + 1) * a8_eff].astype(np.int32)
            qblk = qmat[:, b * a8_eff : (b + 1) * a8_eff]
            dots = (qblk * xblk[None, :]).sum(axis=1, dtype=np.int32)
            for n in range(n_cols):
                wacc[n] = wacc[n] + float(dots[n]) * sc
            wsum = wsum + float(bsum[m, b]) * sc
        for n in range(n_cols):
            factor = float(s_row[n]) * float(np.float32(unit))
            inner = wacc[n] - float(centre) * wsum
            y_rot[m, n] = np.float32(factor * inner)
    eff_out = _py_largest_pow2_divisor(n_cols, rot_out)
    if eff_out >= 2:
        s_out = _py_sign_vec(out_signs, n_cols)
        y = (_py_fwht64(y_rot.astype(np.float64), eff_out) * s_out[None, :]).astype(np.float32)
    else:
        y = y_rot.copy()
    return y_rot, y


def _official_e2e_data():
    m_rows, n_cols, k_cols = E2E_SHAPE
    b_rot = 128
    sign_in = np.frombuffer(_det_bytes("fitq2-e2e:sign_in", 4 * (k_cols // 32)), dtype="<u4").copy()
    s_in = _py_sign_vec(sign_in, k_cols)
    rng = np.random.default_rng(20261223)
    x = rng.standard_normal((m_rows, k_cols)).astype(np.float32)
    x_rot = _py_fwht64(x.astype(np.float64) * s_in[None, :], b_rot).astype(np.float32)
    for _ in range(8):
        xb = x_rot.reshape(m_rows, k_cols // b_rot, b_rot)
        amax = np.maximum(np.abs(xb).max(axis=-1, keepdims=True), np.float32(1e-8))
        sc = (xb * (np.float32(127.0) / amax)).astype(np.float32)
        nh = np.abs(np.abs(sc - np.rint(sc)) - np.float32(0.5)) < np.float32(0.02)
        if not np.any(nh):
            break
        xb_adj = xb + np.where(nh, np.float32(0.05) * (amax / np.float32(127.0)), np.float32(0.0))
        x_rot = xb_adj.reshape(m_rows, k_cols).astype(np.float32)
        x = (_py_fwht64(x_rot.astype(np.float64), b_rot) * s_in[None, :]).astype(np.float32)
        x_rot = _py_fwht64(x.astype(np.float64) * s_in[None, :], b_rot).astype(np.float32)
    assert _sha256_arr(x) == E2E_X_SHA256
    data = {}
    for mode, name, _, w_c, w_f, _, unit in MODES:
        w_tile = w_c + w_f
        streams = np.frombuffer(
            _det_bytes(f"fitq2-e2e:streams:{name}", (k_cols // 16) * (n_cols // 16) * w_tile * 4), dtype="<u4"
        ).copy().view(np.int32)
        s_raw = np.frombuffer(_det_bytes(f"fitq2-e2e:srow:{name}", n_cols * 4), dtype="<u4")
        s_row = (
            np.float32(0.04)
            + np.float32(0.12) * ((s_raw & np.uint32(0xFFFF)).astype(np.float32) / np.float32(65535.0))
        ).astype("<f4")
        out_signs = np.frombuffer(_det_bytes(f"fitq2-e2e:out_signs:{name}", 4 * (n_cols // 32)), dtype="<u4").copy()
        data[name] = (mode, unit, streams, s_row, out_signs)
    return x, x_rot, sign_in, data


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
        cls.lib.fitq_a8_quantize_row.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.fitq_a8_quantize_row.restype = ctypes.c_int
        cls.lib.fitq_trellis_gemm_a8_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.fitq_trellis_gemm_a8_run.restype = ctypes.c_int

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

    def test_a8_quantize_matches_official_e2e_vectors(self) -> None:
        m_rows, k_cols = E2E_SHAPE[0], E2E_SHAPE[2]
        x, x_rot, _sign_in, _data = _official_e2e_data()
        self.assertEqual(_sha256_arr(x), E2E_X_SHA256)
        q_ref, scale_ref, bsum_ref = _py_a8_quantize(x_rot, 128)
        self.assertEqual(_sha256_arr(q_ref), E2E_XQ_SHA256)
        self.assertEqual(_sha256_arr(scale_ref), E2E_XSCALE_SHA256)
        self.assertEqual(_sha256_arr(bsum_ref), E2E_XBSUM_SHA256)
        q = np.zeros((m_rows, k_cols), dtype=np.int8)
        scale = np.zeros((m_rows, k_cols // 128), dtype=np.float32)
        bsum = np.zeros_like(scale, dtype=np.int32)
        for r in range(m_rows):
            rc = self.lib.fitq_a8_quantize_row(
                k_cols, 128, x_rot[r].ctypes.data, q[r].ctypes.data, scale[r].ctypes.data, bsum[r].ctypes.data
            )
            self.assertEqual(rc, 0)
        self.assertTrue(np.array_equal(q, q_ref))
        self.assertTrue(np.array_equal(scale.view("<u4"), scale_ref.view("<u4")))
        self.assertTrue(np.array_equal(bsum, bsum_ref))
        self.assertEqual(_sha256_arr(q), E2E_XQ_SHA256)
        self.assertEqual(_sha256_arr(scale), E2E_XSCALE_SHA256)

    def test_a8_oracle_matches_official_e2e_vectors(self) -> None:
        m_rows, n_cols, k_cols = E2E_SHAPE
        x, _x_rot, sign_in, data = _official_e2e_data()
        for name in ("fq2", "fq2p5", "fq3"):
            mode, unit, streams, s_row, out_signs = data[name]
            yrot_ref, _ = _py_a8_reference(
                m_rows, n_cols, k_cols, mode, unit, 128, 1, 128, streams, s_row, sign_in, None, x
            )
            _, y_ref = _py_a8_reference(
                m_rows, n_cols, k_cols, mode, unit, 128, 128, 128, streams, s_row, sign_in, out_signs, x
            )
            yrot_sha, y_sha = E2E_CODE_SHA256[name]
            self.assertEqual(_sha256_arr(yrot_ref), yrot_sha)
            self.assertEqual(_sha256_arr(y_ref), y_sha)
            with self.subTest(code=name, stage="y_rot_a8"):
                got_rot = np.zeros((m_rows, n_cols), dtype=np.float32)
                rc = self.lib.fitq_trellis_gemm_a8_run(
                    m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), 128, 1, 128,
                    streams.ctypes.data, s_row.ctypes.data, sign_in.ctypes.data, None,
                    x.ctypes.data, got_rot.ctypes.data,
                )
                self.assertEqual(rc, 0)
                self.assertTrue(np.array_equal(got_rot, yrot_ref))
                self.assertEqual(_sha256_arr(got_rot), yrot_sha)
            with self.subTest(code=name, stage="y_a8"):
                got = np.zeros((m_rows, n_cols), dtype=np.float32)
                rc = self.lib.fitq_trellis_gemm_a8_run(
                    m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), 128, 128, 128,
                    streams.ctypes.data, s_row.ctypes.data, sign_in.ctypes.data, out_signs.ctypes.data,
                    x.ctypes.data, got.ctypes.data,
                )
                self.assertEqual(rc, 0)
                self.assertTrue(np.array_equal(got, y_ref))
                self.assertEqual(_sha256_arr(got), y_sha)

    def test_a8_oracle_boundary_and_extrema_parity(self) -> None:
        def run_cpu(
            m_rows: int, n_cols: int, k_cols: int, mode: int, unit: float,
            rot_in: int, rot_out: int, a8_block: int,
            streams: np.ndarray, s_row: np.ndarray,
            in_signs: np.ndarray | None, out_signs: np.ndarray | None, x: np.ndarray,
        ) -> np.ndarray:
            out = np.zeros((m_rows, n_cols), dtype=np.float32)
            rc = self.lib.fitq_trellis_gemm_a8_run(
                m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), rot_in, rot_out, a8_block,
                streams.ctypes.data, s_row.ctypes.data,
                in_signs.ctypes.data if in_signs is not None else None,
                out_signs.ctypes.data if out_signs is not None else None,
                x.ctypes.data, out.ctypes.data,
            )
            self.assertEqual(rc, 0)
            return out

        cases = (
            ("blocks_one", 1, 16, 16, 128, 2, 32, 128, "random"),
            ("blocks_two", 0, 128, 128, 128, 3, 48, 256, "random"),
            ("ragged_k192_n80", 2, 128, 128, 128, 2, 80, 192, "random"),
            ("odd_48", 1, 16, 16, 128, 2, 48, 48, "random"),
            ("whole_token", 0, 1, 1, 0, 2, 32, 64, "random"),
            ("no_rotation", 2, 1, 1, 16, 1, 16, 64, "random"),
            ("zero_subnormal", 1, 1, 1, 16, 2, 32, 64, "special"),
            ("rne_extrema", 2, 1, 1, 16, 2, 32, 64, "extrema"),
        )
        for idx, (name, mode, rot_in, rot_out, a8_block, m_rows, n_cols, k_cols, xkind) in enumerate(cases):
            with self.subTest(case=name):
                rng = np.random.default_rng(30000 + idx * 37 + mode)
                streams = _det_streams(mode, n_cols, k_cols, 31000 + idx * 19)
                s_row = rng.uniform(0.02, 0.25, size=n_cols).astype(np.float32)
                unit = MODES[mode][6]
                n_words_in = (k_cols + 31) // 32
                n_words_out = (n_cols + 31) // 32
                in_signs = rng.integers(0, 1 << 32, size=n_words_in, dtype=np.uint32)
                out_signs = rng.integers(0, 1 << 32, size=n_words_out, dtype=np.uint32)
                # High padding bits must be ignored when dimensions are not word aligned.
                if k_cols % 32:
                    in_signs[-1] |= np.uint32((0xFFFFFFFF << (k_cols % 32)) & 0xFFFFFFFF)
                if n_cols % 32:
                    out_signs[-1] |= np.uint32((0xFFFFFFFF << (n_cols % 32)) & 0xFFFFFFFF)
                if rot_in < 2:
                    in_signs = None
                if rot_out < 2:
                    out_signs = None

                if xkind == "random":
                    x = rng.uniform(-1.5, 1.5, size=(m_rows, k_cols)).astype(np.float32)
                elif xkind == "special":
                    x = np.zeros((m_rows, k_cols), dtype=np.float32)
                    x[:, 0:16] = np.float32(0.0)
                    x[:, 16:32] = np.array(
                        [1e-40, -1e-40, 1e-38, -1e-38, 1e-30, -1e-30, 0.5e-8, -0.5e-8,
                         2e-9, -2e-9, 1e-12, -1e-12, 3e-20, -3e-20, 0.0, -0.0],
                        dtype=np.float32,
                    )
                    x[:, 32:48] = np.float32(1e-9) * rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(m_rows, 16))
                    x[:, 48:64] = rng.uniform(-1.0, 1.0, size=(m_rows, 16)).astype(np.float32)
                else:
                    x = np.zeros((m_rows, k_cols), dtype=np.float32)
                    ties = np.array(
                        [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5,
                         126.5, -126.5, 3.5, -3.5, 0.25, -0.25, 1.0, -1.0],
                        dtype=np.float32,
                    )
                    huge = np.array(
                        [1e30, -5e29, 2.5e29, -1.25e29, 7e28, -7e28, 1e20, -1e20,
                         1e10, -1e10, 3e29, -3e29, 0.5e30, -0.5e30, 4e29, -4e29],
                        dtype=np.float32,
                    )
                    tiny_floor = np.array(
                        [1e-8, -1e-8, 0.5e-8, -0.5e-8, 1e-9, -1e-9, 3e-8, -3e-8,
                         0.0, -0.0, 1e-12, -1e-12, 5e-9, -5e-9, 2e-8, -2e-8],
                        dtype=np.float32,
                    )
                    subn = np.array(
                        [1e-40, -1e-40, 1e-38, -1e-38, 1e-45, -1e-45, 0.0, -0.0,
                         1e-41, -1e-41, 2e-40, -2e-40, 1e-39, -1e-39, 1e-44, -1e-44],
                        dtype=np.float32,
                    )
                    x[0, 0:16] = ties
                    x[0, 16:32] = huge
                    x[0, 32:48] = tiny_floor
                    x[0, 48:64] = subn
                    if m_rows > 1:
                        x[1, 0:16] = -ties
                        x[1, 16:32] = -huge
                        x[1, 32:48] = subn
                        x[1, 48:64] = tiny_floor

                got = run_cpu(
                    m_rows, n_cols, k_cols, mode, unit, rot_in, rot_out, a8_block,
                    streams, s_row, in_signs, out_signs, x,
                )
                yrot_ref, y_ref = _py_a8_reference(
                    m_rows, n_cols, k_cols, mode, unit, rot_in, rot_out, a8_block,
                    streams, s_row, in_signs, out_signs, x,
                )
                if rot_out < 2:
                    self.assertTrue(np.array_equal(got, yrot_ref))
                else:
                    self.assertTrue(np.array_equal(got, y_ref))

        # Direct normative quantizer checks: RNE ties, +/-127 clamp, 1e-8 floor, subnormals.
        with self.subTest(case="quantizer_rne_and_floor"):
            x_row = np.zeros(64, dtype=np.float32)
            x_row[0:16] = np.array(
                [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5,
                 126.5, -126.5, 3.5, -3.5, 0.25, -0.25, 1.0, -1.0],
                dtype=np.float32,
            )
            x_row[16:32] = np.float32(0.0)
            x_row[32:48] = np.array([1e-8, -1e-8, 0.0, 0.5e-8, -0.5e-8, 1e-9, -1e-9, 2e-8,
                                     -2e-8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            x_row[48:64] = np.array([1e-40, -1e-40, 1e-38, -1e-38, 1e-45, -1e-45, 0.0, -0.0,
                                     1e-41, -1e-41, 2e-40, -2e-40, 1e-39, -1e-39, 1e-44, -1e-44], dtype=np.float32)
            q = np.zeros(64, dtype=np.int8)
            sc = np.zeros(4, dtype=np.float32)
            bs = np.zeros(4, dtype=np.int32)
            rc = self.lib.fitq_a8_quantize_row(64, 16, x_row.ctypes.data, q.ctypes.data, sc.ctypes.data, bs.ctypes.data)
            self.assertEqual(rc, 0)
            self.assertEqual(
                q[0:16].tolist(),
                [127, -127, 0, 0, 2, -2, 2, -2, 126, -126, 4, -4, 0, 0, 1, -1],
            )
            q_ref, sc_ref, bs_ref = _py_a8_quantize(x_row.reshape(1, 64), 16)
            self.assertTrue(np.array_equal(q, q_ref[0]))
            self.assertTrue(np.array_equal(sc.view("<u4"), sc_ref[0].view("<u4")))
            self.assertTrue(np.array_equal(bs, bs_ref[0]))
            self.assertEqual(sc[0].view("<u4"), np.float32(1.0).view("<u4"))
            self.assertEqual(bs[0], int(np.sum(q[0:16], dtype=np.int32)))
            self.assertTrue(np.all(q[16:32] == 0))
            self.assertEqual(sc[1], np.float32(1e-8) / np.float32(127.0))
            self.assertEqual(sc[3], np.float32(1e-8) / np.float32(127.0))
            self.assertTrue(np.all(q[48:64] == 0))
            self.assertEqual(bs[3], 0)

            x_all_zero = np.zeros(16, dtype=np.float32)
            q0 = np.full(16, 9, dtype=np.int8)
            sc0 = np.zeros(1, dtype=np.float32)
            bs0 = np.zeros(1, dtype=np.int32)
            self.assertEqual(
                self.lib.fitq_a8_quantize_row(16, 16, x_all_zero.ctypes.data, q0.ctypes.data, sc0.ctypes.data, bs0.ctypes.data),
                0,
            )
            self.assertTrue(np.all(q0 == 0))
            self.assertEqual(bs0[0], 0)
            _, sc_floor_ref, _ = _py_a8_quantize(x_all_zero.reshape(1, 16), 16)
            self.assertEqual(sc0.view("<u4"), sc_floor_ref[0].view("<u4"))

    def test_a8_invalid_arguments_rejected(self) -> None:
        m_rows, n_cols, k_cols, mode, unit = 1, 32, 32, 1, MODES[1][6]
        streams = _det_streams(mode, n_cols, k_cols, 39991)
        s_row = np.ones(n_cols, dtype=np.float32)
        x = np.ones((m_rows, k_cols), dtype=np.float32)
        out = np.full((m_rows, n_cols), -99.0, dtype=np.float32)
        for bad_a8 in (8, 12, 24, 96, -1, -16):
            with self.subTest(bad_a8=bad_a8):
                rc = self.lib.fitq_trellis_gemm_a8_run(
                    m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), 16, 16, bad_a8,
                    streams.ctypes.data, s_row.ctypes.data, None, None, x.ctypes.data, out.ctypes.data,
                )
                self.assertEqual(rc, -1)
                self.assertTrue(np.all(out == -99.0))
        for bad_rot in (0, -16, 96, 256):
            with self.subTest(bad_rot=bad_rot):
                rc = self.lib.fitq_trellis_gemm_a8_run(
                    m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), bad_rot, 16, 16,
                    streams.ctypes.data, s_row.ctypes.data, None, None, x.ctypes.data, out.ctypes.data,
                )
                self.assertEqual(rc, -1)
                rc = self.lib.fitq_trellis_gemm_a8_run(
                    m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), 16, bad_rot, 16,
                    streams.ctypes.data, s_row.ctypes.data, None, None, x.ctypes.data, out.ctypes.data,
                )
                self.assertEqual(rc, -1)
        q = np.zeros(32, dtype=np.int8)
        sc = np.zeros(2, dtype=np.float32)
        bs = np.zeros(2, dtype=np.int32)
        for bad_a8 in (8, 12, 24, 96, -16):
            with self.subTest(quant_bad_a8=bad_a8):
                self.assertEqual(
                    self.lib.fitq_a8_quantize_row(k_cols, bad_a8, x[0].ctypes.data, q.ctypes.data, sc.ctypes.data, bs.ctypes.data),
                    -1,
                )
        self.assertEqual(
            self.lib.fitq_a8_quantize_row(k_cols, 16, x[0].ctypes.data, None, sc.ctypes.data, bs.ctypes.data), -1
        )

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

    def test_quad_xor1_and_contig_coeff_lane_math(self) -> None:
        """Exact CPU simulation of baseline, quad_xor1, contig_coeff, and quad_xor1_contig."""
        def decode_step_words_py(mode: int, w_cur: int, w_prev: int, fw: int, row: int, col: int) -> np.ndarray:
            if col == 3:
                st = w_cur
            else:
                sh = (col + 1) * 8
                st = ((w_prev << sh) | (w_cur >> (32 - sh))) & 0xFFFFFFFF
            a = (st * K0[col]) & 0xFFFFFFFF
            q2 = (a - 15 * ((a >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
            if mode == 2:
                fshift = ((row & 1) << 2) | col
                cw = (q2 + (((fw >> fshift) & 0x01010101) << 3)) & 0xFFFFFFFF
            else:
                cw = (q2 + ((st * K1[col]) & 0x0F0F0F0F)) & 0xFFFFFFFF
            return np.array([(cw >> (8 * e)) & 0xFF for e in range(4)], dtype=np.float32)

        def sim_tile_variant(variant: int, mode: int, words: np.ndarray, x16: np.ndarray) -> tuple[np.ndarray, float]:
            acc0 = np.zeros(32, dtype=np.float32)
            acc1 = np.zeros(32, dtype=np.float32)
            sx = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                if variant in (0, 1):
                    gid, tid = lane >> 2, lane & 3
                    xv = x16[tid * 4 : tid * 4 + 4]
                    sx[lane] += float(np.sum(xv))
                    r0, r1 = gid, gid + 8
                    if mode == 1:
                        for idx, row in ((0, r0), (1, r1)):
                            step = (row << 2) | tid
                            s0 = (step * 10 + 618) % 640
                            j, off = s0 >> 5, s0 & 31
                            hi, lo = int(words[j]), int(words[(j + 1) % 20])
                            st = hi if off == 0 else (((hi << off) | (lo >> (32 - off))) & 0xFFFFFFFF)
                            a = (st * K0[tid]) & 0xFFFFFFFF
                            q = (a - 15 * ((a >> 4) & 0x0F0F0F0F) + ((st * K1[tid]) & 0x0F0F0F0F)) & 0xFFFFFFFF
                            dot = sum(float((q >> (8 * e)) & 0xFF) * float(xv[e]) for e in range(4))
                            if idx == 0:
                                acc0[lane] += dot
                            else:
                                acc1[lane] += dot
                    else:
                        is_odd = (lane & 1) != 0
                        for idx, row in ((0, r0), (1, r1)):
                            my_w = int(words[row if is_odd else ((row - 1) & 15)])
                            ot_w = int(words[(((row - 1) & 15) if is_odd else row)])
                            w_cur = my_w if is_odd else ot_w
                            w_prv = ot_w if is_odd else my_w
                            fw = int(words[16 + (row >> 1)]) if mode == 2 else 0
                            q = decode_step_words_py(mode, w_cur, w_prv, fw, row, tid)
                            dot = float(np.dot(q, xv))
                            if idx == 0:
                                acc0[lane] += dot
                            else:
                                acc1[lane] += dot
                else:
                    row = (lane & 15) if variant == 2 else (lane >> 1)
                    half_k = (lane >> 4) if variant == 2 else (lane & 1)
                    col0, col1 = half_k * 2, half_k * 2 + 1
                    xv0, xv1 = x16[col0 * 4 : col0 * 4 + 4], x16[col1 * 4 : col1 * 4 + 4]
                    sx[lane] += float(np.sum(xv0) + np.sum(xv1))
                    if mode == 1:
                        for col, xv in ((col0, xv0), (col1, xv1)):
                            step = (row << 2) | col
                            s0 = (step * 10 + 618) % 640
                            j, off = s0 >> 5, s0 & 31
                            hi, lo = int(words[j]), int(words[(j + 1) % 20])
                            st = hi if off == 0 else (((hi << off) | (lo >> (32 - off))) & 0xFFFFFFFF)
                            a = (st * K0[col]) & 0xFFFFFFFF
                            q = (a - 15 * ((a >> 4) & 0x0F0F0F0F) + ((st * K1[col]) & 0x0F0F0F0F)) & 0xFFFFFFFF
                            acc0[lane] += sum(float((q >> (8 * e)) & 0xFF) * float(xv[e]) for e in range(4))
                    else:
                        if variant == 3:
                            is_odd = (lane & 1) != 0
                            my_w = int(words[row if is_odd else ((row - 1) & 15)])
                            ot_w = int(words[((row - 1) & 15) if is_odd else row])
                            w_cur = my_w if is_odd else ot_w
                            w_prv = ot_w if is_odd else my_w
                        else:
                            w_cur, w_prv = int(words[row]), int(words[(row - 1) & 15])
                        fw = int(words[16 + (row >> 1)]) if mode == 2 else 0
                        acc0[lane] += float(np.dot(decode_step_words_py(mode, w_cur, w_prv, fw, row, col0), xv0))
                        acc0[lane] += float(np.dot(decode_step_words_py(mode, w_cur, w_prv, fw, row, col1), xv1))
            out = np.zeros(16, dtype=np.float32)
            if variant in (0, 1):
                for off in (1, 2):
                    acc0 = acc0 + acc0[np.arange(32) ^ off]
                    acc1 = acc1 + acc1[np.arange(32) ^ off]
                    sx = sx + sx[np.arange(32) ^ off]
                for gid in range(8):
                    out[gid] = acc0[gid * 4]
                    out[gid + 8] = acc1[gid * 4]
                return out, float(sx[0])
            off = 16 if variant == 2 else 1
            acc0 = acc0 + acc0[np.arange(32) ^ off]
            sx = sx + sx[np.arange(32) ^ off]
            if variant == 2:
                out[:] = acc0[:16]
            else:
                out[:] = acc0[0::2]
            return out, float(sx[0])

        for mode, name, _, _, _, centre, unit in MODES:
            with self.subTest(mode=name):
                rng = np.random.default_rng(18000 + mode * 37)
                streams = _det_streams(mode, 16, 16, 18100 + mode)
                words = streams.view(np.uint32)
                x16 = rng.uniform(-1.0, 1.0, size=16).astype(np.float32)
                q_ref = _py_decode_matrix(mode, streams, 16, 16).astype(np.float32)
                want_raw = q_ref @ x16
                want_sx = float(np.sum(x16))
                want_centered = (want_raw - np.float32(centre) * np.float32(want_sx)) * np.float32(unit)
                for variant in (0, 1, 2, 3):
                    got_raw, got_sx = sim_tile_variant(variant, mode, words, x16)
                    got_centered = (got_raw - np.float32(centre) * np.float32(got_sx)) * np.float32(unit)
                    self.assertLess(abs(got_sx - want_sx), 1e-5)
                    self.assertLess(float(np.max(np.abs(got_centered - want_centered))), 1e-4)


class FitqTrellisContract(unittest.TestCase):
    def test_files_within_loc_budget(self) -> None:
        all_sources = (
            ORACLE_C,
            KERNEL_CU,
            DECODE_CUH,
            GEMM_TC_CUH,
            GEMV_GEMM_CUH,
            ROT_PROLOGUE_CUH,
            ROT_TILED_CUH,
            SWIGLU_CUH,
            DISPATCH_CUH,
            CACHE_HINTS_CUH,
            A8_CUH,
            A8_COMMON_CUH,
            A8_ORACLE_INC,
            M16_SWEEP_CU,
            QUAD_SWEEP_CU,
        )
        for path in all_sources:
            lines = len(path.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(lines, 380, f"{path.name}: {lines} lines > 380")

    def test_geometry_only_no_model_or_internal_names(self) -> None:
        for path in sorted(ALGO_DIR.rglob("*")):
            if not path.is_file() or path.suffix not in {".c", ".cu", ".cuh", ".json"}:
                continue
            text = path.read_text(encoding="utf-8")
            hits = _FORBIDDEN_NAME_RE.findall(text)
            self.assertEqual(hits, [], f"{path.name} contains forbidden names: {hits}")

    def test_dispatch_heuristic_wave_balancing(self) -> None:
        def score_cfg(
            n_tiles: int,
            total_st: int,
            m_rows: int,
            m_blocks: int,
            k_words: int,
            sm_count: int,
            bn_tiles: int,
            split_k: int,
        ) -> float:
            if total_st < split_k or sm_count <= 0:
                return -1.0
            n_blocks = (n_tiles + bn_tiles - 1) // bn_tiles
            ctas = n_blocks * m_blocks * split_k
            waves = (ctas + sm_count - 1) // sm_count
            wave_eff = ctas / (waves * sm_count)
            weight_bytes = float(n_tiles) * total_st * 4.0 * k_words * 4.0
            overhead = 0.0
            launch_pen = 0.0
            if split_k > 1:
                partial_bytes = 2.0 * split_k * m_rows * (n_tiles * 16.0) * 4.0
                overhead = partial_bytes / max(weight_bytes, 1.0)
                if partial_bytes <= 2.0 * 1024.0 * 1024.0:
                    overhead *= 0.35
                launch_pen = 0.04 if weight_bytes < 8.0e6 else 0.015
            bn_pen = 0.02 if bn_tiles == 2 else 0.0
            return wave_eff / (1.0 + overhead + launch_pen + bn_pen)

        def select_cfg(m_rows: int, n_dim: int, k_dim: int, mode: int, sm_count: int) -> tuple[int, int]:
            if m_rows > 32:
                return (4, 1)
            n_tiles = n_dim >> 4
            total_st = k_dim >> 6
            if m_rows <= 16:
                n_blocks = (n_tiles + 3) // 4
                if n_blocks < sm_count and total_st >= 4:
                    return (4, 4)
                if total_st >= 2 and (n_blocks * 2) >= sm_count:
                    return (4, 2)
                return (4, 1)
            k_words = 16 + 4 * mode
            m_blocks = (m_rows + 31) // 32
            best = (4, 1)
            best_score = score_cfg(n_tiles, total_st, m_rows, m_blocks, k_words, sm_count, 4, 1)
            for bn_tiles in (4, 2):
                for split_k in (1, 2, 4):
                    if bn_tiles == 4 and split_k == 1:
                        continue
                    score = score_cfg(n_tiles, total_st, m_rows, m_blocks, k_words, sm_count, bn_tiles, split_k)
                    if score > best_score:
                        best_score = score
                        best = (bn_tiles, split_k)
            return best

        self.assertEqual(select_cfg(16, 19968, 6656, 2, 48), (4, 2))
        self.assertEqual(select_cfg(16, 6656, 19968, 2, 48), (4, 2))
        self.assertEqual(select_cfg(16, 6656, 6656, 2, 48), (4, 2))
        self.assertEqual(select_cfg(16, 4096, 6656, 2, 48), (4, 2))
        self.assertEqual(select_cfg(16, 1024, 6656, 2, 48), (4, 4))
        self.assertEqual(select_cfg(16, 64, 64, 2, 48), (4, 1))
        self.assertEqual(select_cfg(32, 8192, 6656, 2, 48), (4, 1))
        self.assertEqual(select_cfg(32, 1024, 6656, 2, 48), (2, 4))
        self.assertEqual(select_cfg(32, 6656, 8192, 2, 48), (2, 1))
        self.assertEqual(select_cfg(32, 23552, 6656, 2, 48), (4, 1))
        self.assertEqual(select_cfg(32, 6656, 23552, 2, 48), (2, 2))
        self.assertEqual(select_cfg(64, 1024, 6656, 2, 48), (4, 1))
        for n_dim, k_dim in BENCH_M32_FQ3_SHAPES:
            for mode in (0, 1, 2):
                bn_tiles, split_k = select_cfg(32, n_dim, k_dim, mode, 48)
                self.assertIn(bn_tiles, (2, 4))
                self.assertIn(split_k, (1, 2, 4))
                self.assertLessEqual(split_k, k_dim >> 6)

    def test_fitq_prefetch_hoist_contract(self) -> None:
        hints = CACHE_HINTS_CUH.read_text(encoding="utf-8")
        self.assertIn("prefetch.global.L2", hints)
        self.assertIn("fitq_prefetch_l2", hints)
        tc = GEMM_TC_CUH.read_text(encoding="utf-8")
        for token in ("a_swz[mt]", "has_word", "w_cur", "w_next", "fitq_prefetch_l2", "kTileWords > 20"):
            self.assertIn(token, tc, f"fitq_gemm_tc.cuh missing {token}")
        sw = SWIGLU_CUH.read_text(encoding="utf-8")
        for token in ("a_swz[mt]", "wg_cur", "wu_cur", "wg_next", "wu_next", "fitq_prefetch_l2", "kTileWords > 20"):
            self.assertIn(token, sw, f"fitq_gemm_swiglu.cuh missing {token}")
        gv = GEMV_GEMM_CUH.read_text(encoding="utf-8")
        for token in ("w_cur", "w_next"):
            self.assertIn(token, gv, f"fitq_gemv_gemm.cuh missing {token}")
        # Hoisted lane offset precedes the slab loop; next-step word load precedes this step's decode.
        self.assertLess(tc.index("a_swz[mt] = (a_row[mt] & 7) << 3"), tc.index("for (int lst = 0;"))
        self.assertLess(tc.index("w_next = sB[cur][sub + 1]"), tc.index("decode_step_meta<MODE>(w_cur"))

    def test_launch_symbols_and_sync_check(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/fitq_trellis_gemm")
        self.assertEqual(bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]), "fitq_trellis_gemm_cuda_launch")
        txt = KERNEL_CU.read_text(encoding="utf-8")
        self.assertRegex(txt, r'extern\s+"C"\s+void\s+fitq_trellis_gemm_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+void\s+fitq_trellis_gemm_bf16_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_rot_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_rot_bf16_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_swiglu_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_swiglu_bf16_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_swiglu_rot_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_swiglu_rot_bf16_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_splitk_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_prep_x_rot_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_gemm_a8_cuda_launch\s*\(')
        self.assertRegex(txt, r'extern\s+"C"\s+cudaError_t\s+fitq_trellis_ensure_workspace_cuda_launch\s*\(')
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
            "constexpr int cudaDevAttrMultiProcessorCount = 16;\n"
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
            "template <typename T> inline T __shfl_sync(unsigned, T v, int) { return v; }\n"
            "template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline cudaError_t cudaMalloc(T** p, size_t) { *p = nullptr; return cudaSuccess; }\n"
            "inline cudaError_t cudaFree(void*) { return cudaSuccess; }\n"
            "inline cudaError_t cudaGetLastError() { return cudaSuccess; }\n"
            "inline cudaError_t cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }\n"
            "inline cudaError_t cudaDeviceGetAttribute(int* val, int, int) { *val = 48; return cudaSuccess; }\n"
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
            disp_src = re.sub(r"<<<[^>]+>>>", "", DISPATCH_CUH.read_text(encoding="utf-8"))
            (tp / "fitq_dispatch.cuh").write_text(disp_src, encoding="utf-8")
            for hdr in (A8_CUH, A8_COMMON_CUH):
                stripped = re.sub(r"<<<[^>]+>>>", "", hdr.read_text(encoding="utf-8"))
                (tp / hdr.name).write_text(stripped, encoding="utf-8")
            src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
            syntax_cpp = tp / "champion_syntax.cpp"
            syntax_cpp.write_text(src, encoding="utf-8")
            proc = subprocess.run(
                [cxx, "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Wno-unused-parameter", "-fsyntax-only", "-I", str(tp), "-I", str(CUDA_DIR), str(syntax_cpp)],
                capture_output=True, text=True, env=_env(),
            )
            self.assertEqual(proc.returncode, 0, f"CUDA stub syntax check failed:\n{proc.stderr}")

            quad_src = re.sub(r"<<<[^>]+>>>", "", QUAD_SWEEP_CU.read_text(encoding="utf-8"))
            quad_src = "#include <cuda_runtime.h>\nusing cudaEvent_t = void*;\n" \
                "inline cudaError_t cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }\n" \
                "inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }\n" \
                "inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }\n" \
                "inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }\n" \
                "inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }\n" \
                "inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }\n" + quad_src
            quad_cpp = tp / "quad_sweep_syntax.cpp"
            quad_cpp.write_text(quad_src, encoding="utf-8")
            qproc = subprocess.run(
                [cxx, "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Wno-unused-parameter", "-fsyntax-only", "-I", str(tp), "-I", str(CUDA_DIR), str(quad_cpp)],
                capture_output=True, text=True, env=_env(),
            )
            self.assertEqual(qproc.returncode, 0, f"quad sweep stub syntax check failed:\n{qproc.stderr}")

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
        for sym in ("fitq_trellis_gemm_swiglu_cuda_launch", "fitq_trellis_gemm_swiglu_bf16_cuda_launch"):
            fn = getattr(cls.gpu, sym)
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
        for sym in ("fitq_trellis_gemm_swiglu_rot_cuda_launch", "fitq_trellis_gemm_swiglu_rot_bf16_cuda_launch"):
            fn = getattr(cls.gpu, sym)
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_float, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
        cls.gpu.fitq_trellis_gemm_splitk_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        cls.gpu.fitq_trellis_gemm_splitk_cuda_launch.restype = ctypes.c_int
        cls.gpu.fitq_trellis_prep_x_rot_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        cls.gpu.fitq_trellis_prep_x_rot_cuda_launch.restype = ctypes.c_int
        cls.gpu.fitq_trellis_gemm_a8_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.gpu.fitq_trellis_gemm_a8_cuda_launch.restype = ctypes.c_int
        cls.gpu.fitq_trellis_ensure_workspace_cuda_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        cls.gpu.fitq_trellis_ensure_workspace_cuda_launch.restype = ctypes.c_int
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
        cls.cpu.fitq_trellis_gemm_a8_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.cpu.fitq_trellis_gemm_a8_run.restype = ctypes.c_int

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

    def _run_a8_gpu(
        self,
        m_rows: int,
        n_cols: int,
        k_cols: int,
        mode: int,
        unit: float,
        rot_in: int,
        rot_out: int,
        a8_block: int,
        streams: np.ndarray,
        s_row: np.ndarray,
        in_signs: np.ndarray | None,
        out_signs: np.ndarray | None,
        x: np.ndarray,
    ) -> np.ndarray:
        out_bytes = m_rows * n_cols * 4
        streams_buf = cuda_harness.DeviceBuf(self.cudart, streams.nbytes)
        s_row_buf = cuda_harness.DeviceBuf(self.cudart, s_row.nbytes)
        x_buf = cuda_harness.DeviceBuf(self.cudart, x.nbytes)
        in_buf = cuda_harness.DeviceBuf(self.cudart, in_signs.nbytes) if in_signs is not None else None
        out_signs_buf = cuda_harness.DeviceBuf(self.cudart, out_signs.nbytes) if out_signs is not None else None
        out_buf = cuda_harness.DeviceBuf(self.cudart, out_bytes)
        try:
            streams_buf.copy_from_bytes(streams.tobytes())
            s_row_buf.copy_from_bytes(s_row.tobytes())
            x_buf.copy_from_bytes(x.tobytes())
            if in_buf is not None and in_signs is not None:
                in_buf.copy_from_bytes(in_signs.tobytes())
            if out_signs_buf is not None and out_signs is not None:
                out_signs_buf.copy_from_bytes(out_signs.tobytes())
            rc = self.gpu.fitq_trellis_gemm_a8_cuda_launch(
                m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), rot_in, rot_out, a8_block,
                streams_buf.ptr, s_row_buf.ptr,
                in_buf.ptr if in_buf is not None else None,
                out_signs_buf.ptr if out_signs_buf is not None else None,
                x_buf.ptr, out_buf.ptr, None,
            )
            self.assertEqual(rc, 0, f"CUDA A8 launch failed: rc={rc}")
            self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA A8 execution failed")
            raw = out_buf.copy_to_bytes(out_bytes)
        finally:
            out_buf.close()
            if out_signs_buf is not None:
                out_signs_buf.close()
            if in_buf is not None:
                in_buf.close()
            x_buf.close()
            s_row_buf.close()
            streams_buf.close()
        return np.frombuffer(raw, dtype=np.float32).reshape(m_rows, n_cols).copy()

    def test_a8_cuda_parity_official_e2e_vectors(self) -> None:
        m_rows, n_cols, k_cols = E2E_SHAPE
        x, _x_rot, sign_in, data = _official_e2e_data()
        for name in ("fq2", "fq2p5", "fq3"):
            mode, unit, streams, s_row, out_signs = data[name]
            yrot_ref, _ = _py_a8_reference(
                m_rows, n_cols, k_cols, mode, unit, 128, 1, 128, streams, s_row, sign_in, None, x
            )
            _, y_ref = _py_a8_reference(
                m_rows, n_cols, k_cols, mode, unit, 128, 128, 128, streams, s_row, sign_in, out_signs, x
            )
            yrot_sha, y_sha = E2E_CODE_SHA256[name]
            with self.subTest(code=name, stage="y_rot_a8"):
                got_rot = self._run_a8_gpu(
                    m_rows, n_cols, k_cols, mode, unit, 128, 1, 128,
                    streams, s_row, sign_in, None, x,
                )
                self.assertTrue(np.array_equal(got_rot, yrot_ref))
                self.assertEqual(_sha256_arr(got_rot), yrot_sha)
            with self.subTest(code=name, stage="y_a8"):
                got = self._run_a8_gpu(
                    m_rows, n_cols, k_cols, mode, unit, 128, 128, 128,
                    streams, s_row, sign_in, out_signs, x,
                )
                self.assertTrue(np.array_equal(got, y_ref))
                self.assertEqual(_sha256_arr(got), y_sha)

    def test_a8_cuda_parity_boundaries_and_extrema(self) -> None:
        cases = (
            ("blocks_one", 1, 16, 16, 128, 2, 32, 128, "random"),
            ("blocks_two", 0, 128, 128, 128, 3, 48, 256, "random"),
            ("ragged_k192_n80", 2, 128, 128, 128, 2, 80, 192, "random"),
            ("odd_48", 1, 16, 16, 128, 2, 48, 48, "random"),
            ("whole_token", 0, 1, 1, 0, 2, 32, 64, "random"),
            ("no_rotation", 2, 1, 1, 16, 1, 16, 64, "random"),
            ("zero_subnormal", 1, 1, 1, 16, 2, 32, 64, "special"),
            ("rne_extrema", 2, 1, 1, 16, 2, 32, 64, "extrema"),
        )
        for idx, (name, mode, rot_in, rot_out, a8_block, m_rows, n_cols, k_cols, xkind) in enumerate(cases):
            with self.subTest(case=name):
                rng = np.random.default_rng(30000 + idx * 37 + mode)
                streams = _det_streams(mode, n_cols, k_cols, 31000 + idx * 19)
                s_row = rng.uniform(0.02, 0.25, size=n_cols).astype(np.float32)
                unit = MODES[mode][6]
                n_words_in = (k_cols + 31) // 32
                n_words_out = (n_cols + 31) // 32
                in_signs = rng.integers(0, 1 << 32, size=n_words_in, dtype=np.uint32)
                out_signs = rng.integers(0, 1 << 32, size=n_words_out, dtype=np.uint32)
                if k_cols % 32:
                    in_signs[-1] |= np.uint32((0xFFFFFFFF << (k_cols % 32)) & 0xFFFFFFFF)
                if n_cols % 32:
                    out_signs[-1] |= np.uint32((0xFFFFFFFF << (n_cols % 32)) & 0xFFFFFFFF)
                if rot_in < 2:
                    in_signs = None
                if rot_out < 2:
                    out_signs = None

                if xkind == "random":
                    x = rng.uniform(-1.5, 1.5, size=(m_rows, k_cols)).astype(np.float32)
                elif xkind == "special":
                    x = np.zeros((m_rows, k_cols), dtype=np.float32)
                    x[:, 16:32] = np.array(
                        [1e-40, -1e-40, 1e-38, -1e-38, 1e-30, -1e-30, 0.5e-8, -0.5e-8,
                         2e-9, -2e-9, 1e-12, -1e-12, 3e-20, -3e-20, 0.0, -0.0],
                        dtype=np.float32,
                    )
                    x[:, 32:48] = np.float32(1e-9) * rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(m_rows, 16))
                    x[:, 48:64] = rng.uniform(-1.0, 1.0, size=(m_rows, 16)).astype(np.float32)
                else:
                    x = np.zeros((m_rows, k_cols), dtype=np.float32)
                    ties = np.array(
                        [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5,
                         126.5, -126.5, 3.5, -3.5, 0.25, -0.25, 1.0, -1.0],
                        dtype=np.float32,
                    )
                    huge = np.array(
                        [1e30, -5e29, 2.5e29, -1.25e29, 7e28, -7e28, 1e20, -1e20,
                         1e10, -1e10, 3e29, -3e29, 0.5e30, -0.5e30, 4e29, -4e29],
                        dtype=np.float32,
                    )
                    tiny_floor = np.array(
                        [1e-8, -1e-8, 0.5e-8, -0.5e-8, 1e-9, -1e-9, 3e-8, -3e-8,
                         0.0, -0.0, 1e-12, -1e-12, 5e-9, -5e-9, 2e-8, -2e-8],
                        dtype=np.float32,
                    )
                    subn = np.array(
                        [1e-40, -1e-40, 1e-38, -1e-38, 1e-45, -1e-45, 0.0, -0.0,
                         1e-41, -1e-41, 2e-40, -2e-40, 1e-39, -1e-39, 1e-44, -1e-44],
                        dtype=np.float32,
                    )
                    x[0, 0:16] = ties
                    x[0, 16:32] = huge
                    x[0, 32:48] = tiny_floor
                    x[0, 48:64] = subn
                    if m_rows > 1:
                        x[1, 0:16] = -ties
                        x[1, 16:32] = -huge
                        x[1, 32:48] = subn
                        x[1, 48:64] = tiny_floor

                got_gpu = self._run_a8_gpu(
                    m_rows, n_cols, k_cols, mode, unit, rot_in, rot_out, a8_block,
                    streams, s_row, in_signs, out_signs, x,
                )
                cpu_out = np.zeros((m_rows, n_cols), dtype=np.float32)
                rc = self.cpu.fitq_trellis_gemm_a8_run(
                    m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), rot_in, rot_out, a8_block,
                    streams.ctypes.data, s_row.ctypes.data,
                    in_signs.ctypes.data if in_signs is not None else None,
                    out_signs.ctypes.data if out_signs is not None else None,
                    x.ctypes.data, cpu_out.ctypes.data,
                )
                self.assertEqual(rc, 0)
                yrot_ref, y_ref = _py_a8_reference(
                    m_rows, n_cols, k_cols, mode, unit, rot_in, rot_out, a8_block,
                    streams, s_row, in_signs, out_signs, x,
                )
                want = yrot_ref if rot_out < 2 else y_ref
                self.assertTrue(np.array_equal(got_gpu, want))
                self.assertTrue(np.array_equal(got_gpu, cpu_out))

    def test_a8_invalid_arguments_return_error(self) -> None:
        m_rows, n_cols, k_cols, mode, unit = 1, 32, 32, 1, MODES[1][6]
        streams = _det_streams(mode, n_cols, k_cols, 39991)
        s_row = np.ones(n_cols, dtype=np.float32)
        x = np.ones((m_rows, k_cols), dtype=np.float32)
        streams_buf = cuda_harness.DeviceBuf(self.cudart, streams.nbytes)
        s_row_buf = cuda_harness.DeviceBuf(self.cudart, s_row.nbytes)
        x_buf = cuda_harness.DeviceBuf(self.cudart, x.nbytes)
        out_buf = cuda_harness.DeviceBuf(self.cudart, m_rows * n_cols * 4)
        try:
            streams_buf.copy_from_bytes(streams.tobytes())
            s_row_buf.copy_from_bytes(s_row.tobytes())
            x_buf.copy_from_bytes(x.tobytes())
            for bad_a8 in (8, 12, 24, 96, -16):
                with self.subTest(bad_a8=bad_a8):
                    rc = self.gpu.fitq_trellis_gemm_a8_cuda_launch(
                        m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), 16, 16, bad_a8,
                        streams_buf.ptr, s_row_buf.ptr, None, None, x_buf.ptr, out_buf.ptr, None,
                    )
                    self.assertEqual(rc, 1, f"expected cudaErrorInvalidValue, got {rc}")
            for bad_rot in (0, -16, 96, 256):
                with self.subTest(bad_rot=bad_rot):
                    rc = self.gpu.fitq_trellis_gemm_a8_cuda_launch(
                        m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), bad_rot, 16, 16,
                        streams_buf.ptr, s_row_buf.ptr, None, None, x_buf.ptr, out_buf.ptr, None,
                    )
                    self.assertEqual(rc, 1)
                    rc = self.gpu.fitq_trellis_gemm_a8_cuda_launch(
                        m_rows, n_cols, k_cols, mode, ctypes.c_float(unit), 16, bad_rot, 16,
                        streams_buf.ptr, s_row_buf.ptr, None, None, x_buf.ptr, out_buf.ptr, None,
                    )
                    self.assertEqual(rc, 1)
        finally:
            out_buf.close()
            x_buf.close()
            s_row_buf.close()
            streams_buf.close()

    def test_splitk_parity_all_modes(self) -> None:
        tol = SPEC["tolerances"]
        self.assertEqual(self.gpu.fitq_trellis_ensure_workspace_cuda_launch(32, 256, 512, 4), 0)
        for mode, name, _, _, _, _, unit in MODES:
            for m, is_rot, bf16 in ((32, False, False), (32, True, False), (19, True, False), (19, True, True)):
                rng = np.random.default_rng(11200 + mode * 37 + m * 5 + int(is_rot) * 11 + int(bf16) * 3)
                n, k = 256, 512
                streams = _det_streams(mode, n, k, 11300 + mode * 19 + m)
                s_row = rng.uniform(0.02, 0.25, size=n).astype(np.float32)
                in_scale = rng.uniform(0.25, 4.0, size=k).astype(np.float32) if is_rot else None
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k) if is_rot else None
                x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
                ref = np.zeros(m * n, dtype=np.float32)
                if is_rot:
                    self.assertEqual(
                        self.cpu.fitq_trellis_gemm_rot_run(
                            m, n, k, mode, ctypes.c_float(unit), 128,
                            streams.ctypes.data, s_row.ctypes.data,
                            in_scale.ctypes.data if in_scale is not None else None,
                            signs.ctypes.data if signs is not None else None,
                            x.ctypes.data, ref.ctypes.data,
                        ),
                        0,
                    )
                else:
                    self.cpu.fitq_trellis_gemm_run(
                        m, n, k, mode, ctypes.c_float(unit),
                        streams.ctypes.data, s_row.ctypes.data, x.ctypes.data, ref.ctypes.data,
                    )
                out_bytes = m * n * (2 if bf16 else 4)
                streams_buf = cuda_harness.DeviceBuf(self.cudart, streams.nbytes)
                s_row_buf = cuda_harness.DeviceBuf(self.cudart, s_row.nbytes)
                scale_buf = cuda_harness.DeviceBuf(self.cudart, in_scale.nbytes) if in_scale is not None else None
                signs_buf = cuda_harness.DeviceBuf(self.cudart, signs.nbytes) if signs is not None else None
                x_buf = cuda_harness.DeviceBuf(self.cudart, x.nbytes)
                out_buf = cuda_harness.DeviceBuf(self.cudart, out_bytes)
                try:
                    streams_buf.copy_from_bytes(streams.tobytes())
                    s_row_buf.copy_from_bytes(s_row.tobytes())
                    if scale_buf is not None and in_scale is not None:
                        scale_buf.copy_from_bytes(in_scale.tobytes())
                    if signs_buf is not None and signs is not None:
                        signs_buf.copy_from_bytes(signs.tobytes())
                    x_buf.copy_from_bytes(x.tobytes())
                    unsplit = None
                    cfgs = ((4, 1), (2, 1), (4, 2), (2, 2), (4, 4), (2, 4)) if (m == 32 and not is_rot) else ((4, 1), (2, 2), (4, 4), (2, 4))
                    for bn_tiles, split_k in cfgs:
                        with self.subTest(mode=name, M=m, rot=is_rot, bf16=bf16, bn_tiles=bn_tiles, split_k=split_k):
                            rc = self.gpu.fitq_trellis_gemm_splitk_cuda_launch(
                                m, n, k, mode, ctypes.c_float(unit), bn_tiles, split_k, int(is_rot), 128,
                                streams_buf.ptr, s_row_buf.ptr,
                                scale_buf.ptr if scale_buf is not None else None,
                                signs_buf.ptr if signs_buf is not None else None,
                                x_buf.ptr, out_buf.ptr, int(bf16), None,
                            )
                            self.assertEqual(rc, 0, f"splitk launch failed: rc={rc}")
                            self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA sync failed")
                            raw = out_buf.copy_to_bytes(out_bytes)
                            got = _bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).copy()) if bf16 else np.frombuffer(raw, dtype=np.float32).copy()
                            rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                            if bf16:
                                self.assertLessEqual(rel_l2, 0.015)
                            else:
                                max_abs = float(np.max(np.abs(got - ref)))
                                self.assertLessEqual(max_abs, max(tol["max_abs_err"], 1e-2))
                                self.assertLessEqual(rel_l2, tol["rel_l2"])
                                if unsplit is None:
                                    unsplit = got
                                else:
                                    self.assertLessEqual(float(np.max(np.abs(got - unsplit))), 1e-2)
                finally:
                    out_buf.close()
                    x_buf.close()
                    if signs_buf is not None:
                        signs_buf.close()
                    if scale_buf is not None:
                        scale_buf.close()
                    s_row_buf.close()
                    streams_buf.close()

    def test_prep_x_rot_tiled_parity(self) -> None:
        for m, k, block_size in ((32, 128, 128), (32, 512, 64), (32, 1024, 128), (32, 1280, 128), (32, 6656, 128)):
            with self.subTest(M=m, K=k, B=block_size):
                rng = np.random.default_rng(12100 + k + m)
                x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
                in_scale = rng.uniform(0.25, 4.0, size=k).astype(np.float32)
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k)
                x_buf = cuda_harness.DeviceBuf(self.cudart, x.nbytes)
                scale_buf = cuda_harness.DeviceBuf(self.cudart, in_scale.nbytes)
                signs_buf = cuda_harness.DeviceBuf(self.cudart, signs.nbytes)
                xh_ref = cuda_harness.DeviceBuf(self.cudart, m * k * 2)
                xh_til = cuda_harness.DeviceBuf(self.cudart, m * k * 2)
                sx_ref = cuda_harness.DeviceBuf(self.cudart, m * 4)
                sx_til = cuda_harness.DeviceBuf(self.cudart, m * 4)
                try:
                    x_buf.copy_from_bytes(x.tobytes())
                    scale_buf.copy_from_bytes(in_scale.tobytes())
                    signs_buf.copy_from_bytes(signs.tobytes())
                    rc0 = self.gpu.fitq_trellis_prep_x_rot_cuda_launch(
                        m, k, block_size, scale_buf.ptr, signs_buf.ptr, x_buf.ptr, xh_ref.ptr, sx_ref.ptr, 0, None
                    )
                    rc1 = self.gpu.fitq_trellis_prep_x_rot_cuda_launch(
                        m, k, block_size, scale_buf.ptr, signs_buf.ptr, x_buf.ptr, xh_til.ptr, sx_til.ptr, 1, None
                    )
                    self.assertEqual(rc0, 0)
                    self.assertEqual(rc1, 0)
                    self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0)
                    xh0 = np.frombuffer(xh_ref.copy_to_bytes(m * k * 2), dtype=np.uint16).copy()
                    xh1 = np.frombuffer(xh_til.copy_to_bytes(m * k * 2), dtype=np.uint16).copy()
                    sx0 = np.frombuffer(sx_ref.copy_to_bytes(m * 4), dtype=np.float32).copy()
                    sx1 = np.frombuffer(sx_til.copy_to_bytes(m * 4), dtype=np.float32).copy()
                    self.assertTrue(np.array_equal(xh0, xh1), "x_h mismatch between tiled and baseline prep_x_rot")
                    self.assertLessEqual(float(np.max(np.abs(sx0 - sx1))), 1e-3)
                finally:
                    sx_til.close()
                    sx_ref.close()
                    xh_til.close()
                    xh_ref.close()
                    signs_buf.close()
                    scale_buf.close()
                    x_buf.close()

    def _run_swiglu_case(
        self,
        m: int,
        n: int,
        k: int,
        mode: int,
        unit_g: float,
        unit_u: float,
        *,
        rotated: bool,
        distinct_rot: bool = False,
        block_size: int = 128,
        bf16: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(13100 + mode * 43 + m * 11 + n + k + int(rotated) + int(distinct_rot) * 7)
        streams_g = _det_streams(mode, n, k, 13200 + mode * 17 + m + n)
        streams_u = _det_streams(mode, n, k, 13300 + mode * 23 + m + n)
        s_row_g = rng.uniform(0.02, 0.25, size=n).astype(np.float32)
        s_row_u = rng.uniform(0.02, 0.25, size=n).astype(np.float32)
        in_scale_g = rng.uniform(0.25, 4.0, size=k).astype(np.float32) if rotated else None
        signs_g = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k) if rotated else None
        in_scale_u = rng.uniform(0.25, 4.0, size=k).astype(np.float32) if (rotated and distinct_rot) else in_scale_g
        signs_u = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k) if (rotated and distinct_rot) else signs_g
        x = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
        out_bytes = m * n * (2 if bf16 else 4)
        sg_buf = cuda_harness.DeviceBuf(self.cudart, streams_g.nbytes)
        su_buf = cuda_harness.DeviceBuf(self.cudart, streams_u.nbytes)
        rg_buf = cuda_harness.DeviceBuf(self.cudart, s_row_g.nbytes)
        ru_buf = cuda_harness.DeviceBuf(self.cudart, s_row_u.nbytes)
        x_buf = cuda_harness.DeviceBuf(self.cudart, x.nbytes)
        scale_g_buf = cuda_harness.DeviceBuf(self.cudart, in_scale_g.nbytes) if in_scale_g is not None else None
        signs_g_buf = cuda_harness.DeviceBuf(self.cudart, signs_g.nbytes) if signs_g is not None else None
        scale_u_buf = cuda_harness.DeviceBuf(self.cudart, in_scale_u.nbytes) if (distinct_rot and in_scale_u is not None) else scale_g_buf
        signs_u_buf = cuda_harness.DeviceBuf(self.cudart, signs_u.nbytes) if (distinct_rot and signs_u is not None) else signs_g_buf
        out_buf = cuda_harness.DeviceBuf(self.cudart, out_bytes)
        try:
            sg_buf.copy_from_bytes(streams_g.tobytes())
            su_buf.copy_from_bytes(streams_u.tobytes())
            rg_buf.copy_from_bytes(s_row_g.tobytes())
            ru_buf.copy_from_bytes(s_row_u.tobytes())
            x_buf.copy_from_bytes(x.tobytes())
            if scale_g_buf is not None and in_scale_g is not None:
                scale_g_buf.copy_from_bytes(in_scale_g.tobytes())
            if signs_g_buf is not None and signs_g is not None:
                signs_g_buf.copy_from_bytes(signs_g.tobytes())
            if distinct_rot and scale_u_buf is not None and in_scale_u is not None:
                scale_u_buf.copy_from_bytes(in_scale_u.tobytes())
            if distinct_rot and signs_u_buf is not None and signs_u is not None:
                signs_u_buf.copy_from_bytes(signs_u.tobytes())
            if rotated:
                fn = self.gpu.fitq_trellis_gemm_swiglu_rot_bf16_cuda_launch if bf16 else self.gpu.fitq_trellis_gemm_swiglu_rot_cuda_launch
                rc = fn(
                    m, n, k, mode, ctypes.c_float(unit_g), ctypes.c_float(unit_u), block_size,
                    sg_buf.ptr, su_buf.ptr, rg_buf.ptr, ru_buf.ptr,
                    scale_g_buf.ptr if scale_g_buf is not None else None,
                    signs_g_buf.ptr if signs_g_buf is not None else None,
                    scale_u_buf.ptr if scale_u_buf is not None else None,
                    signs_u_buf.ptr if signs_u_buf is not None else None,
                    x_buf.ptr, out_buf.ptr, None,
                )
            else:
                fn = self.gpu.fitq_trellis_gemm_swiglu_bf16_cuda_launch if bf16 else self.gpu.fitq_trellis_gemm_swiglu_cuda_launch
                rc = fn(
                    m, n, k, mode, ctypes.c_float(unit_g), ctypes.c_float(unit_u),
                    sg_buf.ptr, su_buf.ptr, rg_buf.ptr, ru_buf.ptr,
                    x_buf.ptr, out_buf.ptr, None,
                )
            self.assertEqual(rc, 0, f"swiglu launch failed: rc={rc}")
            self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA sync failed")
            raw = out_buf.copy_to_bytes(out_bytes)
        finally:
            out_buf.close()
            if distinct_rot and signs_u_buf is not None:
                signs_u_buf.close()
            if distinct_rot and scale_u_buf is not None:
                scale_u_buf.close()
            if signs_g_buf is not None:
                signs_g_buf.close()
            if scale_g_buf is not None:
                scale_g_buf.close()
            x_buf.close()
            ru_buf.close()
            rg_buf.close()
            su_buf.close()
            sg_buf.close()
        got = _bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).copy()) if bf16 else np.frombuffer(raw, dtype=np.float32).copy()
        ref_g = np.zeros(m * n, dtype=np.float32)
        ref_u = np.zeros(m * n, dtype=np.float32)
        if rotated:
            self.assertEqual(
                self.cpu.fitq_trellis_gemm_rot_run(
                    m, n, k, mode, ctypes.c_float(unit_g), block_size,
                    streams_g.ctypes.data, s_row_g.ctypes.data,
                    in_scale_g.ctypes.data if in_scale_g is not None else None,
                    signs_g.ctypes.data if signs_g is not None else None,
                    x.ctypes.data, ref_g.ctypes.data,
                ),
                0,
            )
            self.assertEqual(
                self.cpu.fitq_trellis_gemm_rot_run(
                    m, n, k, mode, ctypes.c_float(unit_u), block_size,
                    streams_u.ctypes.data, s_row_u.ctypes.data,
                    in_scale_u.ctypes.data if in_scale_u is not None else None,
                    signs_u.ctypes.data if signs_u is not None else None,
                    x.ctypes.data, ref_u.ctypes.data,
                ),
                0,
            )
        else:
            self.cpu.fitq_trellis_gemm_run(
                m, n, k, mode, ctypes.c_float(unit_g),
                streams_g.ctypes.data, s_row_g.ctypes.data, x.ctypes.data, ref_g.ctypes.data,
            )
            self.cpu.fitq_trellis_gemm_run(
                m, n, k, mode, ctypes.c_float(unit_u),
                streams_u.ctypes.data, s_row_u.ctypes.data, x.ctypes.data, ref_u.ctypes.data,
            )
        ref = (ref_g / (1.0 + np.exp(-np.clip(ref_g, -88.0, 88.0)))) * ref_u
        return got, ref.astype(np.float32)

    def test_fused_swiglu_parity_fp32_and_bf16(self) -> None:
        for mode, name, _, _, _, _, unit in MODES:
            unit_u = unit * 0.85
            for m, n, k, rotated, distinct_rot in (
                (1, 128, 256, False, False),
                (1, 128, 256, True, False),
                (8, 64, 48, True, False),
                (32, 128, 256, False, False),
                (32, 256, 512, True, False),
                (32, 256, 512, True, True),
                (33, 80, 256, True, False),
                (64, 256, 512, True, False),
            ):
                with self.subTest(mode=name, M=m, N=n, K=k, rot=rotated, distinct_rot=distinct_rot):
                    got, ref = self._run_swiglu_case(
                        m, n, k, mode, unit, unit_u, rotated=rotated, distinct_rot=distinct_rot, bf16=False
                    )
                    max_abs = float(np.max(np.abs(got - ref)))
                    rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                    # silu(gate) * up amplifies FP16 Tensor-Core rounding with K and output scale.
                    self.assertLessEqual(max_abs, 0.03, f"max_abs={max_abs}")
                    self.assertLessEqual(rel_l2, 0.02, f"rel_l2={rel_l2}")
            with self.subTest(mode=name, bf16=True):
                got, ref = self._run_swiglu_case(32, 128, 256, mode, unit, unit_u, rotated=True, bf16=True)
                rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                self.assertLessEqual(rel_l2, 0.02)

    def test_fused_swiglu_distinct_rotations_parity(self) -> None:
        self.assertEqual(self.gpu.fitq_trellis_ensure_workspace_cuda_launch(64, 256, 512, 4), 0)
        for mode, name, _, _, _, _, unit in MODES:
            unit_u = unit * 0.85
            for m, n, k, bf16 in (
                (16, 256, 512, False),
                (16, 128, 256, True),
                (32, 256, 512, False),
                (32, 128, 256, True),
                (64, 256, 512, False),
                (64, 128, 256, True),
            ):
                with self.subTest(mode=name, M=m, N=n, K=k, bf16=bf16):
                    got, ref = self._run_swiglu_case(
                        m, n, k, mode, unit, unit_u, rotated=True, distinct_rot=True, bf16=bf16
                    )
                    rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
                    if bf16:
                        self.assertLessEqual(rel_l2, 0.02, f"bf16 dual rel_l2={rel_l2}")
                    else:
                        max_abs = float(np.max(np.abs(got - ref)))
                        self.assertLessEqual(max_abs, 0.03, f"dual max_abs={max_abs}")
                        self.assertLessEqual(rel_l2, 0.02, f"dual rel_l2={rel_l2}")


def benchmark_m32_fq3_shapes(
    *,
    warmup: int = 10,
    iters: int = 50,
    batch_m: int = 32,
) -> list[dict[str, float | int | str]]:
    """Optional SM121a timing helper labeled purely by (N, K) geometry for mode 2 (fq3)."""
    if cuda_harness.find_nvcc() is None or not cuda_harness.has_sm121_gpu():
        raise RuntimeError("SM121a device and nvcc are required")
    mode = 2
    unit = MODES[mode][6]
    words = 16 + 4 * mode
    results: list[dict[str, float | int | str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        so_path = Path(tmp) / "fitq_bench.so"
        built = cuda_harness.compile_shared_so(KERNEL_CU, so_path, arch="sm_121a", strict_ptx=True)
        if built["spills_bytes"] != 0:
            raise RuntimeError(f"PTX spills detected: {built['spills_bytes']}")
        gpu = ctypes.CDLL(str(so_path))
        cudart = cuda_harness.load_cudart()
        rot_fn = gpu.fitq_trellis_gemm_rot_cuda_launch
        rot_fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        rot_fn.restype = ctypes.c_int
        swiglu_fn = gpu.fitq_trellis_gemm_swiglu_rot_cuda_launch
        swiglu_fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        swiglu_fn.restype = ctypes.c_int
        import time

        for n_dim, k_dim in BENCH_M32_FQ3_SHAPES:
            rng = np.random.default_rng(14000 + n_dim + k_dim)
            streams = _det_streams(mode, n_dim, k_dim, 14100 + n_dim)
            s_row = rng.uniform(0.02, 0.25, size=n_dim).astype(np.float32)
            in_scale = rng.uniform(0.25, 4.0, size=k_dim).astype(np.float32)
            signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k_dim)
            x = rng.uniform(-1.0, 1.0, size=(batch_m, k_dim)).astype(np.float32)
            sb = cuda_harness.DeviceBuf(cudart, streams.nbytes)
            rb = cuda_harness.DeviceBuf(cudart, s_row.nbytes)
            ib = cuda_harness.DeviceBuf(cudart, in_scale.nbytes)
            gb = cuda_harness.DeviceBuf(cudart, signs.nbytes)
            xb = cuda_harness.DeviceBuf(cudart, x.nbytes)
            ob = cuda_harness.DeviceBuf(cudart, batch_m * n_dim * 4)
            try:
                sb.copy_from_bytes(streams.tobytes())
                rb.copy_from_bytes(s_row.tobytes())
                ib.copy_from_bytes(in_scale.tobytes())
                gb.copy_from_bytes(signs.tobytes())
                xb.copy_from_bytes(x.tobytes())
                for _ in range(warmup):
                    rot_fn(batch_m, n_dim, k_dim, mode, ctypes.c_float(unit), 128, sb.ptr, rb.ptr, ib.ptr, gb.ptr, xb.ptr, ob.ptr, None)
                cudart.cudaDeviceSynchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    rot_fn(batch_m, n_dim, k_dim, mode, ctypes.c_float(unit), 128, sb.ptr, rb.ptr, ib.ptr, gb.ptr, xb.ptr, ob.ptr, None)
                cudart.cudaDeviceSynchronize()
                sec = (time.perf_counter() - t0) / max(iters, 1)
                weight_bytes = (n_dim // 16) * (k_dim // 16) * words * 4
                results.append({"shape": f"M={batch_m},N={n_dim},K={k_dim}", "N": n_dim, "K": k_dim, "us": sec * 1e6, "gbps": weight_bytes / sec / 1e9})
                if (n_dim, k_dim) == (23552, 6656):
                    for _ in range(warmup):
                        swiglu_fn(batch_m, n_dim, k_dim, mode, ctypes.c_float(unit), ctypes.c_float(unit), 128, sb.ptr, sb.ptr, rb.ptr, rb.ptr, ib.ptr, gb.ptr, ib.ptr, gb.ptr, xb.ptr, ob.ptr, None)
                    cudart.cudaDeviceSynchronize()
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        swiglu_fn(batch_m, n_dim, k_dim, mode, ctypes.c_float(unit), ctypes.c_float(unit), 128, sb.ptr, sb.ptr, rb.ptr, rb.ptr, ib.ptr, gb.ptr, ib.ptr, gb.ptr, xb.ptr, ob.ptr, None)
                    cudart.cudaDeviceSynchronize()
                    sec_sw = (time.perf_counter() - t0) / max(iters, 1)
                    results.append({"shape": f"swiglu:M={batch_m},N={n_dim},K={k_dim}", "N": n_dim, "K": k_dim, "us": sec_sw * 1e6, "gbps": (2 * weight_bytes) / sec_sw / 1e9})
            finally:
                ob.close()
                xb.close()
                gb.close()
                ib.close()
                rb.close()
                sb.close()

        # Distinct-rotation fused SwiGLU vs unfused baseline at 2x[19968, 6656] (M=16 and M=32).
        n_dim, k_dim = 19968, 6656
        for dual_m in (16, 32):
            rng = np.random.default_rng(15000 + dual_m)
            streams = _det_streams(mode, n_dim, k_dim, 15100 + dual_m)
            s_row = rng.uniform(0.02, 0.25, size=n_dim).astype(np.float32)
            in_scale_g = rng.uniform(0.25, 4.0, size=k_dim).astype(np.float32)
            signs_g = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k_dim)
            in_scale_u = rng.uniform(0.25, 4.0, size=k_dim).astype(np.float32)
            signs_u = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k_dim)
            x = rng.uniform(-1.0, 1.0, size=(dual_m, k_dim)).astype(np.float32)
            sb = cuda_harness.DeviceBuf(cudart, streams.nbytes)
            rb = cuda_harness.DeviceBuf(cudart, s_row.nbytes)
            igb = cuda_harness.DeviceBuf(cudart, in_scale_g.nbytes)
            sgb = cuda_harness.DeviceBuf(cudart, signs_g.nbytes)
            iub = cuda_harness.DeviceBuf(cudart, in_scale_u.nbytes)
            sub = cuda_harness.DeviceBuf(cudart, signs_u.nbytes)
            xb = cuda_harness.DeviceBuf(cudart, x.nbytes)
            ob = cuda_harness.DeviceBuf(cudart, dual_m * n_dim * 4)
            try:
                sb.copy_from_bytes(streams.tobytes())
                rb.copy_from_bytes(s_row.tobytes())
                igb.copy_from_bytes(in_scale_g.tobytes())
                sgb.copy_from_bytes(signs_g.tobytes())
                iub.copy_from_bytes(in_scale_u.tobytes())
                sub.copy_from_bytes(signs_u.tobytes())
                xb.copy_from_bytes(x.tobytes())
                weight_bytes = (n_dim // 16) * (k_dim // 16) * words * 4
                for _ in range(warmup):
                    rot_fn(dual_m, n_dim, k_dim, mode, ctypes.c_float(unit), 128, sb.ptr, rb.ptr, igb.ptr, sgb.ptr, xb.ptr, ob.ptr, None)
                    rot_fn(dual_m, n_dim, k_dim, mode, ctypes.c_float(unit), 128, sb.ptr, rb.ptr, iub.ptr, sub.ptr, xb.ptr, ob.ptr, None)
                cudart.cudaDeviceSynchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    rot_fn(dual_m, n_dim, k_dim, mode, ctypes.c_float(unit), 128, sb.ptr, rb.ptr, igb.ptr, sgb.ptr, xb.ptr, ob.ptr, None)
                    rot_fn(dual_m, n_dim, k_dim, mode, ctypes.c_float(unit), 128, sb.ptr, rb.ptr, iub.ptr, sub.ptr, xb.ptr, ob.ptr, None)
                cudart.cudaDeviceSynchronize()
                sec_unfused = (time.perf_counter() - t0) / max(iters, 1)
                for _ in range(warmup):
                    swiglu_fn(dual_m, n_dim, k_dim, mode, ctypes.c_float(unit), ctypes.c_float(unit), 128, sb.ptr, sb.ptr, rb.ptr, rb.ptr, igb.ptr, sgb.ptr, iub.ptr, sub.ptr, xb.ptr, ob.ptr, None)
                cudart.cudaDeviceSynchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    swiglu_fn(dual_m, n_dim, k_dim, mode, ctypes.c_float(unit), ctypes.c_float(unit), 128, sb.ptr, sb.ptr, rb.ptr, rb.ptr, igb.ptr, sgb.ptr, iub.ptr, sub.ptr, xb.ptr, ob.ptr, None)
                cudart.cudaDeviceSynchronize()
                sec_dual = (time.perf_counter() - t0) / max(iters, 1)
                results.append({
                    "shape": f"swiglu_dual:M={dual_m},N={n_dim},K={k_dim}",
                    "N": n_dim,
                    "K": k_dim,
                    "us": sec_dual * 1e6,
                    "gbps": (2 * weight_bytes) / sec_dual / 1e9,
                    "unfused_us": sec_unfused * 1e6,
                    "speedup": sec_unfused / max(sec_dual, 1e-12),
                })
            finally:
                ob.close()
                xb.close()
                sub.close()
                iub.close()
                sgb.close()
                igb.close()
                rb.close()
                sb.close()
    return results


def run_m16_bw_sweep(
    *,
    warmup: int = 3,
    iters: int = 10,
    batch_m: int = 16,
    flush_mb: int = 64,
) -> dict[str, list[dict[str, float | int | str]]]:
    """Cold-DRAM SM121a sweep for M=16 fq3 SwiGLU (DUAL_X=0/1) and TC GEMM configs."""
    if cuda_harness.find_nvcc() is None or not cuda_harness.has_sm121_gpu():
        raise RuntimeError("SM121a device and nvcc are required")
    mode = 2
    unit = MODES[mode][6]
    words = 16 + 4 * mode
    flush_vecs = (flush_mb * 1024 * 1024) // 16
    tc_cfgs = (
        (2, 2, 3, 1, 0), (2, 2, 3, 2, 0), (2, 2, 3, 4, 0),
        (2, 4, 3, 1, 0), (2, 4, 3, 2, 0), (2, 4, 3, 4, 0),
        (1, 2, 2, 1, 0), (1, 2, 3, 1, 0), (1, 2, 4, 1, 0),
        (1, 2, 2, 2, 0), (1, 2, 3, 2, 0), (1, 2, 4, 2, 0),
        (1, 2, 2, 4, 0), (1, 2, 3, 4, 0), (1, 2, 4, 4, 0),
        (1, 2, 3, 8, 0),
        (1, 4, 2, 1, 0), (1, 4, 3, 1, 0), (1, 4, 4, 1, 0),
        (1, 4, 2, 2, 0), (1, 4, 3, 2, 0), (1, 4, 4, 2, 0),
        (1, 4, 2, 4, 0), (1, 4, 3, 4, 0), (1, 4, 4, 4, 0),
        (1, 4, 3, 8, 0),
        (1, 2, 3, 1, 1), (1, 2, 3, 2, 1), (1, 2, 3, 4, 1),
        (1, 4, 3, 1, 1), (1, 4, 3, 2, 1), (1, 4, 3, 4, 1),
        (1, 2, 3, 1, 2), (1, 2, 3, 2, 2), (1, 2, 3, 4, 2),
        (1, 4, 3, 1, 2), (1, 4, 3, 2, 2), (1, 4, 3, 4, 2),
        (1, 2, 3, 1, 3), (1, 2, 3, 2, 3), (1, 2, 3, 4, 3),
        (1, 4, 3, 1, 3), (1, 4, 3, 2, 3), (1, 4, 3, 4, 3),
        (1, 4, 3, 8, 1), (1, 4, 3, 8, 3),
        (1, 2, 4, 2, 1), (1, 2, 4, 4, 1), (1, 4, 4, 2, 1), (1, 4, 4, 4, 1),
    )
    sw_cfgs = (
        (2, 2, 1, 0), (2, 3, 1, 0), (2, 4, 1, 0),
        (4, 2, 1, 0), (4, 3, 1, 0), (4, 4, 1, 0),
        (2, 3, 1, 1), (2, 3, 1, 2), (2, 3, 1, 3),
        (4, 3, 1, 1), (4, 3, 1, 2), (4, 3, 1, 3),
        (4, 2, 1, 1), (4, 4, 1, 1), (4, 2, 1, 3), (4, 4, 1, 3),
        (2, 2, 0, 0), (2, 3, 0, 0), (2, 4, 0, 0),
        (4, 2, 0, 0), (4, 3, 0, 0), (4, 4, 0, 0),
        (2, 3, 0, 1), (4, 3, 0, 1),
        (4, 3, 0, 2), (4, 3, 0, 3), (4, 4, 0, 1),
    )
    tc_rows: list[dict[str, float | int | str]] = []
    sw_rows: list[dict[str, float | int | str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        so_path = Path(tmp) / "fitq_m16_sweep.so"
        built = cuda_harness.compile_shared_so(M16_SWEEP_CU, so_path, arch="sm_121a", strict_ptx=True)
        if built["spills_bytes"] != 0:
            raise RuntimeError(f"PTX spills detected: {built['spills_bytes']}")
        gpu = ctypes.CDLL(str(so_path))
        cudart = cuda_harness.load_cudart()
        tc_fn = gpu.fitq_m16_sweep_tc_ms
        tc_fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
        ]
        tc_fn.restype = ctypes.c_int
        sw_fn = gpu.fitq_m16_sweep_swiglu_ms
        sw_fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
        ]
        sw_fn.restype = ctypes.c_int
        flush_buf = cuda_harness.DeviceBuf(cudart, flush_vecs * 16)
        try:
            for n_dim, k_dim in M16_SWEEP_SWIGLU_SHAPES:
                rng = np.random.default_rng(16000 + n_dim + k_dim)
                sg = _det_streams(mode, n_dim, k_dim, 16100 + n_dim)
                su = _det_streams(mode, n_dim, k_dim, 16200 + n_dim)
                srg = rng.uniform(0.02, 0.25, size=n_dim).astype(np.float32)
                sru = rng.uniform(0.02, 0.25, size=n_dim).astype(np.float32)
                xhg = rng.uniform(-1.0, 1.0, size=(batch_m, k_dim)).astype(np.float16)
                xhu = rng.uniform(-1.0, 1.0, size=(batch_m, k_dim)).astype(np.float16)
                sxg = rng.uniform(-1.0, 1.0, size=batch_m).astype(np.float32)
                sxu = rng.uniform(-1.0, 1.0, size=batch_m).astype(np.float32)
                bufs = [cuda_harness.DeviceBuf(cudart, a.nbytes) for a in (sg, su, srg, sru, xhg, xhu, sxg, sxu)]
                ob = cuda_harness.DeviceBuf(cudart, batch_m * n_dim * 4)
                try:
                    for b, a in zip(bufs, (sg, su, srg, sru, xhg, xhu, sxg, sxu)):
                        b.copy_from_bytes(a.tobytes())
                    wbytes = 2 * (n_dim // 16) * (k_dim // 16) * words * 4
                    for bn, st, dx, ch in sw_cfgs:
                        ms = ctypes.c_float(0.0)
                        rc = sw_fn(
                            bn, st, dx, ch, batch_m, n_dim, k_dim, ctypes.c_float(unit),
                            bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, bufs[3].ptr,
                            bufs[4].ptr, bufs[5 if dx else 4].ptr, bufs[6].ptr, bufs[7 if dx else 6].ptr,
                            ob.ptr, flush_buf.ptr, flush_vecs, warmup, iters, ctypes.byref(ms), None,
                        )
                        if rc == 0 and ms.value > 0.0:
                            sw_rows.append({
                                "N": n_dim, "K": k_dim, "bn": bn, "st": st, "dual_x": dx, "ch": ch,
                                "us": float(ms.value) * 1e3, "gbps": wbytes / (float(ms.value) * 1e-3) / 1e9,
                            })
                finally:
                    ob.close()
                    for b in reversed(bufs):
                        b.close()

            for n_dim, k_dim in M16_SWEEP_TC_SHAPES:
                rng = np.random.default_rng(17000 + n_dim + k_dim)
                st_arr = _det_streams(mode, n_dim, k_dim, 17100 + n_dim + k_dim)
                sr = rng.uniform(0.02, 0.25, size=n_dim).astype(np.float32)
                xh = rng.uniform(-1.0, 1.0, size=(batch_m, k_dim)).astype(np.float16)
                sx = rng.uniform(-1.0, 1.0, size=batch_m).astype(np.float32)
                bufs = [cuda_harness.DeviceBuf(cudart, a.nbytes) for a in (st_arr, sr, xh, sx)]
                pb = cuda_harness.DeviceBuf(cudart, 8 * batch_m * n_dim * 4)
                ob = cuda_harness.DeviceBuf(cudart, batch_m * n_dim * 4)
                try:
                    for b, a in zip(bufs, (st_arr, sr, xh, sx)):
                        b.copy_from_bytes(a.tobytes())
                    wbytes = (n_dim // 16) * (k_dim // 16) * words * 4
                    for bm, bn, st, sk, ch in tc_cfgs:
                        ms = ctypes.c_float(0.0)
                        rc = tc_fn(
                            bm, bn, st, sk, ch, batch_m, n_dim, k_dim, ctypes.c_float(unit),
                            bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, bufs[3].ptr,
                            pb.ptr, ob.ptr, flush_buf.ptr, flush_vecs, warmup, iters, ctypes.byref(ms), None,
                        )
                        if rc == 0 and ms.value > 0.0:
                            tc_rows.append({
                                "N": n_dim, "K": k_dim, "bm": bm, "bn": bn, "st": st, "sk": sk, "ch": ch,
                                "us": float(ms.value) * 1e3, "gbps": wbytes / (float(ms.value) * 1e-3) / 1e9,
                            })
                finally:
                    ob.close()
                    pb.close()
                    for b in reversed(bufs):
                        b.close()
        finally:
            flush_buf.close()
    return {"swiglu": sw_rows, "tc": tc_rows}


def run_gemv_quad_sweep(
    *,
    warmup: int = 5,
    iters: int = 30,
    flush_mb: int = 64,
    shapes: tuple[tuple[int, int], ...] = ((6656, 6656), (19968, 6656), (6656, 19968), (4096, 6656), (1024, 6656)),
    modes: tuple[int, ...] = (0, 1, 2),
) -> list[dict[str, float | int | str]]:
    """Cold-DRAM SM121a comparison of baseline, quad_xor1, contig_coeff, and quad_xor1_contig GEMVs."""
    if cuda_harness.find_nvcc() is None or not cuda_harness.has_sm121_gpu():
        raise RuntimeError("SM121a device and nvcc are required")
    names = ("baseline", "quad_xor1", "contig_coeff", "quad_xor1_contig")
    flush_vecs = (flush_mb * 1024 * 1024) // 16
    rows: list[dict[str, float | int | str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        so_path = Path(tmp) / "fitq_gemv_quad_sweep.so"
        built = cuda_harness.compile_shared_so(QUAD_SWEEP_CU, so_path, arch="sm_121a", strict_ptx=True)
        if built["spills_bytes"] != 0:
            raise RuntimeError(f"PTX spills detected: {built['spills_bytes']}")
        oracle_so = Path(tmp) / "fitq_oracle.so"
        proc = subprocess.run([_cc(), "-O3", "-shared", "-fPIC", str(ORACLE_C), "-lm", "-o", str(oracle_so)], capture_output=True, text=True, env=_env())
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        gpu, cpu, cudart = ctypes.CDLL(str(so_path)), ctypes.CDLL(str(oracle_so)), cuda_harness.load_cudart()
        gpu.fitq_gemv_variant_launch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        gpu.fitq_gemv_variant_launch.restype = ctypes.c_int
        gpu.fitq_gemv_variant_cold_ms.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
        ]
        gpu.fitq_gemv_variant_cold_ms.restype = ctypes.c_int
        cpu.fitq_trellis_gemm_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cpu.fitq_trellis_gemm_run.restype = None
        flush_buf = cuda_harness.DeviceBuf(cudart, flush_vecs * 16)
        try:
            for mode in modes:
                _, mode_name, _, _, _, _, unit = MODES[mode]
                words = 16 + 4 * mode
                for n_dim, k_dim in shapes:
                    rng = np.random.default_rng(19000 + mode * 101 + n_dim + k_dim)
                    streams = _det_streams(mode, n_dim, k_dim, 19100 + mode * 17 + n_dim)
                    s_row = rng.uniform(0.02, 0.25, size=n_dim).astype(np.float32)
                    x = rng.uniform(-1.0, 1.0, size=(1, k_dim)).astype(np.float32)
                    ref = np.zeros(n_dim, dtype=np.float32)
                    cpu.fitq_trellis_gemm_run(1, n_dim, k_dim, mode, ctypes.c_float(unit), streams.ctypes.data, s_row.ctypes.data, x.ctypes.data, ref.ctypes.data)
                    bufs = [cuda_harness.DeviceBuf(cudart, a.nbytes) for a in (streams, s_row, x)]
                    ob = cuda_harness.DeviceBuf(cudart, n_dim * 4)
                    try:
                        for b, a in zip(bufs, (streams, s_row, x)):
                            b.copy_from_bytes(a.tobytes())
                        wbytes = (n_dim // 16) * (k_dim // 16) * words * 4
                        base_us = 0.0
                        for var_id, var_name in enumerate(names):
                            rc_l = gpu.fitq_gemv_variant_launch(var_id, mode, n_dim, k_dim, ctypes.c_float(unit), bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, ob.ptr, None)
                            if rc_l != 0 or cudart.cudaDeviceSynchronize() != 0:
                                raise RuntimeError(f"launch failed for {var_name} mode={mode_name} {n_dim}x{k_dim}")
                            got = np.frombuffer(ob.copy_to_bytes(n_dim * 4), dtype=np.float32).copy()
                            max_abs = float(np.max(np.abs(got - ref)))
                            if max_abs > 1e-3:
                                raise RuntimeError(f"parity failed for {var_name} mode={mode_name} {n_dim}x{k_dim}: max_abs={max_abs}")
                            ms = ctypes.c_float(0.0)
                            rc_t = gpu.fitq_gemv_variant_cold_ms(var_id, mode, n_dim, k_dim, ctypes.c_float(unit), bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, ob.ptr, flush_buf.ptr, flush_vecs, warmup, iters, ctypes.byref(ms), None)
                            if rc_t != 0 or ms.value <= 0.0:
                                raise RuntimeError(f"timing failed for {var_name} mode={mode_name} {n_dim}x{k_dim}: rc={rc_t}")
                            us = float(ms.value) * 1e3
                            if var_id == 0:
                                base_us = us
                            rows.append({
                                "mode": mode_name, "variant": var_name, "N": n_dim, "K": k_dim,
                                "us": us, "gbps": wbytes / (float(ms.value) * 1e-3) / 1e9,
                                "speedup_vs_base": base_us / us, "max_abs_err": max_abs,
                            })
                    finally:
                        ob.close()
                        for b in reversed(bufs):
                            b.close()
        finally:
            flush_buf.close()
    return rows


if __name__ == "__main__":
    unittest.main()
