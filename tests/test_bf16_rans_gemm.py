"""Test suite and pure-Python reference codec for gemm/bf16_rans_gemm (B16R v2)."""

from __future__ import annotations

import ctypes
import functools
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

ALGO_DIR = ROOT / "algorithms" / "gemm" / "bf16_rans_gemm"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"

BR_MAGIC = 0x52363142
BR_VERSION = 2
RANS_M = 4096
RANS_L = 65536
TILE_N = 32
STEP_K = 32
NUM_STATES = 4
LANES = 32
HDR_BYTES = 48
LUT_OFF = HDR_BYTES
META_OFF = LUT_OFF + RANS_M * 4
ESC_SYM = 15
ZERO_TAIL_BYTES = 512
_MODEL_RE = re.compile(r"\b(glimmer|muse|qwen|deepseek|mistral|dflash|llama)\b", re.I)


def align16(value: int) -> int:
    return (value + 15) & ~15


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    bits = arr.astype(np.float32).view(np.uint32)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def bf16_u16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def choose_k_splits(num_k: int) -> int:
    k_steps = num_k // STEP_K
    for candidate in (8, 4, 2):
        if k_steps % candidate == 0 and (num_k // candidate) >= 256:
            return candidate
    return 1


def normalize_pair_freqs_12bit(pairs: np.ndarray) -> np.ndarray:
    counts = np.bincount(pairs.reshape(-1), minlength=256).astype(np.int64)
    freqs = np.zeros(256, dtype=np.uint32)
    nz = np.nonzero(counts)[0]
    total = int(counts.sum())
    scaled = np.maximum(np.floor(counts[nz] * RANS_M / total).astype(np.int64), 1)
    diff = RANS_M - int(scaled.sum())
    frac = counts[nz] * RANS_M / total - np.floor(counts[nz] * RANS_M / total)
    if diff > 0:
        for idx in np.argsort(-frac)[:diff]:
            scaled[idx] += 1
    elif diff < 0:
        rem = -diff
        for idx in np.argsort(-scaled):
            take = min(rem, int(scaled[idx]) - 1)
            scaled[idx] -= take
            rem -= take
            if rem == 0:
                break
    freqs[nz] = scaled.astype(np.uint32)
    assert int(freqs.sum()) == RANS_M
    return freqs


def encode_b16r_py(bf16_w: np.ndarray, k_splits: int | None = None) -> tuple[bytes, int]:
    """Encode [N, K] uint16 BF16 weights into warp-interleaved kNS=4 B16R v2 blob."""
    num_n, num_k = bf16_w.shape
    assert num_n % TILE_N == 0 and num_k % STEP_K == 0
    if k_splits is None:
        k_splits = choose_k_splits(num_k)
    k_steps_total = num_k // STEP_K
    assert k_splits in (1, 2, 4, 8, 16) and k_steps_total % k_splits == 0

    exps = ((bf16_w >> 7) & 0xFF).astype(np.uint8)
    sm = (((bf16_w >> 8) & 0x80) | (bf16_w & 0x7F)).astype(np.uint8)

    hist = np.bincount(exps.reshape(-1), minlength=256)
    best_base, best_cov = 1, -1
    for base in range(1, 242):
        cov = int(hist[base : base + 14].sum())
        if cov > best_cov:
            best_base, best_cov = base, cov

    sym4 = np.full_like(exps, ESC_SYM)
    sym4[exps == 0] = 0
    in_win = (exps >= best_base) & (exps <= best_base + 13)
    sym4[in_win] = (1 + (exps[in_win].astype(np.int32) - best_base)).astype(np.uint8)
    pairs = (sym4[:, 0::2] | (sym4[:, 1::2] << 4)).astype(np.uint8)

    freqs = normalize_pair_freqs_12bit(pairs)
    cum = np.zeros(257, dtype=np.uint32)
    cum[1:] = np.cumsum(freqs, dtype=np.uint32)

    lut = np.zeros(RANS_M, dtype=np.uint32)
    for sym in range(256):
        freq = int(freqs[sym])
        start = int(cum[sym])
        end = int(cum[sym + 1])
        for slot in range(start, end):
            lut[slot] = sym | ((freq - 1) << 8) | ((slot - start) << 20)

    freqs_l = [int(v) for v in freqs]
    cum_l = [int(v) for v in cum[:-1]]
    x_max_l = [((RANS_L >> 12) << 16) * f for f in freqs_l]

    n_tiles = num_n // TILE_N
    k_steps_stream = k_steps_total // k_splits
    num_streams = n_tiles * k_splits

    rans_offs: list[int] = []
    rans_lens: list[int] = []
    esc_offs: list[int] = []
    states_blob = bytearray()
    sm_blob = bytearray()
    rans_blob = bytearray()
    esc_blob = bytearray()

    for n_tile in range(n_tiles):
        r0 = n_tile * TILE_N
        for ks_id in range(k_splits):
            k0 = ks_id * k_steps_stream * STEP_K
            k1 = k0 + k_steps_stream * STEP_K

            # SM plane: [step, sub, lane(gid, t4), ni] of uint32 = (b0_0, b0_1, b1_0, b1_1).
            tile_sm = sm[r0 : r0 + TILE_N, k0:k1].reshape(
                NUM_STATES, 8, k_steps_stream, 2, 2, 4, 2
            )
            # Transpose -> (step, sub, gid, t4, ni, ab, p_in_pair)
            sm_ord = np.transpose(tile_sm, (2, 3, 1, 5, 0, 4, 6)).astype(np.uint32)
            sm_u32 = (
                sm_ord[..., 0, 0]
                | (sm_ord[..., 0, 1] << 8)
                | (sm_ord[..., 1, 0] << 16)
                | (sm_ord[..., 1, 1] << 24)
            ).reshape(k_steps_stream, 2, LANES, NUM_STATES)
            sm_blob.extend(sm_u32.tobytes())

            # Pair symbols: (step, sub, ab, st=ni, lane=gid*4+t4)
            tile_sym4 = sym4[r0 : r0 + TILE_N, k0:k1].reshape(
                NUM_STATES, 8, k_steps_stream, 2, 2, 4, 2
            )
            sym4_ord = np.transpose(tile_sym4, (2, 3, 4, 0, 6, 1, 5)).reshape(
                k_steps_stream, 2, 2, NUM_STATES, 2, LANES
            )
            tile_exps = exps[r0 : r0 + TILE_N, k0:k1].reshape(
                NUM_STATES, 8, k_steps_stream, 2, 2, 4, 2
            )
            exps_ord = np.transpose(tile_exps, (2, 3, 4, 0, 6, 1, 5)).reshape(
                k_steps_stream, 2, 2, NUM_STATES, 2, LANES
            )
            esc_offs.append(len(esc_blob))
            esc_mask = sym4_ord == ESC_SYM
            if np.any(esc_mask):
                esc_blob.extend(exps_ord[esc_mask].tobytes())

            pairs_ord = (sym4_ord[..., 0, :] | (sym4_ord[..., 1, :] << 4)).reshape(-1)
            pair_list = pairs_ord.tolist()
            total_pairs = len(pair_list)

            # Encode strictly in reverse (step, sub, ab, st, lane) order across kNS=4 states.
            states = [RANS_L] * (NUM_STATES * LANES)
            rev_words: list[int] = []
            for idx in range(total_pairs - 1, -1, -1):
                slot = idx & (NUM_STATES * LANES - 1)
                sym = pair_list[idx]
                state = states[slot]
                freq = freqs_l[sym]
                if state >= x_max_l[sym]:
                    rev_words.append(state & 0xFFFF)
                    state >>= 16
                states[slot] = ((state // freq) << 12) + (state % freq) + cum_l[sym]

            states_blob.extend(struct.pack(f"<{NUM_STATES * LANES}I", *states))
            rans_offs.append(len(rans_blob))
            rans_lens.append(len(rev_words))
            if rev_words:
                rev_words.reverse()
                rans_blob.extend(struct.pack(f"<{len(rev_words)}H", *rev_words))
            pad_len = align16(len(rans_blob)) - len(rans_blob)
            if pad_len:
                rans_blob.extend(b"\x00" * pad_len)

    rans_blob.extend(b"\x00" * ZERO_TAIL_BYTES)

    meta = (
        struct.pack(f"<{num_streams}I", *rans_offs)
        + struct.pack(f"<{num_streams}I", *rans_lens)
        + struct.pack(f"<{num_streams}I", *esc_offs)
    )
    states_off = align16(META_OFF + len(meta))
    meta_pad = b"\x00" * (states_off - (META_OFF + len(meta)))
    sm_off = align16(states_off + len(states_blob))
    states_pad = b"\x00" * (sm_off - (states_off + len(states_blob)))
    rans_off = align16(sm_off + len(sm_blob))
    sm_pad = b"\x00" * (rans_off - (sm_off + len(sm_blob)))
    esc_off = align16(rans_off + len(rans_blob))
    rans_end_pad = b"\x00" * (esc_off - (rans_off + len(rans_blob)))
    total_bytes = esc_off + len(esc_blob)

    hdr = struct.pack(
        "<12I",
        BR_MAGIC,
        BR_VERSION,
        num_n,
        num_k,
        best_base,
        k_splits,
        TILE_N,
        STEP_K,
        sm_off,
        rans_off,
        esc_off,
        total_bytes,
    )
    blob = (
        hdr
        + lut.tobytes()
        + meta
        + meta_pad
        + bytes(states_blob)
        + states_pad
        + bytes(sm_blob)
        + sm_pad
        + bytes(rans_blob)
        + rans_end_pad
        + bytes(esc_blob)
    )
    assert len(blob) == total_bytes
    return blob, best_base


def make_bf16_case(num_m: int, num_n: int, num_k: int, seed: int):
    rng = np.random.default_rng(seed)
    input_x = rng.uniform(-0.5, 0.5, (num_m, num_k)).astype(np.float32)
    w_f32 = (rng.standard_normal((num_n, num_k)) * 0.02).astype(np.float32)
    w_f32[0, 0] = 0.0
    w_f32[1, 3] = np.float32(1e-12)
    w_f32[2, 5] = np.float32(1e8)
    w_bf16 = f32_to_bf16_u16(w_f32)
    return input_x, w_bf16


def make_escape_heavy_case(num_m: int, num_n: int, num_k: int, seed: int):
    """High-entropy exponents force frequent escapes and multiple 512B ring refills."""
    rng = np.random.default_rng(seed)
    input_x = rng.uniform(-0.25, 0.25, (num_m, num_k)).astype(np.float32)
    exps = rng.integers(90, 145, size=(num_n, num_k), dtype=np.uint16)
    exps[rng.random((num_n, num_k)) < 0.05] = 0
    signs = rng.integers(0, 2, size=(num_n, num_k), dtype=np.uint16)
    mant = rng.integers(0, 128, size=(num_n, num_k), dtype=np.uint16)
    w_bf16 = ((signs << 15) | (exps << 7) | mant).astype(np.uint16)
    return input_x, w_bf16


def ref_gemm_bf16(input_x: np.ndarray, w_bf16: np.ndarray) -> np.ndarray:
    x_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(input_x))
    return (x_bf16 @ bf16_u16_to_f32(w_bf16).T).astype(np.float32)


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="b16r_cpu_"))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_C), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    u8p, u16p, f32p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float)
    lib.bf16_rans_decode_bf16_cpu.restype = ctypes.c_int
    lib.bf16_rans_decode_bf16_cpu.argtypes = [ctypes.c_int, ctypes.c_int, u8p, u16p]
    lib.bf16_rans_gemm_run.restype = None
    lib.bf16_rans_gemm_run.argtypes = [ctypes.c_int] * 3 + [f32p, u8p, f32p]
    return lib


class TestSourceHygiene(unittest.TestCase):
    def test_loc_spdx_no_model_names_and_no_cache_hint(self):
        for path in (CUDA_CU, CUDA_DIR / "bf16_rans_helpers.cuh"):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 400, path.name)
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
            self.assertNotIn("L2::cache_hint", text, f"cache_hint hazard in {path.name}")
        self.assertIsNone(_MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")))


class TestCpuB16rCodecAndGemm(unittest.TestCase):
    def test_bit_exact_round_trip_and_bpw(self):
        lib = load_cpu_lib()
        cases = (
            (128, 128, 1, None),
            (256, 512, 2, None),
            (128, 2048, 3, 8),
            (64, 512, 4, 4),
        )
        for num_n, num_k, seed, k_splits in cases:
            _, w_bf16 = make_bf16_case(1, num_n, num_k, seed)
            blob, _ = encode_b16r_py(w_bf16, k_splits=k_splits)
            dec = np.zeros_like(w_bf16)
            rc = lib.bf16_rans_decode_bf16_cpu(
                num_n, num_k,
                (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob),
                dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            self.assertEqual(rc, 0)
            self.assertTrue(np.array_equal(dec, w_bf16), f"BF16 mismatch for {(num_n, num_k, k_splits)}")
            if num_n >= 256:
                bpw = (len(blob) - (LUT_OFF + RANS_M * 4)) * 8.0 / (num_n * num_k)
                self.assertLess(bpw, 12.0, f"expected B16R v2 compression <12 bpw, got {bpw:.2f}")

    def test_escape_heavy_and_ring_wrap_round_trip(self):
        lib = load_cpu_lib()
        _, w_bf16 = make_escape_heavy_case(1, 32, 2048, 99)
        blob, _ = encode_b16r_py(w_bf16, k_splits=1)
        dec = np.zeros_like(w_bf16)
        rc = lib.bf16_rans_decode_bf16_cpu(
            32, 2048,
            (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob),
            dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(np.array_equal(dec, w_bf16), "escape-heavy ring-wrap BF16 mismatch")

    def test_cpu_gemm_small_m(self):
        lib = load_cpu_lib()
        cases = (
            (1, 128, 128, 10),
            (8, 128, 128, 11),
            (16, 128, 256, 12),
            (17, 128, 256, 13),
            (32, 128, 512, 14),
        )
        for num_m, num_n, num_k, seed in cases:
            input_x, w_bf16 = make_bf16_case(num_m, num_n, num_k, seed)
            blob, _ = encode_b16r_py(w_bf16)
            out = np.zeros((num_m, num_n), dtype=np.float32)
            lib.bf16_rans_gemm_run(
                num_m, num_n, num_k,
                input_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            ref = ref_gemm_bf16(input_x, w_bf16)
            self.assertTrue(np.allclose(out, ref, atol=1e-3, rtol=1e-3), msg=(num_m, num_n, num_k))


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_so = Path(tempfile.mkdtemp(prefix="b16r_gpu_")) / "champion.so"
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
        cls.lib.bf16_rans_decode_bf16_cuda_launch.restype = ctypes.c_int
        cls.lib.bf16_rans_decode_bf16_cuda_launch.argtypes = [ctypes.c_int, ctypes.c_int, vp, vp, vp]
        cls.lib.bf16_rans_gemm_cuda_launch.restype = None
        cls.lib.bf16_rans_gemm_cuda_launch.argtypes = [ctypes.c_int] * 3 + [vp] * 4

    def test_gpu_bit_exact_decode_and_mma_gemm(self):
        rt = self.rt
        cases = (
            (1, 128, 128, 21, None, False),
            (8, 128, 256, 22, 1, False),
            (16, 256, 512, 23, 2, False),
            (17, 128, 512, 24, 4, False),
            (32, 128, 2048, 25, 8, False),
            (16, 32, 2048, 26, 1, True),
        )
        for num_m, num_n, num_k, seed, k_splits, esc_heavy in cases:
            if esc_heavy:
                input_x, w_bf16 = make_escape_heavy_case(num_m, num_n, num_k, seed)
            else:
                input_x, w_bf16 = make_bf16_case(num_m, num_n, num_k, seed)
            blob, _ = encode_b16r_py(w_bf16, k_splits=k_splits)
            with (
                DeviceBuf(rt, input_x.nbytes) as dx,
                DeviceBuf(rt, len(blob)) as db,
                DeviceBuf(rt, w_bf16.nbytes) as dw_out,
                DeviceBuf(rt, num_m * num_n * 4) as dout,
            ):
                dx.copy_from_bytes(input_x.tobytes())
                db.copy_from_bytes(blob)
                rc = self.lib.bf16_rans_decode_bf16_cuda_launch(num_n, num_k, db.ptr, dw_out.ptr, None)
                self.assertEqual(rc, 0)
                self.lib.bf16_rans_gemm_cuda_launch(num_m, num_n, num_k, dx.ptr, db.ptr, dout.ptr, None)
                self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                dec = np.frombuffer(dw_out.copy_to_bytes(), dtype=np.uint16).reshape(num_n, num_k)
                self.assertTrue(np.array_equal(dec, w_bf16), f"GPU BF16 decode mismatch {(num_m, num_n, num_k)}")
                got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(num_m, num_n)
                ref = ref_gemm_bf16(input_x, w_bf16)
                self.assertTrue(np.allclose(got, ref, atol=2e-3, rtol=2e-3), msg=(num_m, num_n, num_k))


if __name__ == "__main__":
    unittest.main(verbosity=2)
