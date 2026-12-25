"""Test suite and pure-Python reference codec for gemm/srans_nvfp4_gemm."""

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

ALGO_DIR = ROOT / "algorithms" / "gemm" / "srans_nvfp4_gemm"
CPU_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CUDA_DIR = ALGO_DIR / "backends" / "cuda_sm121"
CUDA_CU = CUDA_DIR / "champion.cu"

SR_MAGIC = 0x53524134
SR_VERSION = 1
TILE_N = 128
TILE_K = 128
GROUP = 16
SB_STAGES = 4
GROUPS_PER_TILE = TILE_K // GROUP
STAGE_SYMS = TILE_N * GROUPS_PER_TILE
LANES = 32
RANS_M = 1024
RANS_L = 65536
LUT_OFF = 32
OFF_TABLE_OFF = LUT_OFF + RANS_M * 4
SB_HDR_BYTES = 256

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_MODEL_RE = re.compile(r"\b(glimmer|muse|qwen|deepseek|mistral|dflash|llama)\b", re.I)


def normalize_freqs_10bit(scale_idx: np.ndarray) -> np.ndarray:
    """Normalize 64-symbol histogram to exact sum 1024 with >=1 for every observed symbol."""
    counts = np.bincount(scale_idx.reshape(-1), minlength=64).astype(np.int64)
    freqs = np.zeros(64, dtype=np.uint32)
    nonzero = np.nonzero(counts)[0]
    total = int(counts.sum())
    scaled = np.floor(counts[nonzero] * RANS_M / total).astype(np.int64)
    scaled = np.maximum(scaled, 1)
    diff = RANS_M - int(scaled.sum())
    order = np.argsort(-(counts[nonzero] * RANS_M / total - np.floor(counts[nonzero] * RANS_M / total)))
    if diff > 0:
        for idx in order[:diff]:
            scaled[idx] += 1
    elif diff < 0:
        rem = -diff
        for idx in np.argsort(-scaled):
            take = min(rem, int(scaled[idx]) - 1)
            scaled[idx] -= take
            rem -= take
            if rem == 0:
                break
    freqs[nonzero] = scaled.astype(np.uint32)
    assert int(freqs.sum()) == RANS_M
    return freqs


def encode_srans_py(N: int, K: int, scale_idx: np.ndarray, freqs: np.ndarray) -> bytes:
    """Pure-Python reference encoder for TMA4 super-block 10-bit rANS scales."""
    cum = np.zeros(65, dtype=np.uint32)
    cum[1:] = np.cumsum(freqs, dtype=np.uint32)
    n_tiles = N // TILE_N
    k_tiles = K // TILE_K
    n_sbs_row = (k_tiles + SB_STAGES - 1) // SB_STAGES
    total_sbs = n_tiles * n_sbs_row
    meta_end = (OFF_TABLE_OFF + (total_sbs + 1) * 4 + 15) & ~15
    groups_per_row = K // GROUP

    hdr = struct.pack("<8I", SR_MAGIC, SR_VERSION, N, K, TILE_N, TILE_K, n_sbs_row, total_sbs)
    lut = np.zeros(RANS_M, dtype=np.uint32)
    for sym in range(64):
        for slot in range(int(cum[sym]), int(cum[sym + 1])):
            lut[slot] = sym | (int(freqs[sym]) << 6) | ((slot - int(cum[sym])) << 17)

    offs = [0]
    sb_chunks: list[bytes] = []
    for nt in range(n_tiles):
        for sb in range(n_sbs_row):
            kt0 = sb * SB_STAGES
            stages = min(SB_STAGES, k_tiles - kt0)
            syms_per_lane = (stages * STAGE_SYMS) // LANES
            states = []
            wc = []
            lane_off = []
            words_all: list[int] = []
            for lane in range(LANES):
                state = RANS_L
                rev: list[int] = []
                for i in range(syms_per_lane - 1, -1, -1):
                    st = i // (STAGE_SYMS // LANES)
                    local = (i % (STAGE_SYMS // LANES)) * LANES + lane
                    row = nt * TILE_N + local // GROUPS_PER_TILE
                    grp = (kt0 + st) * GROUPS_PER_TILE + local % GROUPS_PER_TILE
                    sym = int(scale_idx[row, grp])
                    freq = int(freqs[sym])
                    x_max = ((RANS_L >> 10) << 16) * freq
                    while state >= x_max:
                        rev.append(state & 0xFFFF)
                        state >>= 16
                    state = ((state // freq) << 10) + (state % freq) + int(cum[sym])
                states.append(state)
                lane_off.append(len(words_all))
                wc.append(len(rev))
                words_all.extend(reversed(rev))
            raw_len = SB_HDR_BYTES + len(words_all) * 2
            pad_len = ((raw_len + 15) & ~15) - raw_len
            chunk = (
                struct.pack("<32I", *states)
                + struct.pack("<32H", *lane_off)
                + struct.pack("<32H", *wc)
                + struct.pack(f"<{len(words_all)}H", *words_all)
                + b"\x00" * pad_len
            )
            sb_chunks.append(chunk)
            offs.append(offs[-1] + len(chunk))

    off_table = struct.pack(f"<{len(offs)}I", *offs)
    prefix = hdr + lut.tobytes() + off_table
    prefix += b"\x00" * (meta_end - len(prefix))
    return prefix + b"".join(sb_chunks)


def ref_gemm_np(x: np.ndarray, w_packed: np.ndarray, scale_idx: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Uncompressed NVFP4 group-16 reference GEMM."""
    M, K = x.shape
    N = w_packed.shape[0]
    lo = E2M1_LUT[w_packed & 0x0F]
    hi = E2M1_LUT[(w_packed >> 4) & 0x0F]
    w_f32 = np.empty((N, K), dtype=np.float32)
    w_f32[:, 0::2] = lo
    w_f32[:, 1::2] = hi
    scales = palette[scale_idx & 63].astype(np.float32)
    w_deq = (w_f32.reshape(N, K // GROUP, GROUP) * scales[:, :, None]).reshape(N, K)
    return (x.astype(np.float32) @ w_deq.T).astype(np.float32)


def make_case(M: int, N: int, K: int, seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (M, K)).astype(np.float32)
    w_packed = rng.integers(0, 256, (N, K // 2), dtype=np.uint8)
    # Peaked distribution over 64 palette entries (mimics E4M3fn block scales)
    probs = np.exp(-0.18 * np.arange(64))
    probs /= probs.sum()
    scale_idx = rng.choice(64, size=(N, K // GROUP), p=probs).astype(np.uint8)
    palette = rng.uniform(0.05, 0.45, 64).astype(np.float32)
    freqs = normalize_freqs_10bit(scale_idx)
    return x, w_packed, scale_idx, palette, freqs


@functools.lru_cache(maxsize=1)
def load_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="srans_cpu_"))
    out = tmp / "cpu.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-std=c99", "-O2", "-shared", "-fPIC", str(CPU_C), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    u8p, u32p, f32p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float)
    lib.srans_nvfp4_max_blob_bytes.restype = ctypes.c_size_t
    lib.srans_nvfp4_max_blob_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.srans_nvfp4_encode_cpu.restype = ctypes.c_int
    lib.srans_nvfp4_encode_cpu.argtypes = [ctypes.c_int, ctypes.c_int, u8p, u32p, u8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.srans_nvfp4_decode_scales_cpu.restype = ctypes.c_int
    lib.srans_nvfp4_decode_scales_cpu.argtypes = [ctypes.c_int, ctypes.c_int, u8p, ctypes.c_size_t, u8p]
    lib.srans_nvfp4_gemm_run.restype = None
    lib.srans_nvfp4_gemm_run.argtypes = [ctypes.c_int] * 4 + [f32p, u8p, u8p, f32p, f32p]
    return lib


class TestSourceHygiene(unittest.TestCase):
    def test_loc_spdx_and_no_model_names(self):
        for path in (CUDA_CU, CUDA_DIR / "srans_tma_helpers.cuh"):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 400, path.name)
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        self.assertIsNone(_MODEL_RE.search((ALGO_DIR / "spec.json").read_text(encoding="utf-8")))
        self.assertNotIn("cp.async.cg.L2::cache_hint", CUDA_CU.read_text(encoding="utf-8"))


class TestCpuCodecAndGemm(unittest.TestCase):
    def test_encode_decode_bit_exact_and_compression(self):
        lib = load_cpu_lib()
        for N, K, seed in ((128, 128, 11), (256, 512, 22), (256, 640, 33)):
            _, _, scale_idx, _, freqs = make_case(1, N, K, seed)
            py_blob = encode_srans_py(N, K, scale_idx, freqs)
            cap = lib.srans_nvfp4_max_blob_bytes(N, K)
            c_buf = (ctypes.c_uint8 * cap)()
            used = ctypes.c_size_t(0)
            rc = lib.srans_nvfp4_encode_cpu(
                N, K,
                scale_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                freqs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                c_buf, cap, ctypes.byref(used),
            )
            self.assertEqual(rc, 0)
            c_blob = bytes(c_buf[: used.value])
            self.assertEqual(c_blob, py_blob, f"C and Python encoders diverged for {(N, K)}")

            dec = np.empty_like(scale_idx)
            rc = lib.srans_nvfp4_decode_scales_cpu(
                N, K,
                (ctypes.c_uint8 * len(c_blob)).from_buffer_copy(c_blob),
                len(c_blob),
                dec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            self.assertEqual(rc, 0)
            self.assertTrue(np.array_equal(dec, scale_idx))
            if K >= 512:
                raw_bytes = N * (K // GROUP)
                payload_bytes = len(c_blob) - ((OFF_TABLE_OFF + ((N // TILE_N) * ((K // TILE_K + 3) // 4) + 1) * 4 + 15) & ~15)
                self.assertLess(payload_bytes, raw_bytes, "expected peaked scale plane to compress")

    def test_cpu_gemm_small_m(self):
        lib = load_cpu_lib()
        for M, N, K, seed in ((1, 128, 128, 1), (8, 128, 256, 2), (16, 256, 512, 3), (17, 128, 640, 4), (32, 256, 512, 5)):
            x, w_packed, scale_idx, palette, freqs = make_case(M, N, K, seed)
            blob = np.frombuffer(encode_srans_py(N, K, scale_idx, freqs), dtype=np.uint8)
            out = np.zeros((M, N), dtype=np.float32)
            lib.srans_nvfp4_gemm_run(
                M, N, K, GROUP,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                palette.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            ref = ref_gemm_np(x, w_packed, scale_idx, palette)
            self.assertLess(float(np.max(np.abs(out - ref))), 1e-4, msg=(M, N, K))

    def test_raw_fallback_matches_palette_index(self):
        lib = load_cpu_lib()
        x, w_packed, scale_idx, palette, _ = make_case(4, 128, 128, 99)
        out = np.zeros((4, 128), dtype=np.float32)
        lib.srans_nvfp4_gemm_run(
            4, 128, 128, GROUP,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            scale_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            palette.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.assertLess(float(np.max(np.abs(out - ref_gemm_np(x, w_packed, scale_idx, palette)))), 1e-4)


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_so = Path(tempfile.mkdtemp(prefix="srans_gpu_")) / "champion.so"
        cmd = [
            nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
            "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared",
            str(CUDA_CU), "-o", str(out_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{res.stdout}\n{res.stderr}")
        log = res.stdout + "\n" + res.stderr
        self_spills = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", log)
        assert not self_spills, f"PTX spills detected: {self_spills}\n{log}"
        sass = subprocess.run(["cuobjdump", "--dump-sass", str(out_so)], capture_output=True, text=True, check=True)
        bad_ur = re.findall(r"desc\[UR[0-9]*[13579]\]", sass.stdout)
        assert not bad_ur, f"Odd UR descriptor hazard detected: {bad_ur[:8]}"

        cls.rt = load_cudart()
        cls.lib = ctypes.CDLL(str(out_so))
        vp = ctypes.c_void_p
        cls.lib.srans_nvfp4_decode_scales_cuda_launch.restype = ctypes.c_int
        cls.lib.srans_nvfp4_decode_scales_cuda_launch.argtypes = [ctypes.c_int, ctypes.c_int, vp, vp, vp]
        cls.lib.srans_nvfp4_gemm_cuda_launch.restype = None
        cls.lib.srans_nvfp4_gemm_cuda_launch.argtypes = [ctypes.c_int] * 4 + [vp] * 6

    def test_tma_decode_and_gemm_m1_to_32(self):
        rt = self.rt
        for M, N, K, seed in ((1, 128, 128, 10), (8, 256, 512, 20), (16, 256, 640, 30), (17, 128, 512, 40), (32, 256, 512, 50)):
            x, w_packed, scale_idx, palette, freqs = make_case(M, N, K, seed)
            blob = encode_srans_py(N, K, scale_idx, freqs)
            with (
                DeviceBuf(rt, x.nbytes) as dx,
                DeviceBuf(rt, w_packed.nbytes) as dw,
                DeviceBuf(rt, len(blob)) as db,
                DeviceBuf(rt, palette.nbytes) as dp,
                DeviceBuf(rt, scale_idx.nbytes) as ds,
                DeviceBuf(rt, M * N * 4) as dout,
            ):
                dx.copy_from_bytes(x.tobytes())
                dw.copy_from_bytes(w_packed.tobytes())
                db.copy_from_bytes(blob)
                dp.copy_from_bytes(palette.tobytes())
                rc = self.lib.srans_nvfp4_decode_scales_cuda_launch(N, K, db.ptr, ds.ptr, None)
                self.assertEqual(rc, 0)
                self.lib.srans_nvfp4_gemm_cuda_launch(M, N, K, GROUP, dx.ptr, dw.ptr, db.ptr, dp.ptr, dout.ptr, None)
                self.assertEqual(rt.cudaStreamSynchronize(None), 0)
                dec = np.frombuffer(ds.copy_to_bytes(), dtype=np.uint8).reshape(scale_idx.shape)
                self.assertTrue(np.array_equal(dec, scale_idx), f"TMA scale decode mismatch {(M, N, K)}")
                got = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(M, N)
                ref = ref_gemm_np(x, w_packed, scale_idx, palette)
                self.assertLess(float(np.max(np.abs(got - ref))), 2e-4, msg=(M, N, K))


if __name__ == "__main__":
    unittest.main(verbosity=2)
