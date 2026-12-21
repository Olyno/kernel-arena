"""SM121 `g2_pair` challenger suite for attention/qsa_decode: static ABI/stream contracts,
then (on SM121) zero-spill strict compilation, scratch-size agreement with the champion,
bitwise output parity on verify/timed/multi-split/fallback shapes, capture replay,
and a measured decode speedup claim. Skips GPU classes without nvcc/SM121."""
from __future__ import annotations

import ctypes
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
from _cuda_harness import find_nvcc, has_sm121_gpu  # noqa: E402

ALGO_DIR = ARENA_ROOT / "algorithms" / "attention" / "qsa_decode"
BACKEND = ALGO_DIR / "backends" / "cuda_sm121"
CHAMP_CU = BACKEND / "champion.cu"
CPU_ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
CHAL_DIR = ARENA_ROOT / "submissions" / "attention" / "qsa_decode" / "cuda_sm121" / "g2_pair"
CHAL_CU = CHAL_DIR / "challenger.cu"
CHAL_SRCS = sorted(CHAL_DIR.glob("*.cu")) + sorted(CHAL_DIR.glob("*.cuh"))
TEST_FILE = Path(__file__).resolve()
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
ALIGN = 256
F32P = ctypes.POINTER(ctypes.c_float)
I8P = ctypes.POINTER(ctypes.c_int8)
VP = ctypes.c_void_p

# Spelled via literal concatenation so this file stays free of the tokens themselves.
_FORBIDDEN = {
    "task-tag": re.compile("".join(("U", "30L15"))),
    "host-a": re.compile(r"\b" + "".join(("ms", "i")) + r"\b", re.I),
    "host-b": re.compile("".join(("gx", "10")), re.I),
}


def _align_up(v: int, a: int) -> int:
    return (v + (a - 1)) & ~(a - 1)


def pick_splits(seq_len: int) -> int:
    if seq_len >= 1024:
        return max(min(12, (seq_len + 15) >> 4), 1)
    return 8 if seq_len >= 256 else 1


def pure_scratch(slots: int, splits: int, d: int, kv_rows: int) -> int:
    if slots <= 0 or splits <= 1 or d <= 0 or kv_rows <= 0:
        return 0
    n = slots * splits
    ml = _align_up(n * 4, ALIGN)
    return _align_up(2 * ml + n * ((d + 3) & ~3) * 4, ALIGN) + _align_up(kv_rows * 4, ALIGN)


def make_case(b: int, qh_n: int, kv_n: int, d: int, seq: int, seed: int):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1.0, 1.0, b * qh_n * d).astype(np.float32)
    k = rng.integers(-120, 121, b * kv_n * seq * d, dtype=np.int8)
    v = rng.integers(-120, 121, b * kv_n * seq * d, dtype=np.int8)
    ks = rng.uniform(0.004, 0.015, b * kv_n * seq).astype(np.float32)
    vs = rng.uniform(0.004, 0.015, b * kv_n * seq).astype(np.float32)
    return q, k, v, ks, vs


def oracle_np(q, k, v, ks, vs, b, qh_n, kv_n, d, seq):
    out = np.empty((b, qh_n, d), dtype=np.float32)
    q4, k4, v4 = q.reshape(b, qh_n, d), k.reshape(b, kv_n, seq, d), v.reshape(b, kv_n, seq, d)
    ks4, vs4 = ks.reshape(b, kv_n, seq), vs.reshape(b, kv_n, seq)
    for bi, qh in ((bi, qh) for bi in range(b) for qh in range(qh_n)):
        kvh = qh // (qh_n // kv_n)
        s = (q4[bi, qh] @ k4[bi, kvh].T.astype(np.float32)) * ks4[bi, kvh] / np.sqrt(np.float32(d))
        p = np.exp(s - s.max(), dtype=np.float64)
        out[bi, qh] = (p / p.sum()).astype(np.float32) @ (v4[bi, kvh].astype(np.float32) * vs4[bi, kvh][:, None])
    return out.reshape(-1)


class TestG2PairSourceContract(unittest.TestCase):
    def test_file_size_caps(self):
        for src in CHAL_SRCS + [TEST_FILE]:
            self.assertLessEqual(len(src.read_text().splitlines()), 380, msg=src.name)

    def test_no_forbidden_identifiers(self):
        for src in CHAL_SRCS + [TEST_FILE]:
            for name, pat in _FORBIDDEN.items():
                self.assertIsNone(pat.search(src.read_text()), msg=f"{name} leaked into {src.name}")

    def test_exported_abi_surface(self):
        txt = CHAL_CU.read_text()
        self.assertEqual(txt.count('extern "C" void qsa_decode_cuda_launch('), 1)
        self.assertIn('extern "C" void qsa_decode_cuda_launch_ws(', txt)
        self.assertIn('extern "C" unsigned long long qsa_decode_cuda_scratch_bytes(', txt)
        self.assertEqual(bench.resolve_cuda_launch_symbol(CHAL_CU, SPEC, "qsa_decode"), "qsa_decode_cuda_launch")

    def test_stream_ordered_workspace_contract(self):
        txt = "\n".join(s.read_text() for s in CHAL_SRCS)
        self.assertIsNone(re.search(r"\bcudaMalloc\(", txt), msg="global cudaMalloc serializes streams")
        self.assertIsNone(re.search(r"\bcudaFree\(", txt), msg="global cudaFree serializes streams")
        self.assertTrue("cudaMallocAsync" in txt and "cudaFreeAsync" in txt)
        self.assertIn("cudaMemsetAsync", txt, msg="completion-counter reset missing")
        self.assertIsNone(re.search(r"\bg_dec_\w+", txt), msg="shared mutable g_dec_* global")
        self.assertFalse("std::mutex" in txt or "std::lock_guard" in txt)

    def test_shared_helper_tier_not_forked(self):
        txt = "\n".join(s.read_text() for s in CHAL_SRCS)
        self.assertIn('include "qsa_decode_helpers.cuh"', txt)
        for helper in ("qd_mma_m16n8k16_f16", "qd_swz_d", "qd_pack_h2", "qd_i8x2_to_h2",
                       "qd_scratch_bytes_pure", "qd_pick_splits", "qsa_decode_fallback_kernel"):
            self.assertIsNone(
                re.search(r"(?:__device__|__global__|static|inline|constexpr|template[^\n]*\n[^\n]*)\s+\S*\s*\b" + helper + r"\b\s*[(<]", txt),
                msg=f"{helper} was redefined instead of reused from the shared tier")


def _compile_shared(src: Path, out: Path, include_dirs: tuple[Path, ...] = ()) -> str:
    cmd = ["nvcc", "-std=c++17", "-O3", "--use_fast_math", "-arch=sm_121a",
           "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", "-Xptxas", "-v"]
    cmd += [f"-I{d}" for d in include_dirs]
    cmd += [str(src), "-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed for {src.name}:\n{(res.stdout + res.stderr)[-2000:]}")
    return res.stdout + res.stderr


def _parse_ptxas(log: str):
    spills = sum(int(m) for m in re.findall(r"([0-9]+) bytes spill (?:stores|loads)", log))
    regs = max((int(m) for m in re.findall(r"Used\s+(\d+)\s+registers", log)), default=0)
    smem = max((int(m) for m in re.findall(r"(\d+) bytes smem", log)), default=0)
    return spills, regs, smem


class TestG2PairSm121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_nvcc() is None or not has_sm121_gpu():
            raise unittest.SkipTest("nvcc / SM121 device not available on this host")
        cls.rt = ctypes.CDLL("libcudart.so")
        rt = cls.rt
        rt.cudaGetErrorString.restype = ctypes.c_char_p
        for fn, args in (("cudaMalloc", (ctypes.POINTER(VP), ctypes.c_size_t)),
                         ("cudaMemcpy", (VP, VP, ctypes.c_size_t, ctypes.c_int)),
                         ("cudaMemset", (VP, ctypes.c_int, ctypes.c_size_t)),
                         ("cudaFree", (VP,)),
                         ("cudaDeviceSynchronize", ()),
                         ("cudaStreamCreateWithFlags", (ctypes.POINTER(VP), ctypes.c_int)),
                         ("cudaStreamDestroy", (VP,)),
                         ("cudaStreamBeginCapture", (VP, ctypes.c_int)),
                         ("cudaStreamEndCapture", (VP, ctypes.POINTER(VP))),
                         ("cudaGraphInstantiateWithFlags", (ctypes.POINTER(VP), VP, ctypes.c_ulonglong)),
                         ("cudaGraphLaunch", (VP, VP)),
                         ("cudaGraphDestroy", (VP,)),
                         ("cudaGraphExecDestroy", (VP,)),
                         ("cudaEventCreate", (ctypes.POINTER(VP),)),
                         ("cudaEventRecord", (VP, VP)),
                         ("cudaEventSynchronize", (VP,)),
                         ("cudaEventElapsedTime", (ctypes.POINTER(ctypes.c_float), VP, VP)),
                         ("cudaEventDestroy", (VP,))):
            f = getattr(rt, fn)
            f.argtypes = list(args) if args else []
            f.restype = ctypes.c_int
        cls.buffers = []
        tmp = Path(tempfile.mkdtemp(prefix="g2pair_"))
        champ_log = _compile_shared(CHAMP_CU, tmp / "champion.so", include_dirs=(BACKEND,))
        chal_log = _compile_shared(CHAL_CU, tmp / "g2_pair.so", include_dirs=(BACKEND,))
        for label, log in (("champion", champ_log), ("g2_pair", chal_log)):
            spills, regs, smem = _parse_ptxas(log)
            print(f"[ptxas] {label}: max {regs} regs, {smem} B smem, {spills} B spills")
            if spills:
                raise AssertionError(f"{label} spilled {spills} register bytes under strict compile")
        cls.champ = ctypes.CDLL(str(tmp / "champion.so"))
        cls.chal = ctypes.CDLL(str(tmp / "g2_pair.so"))
        for lib in (cls.champ, cls.chal):
            lib.qsa_decode_cuda_scratch_bytes.restype = ctypes.c_ulonglong
            lib.qsa_decode_cuda_scratch_bytes.argtypes = [ctypes.c_int] * 5
            lib.qsa_decode_cuda_launch_ws.argtypes = [ctypes.c_int] * 5 + [VP] * 6 + [VP, ctypes.c_ulonglong, VP]

    def tearDown(self):
        for ptr in self.buffers:
            self.assertEqual(self.rt.cudaFree(ptr), 0)
        self.buffers = []

    def _dev(self, arr: np.ndarray) -> VP:
        ptr = VP()
        self.assertEqual(self.rt.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(arr.nbytes)), 0)
        self.assertEqual(self.rt.cudaMemcpy(ptr, arr.ctypes.data, ctypes.c_size_t(arr.nbytes), 1), 0)
        self.buffers.append(ptr)
        return ptr

    def _to_host(self, ptr: VP, out: np.ndarray) -> None:
        self.assertEqual(self.rt.cudaMemcpy(VP(out.ctypes.data), ptr, ctypes.c_size_t(out.nbytes), 2), 0)

    def _held(self, shape, seed):
        b, qh_n, kv_n, d, seq = shape
        arrays = make_case(b, qh_n, kv_n, d, seq, seed)
        devs = [self._dev(a) for a in arrays]
        out = self._dev(np.zeros(b * qh_n * d, dtype=np.float32))
        return devs + [out], arrays, out

    def _run(self, lib, shape, held, ws_bytes):
        ws = self._dev(np.zeros(max(ws_bytes, 4), dtype=np.uint8)) if ws_bytes else VP()
        lib.qsa_decode_cuda_launch_ws(*shape, *held[:6], ws, ctypes.c_ulonglong(ws_bytes), None)
        self.assertEqual(self.rt.cudaDeviceSynchronize(), 0)

    def _out(self, shape, out_dev):
        host = np.zeros(shape[0] * shape[1] * shape[3], dtype=np.float32)
        self._to_host(out_dev, host)
        return host

    def test_scratch_bytes_match_champion_everywhere(self):
        for b, qh_n, kv_n in ((1, 8, 2), (1, 32, 4), (2, 8, 2), (1, 4, 4), (1, 8, 1), (2, 16, 8)):
            for d in (32, 128):
                for seq in (1, 64, 255, 256, 257, 1023, 1024, 1027, 1900, 4096):
                    got_c = self.champ.qsa_decode_cuda_scratch_bytes(b, qh_n, kv_n, d, seq)
                    got_h = self.chal.qsa_decode_cuda_scratch_bytes(b, qh_n, kv_n, d, seq)
                    ref = pure_scratch(b * qh_n, pick_splits(seq), d, b * kv_n)
                    self.assertEqual((got_c, got_h), (ref, ref), msg=(b, qh_n, kv_n, d, seq))

    def test_bitwise_parity_vs_champion(self):
        shapes = [
            ((1, 8, 2, 32, 64), 7001),     # spec verify shape
            ((1, 32, 4, 128, 4096), 7002),  # spec timed shape
            ((1, 8, 1, 128, 257), 7003),
            ((1, 8, 2, 32, 1900), 7004),
            ((2, 8, 2, 128, 1039), 7005),
            ((2, 32, 4, 128, 2048), 7006),
            ((1, 4, 2, 128, 64), 7007),
            ((1, 8, 1, 32, 63), 7008),      # odd pair + partial tile edges
            ((1, 8, 1, 128, 1), 7009),
            ((1, 32, 4, 32, 4096), 7010),
            ((1, 8, 1, 96, 130), 7011),     # shared fallback tier geometry
            ((1, 8, 1, 128, 255), 7012),
        ]
        oracle_checked = {0, 2, 6, 7, 8, 11}
        for idx, (shape, seed) in enumerate(shapes):
            held, arrays, out_dev = self._held(shape, seed)
            ws_c = self.champ.qsa_decode_cuda_scratch_bytes(*shape)
            ws_h = self.chal.qsa_decode_cuda_scratch_bytes(*shape)
            self.assertEqual(ws_c, ws_h)
            self._run(self.champ, shape, held, ws_c)
            bits_c = self._out(shape, out_dev).view(np.uint32)
            self._run(self.chal, shape, held, ws_h)
            bits_h = self._out(shape, out_dev).view(np.uint32)
            self.assertTrue(np.array_equal(bits_c, bits_h),
                            msg=f"shape {shape} seed {seed}: {int((bits_c != bits_h).sum())} bit-diff elements")
            self.assertFalse(np.isnan(bits_h.astype(np.float32)).any(), msg=f"NaN on {shape}")
            if idx in oracle_checked:
                ref = oracle_np(*arrays, *shape)
                self.assertTrue(np.allclose(bits_h.astype(np.float32), ref, atol=2e-2, rtol=2e-2),
                                msg=f"oracle mismatch on {shape}")

    def test_challenger_self_reproduces_bitwise(self):
        shape, seed = (1, 32, 4, 128, 4096), 777
        held, _, out_dev = self._held(shape, seed)
        ws = self.chal.qsa_decode_cuda_scratch_bytes(*shape)
        self._run(self.chal, shape, held, ws)
        first = self._out(shape, out_dev).view(np.uint32).copy()
        self._run(self.chal, shape, held, ws)
        self.assertTrue(np.array_equal(first, self._out(shape, out_dev).view(np.uint32)),
                        msg="completion counter did not self-reset")

    def test_graph_capture_replay_bitwise(self):
        shape, seed = (1, 32, 4, 128, 4096), 778
        held, _, out_dev = self._held(shape, seed)
        ws = self.chal.qsa_decode_cuda_scratch_bytes(*shape)
        ws_dev = self._dev(np.zeros(ws, dtype=np.uint8))
        rt = self.rt
        st = VP()
        self.assertEqual(rt.cudaStreamCreateWithFlags(ctypes.byref(st), 1), 0)
        stream = VP(st.value)
        launch = self.chal.qsa_decode_cuda_launch_ws
        launch(*shape, *held[:6], ws_dev, ctypes.c_ulonglong(ws), stream)
        self.assertEqual(rt.cudaDeviceSynchronize(), 0)
        ref = self._out(shape, out_dev).view(np.uint32).copy()
        self.assertEqual(rt.cudaStreamBeginCapture(stream, 1), 0)
        graph = VP()
        try:
            launch(*shape, *held[:6], ws_dev, ctypes.c_ulonglong(ws), stream)
        finally:
            self.assertEqual(rt.cudaStreamEndCapture(stream, ctypes.byref(graph)), 0)
        exec_ref = VP()
        self.assertEqual(rt.cudaGraphInstantiateWithFlags(ctypes.byref(exec_ref), graph, 0), 0)
        for _ in range(3):
            self.assertEqual(rt.cudaGraphLaunch(exec_ref, stream), 0)
            self.assertEqual(rt.cudaDeviceSynchronize(), 0)
            self.assertTrue(np.array_equal(ref, self._out(shape, out_dev).view(np.uint32)),
                            msg="graph replay changed the bits")
        self.assertEqual(rt.cudaGraphExecDestroy(exec_ref), 0)
        self.assertEqual(rt.cudaGraphDestroy(graph), 0)
        self.assertEqual(rt.cudaStreamDestroy(st), 0)

    def _median_us(self, lib, shape, held, ws, iters=11, warmup=3):
        rt = self.rt
        start, stop = VP(), VP()
        self.assertEqual(rt.cudaEventCreate(ctypes.byref(start)), 0)
        self.assertEqual(rt.cudaEventCreate(ctypes.byref(stop)), 0)
        ws_dev = self._dev(np.zeros(max(ws, 4), dtype=np.uint8))
        launch = lib.qsa_decode_cuda_launch_ws
        times = []
        for i in range(warmup + iters):
            self.assertEqual(rt.cudaEventRecord(start, None), 0)
            launch(*shape, *held[:6], ws_dev, ctypes.c_ulonglong(ws), None)
            self.assertEqual(rt.cudaEventRecord(stop, None), 0)
            self.assertEqual(rt.cudaEventSynchronize(stop), 0)
            ms = ctypes.c_float(0.0)
            self.assertEqual(rt.cudaEventElapsedTime(ctypes.byref(ms), start, stop), 0)
            if i >= warmup:
                times.append(ms.value * 1000.0)
        self.assertEqual(rt.cudaEventDestroy(start), 0)
        self.assertEqual(rt.cudaEventDestroy(stop), 0)
        return float(np.median(times))

    def test_measurable_sm121_decode_speedup(self):
        shapes = [((1, 32, 4, 128, 4096), 9101), ((1, 8, 1, 128, 257), 9102),
                  ((2, 8, 2, 128, 1039), 9103), ((1, 8, 2, 32, 64), 9104)]
        report = {}
        for shape, seed in shapes:
            held, _, _ = self._held(shape, seed)
            ws = self.chal.qsa_decode_cuda_scratch_bytes(*shape)
            champ_us = self._median_us(self.champ, shape, held, ws)
            chal_us = self._median_us(self.chal, shape, held, ws)
            speedup = champ_us / max(chal_us, 1e-6)
            report[shape] = (champ_us, chal_us, speedup)
            self._run(self.chal, shape, held, ws)
            self.assertEqual(self.rt.cudaDeviceSynchronize(), 0)
        for shape, (c_us, h_us, sp) in report.items():
            print(f"[g2pair-speedup] B{shape[0]} Q{shape[1]} KV{shape[2]} D{shape[3]} S{shape[4]}: "
                  f"champion {c_us:.1f}us -> g2_pair {h_us:.1f}us = {sp:.3f}x")
        target = report[(1, 32, 4, 128, 4096)]
        self.assertGreaterEqual(target[2], 1.001,
                                msg=f"no measurable speedup on the timed shape: {target[2]:.4f}x")


if __name__ == "__main__":
    unittest.main(verbosity=2)
