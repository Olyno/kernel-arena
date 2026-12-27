"""Test suite for kv/mxfp4_indexer (SM121 MXFP4 MMA scoring + flat HistoryIndex hash chains)."""

from __future__ import annotations

import ctypes, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

SUB_DIR = ROOT / "submissions" / "kv" / "mxfp4_indexer" / "cuda_sm121" / "mxfp4_indexer_mma"
HEADER_H, OPS_CUH, CUDA_CU = SUB_DIR / "mxfp4_indexer_mma.h", SUB_DIR / "mxfp4_indexer_ops.cuh", SUB_DIR / "challenger.cu"
_MAX_LOC = 400
_MODEL_RE = re.compile(
    r"\b(" + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma")) + r")\b",
    re.I,
)
_E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _ue8m0_to_f32(codes: np.ndarray) -> np.ndarray:
    c = codes.astype(np.uint32)
    out = np.where(c == 0, np.float32(2.0 ** -127), (c << 23).view(np.float32))
    return np.where(c == 0xFF, np.float32(0.0), out).astype(np.float32)


def _dequant_mxfp4(data: np.ndarray, sf: np.ndarray, rows: int, dim: int) -> np.ndarray:
    vals = np.stack([_E2M1_LUT[data & 0x0F], _E2M1_LUT[(data >> 4) & 0x0F]], axis=-1).reshape(rows, dim // 32, 32)
    return (vals * _ue8m0_to_f32(sf).reshape(rows, dim // 32, 1)).reshape(rows, dim).astype(np.float32)


def _quant_mxfp4_ref(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, dim = x.shape
    blk = x.reshape(rows, dim // 32, 32).astype(np.float32)
    amax = np.max(np.abs(blk), axis=-1)
    bits = (amax * np.float32(1.0 / 6.0)).view(np.uint32)
    exp = np.clip(((bits >> 23) & 0xFF).astype(np.int32) + ((bits & 0x007FFFFF) != 0), 0, 254)
    sf = np.where(amax > 0.0, exp, 127).astype(np.uint8)
    sc = _ue8m0_to_f32(sf)[..., None]
    q = np.where((amax[..., None] > 0.0) & (sc > 0.0), blk / sc, np.float32(0.0))
    a = np.abs(q)
    mag = np.zeros_like(q, dtype=np.uint8)
    for thr, strictly_gt, code in ((0.25, True, 1), (0.75, False, 2), (1.25, True, 3), (1.75, False, 4), (2.5, True, 5), (3.5, False, 6), (5.0, True, 7)):
        mag = np.where(a > thr if strictly_gt else a >= thr, code, mag)
    codes = mag | np.where(q < 0.0, 8, 0).astype(np.uint8)
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).reshape(rows, dim // 2).astype(np.uint8), sf.reshape(rows, dim // 32)


def _mix64_np(keys: np.ndarray) -> np.ndarray:
    x = keys.astype(np.uint64).copy()
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return x


def _build_history_index_cpu(in_keys: np.ndarray, in_values: np.ndarray, num_buckets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cap = len(in_keys)
    buckets = np.full(num_buckets, -1, dtype=np.int32)
    nxt = np.full(cap, -1, dtype=np.int32)
    hashes = _mix64_np(in_keys)
    for slot in range(cap):
        b = int(hashes[slot] % np.uint64(num_buckets))
        nxt[slot], buckets[b] = buckets[b], slot
    return buckets, in_keys.astype(np.uint64).copy(), in_values.astype(np.int32).copy(), nxt


def _alloc(cudart: ctypes.CDLL, arr: np.ndarray) -> DeviceBuf:
    raw = np.ascontiguousarray(arr).tobytes()
    buf = DeviceBuf(cudart, max(1, len(raw)))
    if raw:
        buf.copy_from_bytes(raw)
    return buf


def _read(buf: DeviceBuf, dtype: np.dtype, count: int) -> np.ndarray:
    return np.frombuffer(buf.copy_to_bytes(), dtype=dtype)[:count].copy()


def _bind_events(cudart: ctypes.CDLL) -> None:
    for name, args in (
        ("cudaDeviceSynchronize", []),
        ("cudaMemset", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]),
        ("cudaEventCreate", [ctypes.POINTER(ctypes.c_void_p)]),
        ("cudaEventDestroy", [ctypes.c_void_p]),
        ("cudaEventRecord", [ctypes.c_void_p, ctypes.c_void_p]),
        ("cudaEventSynchronize", [ctypes.c_void_p]),
        ("cudaEventElapsedTime", [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]),
    ):
        fn = getattr(cudart, name)
        fn.argtypes, fn.restype = args, ctypes.c_int


def _bench_interleaved(
    cudart: ctypes.CDLL, fn0, fn1, flush_buf: DeviceBuf | None, warmup: int = 8, iters: int = 40
) -> tuple[tuple[float, float], tuple[float, float]]:
    ev0, ev1, ms = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_float(0.0)
    cudart.cudaEventCreate(ctypes.byref(ev0))
    cudart.cudaEventCreate(ctypes.byref(ev1))
    t0: list[float] = []
    t1: list[float] = []
    try:
        for _ in range(warmup):
            fn0()
            fn1()
        cudart.cudaDeviceSynchronize()
        for i in range(iters):
            order = ((fn0, t0), (fn1, t1)) if (i & 1) == 0 else ((fn1, t1), (fn0, t0))
            for fn, out in order:
                if flush_buf is not None:
                    cudart.cudaMemset(flush_buf.ptr, 0, flush_buf.nbytes)
                cudart.cudaEventRecord(ev0, None)
                fn()
                cudart.cudaEventRecord(ev1, None)
                cudart.cudaEventSynchronize(ev1)
                cudart.cudaEventElapsedTime(ctypes.byref(ms), ev0, ev1)
                out.append(ms.value * 1000.0)
        return (float(np.median(t0)), float(np.percentile(t0, 95))), (float(np.median(t1)), float(np.percentile(t1, 95)))
    finally:
        cudart.cudaEventDestroy(ev0)
        cudart.cudaEventDestroy(ev1)


class TestMxfp4IndexerStatic(unittest.TestCase):
    def test_loc_hygiene_and_c11_header(self) -> None:
        for path in (HEADER_H, OPS_CUH, CUDA_CU, Path(__file__)):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, f"{path.name} > {_MAX_LOC}")
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        gcc = shutil.which("gcc")
        if gcc is not None:
            proc = subprocess.run([gcc, "-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", str(HEADER_H)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cpu_oracles_roundtrip(self) -> None:
        rng = np.random.default_rng(101)
        qd, qs = _quant_mxfp4_ref(rng.standard_normal((16, 128), dtype=np.float32) * 2.0)
        kd, ks = _quant_mxfp4_ref(rng.standard_normal((32, 128), dtype=np.float32) * 2.0)
        s = _dequant_mxfp4(qd, qs, 16, 128) @ _dequant_mxfp4(kd, ks, 32, 128).T
        self.assertEqual(s.shape, (16, 32))
        self.assertTrue(np.all(np.isfinite(s)))
        b, ks_t, vs_t, nxt = _build_history_index_cpu(rng.integers(1, 1 << 40, size=64, dtype=np.uint64), np.arange(64, dtype=np.int32), 16)
        self.assertEqual((len(b), len(ks_t), len(vs_t), len(nxt)), (16, 64, 64, 64))


class TestMxfp4IndexerCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.strict = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        cls.nvcc = find_nvcc()
        if not (cls.nvcc is not None and has_sm121_gpu()):
            if cls.strict:
                raise AssertionError("ARENA_STRICT_PTX=1 requires nvcc and SM121a GPU")
            cls.skipTest(cls, "SM121a GPU / nvcc unavailable locally")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls._tmp.name) / "libmxfp4_indexer_mma.so"
        proc = subprocess.run(
            [cls.nvcc, "-O3", "-arch=sm_121a", "-std=c++17", "--shared",
             "-Xcompiler", "-fPIC,-Wall,-Wextra,-Werror", "-Xptxas", "-v,-warn-spills",
             "-o", str(cls.so), str(CUDA_CU)],
            capture_output=True, text=True, check=False,
        )
        cls.ptxas_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            raise AssertionError(cls.ptxas_log)
        cls.lib = ctypes.CDLL(str(cls.so))
        cls.cudart = load_cudart()
        _bind_events(cls.cudart)

        cls.q_fn = cls.lib.mxfp4_indexer_quant_launch
        cls.q_fn.argtypes, cls.q_fn.restype = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4, ctypes.c_int
        cls.sc_fn = cls.lib.mxfp4_indexer_scores_launch
        cls.sc_fn.argtypes, cls.sc_fn.restype = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6, ctypes.c_int
        cls.hb_fn = cls.lib.history_index_build_launch
        cls.hb_fn.argtypes, cls.hb_fn.restype = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7, ctypes.c_int
        cls.hl_fn = cls.lib.history_index_lookup_launch
        cls.hl_fn.argtypes, cls.hl_fn.restype = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 8, ctypes.c_int

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def test_zero_spills_warnings_and_odd_ur(self) -> None:
        self.assertNotRegex(self.ptxas_log, re.compile(r"warning", re.I), self.ptxas_log)
        for m in re.finditer(r"(\d+)\s+bytes\s+(stack frame|spill stores|spill loads)", self.ptxas_log):
            self.assertEqual(int(m.group(1)), 0, m.group(0))
        cuobjdump = shutil.which("cuobjdump")
        if cuobjdump is None and self.nvcc is not None:
            cand = Path(self.nvcc).resolve().parent / "cuobjdump"
            if cand.is_file():
                cuobjdump = str(cand)
        self.assertIsNotNone(cuobjdump, "cuobjdump required to audit SASS descriptors")
        sass = subprocess.run([cuobjdump, "-sass", str(self.so)], capture_output=True, text=True, check=True).stdout
        pat = re.compile(r"\bUR([13579]|[1-5][13579])\b")
        odd = sum(1 for ln in sass.splitlines() if "DESC[" in ln and pat.search(ln))
        print(f"PTXAS_CLEAN=1 ODD_UR_DESCRIPTOR_COUNT={odd}")
        print(self.ptxas_log.strip())
        self.assertEqual(odd, 0)

    def test_mxfp4_quant_and_mma_parity_distinct_scales(self) -> None:
        rng = np.random.default_rng(2026)
        for m, n, d in ((16, 64, 64), (17, 133, 64), (32, 257, 128), (64, 513, 256)):
            q_sf = rng.integers(123, 131, size=(m, d // 32), dtype=np.uint8)
            k_sf = rng.integers(123, 131, size=(n, d // 32), dtype=np.uint8)
            q_data = rng.integers(0, 256, size=(m, d // 2), dtype=np.uint8)
            k_data = rng.integers(0, 256, size=(n, d // 2), dtype=np.uint8)
            ref = _dequant_mxfp4(q_data, q_sf, m, d) @ _dequant_mxfp4(k_data, k_sf, n, d).T

            dq, dqs = _alloc(self.cudart, q_data), _alloc(self.cudart, q_sf)
            dk, dks = _alloc(self.cudart, k_data), _alloc(self.cudart, k_sf)
            do0, do1 = DeviceBuf(self.cudart, m * n * 4), DeviceBuf(self.cudart, m * n * 4)
            try:
                self.assertEqual(self.sc_fn(m, n, d, 0, dq.ptr, dqs.ptr, dk.ptr, dks.ptr, do0.ptr, None), 0)
                self.assertEqual(self.sc_fn(m, n, d, 1, dq.ptr, dqs.ptr, dk.ptr, dks.ptr, do1.ptr, None), 0)
                self.cudart.cudaDeviceSynchronize()
                o0 = _read(do0, np.float32, m * n).reshape(m, n)
                o1 = _read(do1, np.float32, m * n).reshape(m, n)
                err_ref1, err_01 = float(np.max(np.abs(o1 - ref))), float(np.max(np.abs(o1 - o0)))
                self.assertTrue(np.all(np.isfinite(o1)))
                self.assertLess(float(np.max(np.abs(o0 - ref))), 1e-2)
                self.assertLess(err_ref1, 1e-2)
                self.assertLess(err_01, 1e-2)
                print(f"MMA_PARITY ({m},{n},{d}): err_vs_fp32={err_ref1:.3e} err_vs_base={err_01:.3e}")
            finally:
                for b in (dq, dqs, dk, dks, do0, do1):
                    b.close()

        x = rng.standard_normal((32, 128), dtype=np.float32) * 3.0
        ref_d, ref_s = _quant_mxfp4_ref(x)
        dx, dd, ds = _alloc(self.cudart, x), DeviceBuf(self.cudart, ref_d.nbytes), DeviceBuf(self.cudart, ref_s.nbytes)
        try:
            self.assertEqual(self.q_fn(32, 128, dx.ptr, dd.ptr, ds.ptr, None), 0)
            self.cudart.cudaDeviceSynchronize()
            np.testing.assert_array_equal(_read(ds, np.uint8, ref_s.size).reshape(ref_s.shape), ref_s)
            np.testing.assert_array_equal(_read(dd, np.uint8, ref_d.size).reshape(ref_d.shape), ref_d)
            print("QUANT_PARITY (32,128): BITWISE_OK")
        finally:
            for b in (dx, dd, ds):
                b.close()

    def test_history_index_parity_and_collisions(self) -> None:
        rng = np.random.default_rng(77)
        for num_entries, num_buckets in ((128, 8), (500, 127), (4096, 4096)):
            in_keys = rng.integers(1, 1 << 50, size=num_entries, dtype=np.uint64)
            in_keys[10] = in_keys[2]
            in_vals = np.arange(num_entries, dtype=np.int32)
            q_keys = np.concatenate([in_keys, rng.integers(1 << 51, 1 << 60, size=num_entries // 2, dtype=np.uint64)])
            db, dk, dv, dn = DeviceBuf(self.cudart, num_buckets * 4), DeviceBuf(self.cudart, num_entries * 8), DeviceBuf(self.cudart, num_entries * 4), DeviceBuf(self.cudart, num_entries * 4)
            dik, div, dqk = _alloc(self.cudart, in_keys), _alloc(self.cudart, in_vals), _alloc(self.cudart, q_keys)
            dov0, dov1, dop = DeviceBuf(self.cudart, len(q_keys) * 4), DeviceBuf(self.cudart, len(q_keys) * 4), DeviceBuf(self.cudart, len(q_keys) * 4)
            try:
                self.cudart.cudaMemset(db.ptr, 0xFF, num_buckets * 4)
                self.assertEqual(self.hb_fn(num_entries, num_buckets, num_entries, dik.ptr, div.ptr, db.ptr, dk.ptr, dv.ptr, dn.ptr, None), 0)
                max_steps = max(64, num_entries)
                self.assertEqual(self.hl_fn(len(q_keys), num_buckets, num_entries, max_steps, 0, dqk.ptr, db.ptr, dk.ptr, dv.ptr, dn.ptr, dov0.ptr, None, None), 0)
                self.assertEqual(self.hl_fn(len(q_keys), num_buckets, num_entries, max_steps, 1, dqk.ptr, db.ptr, dk.ptr, dv.ptr, dn.ptr, dov1.ptr, dop.ptr, None), 0)
                self.cudart.cudaDeviceSynchronize()
                o0, o1, probes = _read(dov0, np.int32, len(q_keys)), _read(dov1, np.int32, len(q_keys)), _read(dop, np.int32, len(q_keys))
                np.testing.assert_array_equal(o1, o0)
                for i in range(num_entries):
                    self.assertGreaterEqual(int(o1[i]), 0)
                    self.assertEqual(int(in_keys[int(o1[i])]), int(in_keys[i]))
                self.assertTrue(np.all(o1[num_entries:] == -1))
                if num_buckets == 8:
                    self.assertEqual(self.hl_fn(len(q_keys), num_buckets, num_entries, 1, 1, dqk.ptr, db.ptr, dk.ptr, dv.ptr, dn.ptr, dov1.ptr, dop.ptr, None), 0)
                    self.cudart.cudaDeviceSynchronize()
                    self.assertTrue(np.all(_read(dop, np.int32, len(q_keys)) <= 1))
                print(f"HIST_PARITY entries={num_entries} buckets={num_buckets}: OK avg_probes={float(np.mean(probes)):.2f} max_probes={int(np.max(probes))}")
            finally:
                for buf in (db, dk, dv, dn, dik, div, dqk, dov0, dov1, dop):
                    buf.close()

    def test_interleaved_benchmarks_warm_and_cold(self) -> None:
        rng = np.random.default_rng(999)
        flush_buf = DeviceBuf(self.cudart, 64 * 1024 * 1024)
        try:
            for m, n, d in ((32, 4096, 128), (32, 16384, 128), (64, 8192, 128), (32, 8192, 256)):
                qd, qs = rng.integers(0, 256, size=(m, d // 2), dtype=np.uint8), rng.integers(124, 130, size=(m, d // 32), dtype=np.uint8)
                kd, ks = rng.integers(0, 256, size=(n, d // 2), dtype=np.uint8), rng.integers(124, 130, size=(n, d // 32), dtype=np.uint8)
                dq, dqs, dk, dks = _alloc(self.cudart, qd), _alloc(self.cudart, qs), _alloc(self.cudart, kd), _alloc(self.cudart, ks)
                do0, do1 = DeviceBuf(self.cudart, m * n * 4), DeviceBuf(self.cudart, m * n * 4)
                try:
                    bytes_moved, flops = qd.nbytes + qs.nbytes + kd.nbytes + ks.nbytes + m * n * 4, 2.0 * m * n * d
                    f0 = lambda: self.sc_fn(m, n, d, 0, dq.ptr, dqs.ptr, dk.ptr, dks.ptr, do0.ptr, None)
                    f1 = lambda: self.sc_fn(m, n, d, 1, dq.ptr, dqs.ptr, dk.ptr, dks.ptr, do1.ptr, None)
                    (w0m, w0p), (w1m, w1p) = _bench_interleaved(self.cudart, f0, f1, None, warmup=8, iters=40)
                    (c0m, c0p), (c1m, c1p) = _bench_interleaved(self.cudart, f0, f1, flush_buf, warmup=4, iters=20)
                    print(f"MMA_WARM ({m},{n},{d}): base={w0m:.1f}/{w0p:.1f}us mma={w1m:.1f}/{w1p:.1f}us speedup={w0m/w1m:.2f}x bw={bytes_moved/(w1m*1e3):.1f}GB/s tflops={flops/(w1m*1e6):.2f}")
                    print(f"MMA_COLD ({m},{n},{d}): base={c0m:.1f}/{c0p:.1f}us mma={c1m:.1f}/{c1p:.1f}us speedup={c0m/c1m:.2f}x bw={bytes_moved/(c1m*1e3):.1f}GB/s")
                finally:
                    for buf in (dq, dqs, dk, dks, do0, do1):
                        buf.close()

            num_entries, num_buckets, num_q = 65536, 131072, 65536
            in_keys, in_vals = rng.integers(1, 1 << 50, size=num_entries, dtype=np.uint64), np.arange(num_entries, dtype=np.int32)
            q_keys = np.concatenate([in_keys[: num_q // 2], rng.integers(1 << 51, 1 << 60, size=num_q // 2, dtype=np.uint64)])
            rng.shuffle(q_keys)
            db, dk, dv, dn = DeviceBuf(self.cudart, num_buckets * 4), DeviceBuf(self.cudart, num_entries * 8), DeviceBuf(self.cudart, num_entries * 4), DeviceBuf(self.cudart, num_entries * 4)
            dik, div, dqk = _alloc(self.cudart, in_keys), _alloc(self.cudart, in_vals), _alloc(self.cudart, q_keys)
            dov0, dov1 = DeviceBuf(self.cudart, num_q * 4), DeviceBuf(self.cudart, num_q * 4)
            try:
                self.cudart.cudaMemset(db.ptr, 0xFF, num_buckets * 4)
                self.assertEqual(self.hb_fn(num_entries, num_buckets, num_entries, dik.ptr, div.ptr, db.ptr, dk.ptr, dv.ptr, dn.ptr, None), 0)
                f0 = lambda: self.hl_fn(num_q, num_buckets, num_entries, 64, 0, dqk.ptr, db.ptr, dk.ptr, dv.ptr, dn.ptr, dov0.ptr, None, None)
                f1 = lambda: self.hl_fn(num_q, num_buckets, num_entries, 64, 1, dqk.ptr, db.ptr, dk.ptr, dv.ptr, dn.ptr, dov1.ptr, None, None)
                (w0m, w0p), (w1m, w1p) = _bench_interleaved(self.cudart, f0, f1, None, warmup=8, iters=40)
                (c0m, c0p), (c1m, c1p) = _bench_interleaved(self.cudart, f0, f1, flush_buf, warmup=4, iters=20)
                print(f"HIST_WARM q={num_q} e={num_entries} b={num_buckets}: base={w0m:.1f}/{w0p:.1f}us ldg={w1m:.1f}/{w1p:.1f}us speedup={w0m/w1m:.2f}x mops={num_q/w1m:.1f}M/s ns_per_q={w1m*1e3/num_q:.2f}")
                print(f"HIST_COLD q={num_q} e={num_entries} b={num_buckets}: base={c0m:.1f}/{c0p:.1f}us ldg={c1m:.1f}/{c1p:.1f}us speedup={c0m/c1m:.2f}x mops={num_q/c1m:.1f}M/s ns_per_q={c1m*1e3/num_q:.2f}")
            finally:
                for buf in (db, dk, dv, dn, dik, div, dqk, dov0, dov1):
                    buf.close()
        finally:
            flush_buf.close()


if __name__ == "__main__":
    unittest.main()
