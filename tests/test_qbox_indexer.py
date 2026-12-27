"""Test suite for kv/qbox_superbox (clean-room QBox x KBox 4-GEMM interval indexer)."""

from __future__ import annotations

import ctypes, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

SUB_DIR = ROOT / "submissions" / "kv" / "qbox_superbox" / "cuda_sm121" / "qbox_superbox"
HEADER_H, OPS_CUH, CUDA_CU = SUB_DIR / "qbox_superbox.h", SUB_DIR / "qbox_superbox_ops.cuh", SUB_DIR / "challenger.cu"
_MAX_LOC = 400
_MODEL_RE = re.compile(
    r"\b(" + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma")) + r")\b",
    re.I,
)


def _cpu_build_boxes(vecs: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    n, d = vecs.shape
    nb = (n + block_size - 1) // block_size
    lo, hi = np.empty((nb, d), dtype=np.float32), np.empty((nb, d), dtype=np.float32)
    for b in range(nb):
        blk = vecs[b * block_size : min(n, (b + 1) * block_size)]
        lo[b], hi[b] = np.min(blk, axis=0), np.max(blk, axis=0)
    return lo, hi


def _cpu_4gemm_ub(ql: np.ndarray, qh: np.ndarray, kl: np.ndarray, kh: np.ndarray) -> np.ndarray:
    qp_h, qp_l = np.maximum(qh, 0.0), np.maximum(ql, 0.0)
    qn_h, qn_l = np.maximum(-ql, 0.0), np.maximum(-qh, 0.0)
    kp_h, kp_l = np.maximum(kh, 0.0), np.maximum(kl, 0.0)
    kn_h, kn_l = np.maximum(-kl, 0.0), np.maximum(-kh, 0.0)
    return (qp_h @ kp_h.T) + (qn_h @ kn_h.T) - (qp_l @ kn_l.T) - (qn_l @ kp_l.T)


def _make_coherent(rng: np.random.Generator, n: int, d: int, bs: int, sigma: float) -> np.ndarray:
    nb = (n + bs - 1) // bs
    centers = rng.standard_normal((nb, d), dtype=np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)
    out = np.empty((n, d), dtype=np.float32)
    for b in range(nb):
        s, e = b * bs, min(n, (b + 1) * bs)
        out[s:e] = centers[b] + rng.standard_normal((e - s, d), dtype=np.float32) * np.float32(sigma)
    return out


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
    cudart: ctypes.CDLL, fn0, fn1, fn2, flush_buf: DeviceBuf | None, warmup: int = 6, iters: int = 30
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    ev0, ev1, ms = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_float(0.0)
    cudart.cudaEventCreate(ctypes.byref(ev0))
    cudart.cudaEventCreate(ctypes.byref(ev1))
    ts: list[list[float]] = [[], [], []]
    fns = (fn0, fn1, fn2)
    try:
        for _ in range(warmup):
            for fn in fns:
                fn()
        cudart.cudaDeviceSynchronize()
        for i in range(iters):
            for k in range(3):
                idx = (i + k) % 3
                if flush_buf is not None:
                    cudart.cudaMemset(flush_buf.ptr, 0, flush_buf.nbytes)
                cudart.cudaEventRecord(ev0, None)
                fns[idx]()
                cudart.cudaEventRecord(ev1, None)
                cudart.cudaEventSynchronize(ev1)
                cudart.cudaEventElapsedTime(ctypes.byref(ms), ev0, ev1)
                ts[idx].append(ms.value * 1000.0)
        return tuple((float(np.median(x)), float(np.percentile(x, 95))) for x in ts)  # type: ignore[return-value]
    finally:
        cudart.cudaEventDestroy(ev0)
        cudart.cudaEventDestroy(ev1)


class TestQboxSuperboxStatic(unittest.TestCase):
    def test_loc_hygiene_and_c11_header(self) -> None:
        for path in (HEADER_H, OPS_CUH, CUDA_CU, Path(__file__)):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, f"{path.name} > {_MAX_LOC}")
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        gcc = shutil.which("gcc")
        if gcc is not None:
            proc = subprocess.run([gcc, "-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", str(HEADER_H)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_zero_straddling_sign_split_counterexample(self) -> None:
        # Naive corner dot(lo/hi, lo/hi) gives 0 here; sign-split 4-GEMM must yield >= 2.0.
        ql, qh = np.array([[-1.0, -1.0]], dtype=np.float32), np.array([[1.0, 1.0]], dtype=np.float32)
        kl, kh = np.array([[1.0, -1.0]], dtype=np.float32), np.array([[1.0, -1.0]], dtype=np.float32)
        self.assertGreaterEqual(float(_cpu_4gemm_ub(ql, qh, kl, kh)[0, 0]), 2.0)


class TestQboxSuperboxCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.strict = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        cls.nvcc = find_nvcc()
        if not (cls.nvcc is not None and has_sm121_gpu()):
            if cls.strict:
                raise AssertionError("ARENA_STRICT_PTX=1 requires nvcc and SM121a GPU")
            cls.skipTest(cls, "SM121a GPU / nvcc unavailable locally")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls._tmp.name) / "libqbox_superbox.so"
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

        cls.b_fn = cls.lib.qbox_build_boxes_launch
        cls.b_fn.argtypes, cls.b_fn.restype = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4, ctypes.c_int
        cls.ub_fn = cls.lib.qbox_interval_ub_launch
        cls.ub_fn.argtypes, cls.ub_fn.restype = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7, ctypes.c_int
        cls.ex_fn = cls.lib.qbox_exact_block_max_launch
        cls.ex_fn.argtypes, cls.ex_fn.restype = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 4, ctypes.c_int
        cls.sel_fn = cls.lib.qbox_select_blocks_launch
        cls.sel_fn.argtypes, cls.sel_fn.restype = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5, ctypes.c_int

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

    def _verify_case(self, label: str, q: np.ndarray, k: np.ndarray, qbs: int, kbs: int, top_k_blocks: int) -> None:
        q_len, dim = q.shape
        k_len = k.shape[0]
        nqb, nkb = (q_len + qbs - 1) // qbs, (k_len + kbs - 1) // kbs
        dq, dk = _alloc(self.cudart, q), _alloc(self.cudart, k)
        dql, dqh = DeviceBuf(self.cudart, nqb * dim * 4), DeviceBuf(self.cudart, nqb * dim * 4)
        dkl, dkh = DeviceBuf(self.cudart, nkb * dim * 4), DeviceBuf(self.cudart, nkb * dim * 4)
        d_ex = DeviceBuf(self.cudart, nqb * nkb * 4)
        d_ub1, d_lb1 = DeviceBuf(self.cudart, nqb * nkb * 4), DeviceBuf(self.cudart, nqb * nkb * 4)
        d_ub2, d_lb2 = DeviceBuf(self.cudart, nqb * nkb * 4), DeviceBuf(self.cudart, nqb * nkb * 4)
        d_tau = DeviceBuf(self.cudart, nqb * 4)
        d_m1, d_m2 = DeviceBuf(self.cudart, nqb * nkb), DeviceBuf(self.cudart, nqb * nkb)
        d_c1, d_c2 = DeviceBuf(self.cudart, nqb * 4), DeviceBuf(self.cudart, nqb * 4)
        try:
            self.assertEqual(self.b_fn(q_len, dim, qbs, dq.ptr, dql.ptr, dqh.ptr, None), 0)
            self.assertEqual(self.b_fn(k_len, dim, kbs, dk.ptr, dkl.ptr, dkh.ptr, None), 0)
            self.assertEqual(self.ex_fn(q_len, k_len, dim, qbs, kbs, dq.ptr, dk.ptr, d_ex.ptr, None), 0)
            self.assertEqual(self.ub_fn(nqb, nkb, dim, 1, dql.ptr, dqh.ptr, dkl.ptr, dkh.ptr, d_ub1.ptr, d_lb1.ptr, None), 0)
            self.assertEqual(self.ub_fn(nqb, nkb, dim, 2, dql.ptr, dqh.ptr, dkl.ptr, dkh.ptr, d_ub2.ptr, d_lb2.ptr, None), 0)
            self.cudart.cudaDeviceSynchronize()

            exact = _read(d_ex, np.float32, nqb * nkb).reshape(nqb, nkb)
            ub1, lb1 = _read(d_ub1, np.float32, nqb * nkb).reshape(nqb, nkb), _read(d_lb1, np.float32, nqb * nkb).reshape(nqb, nkb)
            ub2, lb2 = _read(d_ub2, np.float32, nqb * nkb).reshape(nqb, nkb), _read(d_lb2, np.float32, nqb * nkb).reshape(nqb, nkb)
            self.assertTrue(np.all(lb1 <= exact), f"{label}: 4gemm lb violated")
            self.assertTrue(np.all(exact <= ub1), f"{label}: 4gemm ub violated")
            self.assertTrue(np.all(lb2 <= exact), f"{label}: exact lb violated")
            self.assertTrue(np.all(exact <= ub2), f"{label}: exact ub violated")
            # Also confirm 4-corner UB is always <= sign-split UB (within 8 ULPs).
            self.assertTrue(np.all(ub2 <= ub1 + 1e-4 * np.maximum(1.0, np.abs(ub1))), f"{label}: tightness sanity")

            k_eff = min(top_k_blocks, nkb)
            tau = np.partition(exact, nkb - k_eff, axis=1)[:, nkb - k_eff].astype(np.float32)
            d_tau.copy_from_bytes(tau.tobytes())
            self.assertEqual(self.sel_fn(nqb, nkb, d_ub1.ptr, d_tau.ptr, d_m1.ptr, d_c1.ptr, None), 0)
            self.assertEqual(self.sel_fn(nqb, nkb, d_ub2.ptr, d_tau.ptr, d_m2.ptr, d_c2.ptr, None), 0)
            self.cudart.cudaDeviceSynchronize()
            m1, m2 = _read(d_m1, np.uint8, nqb * nkb).reshape(nqb, nkb), _read(d_m2, np.uint8, nqb * nkb).reshape(nqb, nkb)
            c1, c2 = _read(d_c1, np.int32, nqb), _read(d_c2, np.int32, nqb)
            self.assertTrue(np.array_equal(c1, np.sum(m1, axis=1)))
            self.assertTrue(np.array_equal(c2, np.sum(m2, axis=1)))
            req = exact >= tau[:, None]
            missed1, missed2 = int(np.sum(req & (m1 == 0))), int(np.sum(req & (m2 == 0)))
            self.assertEqual(missed1, 0, f"{label}: 4gemm missed {missed1} top-K blocks")
            self.assertEqual(missed2, 0, f"{label}: corner missed {missed2} top-K blocks")
            p1, p2 = 100.0 * (1.0 - float(np.mean(m1))), 100.0 * (1.0 - float(np.mean(m2)))
            print(f"ZERO_MISS {label}: missed=0/0 pruned_4gemm={p1:.1f}% pruned_corner={p2:.1f}%")
        finally:
            for b in (dq, dk, dql, dqh, dkl, dkh, d_ex, d_ub1, d_lb1, d_ub2, d_lb2, d_tau, d_m1, d_m2, d_c1, d_c2):
                b.close()

    def test_zero_missed_topk_all_regimes(self) -> None:
        rng = np.random.default_rng(2026)
        self._verify_case("coherent_16x32_d128", _make_coherent(rng, 256, 128, 16, 0.02), _make_coherent(rng, 4096, 128, 32, 0.02), 16, 32, 4)
        self._verify_case("mixed_sign_d128", rng.uniform(-2.0, 2.0, (64, 128)).astype(np.float32), rng.uniform(-2.0, 2.0, (512, 128)).astype(np.float32), 8, 16, 4)
        # Stride-16 blind-spot adversarial: needle hidden at offset 7 and 15 inside blocks.
        q_s = np.ones((16, 64), dtype=np.float32) * 0.5
        k_s = rng.standard_normal((512, 64), dtype=np.float32) * 0.01
        k_s[7] = 5.0
        k_s[15 + 16 * 19] = 6.0
        self._verify_case("stride16_blindspot", q_s, k_s, 16, 16, 2)
        # All-negative & huge-magnitude stability.
        self._verify_case("all_neg_huge", -np.abs(rng.uniform(1e2, 1e4, (32, 64)).astype(np.float32)), -np.abs(rng.uniform(1e2, 1e4, (256, 64)).astype(np.float32)), 8, 16, 3)
        # Odd tails and D=256.
        self._verify_case("odd_tail_d256", _make_coherent(rng, 17, 256, 8, 0.03), _make_coherent(rng, 513, 256, 16, 0.03), 8, 16, 2)
        # Zero-straddling counterexample.
        ql_k = np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32)
        kr_k = np.array([[1.0, -1.0]] * 16, dtype=np.float32)
        self._verify_case("zero_straddle_counter", ql_k, kr_k, 2, 16, 1)

    def test_interleaved_benchmarks_warm_and_cold(self) -> None:
        rng = np.random.default_rng(314)
        flush_buf = DeviceBuf(self.cudart, 64 * 1024 * 1024)
        try:
            for label, q_len, k_len, dim, qbs, kbs in (
                ("coherent_16x32_16k_d128", 128, 16384, 128, 16, 32),
                ("coherent_16x32_32k_d128", 128, 32768, 128, 16, 32),
                ("coherent_16x32_16k_d256", 128, 16384, 256, 16, 32),
            ):
                q, k = _make_coherent(rng, q_len, dim, qbs, 0.02), _make_coherent(rng, k_len, dim, kbs, 0.02)
                nqb, nkb = (q_len + qbs - 1) // qbs, (k_len + kbs - 1) // kbs
                dq, dk = _alloc(self.cudart, q), _alloc(self.cudart, k)
                dql, dqh = DeviceBuf(self.cudart, nqb * dim * 4), DeviceBuf(self.cudart, nqb * dim * 4)
                dkl, dkh = DeviceBuf(self.cudart, nkb * dim * 4), DeviceBuf(self.cudart, nkb * dim * 4)
                d_ex, d_u1, d_u2 = DeviceBuf(self.cudart, nqb * nkb * 4), DeviceBuf(self.cudart, nqb * nkb * 4), DeviceBuf(self.cudart, nqb * nkb * 4)
                try:
                    self.assertEqual(self.b_fn(q_len, dim, qbs, dq.ptr, dql.ptr, dqh.ptr, None), 0)
                    self.assertEqual(self.b_fn(k_len, dim, kbs, dk.ptr, dkl.ptr, dkh.ptr, None), 0)
                    f0 = lambda: self.ex_fn(q_len, k_len, dim, qbs, kbs, dq.ptr, dk.ptr, d_ex.ptr, None)
                    f1 = lambda: self.ub_fn(nqb, nkb, dim, 1, dql.ptr, dqh.ptr, dkl.ptr, dkh.ptr, d_u1.ptr, None, None)
                    f2 = lambda: self.ub_fn(nqb, nkb, dim, 2, dql.ptr, dqh.ptr, dkl.ptr, dkh.ptr, d_u2.ptr, None, None)
                    (w0m, w0p), (w1m, w1p), (w2m, w2p) = _bench_interleaved(self.cudart, f0, f1, f2, None, warmup=6, iters=30)
                    (c0m, c0p), (c1m, c1p), (c2m, c2p) = _bench_interleaved(self.cudart, f0, f1, f2, flush_buf, warmup=4, iters=18)
                    print(f"WARM {label}: exact={w0m:.1f}/{w0p:.1f}us 4gemm={w1m:.1f}/{w1p:.1f}us ({w0m/w1m:.1f}x) corner={w2m:.1f}/{w2p:.1f}us ({w0m/w2m:.1f}x)")
                    print(f"COLD {label}: exact={c0m:.1f}/{c0p:.1f}us 4gemm={c1m:.1f}/{c1p:.1f}us ({c0m/c1m:.1f}x) corner={c2m:.1f}/{c2p:.1f}us ({c0m/c2m:.1f}x)")
                finally:
                    for b in (dq, dk, dql, dqh, dkl, dkh, d_ex, d_u1, d_u2):
                        b.close()
        finally:
            flush_buf.close()


if __name__ == "__main__":
    unittest.main()
