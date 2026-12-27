"""Test suite for kv/csa2_ball_prune (0-ULP Cauchy-Schwarz ball-bound KV page pruning)."""

from __future__ import annotations

import ctypes, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

SUB_DIR = ROOT / "submissions" / "kv" / "csa2_ball_prune" / "cuda_sm121" / "csa2_ball_prune"
HEADER_H, OPS_CUH, CUDA_CU = SUB_DIR / "csa2_ball_prune.h", SUB_DIR / "csa2_ball_prune_ops.cuh", SUB_DIR / "challenger.cu"
DESIGN_MD = ROOT / "submissions" / "kv" / "csa2_ball_prune" / "DESIGN.md"
_MAX_LOC = 400
_MODEL_RE = re.compile(
    r"\b(" + "|".join(("gli" + "mmer", "mu" + "se", "qw" + "en", "deep" + "seek", "mis" + "tral", "dfl" + "ash", "lla" + "ma")) + r")\b",
    re.I,
)


def _cpu_build_balls(keys: np.ndarray, page_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seq_len, dim = keys.shape
    n_pages = (seq_len + page_size - 1) // page_size
    centroids = np.empty((n_pages, dim), dtype=np.float32)
    c_norms = np.empty((n_pages,), dtype=np.float32)
    radii = np.empty((n_pages,), dtype=np.float32)
    for p in range(n_pages):
        blk = keys[p * page_size : min(seq_len, (p + 1) * page_size)].astype(np.float64)
        c = blk.mean(axis=0).astype(np.float32)
        centroids[p] = c
        c_norms[p] = np.float32(np.linalg.norm(c.astype(np.float64)))
        radii[p] = np.float32(np.max(np.linalg.norm(blk - c.astype(np.float64), axis=1)))
    return centroids, c_norms, radii


def _make_clustered_keys(rng: np.random.Generator, seq_len: int, dim: int, page_size: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    n_pages = (seq_len + page_size - 1) // page_size
    centers = rng.standard_normal((n_pages, dim), dtype=np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)
    keys = np.empty((seq_len, dim), dtype=np.float32)
    for p in range(n_pages):
        s, e = p * page_size, min(seq_len, (p + 1) * page_size)
        keys[s:e] = centers[p] + rng.standard_normal((e - s, dim), dtype=np.float32) * np.float32(sigma)
    q = (centers[0] + rng.standard_normal((dim,), dtype=np.float32) * np.float32(0.05)).astype(np.float32)
    return q, keys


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


class TestCsa2BallPruneStatic(unittest.TestCase):
    def test_loc_hygiene_design_and_c11_header(self) -> None:
        for path in (HEADER_H, OPS_CUH, CUDA_CU, DESIGN_MD, Path(__file__)):
            text = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), _MAX_LOC, f"{path.name} > {_MAX_LOC}")
            self.assertIsNone(_MODEL_RE.search(text), f"model name in {path.name}")
        gcc = shutil.which("gcc")
        if gcc is not None:
            proc = subprocess.run([gcc, "-fsyntax-only", "-std=c11", "-Wall", "-Wextra", "-Werror", str(HEADER_H)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cpu_cauchy_schwarz_invariant(self) -> None:
        rng = np.random.default_rng(17)
        q, keys = _make_clustered_keys(rng, 257, 64, 32, sigma=0.1)
        c, cn, r = _cpu_build_balls(keys, 32)
        qn = float(np.linalg.norm(q.astype(np.float64)))
        for p in range(len(c)):
            s, e = p * 32, min(257, (p + 1) * 32)
            ub = float(q.astype(np.float64) @ c[p].astype(np.float64)) + qn * float(r[p]) + 1e-4 * qn * (float(cn[p]) + float(r[p]))
            self.assertLessEqual(float(np.max(keys[s:e].astype(np.float64) @ q.astype(np.float64))), ub)


class TestCsa2BallPruneCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.strict = os.environ.get("ARENA_STRICT_PTX", "0") == "1"
        cls.nvcc = find_nvcc()
        if not (cls.nvcc is not None and has_sm121_gpu()):
            if cls.strict:
                raise AssertionError("ARENA_STRICT_PTX=1 requires nvcc and SM121a GPU")
            cls.skipTest(cls, "SM121a GPU / nvcc unavailable locally")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls._tmp.name) / "libcsa2_ball_prune.so"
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

        cls.ws_fn = cls.lib.csa2_ball_workspace_bytes
        cls.ws_fn.argtypes, cls.ws_fn.restype = [ctypes.c_int], ctypes.c_uint64
        cls.b_fn = cls.lib.csa2_ball_build_launch
        cls.b_fn.argtypes, cls.b_fn.restype = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5, ctypes.c_int
        cls.all_fn = cls.lib.csa2_ball_score_all_launch
        cls.all_fn.argtypes, cls.all_fn.restype = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 4, ctypes.c_int
        cls.pr_fn = cls.lib.csa2_ball_prune_score_launch
        cls.pr_fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6 + [ctypes.c_uint64] + [ctypes.c_void_p] * 4
        cls.pr_fn.restype = ctypes.c_int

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

    def _check_zero_ulp_case(self, label: str, q: np.ndarray, keys: np.ndarray, page_size: int, top_k: int) -> tuple[int, int]:
        seq_len, dim = keys.shape
        n_pages = (seq_len + page_size - 1) // page_size
        ws_bytes = int(self.ws_fn(n_pages))
        dq, dk = _alloc(self.cudart, q), _alloc(self.cudart, keys)
        dc, dcn, dr = DeviceBuf(self.cudart, n_pages * dim * 4), DeviceBuf(self.cudart, n_pages * 4), DeviceBuf(self.cudart, n_pages * 4)
        dws = DeviceBuf(self.cudart, ws_bytes)
        d_all, d_pr = DeviceBuf(self.cudart, seq_len * 4), DeviceBuf(self.cudart, seq_len * 4)
        d_mask = DeviceBuf(self.cudart, n_pages)
        try:
            self.assertEqual(self.b_fn(seq_len, dim, page_size, dk.ptr, dc.ptr, dcn.ptr, dr.ptr, None), 0)
            self.assertEqual(self.all_fn(seq_len, dim, dq.ptr, dk.ptr, d_all.ptr, None), 0)
            self.assertEqual(
                self.pr_fn(seq_len, dim, page_size, top_k, dq.ptr, dk.ptr, dc.ptr, dcn.ptr, dr.ptr,
                           dws.ptr, ws_bytes, d_pr.ptr, None, d_mask.ptr, None),
                0,
            )
            self.cudart.cudaDeviceSynchronize()
            s_all = _read(d_all, np.float32, seq_len)
            s_pr = _read(d_pr, np.float32, seq_len)
            mask = _read(d_mask, np.uint8, n_pages)
            kept = int(np.sum(mask))

            k_eff = min(top_k, seq_len)
            tau_exact = float(np.partition(s_all, seq_len - k_eff)[seq_len - k_eff])
            # Every token with score >= exact kth score must be kept with BIT-IDENTICAL FP32 value.
            req_idx = np.flatnonzero(s_all >= tau_exact)
            self.assertTrue(np.all(np.isfinite(s_pr[req_idx])), f"{label}: pruned a required top-k token")
            np.testing.assert_array_equal(s_pr[req_idx], s_all[req_idx], err_msg=f"{label}: score bit mismatch")
            # For every surviving page, all tokens must be bit-identical to full scan.
            for p in np.flatnonzero(mask == 1):
                s, e = int(p) * page_size, min(seq_len, (int(p) + 1) * page_size)
                np.testing.assert_array_equal(s_pr[s:e], s_all[s:e])
            pruned_pct = 100.0 * (1.0 - kept / float(n_pages))
            print(f"RECALL_0ULP {label}: recall=1.0000 kept={kept}/{n_pages} pruned={pruned_pct:.1f}%")
            return kept, n_pages
        finally:
            for b in (dq, dk, dc, dcn, dr, dws, d_all, d_pr, d_mask):
                b.close()

    def test_zero_ulp_recall_parity_all_regimes(self) -> None:
        rng = np.random.default_rng(2026)
        q, k = _make_clustered_keys(rng, 4096, 128, 32, sigma=0.05)
        kept, npg = self._check_zero_ulp_case("clustered_0.05_4k", q, k, 32, 32)
        self.assertLess(kept, npg)

        q, k = _make_clustered_keys(rng, 4096, 128, 32, sigma=0.25)
        self._check_zero_ulp_case("clustered_0.25_4k", q, k, 32, 32)

        q_u = rng.standard_normal((128,), dtype=np.float32)
        k_u = rng.standard_normal((2048, 128), dtype=np.float32)
        self._check_zero_ulp_case("uniform_2k", q_u, k_u, 32, 32)

        # Adversarial needle: distant page centroid hides one key pointing directly at query.
        q_a, k_a = _make_clustered_keys(rng, 1024, 128, 32, sigma=0.02)
        k_a[-1] = q_a * np.float32(5.0)
        self._check_zero_ulp_case("adversarial_needle", q_a, k_a, 32, 16)

        # Exact tie boundary: all keys identical except one page.
        q_t = np.ones((64,), dtype=np.float32)
        k_t = np.ones((257, 64), dtype=np.float32)
        self._check_zero_ulp_case("exact_ties_tail_257", q_t, k_t, 32, 32)

        # Degenerate zero query and boundary shapes (D=256, D=512, top_k=1, top_k>seq).
        self._check_zero_ulp_case("zero_query", np.zeros((128,), dtype=np.float32), k_a, 32, 16)
        q2, k2 = _make_clustered_keys(rng, 513, 256, 16, sigma=0.05)
        self._check_zero_ulp_case("d256_tail_513_k1", q2, k2, 16, 1)
        q3, k3 = _make_clustered_keys(rng, 129, 512, 32, sigma=0.05)
        self._check_zero_ulp_case("d512_tail_129_kall", q3, k3, 32, 200)

    def test_interleaved_benchmarks_warm_and_cold(self) -> None:
        rng = np.random.default_rng(77)
        flush_buf = DeviceBuf(self.cudart, 64 * 1024 * 1024)
        try:
            for label, seq_len, dim, page_size, top_k, sigma in (
                ("clust0.03_16k_d128_k32", 16384, 128, 32, 32, 0.03),
                ("clust0.03_32k_d128_k32", 32768, 128, 32, 32, 0.03),
                ("clust0.03_16k_d128_k64", 16384, 128, 32, 64, 0.03),
                ("clust0.10_16k_d128_k64", 16384, 128, 32, 64, 0.10),
                ("clust0.03_16k_d256_k32", 16384, 256, 32, 32, 0.03),
                ("uniform_8k_d128_k64", 8192, 128, 32, 64, -1.0),
            ):
                if sigma < 0:
                    q = rng.standard_normal((dim,), dtype=np.float32)
                    keys = rng.standard_normal((seq_len, dim), dtype=np.float32)
                else:
                    q, keys = _make_clustered_keys(rng, seq_len, dim, page_size, sigma=sigma)
                n_pages = (seq_len + page_size - 1) // page_size
                ws_bytes = int(self.ws_fn(n_pages))
                dq, dk = _alloc(self.cudart, q), _alloc(self.cudart, keys)
                dc, dcn, dr = DeviceBuf(self.cudart, n_pages * dim * 4), DeviceBuf(self.cudart, n_pages * 4), DeviceBuf(self.cudart, n_pages * 4)
                dws, d_all, d_pr = DeviceBuf(self.cudart, ws_bytes), DeviceBuf(self.cudart, seq_len * 4), DeviceBuf(self.cudart, seq_len * 4)
                d_cnt = DeviceBuf(self.cudart, 4)
                try:
                    self.assertEqual(self.b_fn(seq_len, dim, page_size, dk.ptr, dc.ptr, dcn.ptr, dr.ptr, None), 0)
                    self.assertEqual(self.pr_fn(seq_len, dim, page_size, top_k, dq.ptr, dk.ptr, dc.ptr, dcn.ptr, dr.ptr, dws.ptr, ws_bytes, d_pr.ptr, d_cnt.ptr, None, None), 0)
                    self.cudart.cudaDeviceSynchronize()
                    seed_p = min(n_pages, (top_k + page_size - 1) // page_size)
                    kept = seed_p + int(_read(d_cnt, np.int32, 1)[0])
                    pruned_pct = 100.0 * (1.0 - kept / float(n_pages))
                    f0 = lambda: self.all_fn(seq_len, dim, dq.ptr, dk.ptr, d_all.ptr, None)
                    f1 = lambda: self.pr_fn(seq_len, dim, page_size, top_k, dq.ptr, dk.ptr, dc.ptr, dcn.ptr, dr.ptr, dws.ptr, ws_bytes, d_pr.ptr, None, None, None)
                    (w0m, w0p), (w1m, w1p) = _bench_interleaved(self.cudart, f0, f1, None, warmup=8, iters=40)
                    (c0m, c0p), (c1m, c1p) = _bench_interleaved(self.cudart, f0, f1, flush_buf, warmup=4, iters=20)
                    bytes_all = (seq_len + 1) * dim * 4 + seq_len * 4
                    print(
                        f"WARM {label}: pruned={pruned_pct:.1f}% ({kept}/{n_pages}) "
                        f"full={w0m:.1f}/{w0p:.1f}us prune={w1m:.1f}/{w1p:.1f}us "
                        f"speedup={w0m/w1m:.2f}x eff_bw={bytes_all/(w1m*1e3):.1f}GB/s"
                    )
                    print(
                        f"COLD {label}: pruned={pruned_pct:.1f}% ({kept}/{n_pages}) "
                        f"full={c0m:.1f}/{c0p:.1f}us prune={c1m:.1f}/{c1p:.1f}us "
                        f"speedup={c0m/c1m:.2f}x eff_bw={bytes_all/(c1m*1e3):.1f}GB/s"
                    )
                finally:
                    for b in (dq, dk, dc, dcn, dr, dws, d_all, d_pr, d_cnt):
                        b.close()
        finally:
            flush_buf.close()


if __name__ == "__main__":
    unittest.main()
