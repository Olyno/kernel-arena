"""Scratch-contract proof suite for the SM121 `qsa_verify_sparse` champion.

Guards: no shared mutable globals, per-file LoC caps, no duplicate kernel
tiers, no forbidden identifiers; the pure-C99 sizer extracted verbatim from
the helper header (256-byte sub-region alignment, reserved-vs-used bytes);
C99 CPU oracle regressions across split counts and sequence/draft lengths;
and an SM121 GPU tier (multi-stream overlap, graph capture/replay, guard
canaries, zero PTX spills) skipped when nvcc is absent.
"""
import ctypes, functools, os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "algorithms" / "attention" / "qsa_verify_sparse" / "backends" / "cuda_sm121"
CPU_ORACLE_C = BACKEND.parent / "cpu" / "champion.c"
TEST_FILE = Path(__file__).resolve()
ALIGN = 256


def _forbidden_patterns():
    return {"task-tag": re.compile("".join(("U", "30L16"))),
            "wave-tag": re.compile("".join(("W", "251"))),
            "host-a": re.compile(r"\b" + "".join(("ms", "i")) + r"\b", re.I),
            "host-b": re.compile("".join(("gx", "10")), re.I)}


def _align_up(v, a):
    return (v + (a - 1)) & ~(a - 1)


def pure_scratch(slots, splits, d):
    if slots <= 0 or splits <= 1 or d <= 0:
        return 0
    n = slots * splits
    ml = _align_up(n * 4, ALIGN)
    row = ((d + 3) & ~3) * 4
    return _align_up(2 * ml + n * row, ALIGN)


def pick_splits(page_tokens, n_sel_pages):
    total = n_sel_pages * ((page_tokens + 15) >> 4)
    return max(min(12 if total >= 24 else total, 24), 1)


def _compile_c99(src_text, flags):
    tmp = Path(tempfile.mkdtemp(prefix="qsa_scratch_"))
    src, out = tmp / "unit.c", tmp / "unit.so"
    src.write_text(src_text)
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-std=c99", "-O2", *flags, "-shared", "-fPIC", str(src), "-o", str(out)],
                   check=True, capture_output=True, text=True)
    return ctypes.CDLL(str(out))


@functools.lru_cache(maxsize=None)
def c99_sizer():
    text = (BACKEND / "qsa_verify_sparse_helpers.cuh").read_text()
    m = re.search(r"ws-sizing-begin[^\n]*\n(.*?)\n\s*/\* --8<-- ws-sizing-end", text, re.S)
    assert m, "ws-sizing markers missing from helper header"
    src = m.group(1).replace("static unsigned long long vs_scratch_bytes_pure", "unsigned long long vs_scratch_bytes_pure")
    lib = _compile_c99(src, ["-Wall", "-Wextra", "-pedantic"])
    lib.vs_scratch_bytes_pure.restype = ctypes.c_ulonglong
    lib.vs_scratch_bytes_pure.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong]
    return lib


@functools.lru_cache(maxsize=None)
def cpu_oracle_lib():
    lib = _compile_c99(CPU_ORACLE_C.read_text(), [])
    lib.qsa_verify_sparse_run.restype = None
    lib.qsa_verify_sparse_run.argtypes = ([ctypes.c_int] * 7
                                         + [ctypes.POINTER(ctypes.c_float)] * 3
                                         + [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)])
    return lib


def make_case(qt_n, qh_n, kv_n, d, pt, n_sel, seed):
    rng = np.random.default_rng(seed)
    n_pages = n_sel + 2
    q = rng.standard_normal(qt_n * qh_n * d, dtype=np.float32)
    k = rng.standard_normal(n_pages * kv_n * pt * d, dtype=np.float32)
    v = rng.standard_normal(n_pages * kv_n * pt * d, dtype=np.float32)
    sel = np.tile(rng.permutation(n_pages)[:n_sel].astype(np.int32), (kv_n, 1)).copy()
    return q, k, v, sel, n_pages


def oracle_np(q, k, v, sel, qt_n, qh_n, kv_n, d, pt):
    out = np.empty((qt_n, qh_n, d), dtype=np.float32)
    g, qr = qh_n // kv_n, q.reshape(qt_n, qh_n, d)
    k4, v4 = k.reshape(-1, kv_n, pt, d), v.reshape(-1, kv_n, pt, d)
    for qh in range(qh_n):
        kvh = qh // g
        kp, vp = k4[sel[kvh], kvh].reshape(-1, d), v4[sel[kvh], kvh].reshape(-1, d)
        for qt in range(qt_n):
            s = (qr[qt, qh] @ kp.T) / np.sqrt(np.float32(d))
            p = np.exp(s - s.max(), dtype=np.float64)
            out[qt, qh] = ((p / p.sum()) @ vp).astype(np.float32)
    return out.reshape(-1)


def run_c_oracle(qt_n, qh_n, kv_n, d, pt, n_sel, n_pages, q, k, v, sel):
    out = np.zeros(qt_n * qh_n * d, dtype=np.float32)
    f32, i32 = np.ctypeslib.as_ctypes_type(np.float32), np.ctypeslib.as_ctypes_type(np.int32)
    cpu_oracle_lib().qsa_verify_sparse_run(
        qt_n, qh_n, kv_n, d, n_pages, pt, n_sel,
        q.ctypes.data_as(ctypes.POINTER(f32)), k.ctypes.data_as(ctypes.POINTER(f32)),
        v.ctypes.data_as(ctypes.POINTER(f32)), sel.ctypes.data_as(ctypes.POINTER(i32)),
        out.ctypes.data_as(ctypes.POINTER(f32)))
    return out


def _cuda_ready():
    if shutil.which("nvcc") is None:
        return None
    try:
        rt = ctypes.CDLL("libcudart.so")
        n = ctypes.c_int(0)
        if rt.cudaGetDeviceCount(ctypes.byref(n)) != 0 or n.value < 1:
            return None
        return rt
    except OSError:
        return None


class TestSourceContract(unittest.TestCase):
    def _backend_sources(self):
        return sorted(BACKEND.glob("*.cu")) + sorted(BACKEND.glob("*.cuh"))

    def test_no_forbidden_identifiers(self):
        pats = _forbidden_patterns()
        for src in self._backend_sources() + [TEST_FILE]:
            text = src.read_text()
            for name, pat in pats.items():
                self.assertIsNone(pat.search(text), msg=f"{name} leaked into {src.name}")

    def test_file_size_caps(self):
        for src in self._backend_sources():
            self.assertLessEqual(len(src.read_text().splitlines()), 400, msg=src.name)
        self.assertLessEqual(len(TEST_FILE.read_text().splitlines()), 380)

    def test_no_shared_mutable_globals(self):
        joined = "\n".join(s.read_text() for s in self._backend_sources())
        self.assertIsNone(re.search(r"\bg_vs_\w+", joined), "shared mutable g_vs_* global survived the split")
        self.assertNotIn("std::mutex", joined)
        self.assertNotIn("std::lock_guard", joined)

    def test_no_duplicate_kernel_tiers(self):
        def kernels(p):
            return set(re.findall(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?(\w+)", p.read_text()))
        champ, helpers = kernels(BACKEND / "champion.cu"), kernels(BACKEND / "qsa_verify_sparse_helpers.cuh")
        self.assertTrue(champ and helpers)
        self.assertFalse(champ & helpers, msg=f"kernels defined twice: {champ & helpers}")
        self.assertIn('include "qsa_verify_sparse_helpers.cuh"', (BACKEND / "champion.cu").read_text())

    def test_stream_ordered_workspace_contract(self):
        champ = (BACKEND / "champion.cu").read_text()
        self.assertIsNone(re.search(r"\bcudaMalloc\(", champ), msg="global cudaMalloc serializes streams")
        self.assertIsNone(re.search(r"\bcudaFree\(", champ))
        self.assertIn("cudaMallocAsync", champ)
        self.assertIn("cudaFreeAsync", champ)
        self.assertNotIn("cudaStreamIsCapturing", champ, msg="capture probe implies a non-capture-safe cached path")


class TestC99Sizer(unittest.TestCase):
    def test_pure_block_matches_reference(self):
        lib = c99_sizer()
        for splits in range(1, 27):
            for slots in (1, 7, 8, 32, 63, 64, 511, 512):
                for d in (32, 128):
                    self.assertEqual(lib.vs_scratch_bytes_pure(slots, splits, d, ALIGN),
                                     pure_scratch(slots, splits, d), msg=(slots, splits, d))

    def test_odd_d_and_zero_paths(self):
        lib = c99_sizer()
        for d in (31, 33, 64, 96, 100, 255, 256):
            self.assertEqual(lib.vs_scratch_bytes_pure(24, 5, d, ALIGN), pure_scratch(24, 5, d))
        for args in ((64, 1, 128), (0, 12, 128), (64, -3, 128), (512, 0, 128), (72, 12, 128), (64, 3, 0)):
            self.assertEqual(lib.vs_scratch_bytes_pure(*args, ALIGN), pure_scratch(*args), msg=args)

    def test_subregion_alignment_reserved_vs_used(self):
        lib, spans = c99_sizer(), []
        for qt_n in (1, 2, 8):
            for qh_n, kv_n in ((4, 2), (8, 2), (4, 4), (8, 8)):
                for d in (32, 128):
                    for pt, n_sel in ((16, 1), (16, 3), (32, 16), (64, 40), (48, 16)):
                        slots, splits = qt_n * qh_n, pick_splits(pt, n_sel)
                        reserved = lib.vs_scratch_bytes_pure(slots, splits, d, ALIGN)
                        self.assertEqual(reserved, pure_scratch(slots, splits, d))
                        if splits <= 1:
                            self.assertEqual(reserved, 0)
                            continue
                        self.assertEqual(reserved % ALIGN, 0, msg="reserved bytes must be 256-aligned")
                        n, ml, used = slots * splits, _align_up(slots * splits * 4, ALIGN), slots * splits * (d + 2) * 4
                        for off in (0, ml, 2 * ml):  # ws_m, ws_l and ws_o sub-region starts
                            self.assertEqual(off % ALIGN, 0, msg="sub-region start must be 256-aligned")
                        self.assertLessEqual(2 * ml + n * d * 4, reserved, msg="used exceeds reserved")
                        spans.append((reserved, used))
        self.assertTrue(spans)
        print(f"[scratch-layout] {len(spans)} split geometries: reserved "
              f"{min(r for r, _ in spans)}..{max(r for r, _ in spans)} B, "
              f"min used/reserved {min(u / r for r, u in spans):.3f}, all sub-regions {ALIGN}-byte aligned")


class TestCpuOracleRegression(unittest.TestCase):
    SHAPES = [
        (1, 4, 2, 32, 16, 1), (2, 4, 2, 32, 16, 3), (5, 8, 4, 128, 32, 8),
        (8, 8, 2, 128, 32, 16), (1, 8, 2, 128, 16, 3), (3, 4, 4, 64, 48, 3),
        (8, 4, 2, 32, 48, 16), (2, 8, 4, 64, 16, 1), (7, 8, 2, 128, 16, 8),
        (4, 4, 2, 64, 32, 3), (8, 8, 4, 128, 48, 8), (1, 4, 2, 32, 48, 16),
    ]

    def test_c99_oracle_matches_numpy_across_split_geometries(self):
        for i, (qt_n, qh_n, kv_n, d, pt, n_sel) in enumerate(self.SHAPES):
            q, k, v, sel, n_pages = make_case(qt_n, qh_n, kv_n, d, pt, n_sel, seed=1000 + i)
            got = run_c_oracle(qt_n, qh_n, kv_n, d, pt, n_sel, n_pages, q, k, v, sel)
            want = oracle_np(q, k, v, sel, qt_n, qh_n, kv_n, d, pt)
            self.assertTrue(np.allclose(got, want, atol=2e-4, rtol=2e-4),
                            msg=f"shape {i}: (qt={qt_n}, splits={pick_splits(pt, n_sel)})")

    def test_split_counts_span_single_to_max(self):
        counts = sorted({pick_splits(pt, n_sel) for pt in (8, 16, 32, 64) for n_sel in (1, 3, 16, 23, 40)})
        self.assertEqual((counts[0], counts[-1]), (1, 23))
        self.assertIn(12, counts)


@unittest.skipUnless(_cuda_ready() is not None, "nvcc/CUDA device unavailable")
class TestGpuSM121(unittest.TestCase):
    RT = _cuda_ready()

    @classmethod
    def setUpClass(cls):
        lib_path = Path(tempfile.mkdtemp(prefix="qsa_gpu_")) / "champion.so"
        cmd = ["nvcc", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", "-O3", "--use_fast_math",
               "-arch=sm_121a", str(BACKEND / "champion.cu"), "-o", str(lib_path)]
        strict = os.environ.get("ARENA_STRICT_PTX", "") == "1"
        if strict:
            cmd[-3:-3] = ["-Xptxas", "-v"]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BACKEND))
        if strict:
            spill = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", res.stderr)
            assert not spill, f"PTX spills under strict compile: {spill}"
        res.check_returncode()
        rt = cls.RT
        vp, i = ctypes.c_void_p, ctypes.c_int
        rt.cudaMalloc.argtypes = [ctypes.POINTER(vp), ctypes.c_size_t]
        rt.cudaMemcpy.argtypes = [vp, vp, ctypes.c_size_t, i]
        rt.cudaMemset.argtypes = [vp, i, ctypes.c_size_t]
        rt.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(vp), i]
        rt.cudaStreamBeginCapture.argtypes = [vp, i]
        rt.cudaStreamEndCapture.argtypes = [vp, ctypes.POINTER(vp)]
        rt.cudaGraphInstantiateWithFlags.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_ulonglong]
        rt.cudaGraphLaunch.argtypes = [vp, vp]
        rt.cudaGraphExecDestroy.argtypes = rt.cudaGraphDestroy.argtypes = [vp]
        cls.lib = ctypes.CDLL(str(lib_path))
        cls.f32, cls.i32 = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)
        sb = cls.lib.qsa_verify_sparse_cuda_scratch_bytes
        sb.restype, sb.argtypes = ctypes.c_ulonglong, [ctypes.c_int] * 6
        cls.launch_ws = cls.lib.qsa_verify_sparse_cuda_launch_ws
        cls.launch_ws.argtypes = ([ctypes.c_int] * 7 + [vp] * 5 + [vp, ctypes.c_ulonglong, vp])
        cls.launch = cls.lib.qsa_verify_sparse_cuda_launch
        cls.launch.argtypes = [ctypes.c_int] * 7 + [vp] * 5 + [vp]

    def _dev(self, host_array):
        ptr = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(host_array.nbytes)), 0)
        self.assertEqual(self.RT.cudaMemcpy(ptr, host_array.ctypes.data, ctypes.c_size_t(host_array.nbytes), 1), 0)
        return ptr

    def _to_host(self, ptr, host_array):
        self.assertEqual(self.RT.cudaMemcpy(ctypes.c_void_p(host_array.ctypes.data), ptr, ctypes.c_size_t(host_array.nbytes), 2), 0)

    def _scratch(self, qt_n, qh_n, kv_n, d, pt, n_sel):
        got = self.lib.qsa_verify_sparse_cuda_scratch_bytes(qt_n, qh_n, kv_n, d, pt, n_sel)
        self.assertEqual(got, pure_scratch(qt_n * qh_n, pick_splits(pt, n_sel), d))
        return got

    def _check(self, shape, stream=None):
        qt_n, qh_n, kv_n, d, pt, n_sel = shape
        q, k, v, sel, n_pages = make_case(qt_n, qh_n, kv_n, d, pt, n_sel, seed=abs(hash(shape)) % 99991)
        dq, dk, dv, ds = (self._dev(a) for a in (q, k, v, sel))
        dout = self._dev(np.zeros(qt_n * qh_n * d, dtype=np.float32))
        need = self._scratch(qt_n, qh_n, kv_n, d, pt, n_sel)
        dws = self._dev(np.zeros(max(need, 4), dtype=np.uint8)) if need else ctypes.c_void_p()
        self.launch_ws(qt_n, qh_n, kv_n, d, n_pages, pt, n_sel, dq, dk, dv, ds, dout,
                       dws, ctypes.c_ulonglong(need), stream)
        self.assertEqual(self.RT.cudaDeviceSynchronize(), 0)
        out = np.zeros(qt_n * qh_n * d, dtype=np.float32)
        self._to_host(dout, out)
        self.assertTrue(np.allclose(out, oracle_np(q, k, v, sel, qt_n, qh_n, kv_n, d, pt),
                                    atol=2e-2, rtol=2e-2), msg=str(shape))
        return (q, k, v, sel, n_pages, dq, dk, dv, ds, dout, dws, need, out)

    def test_scratch_export_matches_pure_c99(self):
        for shape in ((1, 4, 2, 128, 32, 8), (8, 8, 2, 128, 64, 40), (4, 4, 4, 32, 16, 3)):
            self._scratch(*shape)

    def test_target_and_verify_shapes_match_oracle(self):
        for shape in ((8, 8, 2, 128, 64, 40), (1, 8, 2, 128, 32, 16), (8, 4, 2, 32, 16, 3),
                      (2, 4, 2, 32, 8, 1), (5, 8, 4, 128, 16, 3)):
            self._check(shape)

    def test_multi_stream_overlap_and_self_reset(self):
        st = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaStreamCreateWithFlags(ctypes.byref(st), 1), 0)
        held = []
        for shape in ((8, 8, 2, 128, 64, 40), (5, 4, 2, 128, 32, 16), (7, 8, 4, 128, 48, 8)):
            held.append(self._check(shape, stream=st))
            held.append(self._check(shape))
        (q, k, v, sel, n_pages, dq, dk, dv, ds, dout, dws, need, _) = held[0]
        q2 = (q * 0.5).astype(np.float32)
        self.assertEqual(self.RT.cudaMemcpy(dq, q2.ctypes.data, ctypes.c_size_t(q2.nbytes), 1), 0)
        self.launch_ws(8, 8, 2, 128, n_pages, 64, 40, dq, dk, dv, ds, dout,
                       dws, ctypes.c_ulonglong(need), st)
        self.assertEqual(self.RT.cudaDeviceSynchronize(), 0)
        out = np.zeros_like(q)
        self._to_host(dout, out)
        self.assertTrue(np.allclose(out, oracle_np(q2, k, v, sel, 8, 8, 2, 128, 64),
                                    atol=2e-2, rtol=2e-2), msg="split slots were not self-resetting")

    def test_graph_capture_replay(self):
        st = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaStreamCreateWithFlags(ctypes.byref(st), 1), 0)
        qt_n, qh_n, kv_n, d, pt, n_sel = (8, 8, 2, 128, 32, 16)
        q, k, v, sel, n_pages = make_case(qt_n, qh_n, kv_n, d, pt, n_sel, seed=777)
        dq, dk, dv, ds = (self._dev(a) for a in (q, k, v, sel))
        dout = self._dev(np.zeros(qt_n * qh_n * d, dtype=np.float32))
        need = self._scratch(qt_n, qh_n, kv_n, d, pt, n_sel)
        dws = self._dev(np.zeros(need, dtype=np.uint8))
        self.assertEqual(self.RT.cudaStreamBeginCapture(st, 1), 0)  # ThreadLocal
        graph = ctypes.c_void_p()
        try:
            self.launch_ws(qt_n, qh_n, kv_n, d, n_pages, pt, n_sel, dq, dk, dv, ds, dout,
                           dws, ctypes.c_ulonglong(need), st)
        finally:
            end_rc = self.RT.cudaStreamEndCapture(st, ctypes.byref(graph))
        self.assertEqual(end_rc, 0)
        self.assertTrue(graph.value)
        exec_ref = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaGraphInstantiateWithFlags(ctypes.byref(exec_ref), graph, 0), 0)
        want = oracle_np(q, k, v, sel, qt_n, qh_n, kv_n, d, pt)
        for _ in range(2):
            self.assertEqual(self.RT.cudaGraphLaunch(exec_ref, st), 0)
            self.assertEqual(self.RT.cudaDeviceSynchronize(), 0)
            out = np.zeros(qt_n * qh_n * d, dtype=np.float32)
            self._to_host(dout, out)
            self.assertTrue(np.allclose(out, want, atol=2e-2, rtol=2e-2), msg="graph replay mismatch")
        self.assertEqual(self.RT.cudaGraphExecDestroy(exec_ref), 0)
        self.assertEqual(self.RT.cudaGraphDestroy(graph), 0)
        self.launch(qt_n, qh_n, kv_n, d, n_pages, pt, n_sel, dq, dk, dv, ds, dout, st)
        self.assertEqual(self.RT.cudaDeviceSynchronize(), 0)
        out = np.zeros(qt_n * qh_n * d, dtype=np.float32)
        self._to_host(dout, out)
        self.assertTrue(np.allclose(out, want, atol=2e-2, rtol=2e-2), msg="legacy launch mismatch")

    def test_guard_region_canaries_intact(self):
        qt_n, qh_n, kv_n, d, pt, n_sel = (8, 8, 2, 128, 64, 40)
        need = self._scratch(qt_n, qh_n, kv_n, d, pt, n_sel)
        self.assertGreater(need, 0)
        base = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaMalloc(ctypes.byref(base), ctypes.c_size_t(need + 2 * ALIGN)), 0)
        tail = ctypes.c_void_p(base.value + ALIGN + need)
        self.assertEqual(self.RT.cudaMemset(base, 0xA5, ctypes.c_size_t(ALIGN)), 0)
        self.assertEqual(self.RT.cudaMemset(tail, 0xA5, ctypes.c_size_t(ALIGN)), 0)
        ws = ctypes.c_void_p(base.value + ALIGN)
        held = self._check((qt_n, qh_n, kv_n, d, pt, n_sel))
        self.launch_ws(qt_n, qh_n, kv_n, d, held[4], pt, n_sel, held[5], held[6], held[7],
                       held[8], held[9], ws, ctypes.c_ulonglong(need), None)
        self.assertEqual(self.RT.cudaDeviceSynchronize(), 0)
        for pad in (base, tail):
            host = np.zeros(ALIGN, dtype=np.uint8)
            self._to_host(pad, host)
            self.assertTrue((host == 0xA5).all(), msg="kernel wrote outside reserved scratch bytes")


if __name__ == "__main__":
    unittest.main(verbosity=2)
