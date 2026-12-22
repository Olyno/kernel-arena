"""Scratch-contract proof suite for the SM121 `qsa_decode` champion: source guards (no
g_dec_* globals, LoC caps, ABI surface), the verbatim pure-C99 sizer (256-byte sub-regions,
reserved-vs-used), C99 oracle regressions over split counts 1/8/12, and an SM121 GPU tier
(bitwise overlap/replay parity, guard canaries, refusal, zero spills) w/o nvcc/SM121 skip."""
import ctypes, functools, itertools, os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "algorithms" / "attention" / "qsa_decode" / "backends" / "cuda_sm121"
CPU_ORACLE_C = BACKEND.parent / "cpu" / "champion.c"
TEST_FILE = Path(__file__).resolve()
ALIGN = 256


def _forbidden_patterns():
    return {"task-tag": re.compile("".join(("U", "30L15"))), "host-a": re.compile(r"\b" + "".join(("ms", "i")) + r"\b", re.I),
            "host-b": re.compile("".join(("gx", "10")), re.I)}


def _align_up(v, a):
    return (v + (a - 1)) & ~(a - 1)


def pick_splits(seq_len):
    if seq_len >= 1024:
        return max(min(12, (seq_len + 15) >> 4), 1)
    return 8 if seq_len >= 256 else 1


def pure_scratch(slots, splits, d, kv_rows):
    if slots <= 0 or splits <= 1 or d <= 0 or kv_rows <= 0:
        return 0
    n = slots * splits
    ml = _align_up(n * 4, ALIGN)
    return _align_up(2 * ml + n * ((d + 3) & ~3) * 4, ALIGN) + _align_up(kv_rows * 4, ALIGN)


def _compile_c99(src_text, flags):
    tmp = Path(tempfile.mkdtemp(prefix="qd_scratch_"))
    src, out = tmp / "unit.c", tmp / "unit.so"
    src.write_text(src_text)
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-std=c99", "-O2", *flags, "-shared", "-fPIC", str(src), "-o", str(out), "-lm"],
                   check=True, capture_output=True, text=True)
    return ctypes.CDLL(str(out))


@functools.lru_cache(maxsize=None)
def c99_sizer():
    text = (BACKEND / "qsa_decode_helpers.cuh").read_text()
    m = re.search(r"ws-sizing-begin[^\n]*\n(.*?)\n\s*/\* --8<-- ws-sizing-end", text, re.S)
    assert m, "ws-sizing markers missing from helper header"
    src = m.group(1).replace("static unsigned long long qd_scratch_bytes_pure", "unsigned long long qd_scratch_bytes_pure")
    lib = _compile_c99(src, ["-Wall", "-Wextra", "-pedantic"])
    lib.qd_scratch_bytes_pure.restype = ctypes.c_ulonglong
    lib.qd_scratch_bytes_pure.argtypes = [ctypes.c_int] * 4 + [ctypes.c_ulonglong]
    return lib


@functools.lru_cache(maxsize=None)
def cpu_oracle_lib():
    lib = _compile_c99(CPU_ORACLE_C.read_text(), [])
    f32, i8 = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8)
    lib.qsa_decode_run.restype = None
    lib.qsa_decode_run.argtypes = [ctypes.c_int] * 5 + [f32, i8, i8, f32, f32, f32]
    return lib


def make_case(b, qh_n, kv_n, d, seq, seed):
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
    for bi, qh in itertools.product(range(b), range(qh_n)):
        kvh = qh // (qh_n // kv_n)
        s = (q4[bi, qh] @ k4[bi, kvh].T.astype(np.float32)) * ks4[bi, kvh] / np.sqrt(np.float32(d))
        p = np.exp(s - s.max(), dtype=np.float64)
        out[bi, qh] = (p / p.sum()).astype(np.float32) @ (v4[bi, kvh].astype(np.float32) * vs4[bi, kvh][:, None])
    return out.reshape(-1)


def run_c_oracle(q, k, v, ks, vs, b, qh_n, kv_n, d, seq):
    out = np.zeros(b * qh_n * d, dtype=np.float32)
    f32, i8 = np.ctypeslib.as_ctypes_type(np.float32), np.ctypeslib.as_ctypes_type(np.int8)
    cpu_oracle_lib().qsa_decode_run(b, qh_n, kv_n, d, seq, q.ctypes.data_as(ctypes.POINTER(f32)),
                                    k.ctypes.data_as(ctypes.POINTER(i8)), v.ctypes.data_as(ctypes.POINTER(i8)),
                                    ks.ctypes.data_as(ctypes.POINTER(f32)), vs.ctypes.data_as(ctypes.POINTER(f32)),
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
        caps = (ctypes.c_int(0), ctypes.c_int(0))
        if any(rt.cudaDeviceGetAttribute(ctypes.byref(c), a, 0) != 0 for c, a in zip(caps, (75, 76))):
            return None
        return rt if (caps[0].value, caps[1].value) == (12, 1) else None
    except OSError:
        return None


class TestSourceContract(unittest.TestCase):
    def _backend_sources(self):
        return sorted(BACKEND.glob("*.cu")) + sorted(BACKEND.glob("*.cuh"))

    def test_no_forbidden_identifiers(self):
        pats = _forbidden_patterns()
        for src in self._backend_sources() + [TEST_FILE]:
            for name, pat in pats.items():
                self.assertIsNone(pat.search(src.read_text()), msg=f"{name} leaked into {src.name}")

    def test_file_size_caps(self):
        for src in self._backend_sources():
            self.assertLessEqual(len(src.read_text().splitlines()), 400, msg=src.name)
        self.assertLessEqual(len(TEST_FILE.read_text().splitlines()), 380)

    def test_no_shared_mutable_globals(self):
        joined = "\n".join(s.read_text() for s in self._backend_sources())
        self.assertIsNone(re.search(r"\bg_dec_\w+", joined), "shared mutable g_dec_* global survived the split")
        self.assertFalse("std::mutex" in joined or "std::lock_guard" in joined)

    def test_no_duplicate_kernel_tiers(self):
        def kernels(p):
            return set(re.findall(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?(\w+)", p.read_text()))
        champ, helpers = kernels(BACKEND / "champion.cu"), kernels(BACKEND / "qsa_decode_helpers.cuh")
        self.assertTrue(champ and helpers)
        self.assertFalse(champ & helpers, msg=f"kernels defined twice: {champ & helpers}")
        self.assertIn('include "qsa_decode_helpers.cuh"', (BACKEND / "champion.cu").read_text())

    def test_stream_ordered_workspace_contract(self):
        champ = (BACKEND / "champion.cu").read_text()
        self.assertIsNone(re.search(r"\bcudaMalloc\(", champ), msg="global cudaMalloc serializes streams")
        self.assertIsNone(re.search(r"\bcudaFree\(", champ), msg="global cudaFree serializes streams")
        self.assertTrue("cudaMallocAsync" in champ and "cudaFreeAsync" in champ)
        self.assertIn("cudaMemsetAsync", champ, msg="completion-counter reset missing")
        self.assertNotIn("cudaStreamIsCapturing", champ, msg="capture probe implies a non-capture-safe cached path")

    def test_exported_abi_surface(self):
        champ = (BACKEND / "champion.cu").read_text()
        self.assertEqual(champ.count('extern "C" void qsa_decode_cuda_launch('), 1, msg="existing ABI moved")
        self.assertTrue('extern "C" void qsa_decode_cuda_launch_ws(' in champ
                        and 'extern "C" unsigned long long qsa_decode_cuda_scratch_bytes(' in champ)


class TestC99Sizer(unittest.TestCase):
    def test_pure_block_matches_reference(self):
        lib = c99_sizer()
        for slots, splits, d, kv in itertools.product((1, 7, 8, 32, 127, 128), (1, 2, 8, 12, 13, 31, 32),
                                                      (32, 128), (1, 8)):
            self.assertEqual(lib.qd_scratch_bytes_pure(slots, splits, d, kv, ALIGN), pure_scratch(slots, splits, d, kv),
                             msg=(slots, splits, d, kv))
        for d in (31, 33, 96, 127, 255):
            self.assertEqual(lib.qd_scratch_bytes_pure(24, 5, d, 3, ALIGN), pure_scratch(24, 5, d, 3), msg=d)
        for args in ((64, 1, 128, 4), (0, 12, 128, 4), (64, -3, 128, 4), (64, 12, 128, 0), (64, 12, 0, 4)):
            self.assertEqual(lib.qd_scratch_bytes_pure(*args, ALIGN), pure_scratch(*args), msg=args)

    def test_subregion_alignment_reserved_vs_used(self):
        lib, spans = c99_sizer(), []
        for b, qh_n, kv_n in ((1, 8, 2), (1, 32, 4), (2, 8, 2), (1, 4, 4)):
            for d in (32, 128):
                for seq in (256, 257, 1024, 1900, 4096):
                    slots, splits, kv_rows = b * qh_n, pick_splits(seq), b * kv_n
                    reserved = lib.qd_scratch_bytes_pure(slots, splits, d, kv_rows, ALIGN)
                    self.assertEqual(reserved, pure_scratch(slots, splits, d, kv_rows))
                    if splits <= 1:
                        self.assertEqual(reserved, 0)
                        continue
                    self.assertEqual(reserved % ALIGN, 0, msg="reserved bytes must be 256-aligned")
                    n, ml, row = slots * splits, _align_up(slots * splits * 4, ALIGN), (d + 3) & ~3
                    for off in (0, ml, 2 * ml, _align_up(2 * ml + n * row * 4, ALIGN)):  # ws_m/l/o/done starts
                        self.assertEqual(off % ALIGN, 0, msg="sub-region start must be 256-aligned")
                    used = 2 * n * 4 + n * d * 4 + kv_rows * 4
                    self.assertLessEqual(used, reserved, msg="used exceeds reserved")
                    spans.append((reserved, used))
        self.assertTrue(spans)
        print(f"[scratch-layout] {len(spans)} split geometries: reserved {min(r for r, _ in spans)}.."
              f"{max(r for r, _ in spans)} B, min used/reserved {min(u / r for r, u in spans):.3f}, "
              f"all sub-regions {ALIGN}-byte aligned")

    def test_split_counts_span_contract_ladder(self):
        self.assertEqual(sorted({pick_splits(s) for s in (1, 64, 255, 256, 257, 1023, 1024, 1027, 4096)}), [1, 8, 12])


class TestCpuOracleRegression(unittest.TestCase):
    SHAPES = [
        (1, 8, 1, 32, 63), (2, 4, 1, 128, 37), (1, 8, 1, 128, 257), (1, 4, 1, 128, 1024), (2, 8, 2, 128, 1039),
        (1, 8, 1, 32, 1900), (1, 8, 2, 32, 511), (2, 4, 2, 32, 256), (1, 8, 1, 32, 1027), (2, 4, 1, 128, 1),
    ]

    def test_c99_oracle_matches_numpy_across_split_geometries(self):
        for i, (b, qh_n, kv_n, d, seq) in enumerate(self.SHAPES):
            q, k, v, ks, vs = make_case(b, qh_n, kv_n, d, seq, seed=1000 + i)
            got = run_c_oracle(q, k, v, ks, vs, b, qh_n, kv_n, d, seq)
            self.assertTrue(np.allclose(got, oracle_np(q, k, v, ks, vs, b, qh_n, kv_n, d, seq), atol=2e-4, rtol=2e-3),
                            msg=f"shape {i}: (b={b}, seq={seq}, splits={pick_splits(seq)})")


@unittest.skipUnless(_cuda_ready() is not None, "nvcc / SM121 device not available on this host")
class TestGpuSM121(unittest.TestCase):
    RT = _cuda_ready()

    @classmethod
    def setUpClass(cls):
        lib_path = Path(tempfile.mkdtemp(prefix="qd_gpu_")) / "champion.so"
        cmd = ["nvcc", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", "-O3",
               "--use_fast_math", "-arch=sm_121a", str(BACKEND / "champion.cu"), "-o", str(lib_path)]
        if os.environ.get("ARENA_STRICT_PTX", "") == "1":
            cmd[-3:-3] = ["-Xptxas", "-v"]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BACKEND))
        if os.environ.get("ARENA_STRICT_PTX", "") == "1":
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
        sb = cls.lib.qsa_decode_cuda_scratch_bytes
        sb.restype, sb.argtypes = ctypes.c_ulonglong, [ctypes.c_int] * 5
        cls.launch_ws = cls.lib.qsa_decode_cuda_launch_ws
        cls.launch_ws.argtypes = [ctypes.c_int] * 5 + [vp] * 6 + [vp, ctypes.c_ulonglong, vp]
        cls.launch = cls.lib.qsa_decode_cuda_launch
        cls.launch.argtypes = [ctypes.c_int] * 5 + [vp] * 6 + [vp]

    def _dev(self, host_array):
        ptr = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(host_array.nbytes)), 0)
        self.assertEqual(self.RT.cudaMemcpy(ptr, host_array.ctypes.data, ctypes.c_size_t(host_array.nbytes), 1), 0)
        return ptr

    def _to_host(self, ptr, host_array):
        self.assertEqual(self.RT.cudaMemcpy(ctypes.c_void_p(host_array.ctypes.data), ptr, ctypes.c_size_t(host_array.nbytes), 2), 0)

    def _scratch(self, shape):
        b, qh_n, kv_n, d, seq = shape
        got = self.lib.qsa_decode_cuda_scratch_bytes(b, qh_n, kv_n, d, seq)
        self.assertEqual(got, pure_scratch(b * qh_n, pick_splits(seq), d, b * kv_n), msg=str(shape))
        return got

    def _held(self, shape, seed=99991):
        b, qh_n, kv_n, d, seq = shape
        q, k, v, ks, vs = make_case(b, qh_n, kv_n, d, seq, seed=seed)
        dq, dk, dv, dks, dvs = (self._dev(a) for a in (q, k, v, ks, vs))
        dout = self._dev(np.zeros(b * qh_n * d, dtype=np.float32))
        need = self._scratch(shape)
        dws = self._dev(np.zeros(max(need, 4), dtype=np.uint8)) if need else ctypes.c_void_p()
        return (q, k, v, ks, vs, dq, dk, dv, dks, dvs, dout, dws, need)

    def _q_ws(self, held, shape, stream=None):
        self.launch_ws(*shape, *held[5:11], held[11], ctypes.c_ulonglong(held[12]), stream)

    def _sync(self):
        self.assertEqual(self.RT.cudaDeviceSynchronize(), 0)

    def _out_bits(self, held, shape):
        out = np.zeros(shape[0] * shape[1] * shape[3], dtype=np.float32)
        self._to_host(held[10], out)
        return out

    def _isolated(self, shape, seed=99991):
        held = self._held(shape, seed=seed)
        self._q_ws(held, shape)
        self._sync()
        return held, self._out_bits(held, shape)

    def test_split_counts_1_8_12_bitwise_self_reproducing(self):
        for shape in ((1, 8, 1, 128, 257), (1, 32, 4, 128, 4096), (1, 8, 2, 32, 1900), (1, 4, 2, 128, 64)):
            held, first = self._isolated(shape, seed=abs(hash(shape)) % 99991)
            self._q_ws(held, shape)
            self._sync()
            self.assertTrue(np.array_equal(first.view(np.uint32), self._out_bits(held, shape).view(np.uint32)),
                            msg=f"split state was not self-resetting: {shape}")
            self.assertTrue(np.allclose(first, oracle_np(*held[:5], *shape), atol=2e-2, rtol=2e-2), msg=str(shape))

    def test_multi_stream_overlap_matches_isolated_bits(self):
        shapes = ((1, 32, 4, 128, 4096), (1, 8, 1, 128, 257), (2, 8, 2, 32, 511), (1, 4, 2, 128, 64))
        refs, held = [], []
        for shape in shapes:
            h, bits = self._isolated(shape, seed=abs(hash(shape)) % 99991)
            self.assertTrue(np.allclose(bits, oracle_np(*h[:5], *shape), atol=2e-2, rtol=2e-2), msg=str(shape))
            refs.append(bits); held.append(h)
        st = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaStreamCreateWithFlags(ctypes.byref(st), 1), 0)
        for i, shape in enumerate(shapes):  # side-stream queue, no syncs in between...
            self._q_ws(held[i], shape, stream=st)
        held2 = [self._held(s, seed=abs(hash(s)) % 99991) for s in shapes]
        for i, shape in enumerate(shapes):  # ...concurrent with this null-stream queue
            self.launch(*shape, *held2[i][5:11], None)
        self._sync()
        for i, shape in enumerate(shapes):
            for tag, h in (("side-stream", held[i]), ("null-stream", held2[i])):
                got = self._out_bits(h, shape)
                self.assertTrue(np.array_equal(got.view(np.uint32), refs[i].view(np.uint32)),
                                msg=f"{tag} overlap corrupted isolated bits: {shape}")

    def _capture_replay(self, call, held, shape, ref_bits, replays=3):
        st = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaStreamCreateWithFlags(ctypes.byref(st), 1), 0)
        self.assertEqual(self.RT.cudaStreamBeginCapture(st, 1), 0)  # ThreadLocal
        graph = ctypes.c_void_p()
        try:
            call(st)
        finally:
            end_rc = self.RT.cudaStreamEndCapture(st, ctypes.byref(graph))
        self.assertEqual(end_rc, 0)
        exec_ref = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaGraphInstantiateWithFlags(ctypes.byref(exec_ref), graph, 0), 0)
        for _ in range(replays):
            self.assertEqual(self.RT.cudaGraphLaunch(exec_ref, st), 0)
            self._sync()
            self.assertTrue(np.array_equal(self._out_bits(held, shape).view(np.uint32), ref_bits.view(np.uint32)),
                            msg="graph replay mismatch")
        self.assertEqual(self.RT.cudaGraphExecDestroy(exec_ref), 0)
        self.assertEqual(self.RT.cudaGraphDestroy(graph), 0)

    def test_graph_capture_replay_repeatedly_bitwise(self):
        shape = (1, 32, 4, 128, 4096)
        held, ref = self._isolated(shape, seed=777)
        self.assertTrue(np.allclose(ref, oracle_np(*held[:5], *shape), atol=2e-2, rtol=2e-2))
        self._capture_replay(lambda s: self._q_ws(held, shape, stream=s), held, shape, ref, replays=4)
        plain = self._held(shape, seed=777)
        self._capture_replay(lambda s: self.launch(*shape, *plain[5:11], s), plain, shape, ref, replays=4)

    def test_guard_region_canaries_and_contract_refusal(self):
        shape = (1, 32, 4, 128, 4096)
        b, qh_n, kv_n, d, seq = shape
        need = self._scratch(shape)
        self.assertGreater(need, 0)
        held, ref = self._isolated(shape, seed=4242)
        base = ctypes.c_void_p()
        self.assertEqual(self.RT.cudaMalloc(ctypes.byref(base), ctypes.c_size_t(need + 2 * ALIGN)), 0)
        pads = (base, ctypes.c_void_p(base.value + ALIGN + need))
        for pad in pads:
            self.assertEqual(self.RT.cudaMemset(pad, 0xA5, ctypes.c_size_t(ALIGN)), 0)
        ws = ctypes.c_void_p(base.value + ALIGN)  # 0xA5 garbage: the launcher must reset done counters itself
        self.launch_ws(*shape, *held[5:11], ws, ctypes.c_ulonglong(need), None)
        self._sync()
        self.assertTrue(np.array_equal(self._out_bits(held, shape).view(np.uint32), ref.view(np.uint32)),
                        msg="dirty caller memory broke the workspace reset")
        for pad in pads:
            host = np.zeros(ALIGN, dtype=np.uint8)
            self._to_host(pad, host)
            self.assertTrue((host == 0xA5).all(), msg="kernel wrote outside reserved scratch bytes")
        self.assertEqual(self.RT.cudaMemset(held[10], 0xAB, ctypes.c_size_t(b * qh_n * d * 4)), 0)
        for bad_ws, bad_len in ((None, need), (ctypes.c_void_p(base.value + ALIGN), need - 8),
                                (ctypes.c_void_p(base.value + 7), need)):
            self.launch_ws(*shape, *held[5:11], bad_ws, ctypes.c_ulonglong(bad_len), None)
        self._sync()
        host = np.zeros(b * qh_n * d * 4, dtype=np.uint8)
        self._to_host(held[10], host)
        self.assertTrue((host == 0xAB).all(), msg="unsatisfied contract must launch nothing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
