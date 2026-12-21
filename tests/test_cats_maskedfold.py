"""Host parity harness for `gemm/cats_maskedfold` (CATS+MaskedFold + TEAL gate-first gating)."""
from __future__ import annotations

import ctypes, json, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "cats_maskedfold"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
TOL = SPEC["tolerances"]
_F32 = np.float32
_FP32P = ctypes.POINTER(ctypes.c_float)
_INT8P = ctypes.POINTER(ctypes.c_int8)


def _gcc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.expf.argtypes = [ctypes.c_float]
_LIBM.expf.restype = ctypes.c_float


def _expf32(g: _F32) -> _F32:
    return _F32(_LIBM.expf(ctypes.c_float(float(g))))


def _silu32(g: _F32) -> _F32:
    return _F32(g / (_F32(1.0) + _expf32(-g)))


def _dot_i8f(q_row, v_row, n: int) -> _F32:
    acc = _F32(0.0)
    for i in range(n):
        acc = acc + q_row[i] * v_row[i]
    return acc
def _fold_mask(gates: np.ndarray, inter: int, fold_tile: int, thr: _F32) -> list[bool]:
    return [bool(max((_F32(abs(gates[b + i])) for i in range(min(fold_tile, inter - b))), default=_F32(0.0)) <= thr)
            for b in range(0, inter, fold_tile)]


def _mirror_oracle(tokens, hidden, inter, fold_tile, thr, x, w_gate, s_gate, w_up, s_up,
                   w_down, s_down, static_bias):
    thr = _F32(thr)
    out = np.zeros((tokens, hidden), dtype=np.float32)
    closed_all: list[list[bool]] = []
    for t in range(tokens):
        g = np.zeros(inter, dtype=np.float32)
        for j in range(inter):
            g[j] = _dot_i8f(w_gate[j], x[t], hidden) * s_gate[j]
        closed = _fold_mask(g, inter, fold_tile, thr)
        closed_all.append(closed)
        h = g.copy()
        for j in range(inter):
            if closed[j // fold_tile]:
                continue
            u = _dot_i8f(w_up[j], x[t], hidden) * s_up[j]
            h[j] = _silu32(g[j]) * u
        for hh in range(hidden):
            total = _F32(0.0)
            for tile in range(len(closed)):
                base = tile * fold_tile
                span = min(fold_tile, inter - base)
                if closed[tile]:
                    total = total + static_bias[tile][hh]
                    continue
                for i in range(span):
                    j = base + i
                    total = total + (s_down[j] * _F32(w_down[hh][j])) * h[j]
            out[t][hh] = total
    return out, closed_all


def _dense_reference(tokens, hidden, inter, x, w_gate, s_gate, w_up, s_up, w_down, s_down):
    out = np.zeros((tokens, hidden), dtype=np.float32)
    for t in range(tokens):
        h = np.zeros(inter, dtype=np.float32)
        for j in range(inter):
            g = _dot_i8f(w_gate[j], x[t], hidden) * s_gate[j]
            u = _dot_i8f(w_up[j], x[t], hidden) * s_up[j]
            h[j] = _silu32(g) * u
        for hh in range(hidden):
            total = _F32(0.0)
            for j in range(inter):
                total = total + (s_down[j] * _F32(w_down[hh][j])) * h[j]
            out[t][hh] = total
    return out


def _make_case(rng, tokens: int, hidden: int, inter: int, scale: float = 0.02):
    x = rng.uniform(-1.0, 1.0, size=(tokens, hidden)).astype(np.float32)
    w_gate = rng.integers(-127, 127, size=(inter, hidden), dtype=np.int8)
    w_up = rng.integers(-127, 127, size=(inter, hidden), dtype=np.int8)
    w_down = rng.integers(-127, 127, size=(hidden, inter), dtype=np.int8)
    s_gate = rng.uniform(0.5 * scale, 1.5 * scale, size=inter).astype(np.float32)
    s_up = rng.uniform(0.5 * scale, 1.5 * scale, size=inter).astype(np.float32)
    s_down = rng.uniform(0.5 * scale, 1.5 * scale, size=inter).astype(np.float32)
    return x, w_gate, s_gate, w_up, s_up, w_down, s_down


class CatsMaskedfoldOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "champion_oracle.so"
        build = subprocess.run(
            [_gcc(), "-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fpic", str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True,
        )
        assert build.returncode == 0, f"oracle build failed:\n{build.stderr}"
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.cats_maskedfold_run.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            _FP32P, _INT8P, _FP32P, _INT8P, _FP32P, _INT8P, _FP32P, _FP32P, _FP32P,
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @staticmethod
    def _f32(arr: np.ndarray):
        return np.ascontiguousarray(arr).ctypes.data_as(_FP32P)

    @staticmethod
    def _i8(arr: np.ndarray):
        return np.ascontiguousarray(arr).ctypes.data_as(_INT8P)

    def _run(self, tokens, hidden, inter, fold_tile, thr, case, bias):
        x, w_gate, s_gate, w_up, s_up, w_down, s_down = case
        out = np.full(tokens * hidden, np.nan, dtype=np.float32)
        self.lib.cats_maskedfold_run(
            tokens, hidden, inter, fold_tile, ctypes.c_float(float(thr)),
            self._f32(x), self._i8(w_gate), self._f32(s_gate),
            self._i8(w_up), self._f32(s_up), self._i8(w_down), self._f32(s_down),
            self._f32(bias), self._f32(out),
        )
        return out.reshape(tokens, hidden)

    def test_threshold_zero_matches_dense_reference_bitwise(self) -> None:
        for (tokens, hidden, inter, fold_tile) in ((2, 64, 32, 8), (1, 32, 64, 16), (3, 48, 56, 16)):
            rng = np.random.default_rng(4100 + hidden + inter)
            case = _make_case(rng, tokens, hidden, inter)
            n_tiles = (inter + fold_tile - 1) // fold_tile
            bias = rng.uniform(-0.5, 0.5, size=(n_tiles, hidden)).astype(np.float32)
            mirror, closed_all = _mirror_oracle(tokens, hidden, inter, fold_tile, 0.0, *case, bias)
            self.assertFalse(any(c for cs in closed_all for c in cs))
            dense = _dense_reference(tokens, hidden, inter, *case)
            out = self._run(tokens, hidden, inter, fold_tile, 0.0, case, bias)
            with self.subTest(tokens=tokens, hidden=hidden, inter=inter, fold_tile=fold_tile):
                self.assertTrue(np.array_equal(out, dense))
                self.assertTrue(np.array_equal(out, mirror))

    def test_all_closed_matches_folded_static_bias_bitwise(self) -> None:
        rng = np.random.default_rng(90210)
        tokens, hidden, inter, fold_tile = 2, 64, 32, 8
        case = _make_case(rng, tokens, hidden, inter)
        case = ([np.zeros_like(case[0])] + list(case[1:]))
        bias = rng.uniform(-0.4, 0.4, size=(inter // fold_tile, hidden)).astype(np.float32)
        ref = np.zeros((tokens, hidden), dtype=np.float32)
        for t in range(tokens):
            for tile in range(inter // fold_tile):
                ref[t] = ref[t] + bias[tile]
        for thr in (0.0, 5.0, 1e30):
            out = self._run(tokens, hidden, inter, fold_tile, thr, case, bias)
            with self.subTest(thr=thr):
                self.assertTrue(np.array_equal(out, ref))

    def test_masked_fold_formula_at_thirty_to_fifty_percent_sparsity(self) -> None:
        rng = np.random.default_rng(31337)
        tokens, hidden, inter, fold_tile = 2, 64, 128, 16
        case = list(_make_case(rng, tokens, hidden, inter))
        closed_tiles = (0, 2, 5)
        for tile in closed_tiles:
            case[1][tile * fold_tile:(tile + 1) * fold_tile, :] = 0
        bias = rng.uniform(-0.5, 0.5, size=(inter // fold_tile, hidden)).astype(np.float32)
        out = self._run(tokens, hidden, inter, fold_tile, 0.0, case, bias)
        ref, closed_all = _mirror_oracle(tokens, hidden, inter, fold_tile, 0.0, *case, bias)
        self.assertEqual(closed_all, [[t in closed_tiles for t in range(8)]] * 2)
        frac = sum(t in closed_tiles for t in range(8)) / 8
        self.assertGreaterEqual(frac, 0.30)
        self.assertLessEqual(frac, 0.50)
        self.assertTrue(np.array_equal(out, ref))
        alt_case = [a.copy() for a in case]
        for tile in closed_tiles:
            alt_case[3][tile * fold_tile:(tile + 1) * fold_tile] = 111
            alt_case[5][:, tile * fold_tile:(tile + 1) * fold_tile] = -111
        alt_bias = bias.copy()
        for tile in range(inter // fold_tile):
            if tile not in closed_tiles: alt_bias[tile] = 17.25
        self.assertTrue(np.array_equal(out, self._run(tokens, hidden, inter, fold_tile, 0.0, alt_case, alt_bias)))

    def test_tail_tile_open_and_closed(self) -> None:
        rng = np.random.default_rng(20260)
        tokens, hidden, inter, fold_tile = 1, 32, 56, 16
        case = list(_make_case(rng, tokens, hidden, inter))
        bias = rng.uniform(-0.5, 0.5, size=(4, hidden)).astype(np.float32)
        out_open = self._run(tokens, hidden, inter, fold_tile, 0.0, case, bias)
        ref_open, closed_open = _mirror_oracle(tokens, hidden, inter, fold_tile, 0.0, *case, bias)
        self.assertEqual(closed_open, [[False, False, False, False]])
        self.assertTrue(np.array_equal(out_open, ref_open))
        case[1][48:56, :] = 0
        out_tail, closed_tail = _mirror_oracle(tokens, hidden, inter, fold_tile, 0.0, *case, bias)
        self.assertEqual(closed_tail, [[False, False, False, True]])
        self.assertTrue(np.array_equal(self._run(tokens, hidden, inter, fold_tile, 0.0, case, bias), out_tail))

    def test_negative_threshold_never_closes(self) -> None:
        rng = np.random.default_rng(777)
        tokens, hidden, inter, fold_tile = 1, 32, 32, 16
        case = _make_case(rng, tokens, hidden, inter)
        case = ([np.zeros_like(case[0])] + list(case[1:]))
        bias = rng.uniform(-0.5, 0.5, size=(2, hidden)).astype(np.float32)
        dense = _dense_reference(tokens, hidden, inter, *case)
        self.assertTrue(np.array_equal(self._run(tokens, hidden, inter, fold_tile, -1.0, case, bias), dense))

    def test_invalid_geometry_leaves_output_untouched(self) -> None:
        rng = np.random.default_rng(1234)
        tokens, hidden, inter, fold_tile = 1, 16, 16, 8
        case = list(_make_case(rng, tokens, hidden, inter))
        bias = rng.uniform(-0.5, 0.5, size=(2, hidden)).astype(np.float32)
        for bad in ((0, hidden, inter, fold_tile), (tokens, 0, inter, fold_tile),
                    (tokens, hidden, 0, fold_tile), (tokens, hidden, inter, 0)):
            out = self._run(*bad, 0.0, case, bias)
            with self.subTest(shape=bad):
                self.assertTrue(np.isnan(out).all())


class CatsMaskedfoldSm121aContracts(unittest.TestCase):
    STUB = ("#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <math.h>\n"
        "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
        "struct dim3{unsigned x,y,z;dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};\n"
        "struct uint3{unsigned x,y,z;};extern uint3 blockIdx,threadIdx;\n"
        "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
        "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
        "#define __launch_bounds__(...)\nstruct float4{float x,y,z,w;};\nstruct uint4{unsigned x,y,z,w;};\n"
        "inline void __syncthreads(){}\nenum{cudaSuccess=0};\n"
        "template<typename T>inline T __ldg(const T*p){return *p;}\n"
        "template<typename T>inline T __ldcs(const T*p){return *p;}\n"
        "template<typename T>inline T __shfl_down_sync(unsigned,T v,unsigned){return v;}\n"
        "inline unsigned __float_as_uint(float f){unsigned u;__builtin_memcpy(&u,&f,4);return u;}\n"
        "inline unsigned atomicMax(unsigned*p,unsigned v){unsigned o=*p;if(v>o)*p=v;return o;}\n"
        "inline cudaError_t cudaMemsetAsync(void*,int,size_t,cudaStream_t){return 0;}\n"
        "template<typename T>inline cudaError_t cudaGetSymbolAddress(void**d,const T&s){*d=const_cast<void*>(static_cast<const void*>(&s));return 0;}\n")

    def test_cuda_stub_syntax_compiles(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        src = re.sub(r"<<<[^>]+>>>", "", KERNEL_CU.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_runtime.h").write_text(self.STUB, encoding="utf-8")
            probe = Path(tmp) / "champion_probe.cu"
            probe.write_text(src, encoding="utf-8")
            env = os.environ.copy()
            env["CCACHE_DISABLE"] = "1"
            proc = subprocess.run([gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(probe)],
                                  capture_output=True, text=True, env=env)
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_launch_symbol_and_registration(self) -> None:
        entries = bench.discover_algorithms(ARENA_ROOT)
        entry = next(e for e in entries if e["algo"] == "gemm/cats_maskedfold")
        self.assertEqual(bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
                         "cats_maskedfold_cuda_launch")
        catalog = json.loads((ARENA_ROOT / "src" / "data" / "challenges.json").read_text(encoding="utf-8"))
        self.assertIn("gemm/cats_maskedfold", {str(c.get("algo", "")) for c in catalog})

    def test_new_source_files_within_loc_budget(self) -> None:
        for path in (ALGO_DIR / "spec.json", ORACLE_C, KERNEL_CU):
            with self.subTest(path=path.name):
                self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), 380)

    def test_scipy_style_scalar_args_present_in_shapes(self) -> None:
        for shape_key in ("verify", "target"):
            shape = SPEC["shapes"][shape_key]
            for arg in SPEC["c_abi"]["args"]:
                if arg["type"] in ("int", "float"):
                    self.assertIn(arg["name"], shape, f"{shape_key} lacks {arg['name']}")


class CatsMaskedfoldGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import _cuda_harness
        cls.harness = _cuda_harness
        cls.nvcc = _cuda_harness.find_nvcc()
        if cls.nvcc is None:
            raise unittest.SkipTest("nvcc not available; SM121a compile/parity needs a CUDA host")
        cls.has_gpu = _cuda_harness.has_sm121_gpu()
        cls._tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "_tmp", None):
            cls._tmp.cleanup()

    def test_sm121a_compiles_spill_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "champion.o"
            proc = subprocess.run(
                [self.nvcc, "-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v",
                 "-c", str(KERNEL_CU), "-o", str(obj)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            log = (proc.stdout or "") + (proc.stderr or "")
            spills, _regs, _warns = self.harness.parse_ptxas(log)
            self.assertEqual(spills, 0, f"PTX register spills under sm_121a:\n{log[-800:]}")

    def test_gpu_matches_oracle_within_tolerances(self) -> None:
        if not self.has_gpu:
            self.skipTest("no SM121 (compute capability 12.1) device on this host")
        import _cuda_harness
        so = Path(self._tmp.name) / "cats_maskedfold_sm121a.so"
        info = _cuda_harness.compile_shared_so(KERNEL_CU, so, arch="sm_121a",
                                               extra_flags=("--use_fast_math",))
        self.assertEqual(info["spills_bytes"], 0)
        oracle = CatsMaskedfoldOracle.__new__(CatsMaskedfoldOracle)
        CatsMaskedfoldOracle.setUpClass()
        try:
            rng = np.random.default_rng(5150)
            tokens, hidden, inter, fold_tile = 2, 64, 64, 16
            case = list(_make_case(rng, tokens, hidden, inter))
            case[1][3 * fold_tile:4 * fold_tile, :] = 0
            bias = rng.uniform(-0.4, 0.4, size=(inter // fold_tile, hidden)).astype(np.float32)
            ref = CatsMaskedfoldOracle._run(oracle, tokens, hidden, inter, fold_tile, 0.0, case, bias)
            cudart = _cuda_harness.load_cudart()
            lib = ctypes.CDLL(str(so))
            launcher = lib.cats_maskedfold_cuda_launch
            launcher.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                _FP32P, _INT8P, _FP32P, _INT8P, _FP32P, _INT8P, _FP32P, _FP32P, _FP32P,
                ctypes.c_void_p,
            ]
            arrays = [np.ascontiguousarray(a) for a in case] + [np.ascontiguousarray(bias)]
            nbytes = [a.nbytes for a in arrays] + [tokens * hidden * 4]
            bufs = [_cuda_harness.DeviceBuf(cudart, n) for n in nbytes]
            stream, outs = ctypes.c_void_p(0), []
            for _ in range(2):
                for i, arr in enumerate(arrays): bufs[i].copy_from_bytes(arr.tobytes())
                bufs[-1].copy_from_bytes(b"\x00" * nbytes[-1])
                ptrs = [ctypes.cast(ctypes.c_void_p(b.ptr), t) for b, t in zip(
                    bufs[:-1], (_FP32P, _INT8P, _FP32P, _INT8P, _FP32P, _INT8P, _FP32P, _FP32P))]
                launcher(tokens, hidden, inter, fold_tile, ctypes.c_float(0.0), *ptrs,
                         ctypes.cast(ctypes.c_void_p(bufs[-1].ptr), _FP32P), stream)
                self.assertEqual(cudart.cudaStreamSynchronize(stream), 0)
                outs.append(np.frombuffer(bufs[-1].copy_to_bytes(), dtype=np.float32).reshape(tokens, hidden).copy())
            for b in bufs: b.close()
            self.assertTrue(np.array_equal(outs[0], outs[1]))
            abs_err = float(np.max(np.abs(outs[0] - ref)))
            denom = float(np.linalg.norm(ref))
            self.assertLessEqual(abs_err, TOL["max_abs_err"])
            self.assertLessEqual(float(np.linalg.norm(outs[0] - ref)) / denom if denom else abs_err, TOL["rel_l2"])
        finally:
            CatsMaskedfoldOracle.tearDownClass()


if __name__ == "__main__":
    unittest.main()
