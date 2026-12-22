"""Scratch-isolation contract for the SM121 hyper_mixer champion.

Workspace layout arithmetic is checked on the host against the champion's own sizing
function, the C99 oracle pins the formula on shapes taking either CUDA path, and on a
CUDA host multi-stream overlap, graph replay and guard-region canaries run for real.
"""
from __future__ import annotations

import ctypes, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402

KERNEL_CU = ARENA_ROOT / "algorithms" / "norms" / "hyper_mixer" / "backends" / "cuda_sm121" / "champion.cu"
KERNEL_CUH = KERNEL_CU.with_name("hyper_inject_residual_norm.cuh")
ORACLE_C = ARENA_ROOT / "algorithms" / "norms" / "hyper_mixer" / "backends" / "cpu" / "champion.c"
TEST_PY = Path(__file__).resolve()
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v"]
EPS, TOL_ABS, TOL_REL, ALIGN = 1e-6, 2e-4, 2e-4, 256
F32P, VP = ctypes.POINTER(ctypes.c_float), ctypes.c_void_p

# fb_* shapes each force the CUDA generic-fallback path; split3 a ragged tile split.
SHAPES = {
    "target": (32, 4, 2048, 32), "verify": (4, 4, 64, 16), "split3": (3, 4, 48, 16),
    "fb_rows": (40, 4, 64, 16), "fb_hc": (8, 9, 64, 16),
    "fb_rank": (32, 4, 64, 40), "fb_mod": (16, 4, 100, 16),
}


def _align_up(v: int) -> int:
    return (v + ALIGN - 1) & ~(ALIGN - 1)
def host_layout(rows: int, hc: int, hidden: int, rank: int) -> dict[str, int]:
    acc, ss = hc * rows * rank * 4, hc * rows * 4
    ss_off, done_off = _align_up(acc), _align_up(_align_up(acc) + ss)
    normed_off = _align_up(done_off + 4)
    fb = rows * hc * hidden * 4
    return {"acc": acc, "ss": ss, "ss_off": ss_off, "done_off": done_off,
            "normed_off": normed_off, "fb": fb, "reserved": _align_up(normed_off + fb)}
def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    env.update(extra or {})
    return env
def _strip_launch(src: str) -> str:
    return re.sub(r"<<<[^>]+>>>", "", src)
def _carr(values: np.ndarray):
    return (ctypes.c_float * values.size).from_buffer_copy(np.ascontiguousarray(values, dtype=np.float32))


CUDA_STUB = """
#pragma once
#define __CUDA_RUNTIME_H__
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
typedef int cudaError_t; typedef struct CUstream_st* cudaStream_t;
enum { cudaSuccess = 0 };
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
dim3 blockIdx, threadIdx, blockDim, gridDim;
#define __global__
#define __shared__
#define __restrict__
#define __launch_bounds__(...)
#define __align__(n)
inline void __syncthreads() {}
inline void __threadfence() {}
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline float __expf(float x) { return expf(x); }
struct float2 { float x, y; }; struct float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { float4 v = {x, y, z, w}; return v; }
template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T __shfl_xor_sync(unsigned m, T v, int, unsigned = 32) { (void)m; return v; }
template <typename T> inline T __shfl_down_sync(unsigned m, T v, int, unsigned = 32) { (void)m; return v; }
inline float atomicAdd(float* p, float v) { float o = *p; *p = o + v; return o; }
inline int atomicAdd(int* p, int v) { int o = *p; *p = o + v; return o; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s) { (void)s; for (size_t i = 0; i < n; ++i) ((unsigned char*)p)[i] = (unsigned char)v; return 0; }
inline cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) { *p = malloc(n); (void)s; return *p ? 0 : 1; }
inline cudaError_t cudaFreeAsync(void* p, cudaStream_t s) { free(p); (void)s; return 0; }
"""


class HyperMixerScratchGuards(unittest.TestCase):
    def test_no_global_scratch_and_line_limits(self) -> None:
        text = KERNEL_CU.read_text(encoding="utf-8")
        self.assertNotIn("g_hm", text)
        self.assertNotIn("ensure_normed_fb", text)
        self.assertIsNone(re.search(r"^\s*__device__\s+\w", text, re.M))
        self.assertLessEqual(len(text.splitlines()), 400)
        self.assertLessEqual(len(TEST_PY.read_text(encoding="utf-8").splitlines()), 400)

    def test_forbidden_identifiers_absent(self) -> None:
        pattern = re.compile("(?:" + "m" "si" + "|" + "gx" "10" + "|" + "U" "30L18" + "|" + "W" "253" + ")",
                             re.IGNORECASE)
        for path in (KERNEL_CU, KERNEL_CUH, ORACLE_C, TEST_PY):
            self.assertIsNone(pattern.search(path.read_text(encoding="utf-8")), path.name)

    def test_extern_c_surface_and_resolver(self) -> None:
        text = KERNEL_CU.read_text(encoding="utf-8")
        symbols = set(re.findall(r'extern\s+"C"\s+[\w:<>*_ ]+?\b([A-Za-z_]\w*)\s*\(', text))
        self.assertLessEqual({"hyper_mixer_cuda_workspace_bytes", "hyper_mixer_cuda_launch_ws",
                              "hyper_mixer_cuda_launch"}, symbols)
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "norms/hyper_mixer")
        self.assertEqual(bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]),
                         "hyper_mixer_cuda_launch")

    def test_validation_precedes_launch_and_wrapper_streams_scratch(self) -> None:
        text = KERNEL_CU.read_text(encoding="utf-8")
        ws_sig = text.index("int hyper_mixer_cuda_launch_ws(")
        memset = text.index("cudaMemsetAsync(ws", ws_sig)
        legacy = text.index('extern "C" void hyper_mixer_cuda_launch(')
        self.assertLess(text.index("kHmWsAlign - 1u", ws_sig), memset)
        self.assertLess(text.index("ws_bytes < l.reserved", ws_sig), memset)
        self.assertLess(text.index("cudaMallocAsync", legacy), text.index("cudaFreeAsync", legacy))


class HyperMixerLayoutHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            raise unittest.SkipTest("no C++ compiler for the host layout build")
        cls._tmp = tempfile.TemporaryDirectory()
        d = Path(cls._tmp.name)
        (d / "cuda_runtime.h").write_text(CUDA_STUB, encoding="utf-8")
        text = _strip_launch(KERNEL_CU.read_text(encoding="utf-8"))
        text = text.replace('#include "hyper_inject_residual_norm.cuh"\n', "")
        text = text.split('extern "C" void hyper_inject_residual_norm_cuda_launch')[0]
        (d / "champion_host.cpp").write_text(text, encoding="utf-8")
        so = d / "hyper_mixer_host.so"
        build = subprocess.run([gxx, "-std=c++17", "-O1", "-fPIC", "-shared", "-I", str(d),
                                str(d / "champion_host.cpp"), "-o", str(so)],
                               capture_output=True, text=True, env=_env())
        if build.returncode != 0:
            raise AssertionError(f"host layout build failed:\n{build.stderr}")
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.hyper_mixer_cuda_workspace_bytes.restype = ctypes.c_size_t
        cls.lib.hyper_mixer_cuda_workspace_bytes.argtypes = [ctypes.c_int] * 4

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_workspace_bytes_matches_layout_across_shapes(self) -> None:
        for name, shape in SHAPES.items():
            l = host_layout(*shape)
            self.assertEqual(self.lib.hyper_mixer_cuda_workspace_bytes(*shape), l["reserved"], name)
            self.assertEqual(l["reserved"] % ALIGN, 0, name)
            for used_end, off in ((l["acc"], l["ss_off"]), (l["ss_off"] + l["ss"], l["done_off"]),
                                  (l["done_off"] + 4, l["normed_off"]), (l["normed_off"] + l["fb"], l["reserved"])):
                self.assertLessEqual(used_end, off, f"{name} region order")
                self.assertEqual(off % ALIGN, 0, f"{name} sub-region alignment")
            self.assertLess(l["reserved"] - (l["normed_off"] + l["fb"]), ALIGN, f"{name} padding")
        for bad in ((0, 4, 64, 16), (4, 0, 64, 16), (4, 4, 0, 16), (4, 4, 64, 0), (-1, 4, 64, 16)):
            self.assertEqual(self.lib.hyper_mixer_cuda_workspace_bytes(*bad), 0)


class HyperMixerCpuOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "hyper_mixer_cpu.so"
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"
        build = subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared",
                                "-fPIC", str(ORACLE_C), "-lm", "-o", str(so)],
                               capture_output=True, text=True, env=_env())
        if build.returncode != 0:
            raise AssertionError(f"CPU oracle build failed:\n{build.stderr}")
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.hyper_mixer_run.restype = None
        cls.lib.hyper_mixer_run.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float, F32P, F32P, F32P, F32P]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @staticmethod
    def _inputs(rows, hc, hidden, rank, seed):
        rng = np.random.default_rng(seed)
        hid = rng.standard_normal((rows, hc, hidden), dtype=np.float32)
        norm = rng.uniform(-0.5, 0.5, (hc * hidden,)).astype(np.float32)
        down = (rng.standard_normal((rank, hc * hidden), dtype=np.float32) / np.sqrt(hc * hidden)).astype(np.float32)
        return hid, norm, down

    @staticmethod
    def _reference(rows, hc, hidden, rank, hid, norm, down):
        out = np.empty((rows, rank), dtype=np.float64)
        w, d = norm.astype(np.float64), down.astype(np.float64)
        for r in range(rows):
            nx = np.empty(hc * hidden, dtype=np.float64)
            for s in range(hc):
                h = hid[r, s].astype(np.float64)
                sl = slice(s * hidden, (s + 1) * hidden)
                nx[sl] = h / np.sqrt(np.mean(h * h) + EPS) * (1.0 + w[sl])
            for o in range(rank):
                v = float(nx @ d[o]) / hc
                out[r, o] = v / (1.0 + np.exp(-v))
        return out

    def test_oracle_matches_reference_on_fast_and_fallback_shapes(self) -> None:
        for case, (name, (rows, hc, hidden, rank)) in enumerate(SHAPES.items()):
            hid, norm, down = self._inputs(rows, hc, hidden, rank, seed=4214 + case)
            out_c = (ctypes.c_float * (rows * rank))()
            self.lib.hyper_mixer_run(rows, hc, hidden, rank, ctypes.c_float(EPS),
                                     _carr(hid), _carr(norm), _carr(down), out_c)
            got = np.ctypeslib.as_array(out_c).reshape(rows, rank).astype(np.float64)
            want = self._reference(rows, hc, hidden, rank, hid, norm, down)
            diff = np.abs(got - want)
            self.assertFalse(bool((diff > TOL_ABS + TOL_REL * np.abs(want)).any()), f"{name} max={diff.max():.3e}")


@unittest.skipUnless(shutil.which("nvcc"), "nvcc not available on this host")
class HyperMixerGpuScratch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "hyper_mixer_gpu.so"
        build = subprocess.run(["nvcc", *NVCC_FLAGS, "-Xcompiler", "-fPIC", "-shared", "-cudart", "shared", str(KERNEL_CU), "-o", str(so)],
                               capture_output=True, text=True, env=_env({"ARENA_STRICT_PTX": "1"}))
        if build.returncode != 0:
            raise AssertionError(f"nvcc build failed:\n{build.stderr}")
        for line in build.stderr.splitlines():
            if "spill stores" in line:
                nums = [f for f in line.split() if f.isdigit()]
                if not nums or int(nums[0]) != 0:
                    raise AssertionError(f"PTX register spills: {line}")
        lib = ctypes.CDLL(str(so))
        i32, csize = ctypes.c_int, ctypes.c_size_t
        for fn, args in (
            ("cudaMalloc", [ctypes.POINTER(VP), csize]), ("cudaFree", [VP]),
            ("cudaMemset", [VP, i32, csize]), ("cudaMemcpy", [VP, VP, csize, i32]),
            ("cudaStreamCreateWithFlags", [ctypes.POINTER(VP), ctypes.c_uint]), ("cudaStreamDestroy", [VP]),
            ("cudaDeviceSynchronize", []), ("cudaStreamBeginCapture", [VP, i32]),
            ("cudaStreamEndCapture", [VP, ctypes.POINTER(VP)]),
            ("cudaGraphInstantiate", [ctypes.POINTER(VP), VP, ctypes.c_ulonglong]),
            ("cudaGraphLaunch", [VP, VP]), ("cudaGraphDestroy", [VP]), ("cudaGraphExecDestroy", [VP]),
        ):
            f = getattr(lib, fn)
            f.restype, f.argtypes = i32, args
        lib.hyper_mixer_cuda_workspace_bytes.restype = csize
        lib.hyper_mixer_cuda_workspace_bytes.argtypes = [i32] * 4
        lib.hyper_mixer_cuda_launch_ws.restype = i32
        lib.hyper_mixer_cuda_launch_ws.argtypes = [i32, i32, i32, i32, ctypes.c_float, VP, VP, VP, VP, VP, csize, VP]
        lib.hyper_mixer_cuda_launch.restype = None
        lib.hyper_mixer_cuda_launch.argtypes = [i32, i32, i32, i32, ctypes.c_float, VP, VP, VP, VP, VP]
        cls.lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _upload(self, arr: np.ndarray) -> VP:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        p = VP()
        self.assertEqual(self.lib.cudaMalloc(ctypes.byref(p), arr.nbytes), 0)
        self.assertEqual(self.lib.cudaMemcpy(p, arr.ctypes.data_as(VP), arr.nbytes, 1), 0)
        return p

    def _download(self, p: VP, count: int, dtype=np.float32):
        host = np.zeros(count, dtype=dtype)
        self.assertEqual(self.lib.cudaMemcpy(host.ctypes.data_as(VP), p, host.nbytes, 2), 0)
        return host

    def _case(self, shape, seed=7, poison=False):
        rows, hc, hidden, rank = shape
        tensors = HyperMixerCpuOracle._inputs(rows, hc, hidden, rank, seed)
        want = HyperMixerCpuOracle._reference(rows, hc, hidden, rank, *tensors)
        fill = np.full(rows * rank, -9.0 if poison else 0.0, dtype=np.float32)
        ptrs = [self._upload(t) for t in tensors] + [self._upload(fill)]
        return ptrs, want, self.lib.hyper_mixer_cuda_workspace_bytes(rows, hc, hidden, rank)

    def _check(self, out: VP, want: np.ndarray, tag: str) -> None:
        got = self._download(out, want.size).reshape(want.shape).astype(np.float64)
        diff = np.abs(got - want)
        self.assertFalse(bool((diff > TOL_ABS + TOL_REL * np.abs(want)).any()), f"{tag}: max={diff.max():.3e}")

    def test_launch_ws_validates_alignment_and_capacity(self) -> None:
        rows, hc, hidden, rank = SHAPES["verify"]
        ptrs, want, reserved = self._case(SHAPES["verify"])
        hs, ns, ds, out = ptrs
        ws = VP()
        self.assertEqual(self.lib.cudaMalloc(ctypes.byref(ws), reserved + ALIGN), 0)
        args = (rows, hc, hidden, rank, ctypes.c_float(EPS), hs, ns, ds, out)
        self.assertNotEqual(self.lib.hyper_mixer_cuda_launch_ws(*args, VP(ws.value + 16), reserved, VP(0)), 0)
        self.assertNotEqual(self.lib.hyper_mixer_cuda_launch_ws(*args, ws, reserved - 1, VP(0)), 0)
        self.assertNotEqual(self.lib.hyper_mixer_cuda_launch_ws(
            0, hc, hidden, rank, args[4], hs, ns, ds, out, ws, reserved, VP(0)), 0)
        self.assertEqual(self.lib.hyper_mixer_cuda_launch_ws(*args, ws, reserved, VP(0)), 0)
        self.assertEqual(self.lib.cudaDeviceSynchronize(), 0)
        self._check(out, want, "ws launch")
        for p in ptrs + [ws]:
            self.lib.cudaFree(p)

    def test_multi_stream_and_legacy_launch_isolate_scratch(self) -> None:
        plan = []
        for k, name in enumerate(("verify", "split3", "fb_rows")):
            s = VP()
            self.assertEqual(self.lib.cudaStreamCreateWithFlags(ctypes.byref(s), 0), 0)
            ptrs, want, reserved = self._case(SHAPES[name], seed=100 + k, poison=True)
            ws = VP()
            self.assertEqual(self.lib.cudaMalloc(ctypes.byref(ws), reserved), 0)
            plan.append((name, SHAPES[name], s, ptrs, ws, reserved, want))
        for i, (_n, (rows, hc, hidden, rank), s, (hs, ns, ds, out), ws, reserved, _w) in enumerate(plan):
            if i % 2 == 0:
                self.assertEqual(self.lib.hyper_mixer_cuda_launch_ws(rows, hc, hidden, rank,
                                 ctypes.c_float(EPS), hs, ns, ds, out, ws, reserved, s), 0)
            else:
                self.lib.hyper_mixer_cuda_launch(rows, hc, hidden, rank, ctypes.c_float(EPS), hs, ns, ds, out, s)
        self.assertEqual(self.lib.cudaDeviceSynchronize(), 0)
        for name, _shape, s, (hs, ns, ds, out), ws, _r, want in plan:
            self._check(out, want, f"{name} concurrent")
            self.lib.cudaStreamDestroy(s)
            for p in (hs, ns, ds, out, ws):
                self.lib.cudaFree(p)

    def test_graph_capture_replay_is_stable(self) -> None:
        rows, hc, hidden, rank = SHAPES["target"]
        ptrs, want, reserved = self._case(SHAPES["target"], seed=55)
        hs, ns, ds, out = ptrs
        ws = VP()
        self.assertEqual(self.lib.cudaMalloc(ctypes.byref(ws), reserved), 0)
        s = VP()
        self.assertEqual(self.lib.cudaStreamCreateWithFlags(ctypes.byref(s), 0), 0)
        self.assertEqual(self.lib.cudaStreamBeginCapture(s, 1), 0)
        self.assertEqual(self.lib.hyper_mixer_cuda_launch_ws(rows, hc, hidden, rank,
                         ctypes.c_float(EPS), hs, ns, ds, out, ws, reserved, s), 0)
        graph = VP()
        self.assertEqual(self.lib.cudaStreamEndCapture(s, ctypes.byref(graph)), 0)
        gexec = VP()
        self.assertEqual(self.lib.cudaGraphInstantiate(ctypes.byref(gexec), graph, 0), 0)
        for rep in range(3):
            self.assertEqual(self.lib.cudaGraphLaunch(gexec, s), 0)
            self.assertEqual(self.lib.cudaDeviceSynchronize(), 0)
            self._check(out, want, f"graph replay {rep}")
        self.lib.cudaGraphExecDestroy(gexec)
        self.lib.cudaGraphDestroy(graph)
        self.lib.cudaStreamDestroy(s)
        for p in ptrs + [ws]:
            self.lib.cudaFree(p)

    def test_guard_regions_stay_canary(self) -> None:
        canary = 0xA5
        for name in ("verify", "fb_rows"):
            rows, hc, hidden, rank = SHAPES[name]
            l = host_layout(rows, hc, hidden, rank)
            guard = ALIGN * 8
            p = VP()
            self.assertEqual(self.lib.cudaMalloc(ctypes.byref(p), guard + l["reserved"] + guard), 0)
            self.assertEqual(self.lib.cudaMemset(p, canary, guard + l["reserved"] + guard), 0)
            ws = VP(p.value + guard)
            ptrs, _want, _r = self._case(SHAPES[name], seed=77)
            hs, ns, ds, out = ptrs
            rc = self.lib.hyper_mixer_cuda_launch_ws(rows, hc, hidden, rank, ctypes.c_float(EPS),
                                                     hs, ns, ds, out, ws, l["reserved"], VP(0))
            self.assertEqual(rc, 0)
            self.assertEqual(self.lib.cudaDeviceSynchronize(), 0)
            blob = self._download(p, guard + l["reserved"] + guard, dtype=np.uint8)
            region, tail = blob[guard:guard + l["reserved"]], blob[guard + l["reserved"]:]
            self.assertTrue(bool((tail == canary).all()), f"{name}: write past reserved")
            if rows <= 32 and rank <= 32 and hc <= 8 and hidden % 16 == 0:
                self.assertTrue(bool((region[:l["normed_off"]] == 0).all()), f"{name}: scratch not re-zeroed")
                self.assertTrue(bool((region[l["normed_off"]:] == canary).all()), f"{name}: normed touched")
            else:
                self.assertTrue(bool((region[:l["normed_off"]] == canary).all()), f"{name}: fallback wrote slots")
                self.assertTrue(bool((region[l["normed_off"] + l["fb"]:] == canary).all()), f"{name}: padding touched")
            self.lib.cudaFree(p)
            for q in ptrs:
                self.lib.cudaFree(q)


if __name__ == "__main__":
    unittest.main()
