"""Math, contract, and SM121 tests for gemm/stq_trellis_dense."""

from __future__ import annotations

import ctypes, json, os, re, shutil, subprocess, sys, tempfile, textwrap, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
sys.path.insert(0, str(ARENA_ROOT / "tests"))
import bench, _cuda_harness as cuda_harness  # noqa: E402

ALGO_DIR = ARENA_ROOT / "algorithms" / "gemm" / "stq_trellis_dense"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
KERNEL_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))

HARNESS_C = textwrap.dedent(
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    void stq_trellis_dense_run(int T, int N, int K, const uint8_t* sym, const float* sg, const float* su, const float* x, float* out);
    void stq_trellis_gate_up_fwht_run(int T, int N, int K, const uint8_t* sym, const float* sg, const float* su, const float* x, float* out);
    static uint64_t g_seed;
    static uint64_t lcg(void) { g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull; return g_seed; }
    static float frand(float lo, float hi) { return (float)(lo + (hi - lo) * ((double)(lcg() >> 40) / 16777216.0)); }
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    static uint8_t ref_sym(const uint8_t* row, int k) { const uint8_t b = row[k >> 1]; return (uint8_t)((k & 1) ? (b >> 4) : (b & 15u)); }
    static float ref_lat(uint8_t q) { const float m = kMag[q & 7u]; return (q & 8u) ? -m : m; }
    static float ref_dot(const uint8_t* w, const float* s, const float* x, int K, int gs) {
        const int ng = K / gs; float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
            float d = 0.0f;
            for (int j = 0; j < gs; ++j) {
                const int k = g * gs + j;
                const uint8_t q = (uint8_t)((ref_sym(w, k) + (k == 0 ? 0u : ref_sym(w, k - 1))) & 15u);
                d = fmaf(ref_lat(q), x[k], d);
            }
            acc = fmaf(d, s[g], acc);
        }
        return acc;
    }
    static void ref_fwht128(float* h) {
        for (int o = 1; o < 128; o <<= 1)
            for (int j = 0; j < 128; ++j) if ((j & o) == 0) { const float a = h[j], b = h[j ^ o]; h[j] = a + b; h[j | o] = a - b; }
    }
    static int same(float g, float w) { return memcmp(&g, &w, sizeof g) == 0 || (isnan(g) && isnan(w)); }
    struct Bufs { uint8_t* sym; float* sg; float* su; float* x; float* dense; float* fused; int T, N, K; };
    static void gen(struct Bufs* b, uint64_t seed) {
        g_seed = seed; const int half = b->N / 2;
        for (int i = 0; i < b->T * b->K; ++i) b->x[i] = frand(-1.f, 1.f);
        for (size_t i = 0u; i < (size_t)b->N * (size_t)(b->K / 2); ++i) b->sym[i] = (uint8_t)(lcg() >> 33);
        for (int i = 0; i < half * (b->K / 16); ++i) b->sg[i] = (i % 13 == 5) ? (float)((lcg() % 3u) - 1u) * ((i % 3u == 1u) ? 0.f : 1e30f) : frand(0.05f, 0.45f);
        for (int i = 0; i < half * (b->K / 64); ++i) b->su[i] = (i % 17 == 9) ? 0.f : frand(0.05f, 0.45f);
    }
    static int check_all(const struct Bufs* b) {
        int fails = 0; const int half = b->N / 2, hk = b->K / 2; float h[128];
        for (int m = 0; m < b->T && fails < 8; ++m) {
            const float* xr = b->x + (size_t)m * b->K;
            for (int blk = 0; blk < half && fails < 8; blk += 128) {
                for (int i = 0; i < 128; ++i) {
                    const int c = blk + i;
                    const float g = ref_dot(b->sym + (size_t)c * hk, b->sg + (size_t)c * (b->K / 16), xr, b->K, 16);
                    const float u = ref_dot(b->sym + (size_t)(half + c) * hk, b->su + (size_t)c * (b->K / 64), xr, b->K, 64);
                    if (!same(b->dense[(size_t)m * b->N + c], g) || !same(b->dense[(size_t)m * b->N + half + c], u)) { ++fails; printf("FAIL dense m=%d c=%d\\n", m, c); }
                    h[i] = (g / (1.0f + expf(-g))) * u;
                }
                ref_fwht128(h);
                for (int i = 0; i < 128; ++i) {
                    const float want = h[i] * 0.08838834764831845f, got = b->fused[(size_t)m * half + blk + i];
                    if (!same(got, want)) { ++fails; printf("FAIL fused m=%d c=%d got=%.9g want=%.9g\\n", m, blk + i, got, want); }
                }
            }
        }
        return fails;
    }
    static int run_case(int T, int N, int K, uint64_t seed, int fails) {
        const int half = N / 2; struct Bufs b = {(uint8_t*)malloc((size_t)N * (K / 2)), (float*)malloc((size_t)half * (K / 16) * 4), (float*)malloc((size_t)half * (K / 64) * 4), (float*)malloc((size_t)T * K * 4), (float*)malloc((size_t)T * N * 4), (float*)malloc((size_t)T * half * 4), T, N, K};
        gen(&b, seed); stq_trellis_dense_run(T, N, K, b.sym, b.sg, b.su, b.x, b.dense); stq_trellis_gate_up_fwht_run(T, N, K, b.sym, b.sg, b.su, b.x, b.fused);
        fails += check_all(&b); free(b.sym); free(b.sg); free(b.su); free(b.x); free(b.dense); free(b.fused); return fails;
    }
    static int row_identity(int fails) {
        const int N = 256, K = 128, TMAX = 64, half = N / 2; static const int TS[] = {1, 2, 3, 4, 5, 8, 13, 21, 32, 48, 64};
        struct Bufs b = {(uint8_t*)malloc((size_t)N * (K / 2)), (float*)malloc((size_t)half * (K / 16) * 4), (float*)malloc((size_t)half * (K / 64) * 4), (float*)malloc((size_t)TMAX * K * 4), (float*)malloc((size_t)TMAX * N * 4), (float*)malloc((size_t)TMAX * half * 4), TMAX, N, K};
        float *dt = (float*)malloc((size_t)TMAX * N * 4), *ft = (float*)malloc((size_t)TMAX * half * 4);
        gen(&b, 0xC0FFEE12345678ull); stq_trellis_dense_run(TMAX, N, K, b.sym, b.sg, b.su, b.x, b.dense); stq_trellis_gate_up_fwht_run(TMAX, N, K, b.sym, b.sg, b.su, b.x, b.fused);
        for (size_t c = 0u; c < sizeof(TS) / sizeof(TS[0]); ++c) {
            const int T = TS[c]; stq_trellis_dense_run(T, N, K, b.sym, b.sg, b.su, b.x, dt); stq_trellis_gate_up_fwht_run(T, N, K, b.sym, b.sg, b.su, b.x, ft);
            for (int m = 0; m < T; ++m) if (memcmp(dt + (size_t)m * N, b.dense + (size_t)m * N, N * 4u) || memcmp(ft + (size_t)m * half, b.fused + (size_t)m * half, half * 4u)) ++fails;
        }
        free(b.sym); free(b.sg); free(b.su); free(b.x); free(b.dense); free(b.fused); free(dt); free(ft); return fails;
    }
    int main(void) {
        int fails = 0; const int kCases[][3] = {{1, 256, 128}, {8, 256, 128}, {17, 512, 128}, {4, 256, 448}};
        for (size_t c = 0u; c < 4u; ++c) fails = run_case(kCases[c][0], kCases[c][1], kCases[c][2], 0x5EEDull * (c + 1) + 777u, fails);
        fails = row_identity(fails); if (fails == 0) printf("ALL PASS stq_trellis_dense\\n"); return fails == 0 ? 0 : 1;
    }
    """
)

CUDA_STUB_H = (
    "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n"
    "typedef int cudaError_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
    "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
    "extern struct uint3 { unsigned x, y, z; } blockIdx, threadIdx, blockDim;\n"
    "struct float2 { float x, y; };\nstruct float4 { float x, y, z, w; };\n"
    "struct uint2 { unsigned x, y; };\nstruct uint4 { unsigned x, y, z, w; };\n"
    "#define __global__\n#define __device__\n#define __host__\n#define __shared__\n"
    "#define __constant__\n#define __restrict__\n#define __forceinline__ inline\n"
    "#define __launch_bounds__(...)\ninline void __syncthreads() {}\nenum { cudaSuccess = 0 };\n"
    "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
    "inline float4 make_float4(float a, float b, float c, float d) { return float4{a,b,c,d}; }\n"
    "inline float2 make_float2(float a, float b) { return float2{a,b}; }\n"
    "inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a,b}; }\n"
    "inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a,b,c,d}; }\n"
)
CUDA_FP16_STUB_H = (
    "#pragma once\n#include <stdint.h>\nstruct __half { unsigned short x; };\nstruct __half2 { unsigned int x; };\n"
    "inline __half2 __floats2half2_rn(float lo, float hi) { (void)lo; (void)hi; return __half2{0u}; }\n"
)


def _cc() -> str:
    return shutil.which("gcc") or shutil.which("clang") or "cc"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    return env


class StqTrellisCpuOracle(unittest.TestCase):
    def test_oracle_matches_independent_reference_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.c"
            harness.write_text(HARNESS_C, encoding="utf-8")
            exe = Path(tmp) / "selftest"
            build = subprocess.run([_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(harness), str(ORACLE_C), "-lm", "-o", str(exe)], capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stdout}{run.stderr}")
            self.assertIn("ALL PASS stq_trellis_dense", run.stdout)

    def test_cpu_oracle_builds_shared_c99(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "champion.so"
            build = subprocess.run([_cc(), "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared", "-fpic", str(ORACLE_C), "-o", str(so)], capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"shared build failed:\n{build.stderr}")
            self.assertTrue(so.is_file())


class StqTrellisContract(unittest.TestCase):
    def test_cuda_champion_launch_symbols(self) -> None:
        entry = next(e for e in bench.discover_algorithms(ARENA_ROOT) if e["algo"] == "gemm/stq_trellis_dense")
        self.assertEqual(bench.resolve_cuda_launch_symbol(KERNEL_CU, entry["spec"], entry["id"]), "stq_trellis_gate_up_fwht_cuda_launch")
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for fn in ("stq_trellis_dense_cuda_launch", "stq_trellis_gate_up_fwht_cuda_launch"):
            self.assertRegex(txt, r'extern\s+"C"\s+void\s+' + fn + r'\s*\(')

    def test_tensor_core_and_pdl_features_present(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        for marker in (
            r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16\.f16\.f32",
            r"createpolicy\.fractional\.L2::evict_first\.b64",
            r"ld\.global\.nc\.L1::no_allocate\.L2::cache_hint\.v4\.u32",
            r"cvt\.rn\.f16x2\.e2m1x2",
            r"cudaTriggerProgrammaticLaunchCompletion\(\)",
            r"cudaGridDependencySynchronize\(\)",
            r"cudaLaunchAttributeProgrammaticStreamSerialization",
            r"cudaLaunchKernelExC\(",
            r"if \(launch_err != cudaSuccess\)",
        ):
            self.assertRegex(txt, marker)

    def test_cuda_prev_hi_nibble_extracted_at_chunk_boundary(self) -> None:
        txt = KERNEL_CU.read_text(encoding="utf-8")
        self.assertRegex(txt, r"const uint8_t pg = rb \? static_cast<uint8_t>\(__ldg\(gp - 1\) >> 4\) : 0u;")
        self.assertRegex(txt, r"const uint8_t pu = rb \? static_cast<uint8_t>\(__ldg\(up - 1\) >> 4\) : 0u;")

        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the stq_fold4 regression check")

        driver = textwrap.dedent(
            """
            #include <stdint.h>
            #include <stdio.h>
            #include <string.h>
            #include "champion_cpu.cpp"

            int main(void) {
                uint8_t row[64];
                for (int i = 0; i < 64; ++i) {
                    row[i] = static_cast<uint8_t>(((i * 7 + 3) & 15) | (((i * 11 + 5) & 15) << 4));
                }
                row[15] = 0x5Au;  // distinct high (5) and low (10) nibbles at chunk boundary rb=16
                row[31] = 0x2Du;  // distinct high (2) and low (13) nibbles at slab boundary rb=32

                uint8_t got[64];
                uint8_t prev_hi = 0u;
                for (int rb = 0; rb < 64; rb += 16) {
                    uint4 in_vec;
                    memcpy(&in_vec, row + rb, 16);
                    prev_hi = rb ? static_cast<uint8_t>(row[rb - 1] >> 4) : 0u;
                    const uint4 out_vec = stq_fold4(in_vec, prev_hi);
                    memcpy(got + rb, &out_vec, 16);
                }

                for (int k = 0; k < 128; ++k) {
                    const uint8_t cur_byte = row[k >> 1];
                    const uint8_t cur = static_cast<uint8_t>((k & 1) ? (cur_byte >> 4) : (cur_byte & 15u));
                    const uint8_t prev_byte = (k == 0) ? 0u : row[(k - 1) >> 1];
                    const uint8_t prev = (k == 0) ? 0u : static_cast<uint8_t>(((k - 1) & 1) ? (prev_byte >> 4) : (prev_byte & 15u));
                    const uint8_t want_q = static_cast<uint8_t>((cur + prev) & 15u);
                    const uint8_t got_byte = got[k >> 1];
                    const uint8_t got_q = static_cast<uint8_t>((k & 1) ? (got_byte >> 4) : (got_byte & 15u));
                    if (got_q != want_q) {
                        fprintf(stderr, "chunk-boundary fold mismatch at k=%d: got=%u want=%u\\n", k, got_q, want_q);
                        return 1;
                    }
                }
                return 0;
            }
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "cuda_runtime.h").write_text(CUDA_STUB_H, encoding="utf-8")
            (tmp_path / "cuda_fp16.h").write_text(CUDA_FP16_STUB_H, encoding="utf-8")
            champ = tmp_path / "champion_cpu.cpp"
            champ.write_text(txt.replace("namespace {", "", 1).replace("}  // namespace", "", 1), encoding="utf-8")
            drv = tmp_path / "fold_test.cpp"
            drv.write_text(driver, encoding="utf-8")
            exe = tmp_path / "fold_test"
            build = subprocess.run([gxx, "-std=c++17", "-O2", "-I", str(tmp_path), str(drv), "-o", str(exe)], capture_output=True, text=True, env=_env())
            self.assertEqual(build.returncode, 0, f"fold regression build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, f"fold regression failed:\n{run.stdout}{run.stderr}")

    def test_cuda_champion_cxx_syntax_with_runtime_stubs(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("no C++ compiler for the CUDA syntax check")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_runtime.h").write_text(CUDA_STUB_H, encoding="utf-8")
            (Path(tmp) / "cuda_fp16.h").write_text(CUDA_FP16_STUB_H, encoding="utf-8")
            cpp = Path(tmp) / "champion_syntax.cpp"
            cpp.write_text(KERNEL_CU.read_text(encoding="utf-8"), encoding="utf-8")
            proc = subprocess.run([gxx, "-std=c++17", "-fsyntax-only", "-I", str(tmp), str(cpp)], capture_output=True, text=True, env=_env())
            self.assertEqual(proc.returncode, 0, f"C++ syntax check failed:\n{proc.stderr}")

    def test_registered_in_catalog_and_sync_check_ok(self) -> None:
        report = bench.run_sync_check(ARENA_ROOT)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")

    def test_new_source_files_within_loc_budget(self) -> None:
        for path in (ORACLE_C, KERNEL_CU):
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), 380, path.name)


class StqTrellisSm121(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if cuda_harness.find_nvcc() is None:
            raise unittest.SkipTest("GPU-only: no nvcc on this host")
        if not cuda_harness.has_sm121_gpu():
            raise unittest.SkipTest("GPU-only: no SM121 device on this host")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.so = Path(cls.tmp.name) / "stq_champion.so"
        built = cuda_harness.compile_shared_so(KERNEL_CU, cls.so, arch="sm_121a", extra_flags=("--use_fast_math",))
        assert built["spills_bytes"] == 0, "SM121a champion must stay spill-free"
        oracle_so = Path(cls.tmp.name) / "stq_oracle.so"
        proc = subprocess.run([_cc(), "-O3", "-shared", "-fpic", str(ORACLE_C), "-lm", "-o", str(oracle_so)], capture_output=True, text=True, env=_env())
        assert proc.returncode == 0, proc.stderr
        cls.gpu, cls.cpu, cls.cudart = ctypes.CDLL(str(cls.so)), ctypes.CDLL(str(oracle_so)), cuda_harness.load_cudart()
        for lib, syms in ((cls.gpu, ("stq_trellis_dense_cuda_launch", "stq_trellis_gate_up_fwht_cuda_launch")),
                          (cls.cpu, ("stq_trellis_dense_run", "stq_trellis_gate_up_fwht_run"))):
            for name in syms:
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
                if name.endswith("cuda_launch"):
                    fn.argtypes.append(ctypes.c_void_p)
                fn.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def _run_pair(self, T: int, N: int, K: int):
        rng = np.random.default_rng(27301)
        half = N // 2
        sym = rng.integers(0, 256, size=N * (K // 2), dtype=np.uint8)
        sg = rng.uniform(0.05, 0.45, size=half * (K // 16)).astype(np.float32)
        su = rng.uniform(0.05, 0.45, size=half * (K // 64)).astype(np.float32)
        x = rng.uniform(-1.0, 1.0, size=T * K).astype(np.float32)
        bufs = [cuda_harness.DeviceBuf(self.cudart, a.nbytes) for a in (sym, sg, su, x)]
        bufs += [cuda_harness.DeviceBuf(self.cudart, max(T * N, T * half) * 4) for _ in range(2)]
        for buf, arr in zip(bufs, (sym, sg, su, x)):
            buf.copy_from_bytes(arr.tobytes())
        args = (T, N, K, bufs[0].ptr, bufs[1].ptr, bufs[2].ptr, bufs[3].ptr)
        self.gpu.stq_trellis_dense_cuda_launch(*args, bufs[4].ptr, None)
        self.gpu.stq_trellis_gate_up_fwht_cuda_launch(*args, bufs[5].ptr, None)
        self.assertEqual(self.cudart.cudaDeviceSynchronize(), 0, "CUDA execution failed")
        dense = np.frombuffer(bufs[4].copy_to_bytes(T * N * 4), dtype=np.float32).copy()
        fused = np.frombuffer(bufs[5].copy_to_bytes(T * half * 4), dtype=np.float32).copy()
        for buf in reversed(bufs):
            buf.close()
        dense_ref, fused_ref = np.zeros(T * N, dtype=np.float32), np.zeros(T * half, dtype=np.float32)
        self.cpu.stq_trellis_dense_run(T, N, K, sym.ctypes.data, sg.ctypes.data, su.ctypes.data, x.ctypes.data, dense_ref.ctypes.data)
        self.cpu.stq_trellis_gate_up_fwht_run(T, N, K, sym.ctypes.data, sg.ctypes.data, su.ctypes.data, x.ctypes.data, fused_ref.ctypes.data)
        return dense, fused, dense_ref, fused_ref

    def test_dense_and_fused_match_oracle_within_tolerance(self) -> None:
        tol = SPEC["tolerances"]
        for (T, N, K) in ((1, 256, 128), (8, 256, 448), (64, 512, 128)):
            with self.subTest(T=T, N=N, K=K):
                dense, fused, dref, fref = self._run_pair(T, N, K)
                for got, ref in ((dense, dref), (fused, fref)):
                    self.assertLessEqual(float(np.max(np.abs(got - ref))), tol["max_abs_err"])
                    self.assertLessEqual(float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12)), tol["rel_l2"])

    def test_row_identity_across_T_1_to_64(self) -> None:
        N, K = 256, 128
        d64, f64, *_ = self._run_pair(64, N, K)
        for T in (1, 2, 3, 4, 5, 8, 13, 21, 32, 48, 64):
            with self.subTest(T=T):
                d, f, *_ = self._run_pair(T, N, K)
                self.assertTrue(np.array_equal(d[: T * N].view(np.uint32), d64[: T * N].view(np.uint32)))
                self.assertTrue(np.array_equal(f[: T * (N // 2)].view(np.uint32), f64[: T * (N // 2)].view(np.uint32)))

    def test_fused_matches_unfused_composition(self) -> None:
        T, N, K = 8, 256, 448
        dense, fused, *_ = self._run_pair(T, N, K)
        half = N // 2
        gate, up = dense.reshape(T, N)[:, :half], dense.reshape(T, N)[:, half:]
        h = (gate / (1.0 + np.exp(-gate))).astype(np.float32) * up
        for o in (1, 2, 4, 8, 16, 32, 64):
            blocks = h.reshape(T, half // 128, 128)
            out = blocks.copy()
            for j in range(128):
                if (j & o) == 0:
                    a, b_ = blocks[:, :, j], blocks[:, :, j ^ o]
                    out[:, :, j], out[:, :, j | o] = a + b_, a - b_
            h = out.reshape(T, half).astype(np.float32)
        unfused = (h * np.float32(0.08838834764831845)).reshape(-1)
        self.assertLessEqual(float(np.max(np.abs(fused - unfused))), SPEC["tolerances"]["max_abs_err"])


if __name__ == "__main__":
    unittest.main()
