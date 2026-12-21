"""Source contracts, C99 oracle regressions, and SM121 parity for attention_kv_layout."""

from __future__ import annotations

import ctypes, json, math, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402

CHAL_DIR = ARENA_ROOT / "submissions/attention/qsa_prefill_fa2/cuda_sm121/attention_kv_layout"
CHAL_CU, OPS_CUH = CHAL_DIR / "challenger.cu", CHAL_DIR / "kv_ops.cuh"
KERNEL_CUH, SMALL_CUH = CHAL_DIR / "kv_main_kernel.cuh", CHAL_DIR / "kv_small_kernel.cuh"
ALGO_DIR = ARENA_ROOT / "algorithms/attention/qsa_prefill_fa2"
BASE_CU = ALGO_DIR / "backends/cuda_sm121/champion.cu"
ORACLE_C = ALGO_DIR / "backends/cpu/champion.c"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
TOL = SPEC["tolerances"]
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a"]
F32P = ctypes.POINTER(ctypes.c_float)

# Spelled via literal concatenation so the guard file stays free of the tokens.
_FORBIDDEN = [
    ("U30" "L34", re.I), ("w" "241", re.I), ("SP" "-", re.I),
    ("gx" "10", re.I), (r"\b" + "m" "si" + r"\b", re.I),
]


def _cc() -> str:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"


def _launcher_sig(text: str) -> str:
    m = re.search(r'extern\s+"C"\s+void\s+qsa_prefill_fa2_cuda_launch\s*\(([^)]*)\)', text, re.S)
    assert m, "extern \"C\" launcher not found"
    return re.sub(r"\s+", " ", m.group(1)).strip()


def _swz(row: int, col: int, head_dim: int) -> int:
    chunks = head_dim >> 3
    mask = 7 if chunks >= 8 else chunks - 1
    return col ^ ((row & mask) << 3)


def _cast_global_swizzle(tk: int, d0: int) -> int:
    return d0 ^ ((tk & 7) << 3)


def _half_bits(x: np.float32) -> int:
    return int(np.float32(x).astype(np.float16).view(np.uint16))


def _pack_rne(a: float, b: float) -> int:
    return _half_bits(np.float32(a)) | (_half_bits(np.float32(b)) << 16)


def _causal_ref(q, k, v, qh, kvh):
    seq, D = q.shape[0], q.shape[2]
    scale = 1.0 / math.sqrt(D)
    mask = np.tril(np.ones((seq, seq), dtype=bool))
    out = np.empty((seq, qh, D), dtype=np.float64)
    for h in range(qh):
        s = (q[:, h, :].astype(np.float64) @ k[:, h // (qh // kvh), :].astype(np.float64).T) * scale
        s = np.where(mask, s, -np.inf)
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        out[:, h, :] = p @ v[:, h // (qh // kvh), :].astype(np.float64)
    return out


def _within_spec_tol(out, ref):
    diff = np.abs(out.astype(np.float64) - ref)
    assert diff.max() < TOL["max_abs_err"], f"max_abs_err {diff.max()} >= {TOL['max_abs_err']}"
    rel = float(np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-30))
    assert rel < TOL["rel_l2"], f"rel_l2 {rel} >= {TOL['rel_l2']}"


class AttentionKvLayoutSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chal = CHAL_CU.read_text(encoding="utf-8")
        cls.ops = OPS_CUH.read_text(encoding="utf-8")
        cls.kern = KERNEL_CUH.read_text(encoding="utf-8")
        cls.small = SMALL_CUH.read_text(encoding="utf-8")
        cls.base = BASE_CU.read_text(encoding="utf-8")
        cls.srcs = {"challenger.cu": cls.chal, "kv_ops.cuh": cls.ops,
                    "kv_main_kernel.cuh": cls.kern, "kv_small_kernel.cuh": cls.small}

    def test_files_present_and_size_bounded(self) -> None:
        for path in (CHAL_CU, OPS_CUH, KERNEL_CUH, SMALL_CUH):
            self.assertTrue(path.is_file(), path)
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), 400, path)

    def test_zero_forbidden_identifiers(self) -> None:
        for path in sorted(CHAL_DIR.iterdir()):
            text = path.read_text(encoding="utf-8")
            for token, flags in _FORBIDDEN:
                self.assertIsNone(re.search(token, text, flags), f"forbidden {token!r} in {path.name}")

    def test_no_standalone_d128_cast_pass(self) -> None:
        for name, text in self.srcs.items():
            self.assertIsNone(re.search(r"cast_kv", text), name)
            self.assertIsNone(re.search(r"\bk_h\b|\bv_h\b", text), name)
            self.assertIsNone(re.search(r"cudaMalloc|cudaFree|fa2_ensure_kv_half", text), name)
            self.assertIsNone(re.search(r"g_fa2_k[vh]", text), name)
        self.assertRegex(self.base, r"fa2_cast_kv_fp16_kernel<<<")
        self.assertEqual(len(re.findall(r"<<<", self.chal)), 4, "exactly the four dispatch launches")
        self.assertIsNone(re.search(r"<<<", self.kern))
        self.assertIsNone(re.search(r"<<<", self.small))
        self.assertIsNone(re.search(r"cp\.async", self.kern), "fused D128 kernel must not cp.async halves")
        self.assertNotIn("kv_head_off", self.kern)

    def test_fused_producer_contract(self) -> None:
        self.assertEqual(len(re.findall(r"produce_kv_tile\(sK, k,", self.kern)), 2)
        self.assertEqual(len(re.findall(r"produce_kv_tile\(sV, v,", self.kern)), 2)
        self.assertEqual(len(re.findall(r"fa2_swz_kv<HEAD_DIM>\(b, c8\)", self.kern)), 1)
        self.assertEqual(len(re.findall(r"__ldg\(reinterpret_cast<const float4\*>\(src \+ off", self.kern)), 2)
        self.assertRegex(
            self.kern,
            r"make_uint4\(\s*fa2_pack_fp16x2\(a4\.x, a4\.y\), fa2_pack_fp16x2\(a4\.z, a4\.w\),\s*"
            r"fa2_pack_fp16x2\(b4\.x, b4\.y\), fa2_pack_fp16x2\(b4\.z, b4\.w\)\)",
        )
        self.assertIn("make_uint4(0u, 0u, 0u, 0u)", self.kern)
        guard = self.kern.find("aliases the sK bytes")
        self.assertNotEqual(guard, -1)
        self.assertLess(self.kern.find("qdown1"), guard)
        self.assertLess(self.kern.find("__syncthreads();", guard), self.kern.find("produce_kv_tile(sK, k, 0)"))

    def test_rounding_point_and_consumer_unchanged(self) -> None:
        for text in (self.ops, self.kern, self.small, self.chal):
            self.assertIsNone(re.search(r"fa2_hf_sat", text))
        self.assertEqual(len(re.findall(r"__floats2half2_rn", self.ops)), 1)
        self.assertEqual(len(re.findall(r"__float2half_rn", self.ops)), 1)
        self.assertIn("ex2.approx.ftz.f32", self.ops)
        self.assertIn("ldmatrix.sync.aligned.m8n8.x4", self.ops)
        self.assertIn("mma.sync.aligned.m16n8k16", self.ops)
        self.assertRegex(self.kern, r"fa2_pack_fp16x2\(qt\[i\]\.x \* qup, qt\[i\]\.y \* qup\)")
        self.assertRegex(self.kern, r"fa2_ex2_f32\(fmaf\(s_acc\[nt\]\[0\], qdown0, -m_new0\)\)")

    def test_abi_metadata_and_dispatch_parity(self) -> None:
        self.assertIn('#include "kv_ops.cuh"', self.chal)
        self.assertIn('#include "kv_main_kernel.cuh"', self.chal)
        self.assertIn('#include "kv_small_kernel.cuh"', self.chal)
        self.assertEqual(_launcher_sig(self.chal), _launcher_sig(self.base))
        guard = "if (seq_len <= 0 || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;"
        self.assertIn(guard, self.chal)
        self.assertIn(guard, self.base)
        self.assertRegex(self.chal, r"fa2_cpasync_pipe_small_kernel<32, 8, 2><<<")
        self.assertRegex(self.chal, r"fa2_cpasync_pipe_small_kernel<64, 8, 2><<<")
        self.assertRegex(self.chal, r"fa2_fused_kv_layout_kernel<128, 8, 2><<<")
        self.assertRegex(self.chal, r"fa2_generic_kernel<<<grid, 32")
        self.assertIn("cuda_sm121", SPEC["target_backends"])
        self.assertEqual(SPEC["c_abi"]["symbol"], "qsa_prefill_fa2_run")
        self.assertEqual(bench.resolve_cuda_launch_symbol(CHAL_CU, SPEC, "qsa_prefill_fa2"), "qsa_prefill_fa2_cuda_launch")


class AttentionKvLayoutOracleRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        so = Path(cls._tmp.name) / "fa2_oracle.so"
        proc = subprocess.run(
            [_cc(), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ORACLE_C), "-lm", "-o", str(so)],
            capture_output=True, text=True, env={**os.environ, "CCACHE_DISABLE": "1"},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CPU oracle build failed:\n{proc.stderr}")
        lib = ctypes.CDLL(str(so))
        cls.fn = lib.qsa_prefill_fa2_run
        cls.fn.restype = None
        cls.fn.argtypes = [ctypes.c_int] * 4 + [F32P] * 4

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run_oracle(self, q, k, v, kvh):
        seq, qh, D = q.shape
        out = np.zeros_like(q)
        self.fn(seq, qh, kvh, D, q.ctypes.data_as(F32P), k.ctypes.data_as(F32P),
                v.ctypes.data_as(F32P), out.ctypes.data_as(F32P))
        return out

    @staticmethod
    def _inputs(seq, qh, kvh, D, seed):
        rng = np.random.default_rng(seed)
        q = rng.uniform(-0.5, 0.5, size=(seq, qh, D)).astype(np.float32)
        k = rng.uniform(-0.5, 0.5, size=(seq, kvh, D)).astype(np.float32)
        v = rng.uniform(-0.5, 0.5, size=(seq, kvh, D)).astype(np.float32)
        return q, k, v

    def test_swizzle_indices_invert_and_match_cast_kernel(self) -> None:
        for head_dim in (64, 128):
            for b in range(32):
                cols = {_swz(b, c8, head_dim) for c8 in range(0, head_dim, 8)}
                self.assertEqual(len(cols), head_dim >> 3, head_dim)
                for c8 in range(0, head_dim, 8):
                    self.assertEqual(_swz(b, _swz(b, c8, head_dim), head_dim), c8)
        for t0 in (0, 32, 64, 96):
            for b in range(32):
                for d0 in range(0, 128, 8):
                    self.assertEqual(
                        _swz(b, d0, 128), _cast_global_swizzle(t0 + b, d0),
                        f"fused swizzle destination must equal the frozen cast layout (t0={t0}, b={b})",
                    )

    def test_fp16_rne_rounding_semantics(self) -> None:
        cases = [(1.0, -2.0), (0.0, -0.0), (0.00048828125, 0.00048828125),
                 (1.00048828125, 1.00146484375), (2.0 ** -25, 3.0 * 2.0 ** -25),
                 (65504.0, 65520.0), (-65520.0, 1e39)]
        for a, b in cases:
            packed = _pack_rne(a, b)
            lo = np.uint16(packed & 0xFFFF).view(np.float16).astype(np.float32)
            hi = np.uint16(packed >> 16).view(np.float16).astype(np.float32)
            with np.errstate(over="ignore"):
                self.assertEqual(float(lo), float(np.float32(a).astype(np.float16)))
                self.assertEqual(float(hi), float(np.float32(b).astype(np.float16)))
        self.assertEqual(_pack_rne(65520.0, -65520.0) & 0xFFFF, 0x7C00)
        self.assertEqual(_pack_rne(65520.0, -65520.0) >> 16, 0xFC00)
        self.assertEqual(_pack_rne(2.0 ** -25, 0.25) & 0xFFFF, 0x0000)
        self.assertEqual(_pack_rne(1.00048828125, 0.0) & 0xFFFF, 0x3C00)

    def test_boundary_token_tile_shapes(self) -> None:
        for seq in (15, 16, 17, 31, 32, 33, 63, 64, 65):
            q, k, v = self._inputs(seq, 4, 2, 32, 100 + seq)
            _within_spec_tol(self._run_oracle(q, k, v, 2), _causal_ref(q, k, v, 4, 2))

    def test_gqa_grouping(self) -> None:
        for qh, kvh, seq, D in ((8, 1, 48, 64), (4, 4, 48, 32), (16, 2, 66, 32)):
            q, k, v = self._inputs(seq, qh, kvh, D, 900 + qh)
            _within_spec_tol(self._run_oracle(q, k, v, kvh), _causal_ref(q, k, v, qh, kvh))
        q, k, v = self._inputs(32, 8, 2, 32, 908)
        out = self._run_oracle(q, k, v, 2).view(np.uint32)
        self.assertFalse((out[:, 0, :] == out[:, 1, :]).all())
        self.assertFalse((out[:, 0, :] == out[:, 4, :]).all())

    def test_final_bits_determinism_and_signed_zeros(self) -> None:
        q, k, v = self._inputs(40, 4, 2, 32, 707)
        self.assertTrue((self._run_oracle(q, k, v, 2).view(np.uint32)
                         == self._run_oracle(q, k, v, 2).view(np.uint32)).all())
        v_neg = np.full((40, 2, 32), np.float32(-0.0), dtype=np.float32)
        bits_neg = self._run_oracle(q, k, v_neg, 2).view(np.uint32)
        self.assertTrue((bits_neg == 0x00000000).all())

    def test_d128_target_geometry_longer_context(self) -> None:
        q, k, v = self._inputs(512, 32, 4, 128, 555)
        _within_spec_tol(self._run_oracle(q, k, v, 4), _causal_ref(q, k, v, 32, 4))


CUDA_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>
typedef void (*LaunchFn)(int, int, int, int, const float*, const float*, const float*,
                         float*, cudaStream_t);
static int check_case(LaunchFn fb, LaunchFn fc, const char* name,
                      int seq, int qh, int kvh, int mode) {
    const int D = 128;
    std::vector<float> q((size_t)seq * qh * D), k((size_t)seq * kvh * D), v(k.size());
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = 0.4f * sinf((float)i * 0.013f) + 0.2f * cosf((float)(i % 97u) * 0.07f);
    for (size_t i = 0; i < k.size(); ++i) {
        const long t = (long)(i / ((size_t)kvh * D));
        float s = 0.4f * sinf((float)i * 0.017f);
        if (mode == 1) s = 0.05f;
        else if (mode == 2) s += 0.004f * (float)t;
        else if (mode == 3) s -= 0.004f * (float)t;
        k[i] = s;
    }
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (mode == 4) ? -0.0f
            : 0.4f * sinf((float)i * 0.011f + 1.3f) + 0.2f * cosf((float)(i % 89u) * 0.05f);
    }
    if (mode == 5) {
        q[5 * qh * D] = nanf("");
        k[9 * kvh * D] = INFINITY;
        v[13 * kvh * D] = -INFINITY;
    }
    float *dq, *dk, *dv, *db, *dc;
    cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dk, k.size() * 4); cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dv, v.size() * 4); cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&db, q.size() * 4); cudaMemset(db, 0, q.size() * 4);
    cudaMalloc(&dc, q.size() * 4); cudaMemset(dc, 0, q.size() * 4);
    fb(seq, qh, kvh, D, dq, dk, dv, db, 0);
    fc(seq, qh, kvh, D, dq, dk, dv, dc, 0);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "FAIL %s cuda error: %s\n", name, cudaGetErrorString(err));
        return 1;
    }
    std::vector<float> ob(q.size()), oc(q.size());
    cudaMemcpy(ob.data(), db, ob.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(oc.data(), dc, oc.size() * 4, cudaMemcpyDeviceToHost);
    size_t bitdiff = 0;
    for (size_t i = 0; i < ob.size(); ++i) {
        uint32_t ub, uc;
        memcpy(&ub, &ob[i], 4); memcpy(&uc, &oc[i], 4);
        bitdiff += (ub != uc) ? 1 : 0;
    }
    printf("PARITY %s seq=%d qh=%d kvh=%d mode=%d bitdiff=%zu/%zu\n",
           name, seq, qh, kvh, mode, bitdiff, ob.size());
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(db); cudaFree(dc);
    return bitdiff ? 1 : 0;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    void* hb = dlopen(argv[1], RTLD_NOW);
    void* hc = dlopen(argv[2], RTLD_NOW);
    if (!hb || !hc) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    LaunchFn fb = (LaunchFn)dlsym(hb, "qsa_prefill_fa2_cuda_launch");
    LaunchFn fc = (LaunchFn)dlsym(hc, "qsa_prefill_fa2_cuda_launch");
    if (!fb || !fc) { fprintf(stderr, "dlsym failed\n"); return 1; }
    int rc = 0;
    rc |= check_case(fb, fc, "partial33", 33, 8, 2, 0);
    rc |= check_case(fb, fc, "causal65", 65, 8, 2, 0);
    rc |= check_case(fb, fc, "equal_max", 128, 32, 4, 1);
    rc |= check_case(fb, fc, "max_grow", 128, 32, 4, 2);
    rc |= check_case(fb, fc, "max_shrink", 128, 32, 4, 3);
    rc |= check_case(fb, fc, "signed_zero", 96, 8, 4, 4);
    rc |= check_case(fb, fc, "nonfinite", 160, 8, 4, 5);
    rc |= check_case(fb, fc, "group1", 96, 4, 4, 0);
    rc |= check_case(fb, fc, "target2048", 2048, 32, 4, 0);
    if (rc == 0) printf("ALL_ATTENTION_KV_LAYOUT_PARITY_PASS\n");
    return rc;
}
"""


class AttentionKvLayoutSm121Parity(unittest.TestCase):
    def test_sm121_bitwise_parity_vs_frozen_baseline(self) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not installed on this host")
        if shutil.which("nvidia-smi") and subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True
        ).returncode != 0:
            self.skipTest("no CUDA device visible")
        strict = os.environ.get("NIE_STRICT_PTX", "0") == "1"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            obj = tmp_p / "chal.o"
            ptx = subprocess.run(
                [nvcc, *NVCC_FLAGS, "-Xptxas", "-v", "-c", str(CHAL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
            if ptx.returncode != 0 and not strict and "sm_121" in (ptx.stderr + ptx.stdout).lower():
                self.skipTest("toolchain predates the SM121 target and NIE_STRICT_PTX is unset")
            self.assertEqual(ptx.returncode, 0, ptx.stderr)
            for line in ptx.stderr.splitlines():
                for pat in (r"(\d+) bytes stack frame", r"(\d+) bytes spill stores",
                            r"(\d+) bytes spill loads"):
                    m = re.search(pat, line)
                    if m:
                        self.assertEqual(int(m.group(1)), 0, f"spills detected: {line}")
            base_so = tmp_p / "libbase.so"
            chal_so = tmp_p / "libchal.so"
            for src, so in ((BASE_CU, base_so), (CHAL_CU, chal_so)):
                r = subprocess.run(
                    [nvcc, *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
            bench_cu = tmp_p / "parity_bench.cu"
            bench_bin = tmp_p / "parity_bench"
            bench_cu.write_text(CUDA_BENCH_SRC, encoding="utf-8")
            rb = subprocess.run(
                [nvcc, "-O3", str(bench_cu), "-ldl", "-o", str(bench_bin)],
                capture_output=True, text=True,
            )
            self.assertEqual(rb.returncode, 0, rb.stderr)
            rr = subprocess.run([str(bench_bin), str(base_so), str(chal_so)],
                                capture_output=True, text=True)
            print("\n" + rr.stdout.strip())
            self.assertEqual(rr.returncode, 0, rr.stderr + "\n" + rr.stdout)
            self.assertIn("ALL_ATTENTION_KV_LAYOUT_PARITY_PASS", rr.stdout)
            self.assertEqual(len(re.findall(r"bitdiff=0/", rr.stdout)), 9, rr.stdout)


if __name__ == "__main__":
    unittest.main()
