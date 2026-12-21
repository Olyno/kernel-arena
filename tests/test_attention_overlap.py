"""Guards and regressions for the attention_overlap qsa_prefill_fa2 challenger.

Source-contract guards for the single-buffer softmax/PV overlap schedule (decoupled
K prefetch, full-copy wait between the register-only softmax and PV, the added sK
staging barrier, no ping-pong double buffer), byte-identity of every frozen
fragment against the champion, ABI/dispatch parity, C99-oracle behavioral cases,
and an SM121 bit-for-bit replay against the frozen champion; NIE_STRICT_PTX=1 turns
a missing CUDA setup into a failure, never a skip.
"""

from __future__ import annotations

import ctypes, json, math, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402

CHAL_DIR = (
    ARENA_ROOT / "submissions" / "attention" / "qsa_prefill_fa2" / "cuda_sm121" / "attention_overlap"
)
CHAL_CU = CHAL_DIR / "challenger.cu"
OPS_CUH = CHAL_DIR / "overlap_ops.cuh"
SMALL_CUH = CHAL_DIR / "overlap_small_kernel.cuh"
KERNEL_CUH = CHAL_DIR / "overlap_main_kernel.cuh"
ALGO_DIR = ARENA_ROOT / "algorithms" / "attention" / "qsa_prefill_fa2"
BASE_CU = ALGO_DIR / "backends" / "cuda_sm121" / "champion.cu"
ORACLE_C = ALGO_DIR / "backends" / "cpu" / "champion.c"
SPEC = json.loads((ALGO_DIR / "spec.json").read_text(encoding="utf-8"))
TOL = SPEC["tolerances"]
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a"]
F32P = ctypes.POINTER(ctypes.c_float)

# Spelled via literal concatenation so the guard file itself stays free of the tokens.
_FORBIDDEN = [
    ("U30" "L3", re.I), ("W2" "40", re.I), ("SP" "-", re.I), ("w1" "86", re.I),
    ("gx" "10", re.I), (r"\b" + "m" "si" + r"\b", re.I),
]

MAIN_SIG = "__global__ void __launch_bounds__(256, MIN_CTAS_SM)\nfa2_sq48_min2_opt_kernel("
CAST_SIG = "__global__ void __launch_bounds__(256, 4) fa2_cast_kv_fp16_kernel("
OPS_FUNCS = [
    "__device__ __forceinline__ float fa2_warp_max(float v) {",
    "__device__ __forceinline__ unsigned fa2_pack_fp16x2(float a, float b) {",
    "__device__ __forceinline__ float fa2_ex2_f32(float x) {",
    "__device__ __forceinline__ unsigned fa2_smem_addr(const void* p) {",
    "__device__ __forceinline__ void fa2_ldmatrix_x4(",
    "__device__ __forceinline__ void fa2_ldmatrix_x4_trans(",
    "__device__ __forceinline__ void fa2_mma_m16n8k16_fp16(",
    "__device__ __forceinline__ void fa2_cp16_ca_z(void* dst, const void* src, bool pred) {",
    "__device__ __forceinline__ void fa2_kv_commit() {",
    "template <int N>\n__device__ __forceinline__ void fa2_kv_wait() {",
    "template <int HEAD_DIM>\n__device__ __forceinline__ int fa2_swz_kv(int row, int col_b16) {",
]
SMALL_FUNCS = [
    "__device__ __forceinline__ unsigned short fa2_f32_to_fp16_bits(float x) {",
    "__device__ __forceinline__ void fa2_cp_async16(void* smem_dst, const void* gmem_src) {",
    "__device__ __forceinline__ void fa2_cp_commit() {",
    "template <int N>\n__device__ __forceinline__ void fa2_cp_wait() {",
    "__global__ void __launch_bounds__(256, MIN_CTAS_SM)\nfa2_cpasync_pipe_small_kernel(",
    "__global__ void __launch_bounds__(256, 2)\nfa2_generic_kernel(",
]


def _cc() -> str:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"


def _launcher_sig(text: str) -> str:
    m = re.search(r'extern\s+"C"\s+void\s+qsa_prefill_fa2_cuda_launch\s*\(([^)]*)\)', text, re.S)
    assert m, "extern \"C\" launcher not found"
    return re.sub(r"\s+", " ", m.group(1)).strip()


def _norm(t: str) -> str:
    t = re.sub(r"//[^\n]*", "", t)
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    return " ".join(t.split())


def _func(text: str, marker: str) -> str:
    i = text.index(marker)
    return _norm(text[i:text.index("\n}\n", i) + 3])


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


class AttentionOverlapSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chal = CHAL_CU.read_text(encoding="utf-8")
        cls.ops = OPS_CUH.read_text(encoding="utf-8")
        cls.small = SMALL_CUH.read_text(encoding="utf-8")
        cls.kern = KERNEL_CUH.read_text(encoding="utf-8")
        cls.base = BASE_CU.read_text(encoding="utf-8")

    def test_files_present_and_size_bounded(self) -> None:
        for path, cap in ((CHAL_CU, 350), (OPS_CUH, 400), (SMALL_CUH, 400), (KERNEL_CUH, 400)):
            self.assertTrue(path.is_file(), path)
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), cap, path)

    def test_zero_forbidden_identifiers(self) -> None:
        for path in sorted(CHAL_DIR.iterdir()):
            text = path.read_text(encoding="utf-8")
            for token, flags in _FORBIDDEN:
                self.assertIsNone(
                    re.search(token, text, flags),
                    f"forbidden identifier {token!r} in {path.name}",
                )

    def test_frozen_fragments_match_champion(self) -> None:
        for marker in OPS_FUNCS:
            self.assertEqual(_func(self.ops, marker), _func(self.base, marker), marker[:60])
        for marker in SMALL_FUNCS:
            self.assertEqual(_func(self.small, marker), _func(self.base, marker), marker[:60])
        self.assertEqual(_func(self.kern, CAST_SIG), _func(self.base, CAST_SIG), "cast kernel")

    def test_schedule_single_buffer_moved_wait(self) -> None:
        main, base = _func(self.kern, MAIN_SIG), _func(self.base, MAIN_SIG)
        self.assertIn("unsigned short sK[BC][HEAD_DIM];", main)
        self.assertIn("unsigned short sV[BC][HEAD_DIM];", main)
        self.assertEqual(main.count("__shared__"), 3)
        for tok in ("sK2", "sV2", "sK[2]", "sV[2]", "ping", "pong"):
            self.assertNotIn(tok, main)
        # Exactly one barrier more than the frozen baseline: the sK staging barrier
        # that lets the K prefetch issue without the full-copy wait.
        self.assertEqual(main.count("__syncthreads();"), base.count("__syncthreads();") + 1)
        self.assertEqual(main.count("fa2_kv_wait<1>()"), 1)
        self.assertEqual(main.count("fa2_kv_wait<0>()"), 1)
        i_k = main.index("load_k_tile(tile + 1)")
        i_wait0 = main.index("fa2_kv_wait<0>()")
        self.assertLess(i_k, i_wait0, "K prefetch must be issued before the full-copy wait")
        self.assertLess(main.index("unsigned pa[2][4];"), main.index("full_tile = (q_row0 + 15"),
                        "p-packs must be hoisted above the softmax branch")
        self.assertLess(main.rfind("l_row[1] = l_row[1] * alpha1 + rsum1"), i_wait0,
                        "softmax must finish before the pre-PV wait")
        self.assertLess(i_wait0, main.index("fa2_ldmatrix_x4_trans("),
                        "full-copy wait must sit directly before PV")
        between = main[i_k + len("load_k_tile(tile + 1)"):i_wait0]
        for tok in ("__syncthreads", "sK[", "sV[", "sQ["):
            self.assertNotIn(tok, between, "softmax between K issue and PV must be register-only")
        self.assertRegex(main, r"__syncthreads\(\);\s*if \(tile \+ 1 < n_tiles\) \{\s*load_k_tile\(tile \+ 1\);")
        self.assertRegex(main, r"__syncthreads\(\);\s*if \(tile \+ 1 < n_tiles\) \{\s*load_v_tile\(tile \+ 1\);")
        self.assertRegex(main, r"fa2_kv_wait<0>\(\);\s*__syncthreads\(\);")

    def test_abi_metadata_and_dispatch_parity(self) -> None:
        for frag in ('overlap_ops.cuh', 'overlap_small_kernel.cuh', 'overlap_main_kernel.cuh'):
            self.assertIn(f'#include "{frag}"', self.chal)
        self.assertEqual(_launcher_sig(self.chal), _launcher_sig(self.base))
        guard = "if (seq_len <= 0 || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;"
        self.assertIn(guard, self.chal)
        self.assertIn(guard, self.base)
        self.assertRegex(self.chal, r"fa2_cpasync_pipe_small_kernel<32, 8, 2><<<")
        self.assertRegex(self.chal, r"fa2_cpasync_pipe_small_kernel<64, 8, 2><<<")
        self.assertRegex(self.chal, r"fa2_cast_kv_fp16_kernel<<<")
        self.assertRegex(self.chal, r"fa2_sq48_min2_opt_kernel<128, 8, 2><<<")
        self.assertRegex(self.chal, r"fa2_generic_kernel<<<")
        self.assertIn("cuda_sm121", SPEC["target_backends"])
        self.assertEqual(SPEC["c_abi"]["symbol"], "qsa_prefill_fa2_run")
        self.assertEqual(
            bench.resolve_cuda_launch_symbol(CHAL_CU, SPEC, "qsa_prefill_fa2"),
            "qsa_prefill_fa2_cuda_launch",
        )


class AttentionOverlapOracleRegressions(unittest.TestCase):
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

    def test_odd_tiles_and_causal_boundaries(self) -> None:
        for seq in (17, 31, 32, 33, 63, 64, 65, 97):
            q, k, v = self._inputs(seq, 4, 2, 32, 200 + seq)
            _within_spec_tol(self._run_oracle(q, k, v, 2), _causal_ref(q, k, v, 4, 2))

    def test_masked_tail_tile_rows(self) -> None:
        q, k, v = self._inputs(33, 8, 1, 64, 410)
        out = self._run_oracle(q, k, v, 1)
        _within_spec_tol(out, _causal_ref(q, k, v, 8, 1))
        self.assertTrue((out[32, :, :] != 0.0).any(), "single-column tail tile must contribute")
        q, k, v = self._inputs(1, 4, 2, 32, 411)
        _within_spec_tol(self._run_oracle(q, k, v, 2), _causal_ref(q, k, v, 4, 2))

    def test_short_and_long_d128_sequences(self) -> None:
        q, k, v = self._inputs(16, 8, 2, 128, 420)
        _within_spec_tol(self._run_oracle(q, k, v, 2), _causal_ref(q, k, v, 8, 2))
        q, k, v = self._inputs(512, 32, 4, 128, 555)
        _within_spec_tol(self._run_oracle(q, k, v, 4), _causal_ref(q, k, v, 32, 4))

    def test_multi_tile_growing_max_with_masked_tail(self) -> None:
        seq, qh, kvh, D = 257, 32, 4, 128
        rng = np.random.default_rng(257)
        q, _, v = self._inputs(seq, qh, kvh, D, 258)
        base = rng.uniform(-0.5, 0.5, size=(kvh, D)).astype(np.float32)
        t = np.arange(seq, dtype=np.float32)[:, None, None]
        k = (base[None] * (0.2 + 0.05 * t)).astype(np.float32)
        qq = np.empty((seq, qh, D), dtype=np.float32)
        for h in range(qh):
            qq[:, h, :] = k[:, h // (qh // kvh), :]
        _within_spec_tol(self._run_oracle(qq, k, v, kvh), _causal_ref(qq, k, v, qh, kvh))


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
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = (mode == 4) ? -0.0f : 0.4f * sinf((float)i * 0.011f + 1.3f) + 0.2f * cosf((float)(i % 89u) * 0.05f);
    if (mode == 5) { q[5 * qh * D] = nanf(""); k[9 * kvh * D] = INFINITY; v[13 * kvh * D] = -INFINITY; }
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
    if (err != cudaSuccess) { fprintf(stderr, "FAIL %s cuda error: %s\n", name, cudaGetErrorString(err)); return 1; }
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
    rc |= check_case(fb, fc, "single", 1, 8, 2, 0);
    rc |= check_case(fb, fc, "partial33", 33, 8, 2, 0);
    rc |= check_case(fb, fc, "causal65", 65, 8, 2, 0);
    rc |= check_case(fb, fc, "tail257", 257, 32, 4, 2);
    rc |= check_case(fb, fc, "equal_max", 128, 32, 4, 1);
    rc |= check_case(fb, fc, "max_grow", 128, 32, 4, 2);
    rc |= check_case(fb, fc, "max_shrink", 128, 32, 4, 3);
    rc |= check_case(fb, fc, "signed_zero", 96, 8, 4, 4);
    rc |= check_case(fb, fc, "nonfinite", 160, 8, 4, 5);
    rc |= check_case(fb, fc, "group1", 96, 4, 4, 0);
    rc |= check_case(fb, fc, "target2048", 2048, 32, 4, 0);
    if (rc == 0) printf("ALL_ATTENTION_OVERLAP_PARITY_PASS\n");
    return rc;
}
"""

PARITY_CASES = 11


class AttentionOverlapSm121Parity(unittest.TestCase):
    def test_sm121_bitwise_parity_vs_frozen_baseline(self) -> None:
        strict = os.environ.get("NIE_STRICT_PTX", "0") == "1"
        nvcc = shutil.which("nvcc")
        if not nvcc:
            if strict:
                self.fail("NIE_STRICT_PTX=1 forbids skipping SM121 parity: no local nvcc")
            self.skipTest("nvcc not installed on this machine")
        if shutil.which("nvidia-smi") and subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True
        ).returncode != 0:
            if strict:
                self.fail("NIE_STRICT_PTX=1 forbids skipping SM121 parity: no CUDA device")
            self.skipTest("no CUDA device visible")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ptx = subprocess.run([nvcc, *NVCC_FLAGS, "-Xptxas", "-v", "-c", str(CHAL_CU),
                                  "-o", str(tmp_p / "chal.o")], capture_output=True, text=True)
            self.assertEqual(ptx.returncode, 0, ptx.stderr)
            for line in ptx.stderr.splitlines():
                m = re.search(r"(\d+) bytes (?:stack frame|spill stores|spill loads)", line)
                if m:
                    self.assertEqual(int(m.group(1)), 0, f"spills detected: {line}")
            base_so, chal_so = tmp_p / "libbase.so", tmp_p / "libchal.so"
            for src, so in ((BASE_CU, base_so), (CHAL_CU, chal_so)):
                r = subprocess.run([nvcc, *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            bench_cu, bench_bin = tmp_p / "parity_bench.cu", tmp_p / "parity_bench"
            bench_cu.write_text(CUDA_BENCH_SRC, encoding="utf-8")
            rb = subprocess.run([nvcc, "-O3", str(bench_cu), "-ldl", "-o", str(bench_bin)],
                                capture_output=True, text=True)
            self.assertEqual(rb.returncode, 0, rb.stderr)
            rr = subprocess.run([str(bench_bin), str(base_so), str(chal_so)], capture_output=True, text=True)
            print("\n" + rr.stdout.strip())
            self.assertEqual(rr.returncode, 0, rr.stderr + "\n" + rr.stdout)
            self.assertIn("ALL_ATTENTION_OVERLAP_PARITY_PASS", rr.stdout)
            self.assertEqual(len(re.findall(r"PARITY ", rr.stdout)), PARITY_CASES, rr.stdout)
            self.assertEqual(len(re.findall(r"bitdiff=0/", rr.stdout)), PARITY_CASES, rr.stdout)


if __name__ == "__main__":
    unittest.main()
