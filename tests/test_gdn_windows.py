"""Bounded-window guards and SM121 parity for the windowed GDN prefill challenger.

Source-contract guards (4096-token rolling window loop, constant window-sized
scratch under a 70 MiB budget at H16 D128 for 4K/32K/256K tokens, exact FP32
state carry across 31/32/33 and 4095/4096/4097 boundaries, champion-verbatim
fallback dispatch, ABI parity, LoC caps, zero forbidden identifiers) plus a
bit-for-bit differential replay against the frozen SM121 champion whenever an
SM121 toolchain and device are available. Hosts without CUDA run only the
source checks; they never fake GPU results.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent
CHAL_DIR = (
    ARENA_ROOT / "submissions" / "recurrence" / "gdn_prefill_flashqla"
    / "cuda_sm121" / "gdn_windows"
)
CHAL_CU = CHAL_DIR / "challenger.cu"
COMMON_CUH = CHAL_DIR / "gdn_common.cuh"
PREP_CUH = CHAL_DIR / "gdn_prep_window.cuh"
RECUR_CUH = CHAL_DIR / "gdn_recur_window.cuh"
FALLBACK_CUH = CHAL_DIR / "gdn_fallback_paths.cuh"
BASE_CU = (
    ARENA_ROOT / "algorithms" / "recurrence" / "gdn_prefill_flashqla"
    / "backends" / "cuda_sm121" / "champion.cu"
)
NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_121a"]

# Spelled via literal concatenation so the guard file itself stays free of the tokens.
_FORBIDDEN = [
    ("U" "30L22", re.I), ("W" "247B", re.I), ("SP" "-", re.I),
    ("gx" "10", re.I), (r"\b" + "m" + "si" + r"\b", re.I),
]

CHUNK = 32
WIN_CHUNKS = 128
WIN_TOKENS = CHUNK * WIN_CHUNKS
D128 = 128
SCRATCH_BUDGET = 70 * 1024 * 1024


def _launcher_sig(text: str) -> str:
    m = re.search(
        r'extern\s+"C"\s+void\s+gdn_prefill_flashqla_cuda_launch\s*\(([^)]*)\)', text, re.S
    )
    assert m, "extern \"C\" launcher not found"
    return re.sub(r"\s+", " ", m.group(1)).strip()


def _scratch_bytes(seq: int, heads: int) -> int:
    """Window-capped scratch the challenger launcher allocates for a shape."""
    wch = min((seq + CHUNK - 1) // CHUNK, WIN_CHUNKS)
    hslab = 4 * wch * heads * CHUNK * D128 * 2
    a_slab = wch * heads * CHUNK * CHUNK * 2
    cg_slab = wch * heads * (CHUNK + 1) * 4
    state_carry = heads * D128 * D128 * 4
    return hslab + a_slab + cg_slab + state_carry


CUDA_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>
typedef void (*LaunchFn)(int, int, int, const float*, const float*, const float*,
                         const float*, const float*, const float*, float*, cudaStream_t);
static float det_val(size_t i, float s, float bias) {
    return sinf((float)i * 0.017f + bias) * s + cosf((float)i * 0.011f - bias) * s * 0.5f;
}
static int check_case(LaunchFn f_base, LaunchFn f_chal, const char* name,
                      int seq, int H, int D, int decay_mode) {
    std::vector<float> s0((size_t)H * D * D, 0.0f);
    std::vector<float> q((size_t)seq * H * D), k(q.size()), v(q.size());
    std::vector<float> alpha((size_t)seq * H), beta((size_t)seq * H);
    std::vector<float> ob(q.size(), 0.0f), oc(q.size(), 0.0f);
    for (size_t i = 0; i < s0.size(); ++i) s0[i] = det_val(i, 0.02f, 0.3f);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = det_val(i, 0.12f, 0.0f);
        k[i] = det_val(i, 0.12f, 1.1f);
        v[i] = det_val(i, 0.12f, 2.2f);
    }
    for (size_t i = 0; i < alpha.size(); ++i) {
        alpha[i] = (decay_mode == 1 && (i & 1u))
                       ? 0.05f
                       : 0.85f + 0.14f * fabsf(sinf((float)i * 0.13f));
        beta[i] = 0.15f + 0.25f * fabsf(cosf((float)i * 0.07f));
    }
    float *ds0, *dq, *dk, *dv, *da, *db, *dob, *doc;
    cudaMalloc(&ds0, s0.size() * 4); cudaMemcpy(ds0, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dk, k.size() * 4); cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dv, v.size() * 4); cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&da, alpha.size() * 4); cudaMemcpy(da, alpha.data(), alpha.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&db, beta.size() * 4); cudaMemcpy(db, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dob, ob.size() * 4); cudaMemset(dob, 0, ob.size() * 4);
    cudaMalloc(&doc, oc.size() * 4); cudaMemset(doc, 0, oc.size() * 4);
    f_base(seq, H, D, ds0, dq, dk, dv, da, db, dob, 0);
    f_chal(seq, H, D, ds0, dq, dk, dv, da, db, doc, 0);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "FAIL %s cuda error: %s\n", name, cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(ob.data(), dob, ob.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(oc.data(), doc, oc.size() * 4, cudaMemcpyDeviceToHost);
    size_t bitdiff = 0;
    for (size_t i = 0; i < ob.size(); ++i) {
        uint32_t ub, uc;
        memcpy(&ub, &ob[i], 4);
        memcpy(&uc, &oc[i], 4);
        bitdiff += (ub != uc) ? 1 : 0;
    }
    printf("PARITY %s seq=%d H=%d D=%d bitdiff=%zu/%zu\n", name, seq, H, D, bitdiff, ob.size());
    cudaFree(ds0); cudaFree(dq); cudaFree(dk); cudaFree(dv);
    cudaFree(da); cudaFree(db); cudaFree(dob); cudaFree(doc);
    return bitdiff ? 1 : 0;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    void* hb = dlopen(argv[1], RTLD_NOW);
    void* hc = dlopen(argv[2], RTLD_NOW);
    if (!hb || !hc) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    LaunchFn fb = (LaunchFn)dlsym(hb, "gdn_prefill_flashqla_cuda_launch");
    LaunchFn fc = (LaunchFn)dlsym(hc, "gdn_prefill_flashqla_cuda_launch");
    if (!fb || !fc) { fprintf(stderr, "dlsym failed\n"); return 1; }
    int rc = 0;
    rc |= check_case(fb, fc, "chunk_lo31",   31,    4, 128, 0);
    rc |= check_case(fb, fc, "chunk_exact32", 32,   4, 128, 0);
    rc |= check_case(fb, fc, "chunk_hi33",   33,    4, 128, 0);
    rc |= check_case(fb, fc, "win_lo4095",   4095, 16, 128, 0);
    rc |= check_case(fb, fc, "win_exact4096", 4096, 16, 128, 0);
    rc |= check_case(fb, fc, "win_hi4097",   4097, 16, 128, 0);
    rc |= check_case(fb, fc, "carry_decay",  4097, 16, 128, 1);
    rc |= check_case(fb, fc, "target_1024",  1024, 16, 128, 0);
    rc |= check_case(fb, fc, "d32_lo31",     31,    4,  32, 0);
    rc |= check_case(fb, fc, "d32_hi33",     33,    4,  32, 0);
    if (rc == 0) printf("ALL_GDN_WINDOWS_PARITY_PASS\n");
    return rc;
}
"""


def _nvcc_available() -> bool:
    if not shutil.which("nvcc"):
        return False
    if shutil.which("nvidia-smi") and subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True
    ).returncode != 0:
        return False
    return True


class GdnWindowsSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chal = CHAL_CU.read_text(encoding="utf-8")
        cls.common = COMMON_CUH.read_text(encoding="utf-8")
        cls.prep = PREP_CUH.read_text(encoding="utf-8")
        cls.recur = RECUR_CUH.read_text(encoding="utf-8")
        cls.fallback = FALLBACK_CUH.read_text(encoding="utf-8")
        cls.base = BASE_CU.read_text(encoding="utf-8")

    def test_file_inventory_and_loc_caps(self) -> None:
        for path in (CHAL_CU, COMMON_CUH, PREP_CUH, RECUR_CUH, FALLBACK_CUH, Path(__file__)):
            self.assertTrue(path.is_file(), path)
            self.assertLessEqual(
                len(path.read_text(encoding="utf-8").splitlines()), 400,
                f"{path.name} exceeds the 400 LoC cap",
            )

    def test_zero_forbidden_identifiers(self) -> None:
        for path in sorted(CHAL_DIR.iterdir()):
            texts = [(path, path.read_text(encoding="utf-8"))]
            texts.append((Path(__file__), Path(__file__).read_text(encoding="utf-8")))
            for where, text in texts:
                for token, flags in _FORBIDDEN:
                    self.assertIsNone(
                        re.search(token, text, flags),
                        f"forbidden identifier {token!r} in {where.name}",
                    )

    def test_window_constants_and_rolling_loop(self) -> None:
        self.assertIn("FG_WIN_CHUNKS = 128", self.common)
        self.assertIn("FG_WIN_TOKENS = FG_WIN_CHUNKS * FG_CHUNK", self.common)
        self.assertIn("gdn_common.cuh", self.chal)
        self.assertEqual(WIN_TOKENS, 4096)
        self.assertIn(
            "const int n_windows = (seq_len + FG_WIN_TOKENS - 1) / FG_WIN_TOKENS;", self.chal
        )
        self.assertIn("for (int w = 0; w < n_windows; ++w)", self.chal)
        self.assertIn("const int tok_base = w * FG_WIN_TOKENS;", self.chal)
        # Window kernels take the window extent plus the token base, so slabs are
        # window-relative while inputs/outputs use absolute token rows.
        self.assertRegex(self.prep, r"gdn_win_prep_d128_kernel\(\s*\n?\s*int w_seq, int tok_base, int H")
        self.assertRegex(self.recur, r"gdn_win_recur_pipe_kernel\(\s*\n?\s*int w_seq, int tok_base, int H")

    def test_constant_scratch_under_budget(self) -> None:
        # Allocation is capped by the window, never by the raw sequence length.
        self.assertIn(
            "n_chunks < FG_WIN_CHUNKS ? n_chunks : FG_WIN_CHUNKS", self.chal
        )
        self.assertNotIn("static_cast<size_t>(n_chunks) * H * FG_CHUNK", self.chal)
        budgets = {_scratch_bytes(seq, 16) for seq in (4096, 32768, 262144)}
        self.assertEqual(len(budgets), 1, "scratch must stay constant across 4K/32K/256K")
        self.assertLessEqual(
            budgets.pop(), SCRATCH_BUDGET,
            "window scratch exceeds the 70 MiB budget at H16 D128",
        )

    def test_exact_fp32_state_carry_across_boundaries(self) -> None:
        # Partial-chunk tail (covers 31/32/33) exists in both window kernels...
        tail = "(t0 + FG_CHUNK <= w_seq) ? FG_CHUNK : (w_seq - t0)"
        self.assertIn(tail, self.prep)
        self.assertIn(tail, self.recur)
        # ...and window tailing covers 4095/4096/4097 in the launcher.
        self.assertIn(
            "const int w_seq = (tok_base + FG_WIN_TOKENS <= seq_len)", self.chal
        )
        # State crosses windows as raw FP32 register bits: publish only under
        # save_state, stage the exact h_reg values, no half conversion anywhere
        # in the carry-out path, plain float4 stores into the carry buffer.
        self.assertIn("if (save_state != 0) {", self.recur)
        self.assertIn("s_stage[(kr0 + 0) * FG_CHUNK + nc] = h_reg[ks][0];", self.recur)
        self.assertIn("float4*>(state_out + st_head_off", self.recur)
        carry_block = self.recur[self.recur.index("if (save_state != 0)"):]
        self.assertIsNone(re.search(r"__float2half|half2", carry_block))
        self.assertIn("const float* st_in = (w == 0) ? state0 : g_gw_state;", self.chal)
        self.assertIn("(w + 1 < n_windows) ? 1 : 0", self.chal)

    def test_fallback_paths_verbatim_dispatch(self) -> None:
        # Same dispatch guards and launch geometry as the frozen champion.
        self.assertEqual(_launcher_sig(self.chal), _launcher_sig(self.base))
        guard = "if (seq_len <= 0 || H <= 0 || D <= 0) return;"
        self.assertIn(guard, self.chal)
        self.assertIn(guard, self.base)
        self.assertIn("gdn_win_fused_d32_kernel<<<H, 256, 0, stream>>>", self.chal)
        self.assertIn("flash_gdn2_fused_d32_kernel<<<H, 256, 0, stream>>>", self.base)
        self.assertIn("gdn_win_generic_kernel<<<H, D, smem_bytes, stream>>>", self.chal)
        self.assertIn("flash_gdn2_generic_kernel<<<H, D, smem_bytes, stream>>>", self.base)
        self.assertRegex(self.fallback, r"__global__ void __launch_bounds__\(256, 2\)\s*\n?gdn_win_fused_d32_kernel\(")
        self.assertRegex(self.fallback, r"__global__ void __launch_bounds__\(256, 2\)\s*\n?gdn_win_generic_kernel\(")

    def test_d128_dispatch_geometry(self) -> None:
        self.assertIn("dim3 prep_grid(static_cast<unsigned>(H), static_cast<unsigned>(w_chunks));", self.chal)
        self.assertIn("gdn_win_prep_d128_kernel<<<prep_grid, 256, 0, stream>>>", self.chal)
        self.assertIn("gdn_win_recur_pipe_kernel<<<rec_grid, 256, 0, stream>>>", self.chal)
        self.assertIn("dim3 rec_grid(static_cast<unsigned>(H), 4u);", self.chal)


@unittest.skipUnless(_nvcc_available(), "nvcc / SM121 device not available on this host")
class GdnWindowsSm121Parity(unittest.TestCase):
    def test_sm121_zero_spill_and_bitwise_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            obj = tmp_p / "chal.o"
            ptx = subprocess.run(
                [os.environ.get("NVCC", "nvcc"), *NVCC_FLAGS, "-Xptxas", "-v",
                 "-c", str(CHAL_CU), "-o", str(obj)],
                capture_output=True, text=True,
            )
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
                    [os.environ.get("NVCC", "nvcc"), *NVCC_FLAGS, "-shared",
                     "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
            bench_cu = tmp_p / "parity_bench.cu"
            bench_bin = tmp_p / "parity_bench"
            bench_cu.write_text(CUDA_BENCH_SRC, encoding="utf-8")
            rb = subprocess.run(
                [os.environ.get("NVCC", "nvcc"), "-O3", str(bench_cu), "-ldl", "-o", str(bench_bin)],
                capture_output=True, text=True,
            )
            self.assertEqual(rb.returncode, 0, rb.stderr)
            rr = subprocess.run([str(bench_bin), str(base_so), str(chal_so)],
                                capture_output=True, text=True)
            print("\n" + rr.stdout.strip())
            self.assertEqual(rr.returncode, 0, rr.stderr + "\n" + rr.stdout)
            self.assertIn("ALL_GDN_WINDOWS_PARITY_PASS", rr.stdout)
            self.assertEqual(len(re.findall(r"bitdiff=0/", rr.stdout)), 10, rr.stdout)


if __name__ == "__main__":
    unittest.main()
