"""Packed INT8 KV roundtrip suite for quantization/kv_quant_pack (`kv_roundtrip`)."""

from __future__ import annotations

import ctypes, json, re, shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KV = ROOT / "algorithms" / "quantization" / "kv_quant_pack"
CHAL_DIR = ROOT / "submissions" / "quantization" / "kv_quant_pack" / "cuda_sm121" / "kv_roundtrip"
CHAL_CU, BASE_CU, CPU_C = CHAL_DIR / "challenger.cu", KV / "backends" / "cuda_sm121" / "champion.cu", KV / "backends" / "cpu" / "champion.c"
SPEC = json.loads((KV / "spec.json").read_text())
TOL, LOC_CAP = SPEC["tolerances"], 380
_FORBIDDEN = tuple(re.compile(r"\b" + p + r"\b", re.I) for p in ("U" "30L36", "W" "264", "gx" "10", "m" "si")) + (re.compile("SP" "-" + r"\d"),)
NVCC_FLAGS = ["-O3", "-arch=sm_121a"]  # No --use_fast_math: IEEE div/rintf required.

def _cuda_ready() -> bool:
    if not shutil.which("nvcc"): return False
    smi = shutil.which("nvidia-smi")
    return not (smi and subprocess.run([smi, "-L"], capture_output=True).returncode != 0)

def _sig(text: str, symbol: str) -> str:
    m = re.search(r'extern\s+"C"\s+void\s+' + symbol + r"\s*\(([^)]*)\)", text, re.S)
    assert m, f'extern "C" launcher {symbol} not found'
    return re.sub(r"\s+", " ", m.group(1)).strip()

def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)

def _quant(x2d: np.ndarray):
    with np.errstate(all="ignore"):
        amax = np.fmax(np.float32(0.0), np.fmax.reduce(np.abs(x2d), axis=1))
        inv = np.where(amax > np.float32(0.0), np.float32(127.0) / amax, np.float32(0.0))
        codes = np.rint(np.fmax(np.float32(-127.0), np.fmin(np.float32(127.0), x2d * inv[:, None]))).astype(np.int8)
        q = codes.astype(np.float32)
    return codes, q * (amax * np.float32(1.0 / 127.0))[:, None], q * (amax / np.float32(127.0))[:, None]

def _mix(n: int, rng: np.random.Generator, extreme: bool) -> np.ndarray:
    v = rng.uniform(-1.5, 1.5, size=n).astype(np.float32)
    if extreme:
        idx = np.arange(n)
        v[(idx % 53) == 7], v[(idx % 61) == 11], v[(idx % 83) == 29] = 0.0, -0.0, np.float32(127.0)
        v[(idx % 67) == 13] = np.float32(3.0e38) * np.where((idx[(idx % 67) == 13] & 1), -1.0, 1.0)
        v[(idx % 71) == 17], v[(idx % 73) == 19] = np.float32(1e-39), np.float32(-1e-39)
    return v

class TestSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chal, cls.base = CHAL_CU.read_text("utf-8"), BASE_CU.read_text("utf-8")

    def _files(self):
        return [p for p in sorted(CHAL_DIR.iterdir()) if p.is_file()] + [Path(__file__)]

    def test_inventory_and_loc_caps(self) -> None:
        self.assertTrue([p for p in self._files() if p.parent == CHAL_DIR])
        for path in self._files():
            self.assertLessEqual(len(path.read_text("utf-8").splitlines()), LOC_CAP, f"{path.name} exceeds {LOC_CAP} LoC")

    def test_zero_forbidden_identifiers(self) -> None:
        for path in self._files():
            txt = path.read_text("utf-8")
            for tok in _FORBIDDEN: self.assertIsNone(re.search(tok, txt), f"forbidden token in {path.name}")

    def test_multiply_form_scale_no_division(self) -> None:
        code = "\n".join(line.split("//")[0] for line in self.chal.splitlines())
        self.assertIn("constexpr float kInv127 = 1.0f / 127.0f;", code)
        self.assertEqual(self.chal.count("scales[g_idx] = amax * kInv127;"), 2)
        self.assertNotRegex(code, r"scales\[[^\]]*\]\s*=\s*[^;]*\s/\s[^;]*;")
        self.assertNotIn("__fdiv_rn(amax", code)

    def test_two_stage_contract(self) -> None:
        for k in ("kv_rt_pack_g64_kernel", "kv_rt_unpack_g64_kernel", "kv_rt_pack_fb_kernel", "kv_rt_unpack_fb_kernel"):
            self.assertIn(k, self.chal)
        fused = self.chal[self.chal.index("kv_quant_pack_cuda_launch"):]
        self.assertIn("kv_roundtrip_pack_cuda_launch(", fused)
        self.assertIn("kv_roundtrip_unpack_cuda_launch(", fused)
        self.assertNotIn("<<<", fused)

    def test_stream_ordered_buffers_no_globals(self) -> None:
        self.assertEqual((self.chal.count("cudaMallocAsync"), self.chal.count("cudaFreeAsync")), (2, 3))
        self.assertNotRegex(self.chal, r"cudaMalloc\s*\(")
        self.assertNotRegex(self.chal, r"__device__|__constant__")

    def test_degenerate_guards(self) -> None:
        self.assertEqual(self.chal.count("rows <= 0 || n_kv_heads <= 0 || head_dim <= 0 || group_size <= 0"), 3)
        self.assertEqual(self.chal.count("if (total_groups <= 0) return;"), 3)

    def test_dispatch_geometry(self) -> None:
        self.assertEqual((self.chal.count("group_size == 64"), self.chal.count("(total_groups + 11) / 12"), self.chal.count("<<<total_groups, 32, 0, stream>>>")), (3, 2, 2))
        self.assertIn("__shfl_xor_sync", self.chal)

    def test_abi_parity_with_champion(self) -> None:
        self.assertEqual(_sig(self.chal, "kv_quant_pack_cuda_launch"), _sig(self.base, "kv_quant_pack_cuda_launch"))
        self.assertEqual(_sig(self.chal, "kv_roundtrip_pack_cuda_launch"),
                         "int rows, int n_kv_heads, int head_dim, int group_size, const float* k_src, int8_t* codes, float* scales, cudaStream_t stream")
        self.assertEqual(_sig(self.chal, "kv_roundtrip_unpack_cuda_launch"),
                         "int rows, int n_kv_heads, int head_dim, int group_size, const int8_t* codes, const float* scales, float* out, cudaStream_t stream")

class TestC99OracleParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        so = Path(cls.tmp.name) / "libcpu_champ.so"
        subprocess.run(["cc", "-O2", "-std=c99", "-fPIC", "-shared", str(CPU_C), "-o", str(so), "-lm"], check=True, capture_output=True, text=True)
        fn = ctypes.CDLL(str(so)).kv_quant_pack_run
        fn.argtypes = [ctypes.c_int] * 4 + [ctypes.POINTER(ctypes.c_float)] * 2
        cls.invoke = staticmethod(fn)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _oracle(self, x, rows, heads, dim, gs):
        out = np.full(x.shape, np.float32(np.nan), dtype=np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        self.invoke(ctypes.c_int(rows), ctypes.c_int(heads), ctypes.c_int(dim), ctypes.c_int(gs), x.ctypes.data_as(fp), out.ctypes.data_as(fp))
        return out

    def _case(self, rows, heads, dim, gs, extreme=False, seed=4217):
        x = _mix(rows * heads * dim, np.random.default_rng(seed), extreme).reshape(rows, heads, dim)
        codes, out_mul, out_div = _quant(x.reshape(-1, gs))
        return self._oracle(x, rows, heads, dim, gs).ravel(), out_mul.ravel(), out_div.ravel(), codes

    def test_model_div_matches_c99_bitwise(self) -> None:
        for (r, h, d, g) in ((8, 2, 64, 64), (64, 4, 128, 64), (7, 3, 128, 64), (5, 3, 192, 32)):
            oracle, _, out_div, _ = self._case(r, h, d, g, extreme=True)
            self.assertTrue(np.array_equal(_bits(oracle), _bits(out_div)), (r, h, d, g))

    def test_roundtrip_within_one_ulp_and_spec_tolerance(self) -> None:
        verify = tuple(SPEC["shapes"]["verify"].values())
        oracle, out_mul, _, _ = self._case(*verify, extreme=True)
        ulp = np.abs(np.abs(oracle).view(np.uint32).astype(np.int64) - np.abs(out_mul).view(np.uint32).astype(np.int64))
        self.assertLessEqual(int(np.max(ulp)), 1)
        oq, mq, _, _ = self._case(*verify, extreme=False)
        self.assertLessEqual(float(np.max(np.abs(oq - mq))), TOL["max_abs_err"])
        self.assertLessEqual(float(np.linalg.norm(oq - mq) / np.linalg.norm(oq)), TOL["rel_l2"])

    def test_scale_forms_differ_on_normal_mantissas(self) -> None:
        a = np.random.default_rng(11).integers(0, 0x7F800000, size=20000, dtype=np.uint64).astype(np.uint32).view(np.float32)
        self.assertGreater(int(np.count_nonzero(_bits(a * np.float32(1.0 / 127.0)) != _bits(a / np.float32(127.0)))), 0)

    def test_codes_are_exact_int8_storage(self) -> None:
        _, _, _, codes = self._case(8, 2, 192, 64, extreme=True)
        self.assertLessEqual(int(np.max(np.abs(codes.astype(np.int64)))), 127)
        self.assertTrue(np.array_equal(np.frombuffer(codes.ravel().tobytes(), dtype=np.int8), codes.ravel()))

    def test_zero_rows_leave_output_untouched(self) -> None:
        out, x, fp = np.full(64, np.float32(0.25), np.float32), np.zeros(64, np.float32), ctypes.POINTER(ctypes.c_float)
        self.invoke(ctypes.c_int(0), ctypes.c_int(4), ctypes.c_int(128), ctypes.c_int(64), x.ctypes.data_as(fp), out.ctypes.data_as(fp))
        self.assertTrue(np.array_equal(out, np.full(64, 0.25, dtype=np.float32)))

_DRIVER = r"""
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef void (*FusedFn)(int,int,int,int,const float*,float*,cudaStream_t);
typedef void (*PackFn)(int,int,int,int,const float*,int8_t*,float*,cudaStream_t);
typedef void (*UnpackFn)(int,int,int,int,const int8_t*,const float*,float*,cudaStream_t);
static float fmaxn(float a, float b) { return isnan(a) ? b : (isnan(b) ? a : (a > b ? a : b)); }
static void oracle(int tg, int gs, const float* src, int8_t* codes, float* scales, float* out) {
    for (int g = 0; g < tg; ++g) {
        const float* p = src + (size_t)g * gs; float amax = 0.0f;
        for (int i = 0; i < gs; ++i) amax = fmaxn(amax, fabsf(p[i]));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f, sc = amax * (1.0f / 127.0f);
        for (int i = 0; i < gs; ++i) {
            const int8_t c = (int8_t)rintf(fmaxf(-127.0f, fminf(127.0f, p[i] * inv)));
            codes[(size_t)g * gs + i] = c; out[(size_t)g * gs + i] = (float)c * sc;
        }
        scales[g] = sc;
    }
}
static void fill(float* v, size_t n, int mode) {
    for (size_t i = 0; i < n; ++i) {
        float x = sinf((float)i * 0.017f) * 1.4f + cosf((float)i * 0.0031f) * 0.3f; size_t m = i % 120u;
        if (mode == 1) {
            if (m == 7u) x = 0.0f; else if (m == 11u) x = -0.0f; else if (m == 13u) x = (i & 1u) ? -3.0e38f : 3.0e38f;
            else if (m == 17u) x = 1.0e-39f; else if (m == 19u) x = -1.0e-39f; else if (m == 23u) x = NAN; else if (m == 29u) x = 127.0f;
        }
        v[i] = x;
    }
}
static int cmp_bits(const float* a, const float* b, size_t n, const char* name) {
    size_t strict = 0, zonly = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua != ub) { ++strict; if (a[i] == 0.0f && b[i] == 0.0f) ++zonly; }
    }
    printf("CASE %s strict=%zu zeroonly=%zu\n", name, strict, zonly);
    return (strict == zonly) ? 0 : 1;
}
static int check(const char* name, FusedFn fb, FusedFn fc, PackFn fp, UnpackFn fu, int rows, int heads, int dim, int gs, int mode) {
    const size_t n = (size_t)(rows > 0 ? rows : 1) * heads * dim;
    const int tg = (rows * heads * dim) / gs; const size_t sb = (size_t)(tg > 0 ? tg : 1) * 4;
    float *hs = (float*)malloc(n * 4), *ds, *db, *dc, *dt, *dsc; int8_t* dcd; fill(hs, n, mode);
    cudaMalloc(&ds, n * 4); cudaMemcpy(ds, hs, n * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&db, n * 4); cudaMalloc(&dc, n * 4); cudaMalloc(&dt, n * 4); cudaMalloc(&dsc, sb); cudaMalloc(&dcd, n);
    cudaMemset(db, 0x3C, n * 4); cudaMemset(dc, 0x3C, n * 4); cudaMemset(dt, 0x3C, n * 4); cudaMemset(dsc, 0x3C, sb); cudaMemset(dcd, 0x3C, n);
    if (rows > 0) fb(rows, heads, dim, gs, ds, db, 0);
    fc(rows, heads, dim, gs, ds, dc, 0);
    fp(rows, heads, dim, gs, ds, dcd, dsc, 0); fu(rows, heads, dim, gs, dcd, dsc, dt, 0); cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) { fprintf(stderr, "FAIL %s cuda error\n", name); return 1; }
    float *hb = (float*)malloc(n * 4), *hc = (float*)malloc(n * 4), *ht = (float*)malloc(n * 4), *hsc = (float*)malloc(sb); int8_t* hcd = (int8_t*)malloc(n);
    cudaMemcpy(hb, db, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hc, dc, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ht, dt, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hsc, dsc, sb, cudaMemcpyDeviceToHost); cudaMemcpy(hcd, dcd, n, cudaMemcpyDeviceToHost);
    int rc = 0; char tag[96];
    if (rows <= 0) {
        for (size_t i = 0; i < n * 4; ++i) if (((unsigned char*)hb)[i] != 0x3C || ((unsigned char*)hc)[i] != 0x3C) { fprintf(stderr, "FAIL %s canary\n", name); rc = 1; break; }
        printf("CASE %s zero_rows canary=%s\n", name, rc ? "BROKEN" : "INTACT");
    } else {
        snprintf(tag, sizeof tag, "%s fused_vs_champ", name); rc |= cmp_bits(hb, hc, n, tag);
        snprintf(tag, sizeof tag, "%s rt_vs_champ", name); rc |= cmp_bits(hb, ht, n, tag);
        float *oc = (float*)malloc(n * 4), *osc = (float*)malloc((size_t)tg * 4); int8_t* ocd = (int8_t*)malloc((size_t)tg * gs);
        oracle(tg, gs, hs, ocd, osc, oc);
        if (memcmp(hcd, ocd, (size_t)tg * gs) != 0) { printf("FAIL %s codes strict\n", name); rc = 1; }
        if (memcmp(hsc, osc, (size_t)tg * 4) != 0) { printf("FAIL %s scales strict\n", name); rc = 1; }
        printf("CASE %s packed_oracle strict=0 zeroonly=0\n", name);
        if (mode == 1) {
            size_t z = 0; for (size_t i = 0; i < n; ++i) { uint32_t u; memcpy(&u, &hb[i], 4); z += (u == 0x80000000u); }
            printf("CASE %s champion_negzero=%zu\n", name, z);
            if (z == 0) { printf("FAIL %s negzero unexercised\n", name); rc = 1; }
        }
        free(oc); free(ocd); free(osc);
    }
    free(hs); free(hb); free(hc); free(ht); free(hsc); free(hcd);
    cudaFree(ds); cudaFree(db); cudaFree(dc); cudaFree(dt); cudaFree(dsc); cudaFree(dcd);
    return rc;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    int ndev = 0; if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) { printf("NO_CUDA_DEVICE\n"); return 3; }
    void *hb = dlopen(argv[1], RTLD_NOW), *hc = dlopen(argv[2], RTLD_NOW);
    if (!hb || !hc) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    FusedFn fb = (FusedFn)dlsym(hb, "kv_quant_pack_cuda_launch"), fc = (FusedFn)dlsym(hc, "kv_quant_pack_cuda_launch");
    PackFn fp = (PackFn)dlsym(hc, "kv_roundtrip_pack_cuda_launch"); UnpackFn fu = (UnpackFn)dlsym(hc, "kv_roundtrip_unpack_cuda_launch");
    if (!fb || !fc || !fp || !fu) { fprintf(stderr, "dlsym failed\n"); return 1; }
    const int cs[][5] = {{8,2,64,64,0},{64,4,128,64,0},{5,3,192,64,0},{7,3,128,64,0},{1,1,64,64,0},{8,2,96,32,0},{4,3,144,48,0},{8,2,64,64,1},{8,2,96,32,1},{0,4,128,64,0}};
    const char* nm[] = {"verify","target","odd_tail","multi_h","one_group","g32_fb","g48_fb","extremes","extremes_fb","zero_rows"};
    int rc = 0; for (size_t i = 0; i < sizeof(nm) / sizeof(nm[0]); ++i) rc |= check(nm[i], fb, fc, fp, fu, cs[i][0], cs[i][1], cs[i][2], cs[i][3], cs[i][4]);
    if (rc == 0) printf("ALL_KV_RT_PARITY_PASS\n");
    return rc;
}
"""

_SPILL = re.compile(r"(\d+) bytes (?:stack frame|spill (?:stores|loads))")

@unittest.skipUnless(_cuda_ready(), "nvcc / SM121 device not available on this host")
class TestSM121Parity(unittest.TestCase):
    def test_zero_spill_and_bitwise_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            r = subprocess.run(["nvcc", *NVCC_FLAGS, "-Xptxas", "-v", "-c", str(CHAL_CU), "-o", str(tp / "o")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            for line in r.stderr.splitlines():
                m = _SPILL.search(line)
                if m: self.assertEqual(int(m.group(1)), 0, f"spills detected: {line}")
            for src, so in ((BASE_CU, tp / "libbase.so"), (CHAL_CU, tp / "libchal.so")):
                b = subprocess.run(["nvcc", *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared", str(src), "-o", str(so)], capture_output=True, text=True)
                self.assertEqual(b.returncode, 0, b.stderr)
            drv, exe = tp / "parity.cu", tp / "parity"
            drv.write_text(_DRIVER, encoding="utf-8")
            rb = subprocess.run(["nvcc", "-O3", "-cudart", "shared", str(drv), "-ldl", "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rb.returncode, 0, rb.stderr)
            rr = subprocess.run([str(exe), str(tp / "libbase.so"), str(tp / "libchal.so")], capture_output=True, text=True)
            print("\n" + rr.stdout.strip())
            if rr.returncode == 3 or "NO_CUDA_DEVICE" in rr.stdout: self.skipTest("no CUDA device on this host")
            self.assertEqual(rr.returncode, 0, rr.stderr + "\n" + rr.stdout)
            self.assertIn("ALL_KV_RT_PARITY_PASS", rr.stdout)
            self.assertIn("champion_negzero=", rr.stdout)
            self.assertEqual(len(re.findall(r"strict=\d+ zeroonly=\d+", rr.stdout)), 27)

if __name__ == "__main__":
    unittest.main()
