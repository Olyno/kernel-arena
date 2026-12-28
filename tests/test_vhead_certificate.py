"""Tests for exact interval-certificate argmax over unchanged FP32 LM-head weights."""

from __future__ import annotations

import ctypes
import functools
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuda_harness import DeviceBuf, find_nvcc, has_sm121_gpu, load_cudart  # noqa: E402

SUB_DIR = ROOT / "submissions" / "sampling" / "vhead_bitplane" / "cuda_sm121" / "vhead_certificate"
CERT_MATH_H = SUB_DIR / "vhead_certificate_math.h"
CERT_H = SUB_DIR / "vhead_certificate.h"
CERT_CU = SUB_DIR / "champion.cu"
CPU_ORACLE_C = ROOT / "algorithms" / "sampling" / "vhead_bitplane" / "backends" / "cpu" / "champion.c"
GPU_BASE_CU = ROOT / "algorithms" / "sampling" / "vhead_bitplane" / "backends" / "cuda_sm121" / "champion.cu"

CUDA_STUB_H = """#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define __launch_bounds__(x)
typedef void* cudaStream_t;
typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0;
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1): x(a), y(b), z(c) {} };
static const dim3 threadIdx{0,0,0}, blockIdx{0,0,0}, gridDim{1,1,1};
inline void __syncthreads() {}
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }
template <typename T> inline T atomicAdd(T* p, T v) { T old = *p; *p += v; return old; }
inline cudaError_t cudaMallocAsync(void**, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaFreeAsync(void*, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }"""

CPU_WRAPPER_C = r"""#include <stddef.h>
#include <stdint.h>
#include "vhead_certificate.h"
size_t wrap_index_bytes(int vocab, int dim) { return vhc_index_bytes(vocab, dim); }
int wrap_build_index(int v, int d, const float* w, void* buf, size_t nb) { return vhc_build_index(v, d, w, buf, nb); }
int wrap_validate_index(int v, int d, const float* w, const void* buf, size_t nb) { return vhc_validate_index(v, d, w, buf, nb); }
int wrap_run_certified(int r, int v, int d, const float* x, const float* w, const void* buf, size_t nb, float* out, VhcStats* st) {
    return vhc_run_certified_cpu(r, v, d, x, w, buf, nb, out, st);
}
int wrap_row_bounds_with_dots(const float* xr, const float* w, int vocab, int dim, const void* buf, double* out_lo, double* out_ub, float* out_dots, int* out_rc) {
    const uint8_t* base = (const uint8_t*)buf;
    const VhcRowMeta* meta = (const VhcRowMeta*)(base + vhc_meta_offset());
    const float* scales = (const float*)(base + vhc_scales_offset(vocab));
    const uint8_t* q_data = base + vhc_q_offset(vocab, dim);
    const uint32_t nb = vhc_num_blocks(dim), pdim = vhc_packed_dim(dim);
    double xn = 0.0, xa = 0.0;
    const int nrc = vhc_query_norms(xr, dim, &xn, &xa);
    if (nrc != VHC_OK) return nrc;
    const double g32 = vhc_gamma_f32_ub(dim), g64 = vhc_gamma_f64_ub(dim);
    for (int v = 0; v < vocab; ++v) {
        out_rc[v] = vhc_row_bounds(xr, dim, xn, xa, g32, g64, &meta[v], scales + (size_t)v * nb, q_data + (size_t)v * pdim, &out_lo[v], &out_ub[v]);
        out_dots[v] = vhc_exact_dot_f32_seq(xr, w + (size_t)v * dim, dim);
    }
    return VHC_OK;
}"""


class VhcStatsC(ctypes.Structure):
    _fields_ = [
        ("total_rows", ctypes.c_uint64), ("survivor_rows", ctypes.c_uint64),
        ("pruned_rows", ctypes.c_uint64), ("index_bytes", ctypes.c_uint64),
        ("fail_closed_reason", ctypes.c_uint32), ("used_certificate", ctypes.c_uint32),
    ]


@functools.lru_cache(maxsize=1)
def load_oracle_lib():
    tmp = Path(tempfile.mkdtemp(prefix="vhead_oracle_"))
    out = tmp / "oracle.so"
    cc = os.environ.get("CC", "cc")
    env = {**os.environ, "CCACHE_DISABLE": "1"}
    subprocess.run([cc, "-std=c99", "-O2", "-ffp-contract=off", "-shared", "-fpic", str(CPU_ORACLE_C), "-lm", "-o", str(out)], check=True, env=env)
    lib = ctypes.CDLL(str(out))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.vhead_bitplane_run.restype = None
    lib.vhead_bitplane_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, fp, fp, fp]
    return lib


@functools.lru_cache(maxsize=1)
def load_cert_cpu_lib():
    tmp = Path(tempfile.mkdtemp(prefix="vhead_cert_cpu_"))
    wrap_c = tmp / "wrap.c"
    out = tmp / "cert_cpu.so"
    wrap_c.write_text(CPU_WRAPPER_C, encoding="utf-8")
    cc = os.environ.get("CC", "cc")
    env = {**os.environ, "CCACHE_DISABLE": "1"}
    subprocess.run(
        [cc, "-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-I", str(SUB_DIR), "-shared", "-fpic", str(wrap_c), "-lm", "-o", str(out)],
        check=True, env=env,
    )
    lib = ctypes.CDLL(str(out))
    fp, dp, ip, vp = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_void_p
    lib.wrap_index_bytes.restype = ctypes.c_size_t
    lib.wrap_index_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.wrap_build_index.restype = ctypes.c_int
    lib.wrap_build_index.argtypes = [ctypes.c_int, ctypes.c_int, fp, vp, ctypes.c_size_t]
    lib.wrap_validate_index.restype = ctypes.c_int
    lib.wrap_validate_index.argtypes = [ctypes.c_int, ctypes.c_int, fp, vp, ctypes.c_size_t]
    lib.wrap_run_certified.restype = ctypes.c_int
    lib.wrap_run_certified.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, fp, fp, vp, ctypes.c_size_t, fp, ctypes.POINTER(VhcStatsC)]
    lib.wrap_row_bounds_with_dots.restype = ctypes.c_int
    lib.wrap_row_bounds_with_dots.argtypes = [fp, fp, ctypes.c_int, ctypes.c_int, vp, dp, dp, fp, ip]
    return lib


def aligned_alloc_buf(nbytes: int, align: int = 64) -> tuple[ctypes.Array, ctypes.c_void_p]:
    raw = ctypes.create_string_buffer(nbytes + align)
    aligned = (ctypes.addressof(raw) + align - 1) & ~(align - 1)
    return raw, ctypes.c_void_p(aligned)


def run_oracle(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    rows, dim = x.shape
    out = np.zeros((rows, 2), dtype=np.float32)
    fp = ctypes.POINTER(ctypes.c_float)
    load_oracle_lib().vhead_bitplane_run(rows, w.shape[0], dim, x.ctypes.data_as(fp), w.ctypes.data_as(fp), out.ctypes.data_as(fp))
    return out


def build_cert_index(w: np.ndarray) -> tuple[ctypes.Array, ctypes.c_void_p, int, float]:
    lib = load_cert_cpu_lib()
    vocab, dim = w.shape
    nbytes = lib.wrap_index_bytes(vocab, dim)
    raw, ptr = aligned_alloc_buf(nbytes, 64)
    t0 = time.perf_counter()
    rc = lib.wrap_build_index(vocab, dim, w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ptr, nbytes)
    if rc != 0:
        raise RuntimeError(f"wrap_build_index failed with rc={rc}")
    return raw, ptr, nbytes, (time.perf_counter() - t0) * 1000.0


def run_cert_cpu(x: np.ndarray, w: np.ndarray, ptr: ctypes.c_void_p | None, nbytes: int) -> tuple[np.ndarray, VhcStatsC]:
    rows, dim = x.shape
    out = np.zeros((rows, 2), dtype=np.float32)
    stats = VhcStatsC()
    fp = ctypes.POINTER(ctypes.c_float)
    rc = load_cert_cpu_lib().wrap_run_certified(
        rows, w.shape[0], dim, x.ctypes.data_as(fp), w.ctypes.data_as(fp), ptr, nbytes, out.ctypes.data_as(fp), ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"wrap_run_certified failed with rc={rc}")
    return out, stats


def assert_bit_exact(got: np.ndarray, ref: np.ndarray, label: str, case: unittest.TestCase) -> None:
    got_bits, ref_bits = got.view(np.uint32), ref.view(np.uint32)
    case.assertTrue(np.array_equal(got_bits, ref_bits), f"{label}: got={got.tolist()} ref={ref.tolist()}")


class TestVheadCertificateSource(unittest.TestCase):
    def test_loc_cap(self):
        for path in (CERT_MATH_H, CERT_H, CERT_CU):
            self.assertLessEqual(len(path.read_text(encoding="utf-8").splitlines()), 380, path.name)

    def test_cuda_stub_syntax_with_gxx(self):
        tmp = Path(tempfile.mkdtemp(prefix="vhead_stub_"))
        (tmp / "cuda_runtime.h").write_text(CUDA_STUB_H, encoding="utf-8")
        env = {**os.environ, "CCACHE_DISABLE": "1"}
        res = subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-I", str(tmp), "-I", str(SUB_DIR), "-fsyntax-only", str(CERT_CU)],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(res.returncode, 0, f"g++ stub syntax failed:\n{res.stderr}")


class TestVheadCertificateCpu(unittest.TestCase):
    def assert_bounds_contain_exact(self, x_row: np.ndarray, w: np.ndarray):
        vocab, dim = w.shape
        _raw, ptr, _nb, _ms = build_cert_index(w)
        lo, ub = np.zeros(vocab, dtype=np.float64), np.zeros(vocab, dtype=np.float64)
        dots, rcs = np.zeros(vocab, dtype=np.float32), np.zeros(vocab, dtype=np.int32)
        fp, dp, ip = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        nrc = load_cert_cpu_lib().wrap_row_bounds_with_dots(
            x_row.ctypes.data_as(fp), w.ctypes.data_as(fp), vocab, dim, ptr,
            lo.ctypes.data_as(dp), ub.ctypes.data_as(dp), dots.ctypes.data_as(fp), rcs.ctypes.data_as(ip),
        )
        self.assertEqual(nrc, 0)
        for v in range(vocab):
            if rcs[v] != 0:
                continue
            exact_d = math.fsum(float(x_row[d]) * float(w[v, d]) for d in range(dim))
            self.assertLessEqual(lo[v], exact_d, f"lo > exact at v={v}")
            self.assertGreaterEqual(ub[v], exact_d, f"ub < exact at v={v}")
            self.assertLessEqual(lo[v], float(dots[v]), f"lo > fl32 at v={v}")
            self.assertGreaterEqual(ub[v], float(dots[v]), f"ub < fl32 at v={v}")

    def test_exhaustive_small_cases_and_bounds(self):
        rng = np.random.default_rng(7)
        for rows in (1, 2, 4):
            for vocab in (1, 2, 5, 12):
                for dim in (1, 2, 3, 7, 8, 65):
                    x, w = rng.standard_normal((rows, dim)).astype(np.float32), rng.standard_normal((vocab, dim)).astype(np.float32)
                    _raw, ptr, nbytes, _ms = build_cert_index(w)
                    got, st = run_cert_cpu(x, w, ptr, nbytes)
                    assert_bit_exact(got, run_oracle(x, w), f"r={rows},v={vocab},d={dim}", self)
                    self.assertEqual((st.used_certificate, st.fail_closed_reason, st.survivor_rows + st.pruned_rows), (1, 0, rows * vocab))
                    self.assert_bounds_contain_exact(x[0], w)

    def test_ties_signed_zero_and_adjacent_ulps(self):
        w = np.array([[1.0, 2.0, -1.0], [1.0, 2.0, -1.0], [0.5, 0.5, 0.5]], dtype=np.float32)
        x = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        _r1, p1, n1, _ = build_cert_index(w)
        got, st = run_cert_cpu(x, w, p1, n1)
        assert_bit_exact(got, run_oracle(x, w), "exact_ties", self)
        self.assertEqual((int(got[0, 0]), st.fail_closed_reason), (0, 0))
        w_sz, x_sz = np.array([[-0.0, 1.0], [0.0, 1.0]], dtype=np.float32), np.array([[1.0, 0.0]], dtype=np.float32)
        _r2, p2, n2, _ = build_cert_index(w_sz)
        got_sz, _ = run_cert_cpu(x_sz, w_sz, p2, n2)
        assert_bit_exact(got_sz, run_oracle(x_sz, w_sz), "signed_zero_tie", self)
        self.assertEqual(int(got_sz[0, 0]), 0)
        nxt = np.nextafter(np.float32(1.0), np.float32(2.0))
        w_ulp, x_ulp = np.array([[1.0, 0.0], [nxt, 0.0], [1.0, 0.0]], dtype=np.float32), np.array([[1.0, 0.0]], dtype=np.float32)
        _r3, p3, n3, _ = build_cert_index(w_ulp)
        got_ulp, _ = run_cert_cpu(x_ulp, w_ulp, p3, n3)
        assert_bit_exact(got_ulp, run_oracle(x_ulp, w_ulp), "one_ulp_gap", self)
        self.assertEqual(int(got_ulp[0, 0]), 1)

    def test_adversarial_cancellation_and_quant_inversion(self):
        x = np.array([[1e8, 1.0, -1e8, 0.5]], dtype=np.float32)
        w = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0], [1.0, -1.0, 1.0, 0.0]], dtype=np.float32)
        self.assert_bounds_contain_exact(x[0], w)
        _r1, p1, n1, _ = build_cert_index(w)
        assert_bit_exact(run_cert_cpu(x, w, p1, n1)[0], run_oracle(x, w), "cancellation", self)
        w_inv, x_inv = np.zeros((2, 64), dtype=np.float32), np.zeros((1, 64), dtype=np.float32)
        w_inv[:, 0], w_inv[0, 1], w_inv[1, 1], x_inv[0, 1] = 7.0, 0.01, 0.09, 10.0
        self.assert_bounds_contain_exact(x_inv[0], w_inv)
        _r2, p2, n2, _ = build_cert_index(w_inv)
        got_inv, _ = run_cert_cpu(x_inv, w_inv, p2, n2)
        assert_bit_exact(got_inv, run_oracle(x_inv, w_inv), "quant_inversion", self)
        self.assertEqual(int(got_inv[0, 0]), 1)

    def test_subnormals_and_overflow_risk_fail_closed(self):
        sub = np.float32(1.4e-45)
        w_sub, x_sub = np.array([[sub, sub, 0.0], [sub, sub * 4.0, 0.0]], dtype=np.float32), np.array([[1.0, 1.0, 0.0]], dtype=np.float32)
        self.assert_bounds_contain_exact(x_sub[0], w_sub)
        _r1, p1, n1, _ = build_cert_index(w_sub)
        assert_bit_exact(run_cert_cpu(x_sub, w_sub, p1, n1)[0], run_oracle(x_sub, w_sub), "subnormals", self)
        w_big, x_big = np.array([[1e20, 1.0], [2e20, -1.0]], dtype=np.float32), np.array([[1e19, 1.0]], dtype=np.float32)
        _r2, p2, n2, _ = build_cert_index(w_big)
        got_big, st_big = run_cert_cpu(x_big, w_big, p2, n2)
        assert_bit_exact(got_big, run_oracle(x_big, w_big), "overflow_risk", self)
        self.assertEqual((st_big.fail_closed_reason, st_big.pruned_rows), (7, 0))

    def test_nonfinite_inputs_fail_closed(self):
        rng = np.random.default_rng(19)
        for bad in (np.nan, np.inf, -np.inf):
            w, x = rng.standard_normal((8, 64)).astype(np.float32), rng.standard_normal((1, 64)).astype(np.float32)
            _r1, p1, n1, _ = build_cert_index(w)
            x_bad = x.copy(); x_bad[0, 3] = np.float32(bad)
            got_x, st_x = run_cert_cpu(x_bad, w, p1, n1)
            assert_bit_exact(got_x, run_oracle(x_bad, w), f"x_{bad}", self)
            self.assertEqual((st_x.fail_closed_reason, st_x.pruned_rows), (6, 0))
            w_bad = w.copy(); w_bad[0, 0] = np.float32(bad)
            _r2, p2, n2, _ = build_cert_index(w_bad)
            got_w, st_w = run_cert_cpu(x, w_bad, p2, n2)
            assert_bit_exact(got_w, run_oracle(x, w_bad), f"w0_{bad}", self)
            self.assertEqual((st_w.fail_closed_reason, st_w.pruned_rows), (6, 0))

    def test_stale_corrupt_and_null_index_fail_closed(self):
        rng = np.random.default_rng(23)
        w, x = rng.standard_normal((16, 64)).astype(np.float32), rng.standard_normal((2, 64)).astype(np.float32)
        ref = run_oracle(x, w)
        _raw, ptr, nbytes, _ = build_cert_index(w)
        got_null, st_null = run_cert_cpu(x, w, None, 0)
        assert_bit_exact(got_null, ref, "null_index", self)
        self.assertEqual((st_null.fail_closed_reason, st_null.pruned_rows), (1, 0))
        got_short, st_short = run_cert_cpu(x, w, ptr, nbytes - 1)
        assert_bit_exact(got_short, ref, "truncated_index", self)
        self.assertEqual(st_short.fail_closed_reason, 2)
        w_mut = w.copy(); w_mut[7, 13] = np.nextafter(w_mut[7, 13], np.float32(10.0))
        got_stale, st_stale = run_cert_cpu(x, w_mut, ptr, nbytes)
        assert_bit_exact(got_stale, run_oracle(x, w_mut), "stale_weight_digest", self)
        self.assertEqual((st_stale.fail_closed_reason, st_stale.pruned_rows), (3, 0))
        raw_bad = bytearray(ctypes.string_at(ptr.value, nbytes)); raw_bad[0] ^= 0xFF
        _holder, ptr_bad = aligned_alloc_buf(nbytes, 64)
        ctypes.memmove(ptr_bad.value, bytes(raw_bad), nbytes)
        got_hdr, st_hdr = run_cert_cpu(x, w, ptr_bad, nbytes)
        assert_bit_exact(got_hdr, ref, "bad_magic", self)
        self.assertEqual(st_hdr.fail_closed_reason, 1)

    def test_full_vocab_peaked_pruning_report(self):
        rng = np.random.default_rng(101)
        rows, vocab, dim = 4, 2048, 256
        w = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.05
        x = rng.standard_normal((rows, dim)).astype(np.float32) * 0.5
        for r in range(rows):
            w[37 + r * 311] = x[r] * 4.0
        _raw, ptr, nbytes, build_ms = build_cert_index(w)
        got, st = run_cert_cpu(x, w, ptr, nbytes)
        assert_bit_exact(got, run_oracle(x, w), "peaked_full_vocab", self)
        self.assertGreater(st.pruned_rows, 0)
        print(
            f"[cert-cpu] vocab={vocab} dim={dim} rows={rows} "
            f"survivor_rate={st.survivor_rows / st.total_rows:.4f} pruned={st.pruned_rows}/{st.total_rows} "
            f"extra_bytes={nbytes} ({100.0 * nbytes / w.nbytes:.2f}%) build_ms={build_ms:.2f}"
        )


@unittest.skipUnless(has_sm121_gpu(), "nvcc / SM121 device not available")
class TestVheadCertificateGpuSM121(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nvcc = find_nvcc()
        assert nvcc is not None
        out_dir = Path(tempfile.mkdtemp(prefix="vhead_cert_gpu_"))
        cert_so, base_so = out_dir / "vhead_certificate.so", out_dir / "vhead_base.so"
        common = [
            nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
            "-Xptxas=-v,-Werror", "-shared", "-Xcompiler", "-fPIC", "-cudart", "shared",
        ]
        res = subprocess.run(common + ["-I", str(SUB_DIR), str(CERT_CU), "-o", str(cert_so)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc cert failed:\n{res.stdout}\n{res.stderr}")
        log = res.stdout + "\n" + res.stderr
        spills = re.findall(r"([1-9]\d*) bytes spill (?:stores|loads)", log)
        assert not spills, f"PTX spills detected: {spills}\n{log}"
        sass = subprocess.run(["cuobjdump", "--dump-sass", str(cert_so)], capture_output=True, text=True, check=True)
        bad_ur = re.findall(r"desc\[UR[0-9]*[13579]\]", sass.stdout)
        assert not bad_ur, f"Odd UR descriptor hazard: {bad_ur[:8]}"

        subprocess.run(common + [str(GPU_BASE_CU), "-o", str(base_so)], check=True)
        cls.rt, cls.cert_lib, cls.base_lib = load_cudart(), ctypes.CDLL(str(cert_so)), ctypes.CDLL(str(base_so))
        vp = ctypes.c_void_p
        cls.cert_lib.vhead_certificate_scratch_bytes.restype = ctypes.c_ulonglong
        cls.cert_lib.vhead_certificate_scratch_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
        cls.cert_lib.vhead_certificate_cuda_launch_ws.restype = ctypes.c_int
        cls.cert_lib.vhead_certificate_cuda_launch_ws.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, vp, vp, vp, ctypes.c_ulonglong,
            ctypes.c_int, vp, vp, ctypes.c_ulonglong, vp, vp,
        ]
        cls.base_lib.vhead_bitplane_cuda_launch_ws.restype = ctypes.c_int
        cls.base_lib.vhead_bitplane_cuda_launch_ws.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, vp, vp, vp, vp, ctypes.c_ulonglong, vp,
        ]

    def test_gpu_exact_parity_and_counters(self):
        rng = np.random.default_rng(303)
        rows, vocab, dim = 4, 2048, 256
        w, x = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.05, rng.standard_normal((rows, dim)).astype(np.float32) * 0.5
        for r in range(rows): w[19 + r * 257] = x[r] * 4.0
        _raw, idx_ptr, idx_bytes, _ = build_cert_index(w)
        ref, rt = run_oracle(x, w), self.rt
        ws_bytes = self.cert_lib.vhead_certificate_scratch_bytes(rows, vocab)
        with (DeviceBuf(rt, x.nbytes) as dx, DeviceBuf(rt, w.nbytes) as dw, DeviceBuf(rt, idx_bytes) as didx,
              DeviceBuf(rt, rows * 8) as dout, DeviceBuf(rt, ws_bytes) as dws, DeviceBuf(rt, 16) as dcnt):
            dx.copy_from_bytes(x.tobytes()); dw.copy_from_bytes(w.tobytes()); didx.copy_from_bytes(ctypes.string_at(idx_ptr.value, idx_bytes))
            self.assertEqual(self.cert_lib.vhead_certificate_cuda_launch_ws(rows, vocab, dim, dx.ptr, dw.ptr, didx.ptr, idx_bytes, 1, dout.ptr, dws.ptr, ws_bytes, dcnt.ptr, None), 0)
            self.assertEqual(rt.cudaStreamSynchronize(None), 0)
            got, cnt = np.frombuffer(dout.copy_to_bytes(), dtype=np.float32).reshape(rows, 2), np.frombuffer(dcnt.copy_to_bytes(), dtype=np.uint64)
            assert_bit_exact(got, ref, "sm121_cert_parity", self)
            self.assertEqual(int(cnt[0] + cnt[1]), rows * vocab)
            self.assertGreater(int(cnt[1]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
