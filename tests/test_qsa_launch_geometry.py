"""SM121 host-launcher grouped-query geometry guards for qsa_decode + qsa_verify_sparse.

Invalid head counts (KV_heads <= 0, Q_heads < KV_heads, Q_heads %% KV_heads != 0)
must return from the exported launcher before any integer division (host UBSan,
built with -Xcompiler=-fsanitize=undefined) and before any CUDA launch (stream
capture must record an empty graph). Output buffers keep their 0xABABABAB
sentinel bit-for-bit. Valid controls still launch and fully overwrite output.
Runs under compute-sanitizer memcheck; requires SM121, zero PTX spills, no skips.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_verify_bounds import ARENA_ROOT, CHAMPION_CU  # reuse the existing suite's anchors

DECODE_CU = ARENA_ROOT / "algorithms" / "attention" / "qsa_decode" / "backends" / "cuda_sm121" / "champion.cu"
_INVALID_PROBES = 13
_VALID_PROBES = 4


def _decode_src_namespaced() -> str:
    """Whole decode champion inside a named namespace so both launchers coexist
    in one TU with correctly bound kernels (bodies unchanged; only the exported
    C symbol is renamed, as extern "C" ignores namespaces and would clash)."""
    src = DECODE_CU.read_text(encoding="utf-8")
    assert src.count('extern "C" void qsa_decode_cuda_launch(') == 1, "decode launcher layout changed"
    src = src.replace(
        'extern "C" void qsa_decode_cuda_launch(',
        'extern "C" void decode_champ_cuda_launch(',
        1,
    )
    # Headers at the top are already processed via champion.cu (include guards),
    # so wrapping the whole file introduces no declarations into the namespace.
    return "namespace decode_champ {\n" + src + "\n}  // namespace decode_champ\n"


def _run_cuda_harness(src: str, extra_files: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """tests/test_verify_bounds.py::__run_cuda_test flow, UBSan-instrumented host build."""
    remote = os.environ.get("ARENA_GPU_HOST", "").strip()
    flags = ["-O3", "--use_fast_math", "-arch=sm_121a", "-Xptxas", "-v",
             "-Xcompiler=-fsanitize=undefined", "-lubsan"]
    if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
        with tempfile.TemporaryDirectory() as td:
            cu_path = Path(td) / "test_qsa_launch_geometry.cu"
            bin_path = Path(td) / "test_qsa_launch_geometry"
            cu_path.write_text(src, encoding="utf-8")
            for name, body in extra_files.items():
                (Path(td) / name).write_text(body, encoding="utf-8")
            shutil.copy(CHAMPION_CU, Path(td) / "champion.cu")
            comp = subprocess.run(
                ["nvcc", *flags, str(cu_path), "-o", str(bin_path)],
                capture_output=True, text=True, check=True,
            )
            spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", comp.stderr)]
            assert sum(spills) == 0, f"PTX spills detected: {comp.stderr}"
            return subprocess.run(
                ["compute-sanitizer", "--tool", "memcheck", str(bin_path)],
                capture_output=True, text=True, check=True,
            )
    if not remote:
        raise unittest.SkipTest("Set ARENA_GPU_HOST or run on a CUDA host")

    with tempfile.TemporaryDirectory() as td:
        cu_local = Path(td) / "test_qsa_launch_geometry.cu"
        cu_local.write_text(src, encoding="utf-8")
        for name, body in extra_files.items():
            (Path(td) / name).write_text(body, encoding="utf-8")
        rdir = f"/tmp/arena_test_qsa_launch_geometry_{os.getpid()}"
        subprocess.run(["ssh", remote, f"mkdir -p '{rdir}'"], check=True)
        try:
            subprocess.run(["rsync", "-az", f"{td}/", f"{remote}:{rdir}/"], check=True)
            cmd = (
                f"export PATH=/usr/local/cuda/bin:$PATH && "
                f"nvcc -O3 --use_fast_math -arch=sm_121a -Xptxas -v -Xcompiler=-fsanitize=undefined -lubsan "
                f"'{rdir}/test_qsa_launch_geometry.cu' -o '{rdir}/test_bin' 2>&1 && "
                f"compute-sanitizer --tool memcheck '{rdir}/test_bin'"
            )
            return subprocess.run(["ssh", remote, cmd], capture_output=True, text=True, check=True)
        finally:
            subprocess.run(["ssh", remote, f"rm -rf '{rdir}'"], capture_output=True)


HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "champion.cu"
/* First declaration of the wrapped launcher at global scope (C linkage); the
   namespaced definition below binds to this entity. */
extern "C" void decode_champ_cuda_launch(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out, cudaStream_t stream);
#include "decode_champion.cu"

#define SENT 0xABABABABu

static int g_fail = 0;
static int g_invalid_run = 0, g_valid_run = 0;

static size_t capture_nodes(void (*launch)(cudaStream_t, void*), void* ctx) {
    cudaStream_t cs = nullptr;
    if (cudaStreamCreate(&cs) != cudaSuccess) { printf("STREAM_CREATE_FAIL\n"); return (size_t)-1; }
    if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        printf("CAPTURE_BEGIN_FAIL\n"); cudaStreamDestroy(cs); return (size_t)-1;
    }
    launch(cs, ctx);
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(cs, &g) != cudaSuccess) { printf("CAPTURE_END_FAIL\n"); cudaStreamDestroy(cs); return (size_t)-1; }
    size_t nodes = 0;
    cudaGraphGetNodes(g, nullptr, &nodes);
    cudaGraphDestroy(g);
    cudaStreamDestroy(cs);
    return nodes;
}

static size_t sentinel_left(const float* h, size_t n) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(h);
    size_t left = 0;
    for (size_t i = 0; i < n; ++i) if (u[i] == SENT) ++left;
    return left;
}

struct VProbe { const char* name; int q_tokens, Q_heads, KV_heads, D, n_pages, page_tokens, n_sel_pages; int valid; };
struct DProbe { const char* name; int B, Q_heads, KV_heads, D, seq_len; int valid; };

static void verify_launch_cs(cudaStream_t s, void* ctx) {
    const VProbe* p = (const VProbe*)ctx;
    qsa_verify_sparse_cuda_launch(p->q_tokens, p->Q_heads, p->KV_heads, p->D, p->n_pages,
                                  p->page_tokens, p->n_sel_pages,
                                  NULL, NULL, NULL, NULL, NULL, s);
}
static void decode_launch_cs(cudaStream_t s, void* ctx) {
    const DProbe* p = (const DProbe*)ctx;
    decode_champ_cuda_launch(p->B, p->Q_heads, p->KV_heads, p->D, p->seq_len,
                             NULL, NULL, NULL, NULL, NULL, NULL, s);
}

static size_t vq_n(const VProbe* p) { return (size_t)p->q_tokens * (size_t)(p->Q_heads > 0 ? p->Q_heads : 1) * p->D; }
static size_t dq_n(const DProbe* p) { return (size_t)p->B * (size_t)(p->Q_heads > 0 ? p->Q_heads : 1) * p->D; }

static void probe_verify(const VProbe* p) {
    const size_t kvh = p->KV_heads > 0 ? (size_t)p->KV_heads : 1u;
    const size_t q_n = vq_n(p);
    const size_t kv_n = (size_t)p->n_pages * kvh * (size_t)p->page_tokens * (size_t)p->D;
    const size_t sel_n = kvh * (size_t)p->n_sel_pages;
    float *q, *k, *v, *out; int32_t* sel;
    cudaMalloc(&q, q_n * 4); cudaMalloc(&k, kv_n * 4); cudaMalloc(&v, kv_n * 4);
    cudaMalloc(&out, q_n * 4); cudaMalloc(&sel, (sel_n ? sel_n : 1) * 4);
    cudaMemset(q, 0x11, q_n * 4);
    cudaMemset(k, 0x15, kv_n * 4);
    cudaMemset(v, 0x13, kv_n * 4);
    cudaMemset(sel, 0, (sel_n ? sel_n : 1) * 4);
    cudaMemset(out, 0xAB, q_n * 4);

    const size_t nodes = capture_nodes(verify_launch_cs, (void*)p);
    qsa_verify_sparse_cuda_launch(p->q_tokens, p->Q_heads, p->KV_heads, p->D, p->n_pages,
                                  p->page_tokens, p->n_sel_pages, q, k, v, sel, out, 0);
    const int lasterr = (int)cudaGetLastError();
    const int syncerr = (int)cudaDeviceSynchronize();
    float* h = (float*)malloc(q_n * 4);
    cudaMemcpy(h, out, q_n * 4, cudaMemcpyDeviceToHost);
    const size_t left = sentinel_left(h, q_n);
    if (p->valid) {
        ++g_valid_run;
        if (nodes == 0 || left != 0 || lasterr || syncerr) ++g_fail;
        printf("GEO_PROBE case=%s kind=valid nodes=%zu lasterr=%d syncerr=%d sentinel_left=%zu\n",
               p->name, nodes, lasterr, syncerr, left);
    } else {
        ++g_invalid_run;
        if (nodes != 0 || left != q_n || lasterr || syncerr) ++g_fail;
        printf("GEO_PROBE case=%s kind=invalid nodes=%zu lasterr=%d syncerr=%d sentinel_intact=%d\n",
               p->name, nodes, lasterr, syncerr, left == q_n);
    }
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(sel); cudaFree(out); free(h);
}

static void probe_decode(const DProbe* p) {
    const size_t kvh = p->KV_heads > 0 ? (size_t)p->KV_heads : 1u;
    const size_t q_n = dq_n(p);
    const size_t kv_n = (size_t)p->B * kvh * (size_t)p->seq_len * (size_t)p->D;
    const size_t sc_n = (size_t)p->B * kvh * (size_t)p->seq_len;
    float *q, *out, *ks, *vs; int8_t *kq, *vq;
    cudaMalloc(&q, q_n * 4); cudaMalloc(&out, q_n * 4);
    cudaMalloc(&kq, kv_n); cudaMalloc(&vq, kv_n);
    cudaMalloc(&ks, (sc_n ? sc_n : 1) * 4); cudaMalloc(&vs, (sc_n ? sc_n : 1) * 4);
    cudaMemset(q, 0x11, q_n * 4);
    cudaMemset(kq, 0x21, kv_n); cudaMemset(vq, 0x19, kv_n);
    cudaMemset(ks, 0x31, (sc_n ? sc_n : 1) * 4); cudaMemset(vs, 0x35, (sc_n ? sc_n : 1) * 4);
    cudaMemset(out, 0xAB, q_n * 4);

    const size_t nodes = capture_nodes(decode_launch_cs, (void*)p);
    decode_champ_cuda_launch(p->B, p->Q_heads, p->KV_heads, p->D, p->seq_len, q, kq, vq, ks, vs, out, 0);
    const int lasterr = (int)cudaGetLastError();
    const int syncerr = (int)cudaDeviceSynchronize();
    float* h = (float*)malloc(q_n * 4);
    cudaMemcpy(h, out, q_n * 4, cudaMemcpyDeviceToHost);
    const size_t left = sentinel_left(h, q_n);
    if (p->valid) {
        ++g_valid_run;
        if (nodes == 0 || left != 0 || lasterr || syncerr) ++g_fail;
        printf("GEO_PROBE case=%s kind=valid nodes=%zu lasterr=%d syncerr=%d sentinel_left=%zu\n",
               p->name, nodes, lasterr, syncerr, left);
    } else {
        ++g_invalid_run;
        if (nodes != 0 || left != q_n || lasterr || syncerr) ++g_fail;
        printf("GEO_PROBE case=%s kind=invalid nodes=%zu lasterr=%d syncerr=%d sentinel_intact=%d\n",
               p->name, nodes, lasterr, syncerr, left == q_n);
    }
    cudaFree(q); cudaFree(out); cudaFree(kq); cudaFree(vq); cudaFree(ks); cudaFree(vs); free(h);
}

int main() {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { printf("NO_GPU\n"); return 8; }
    printf("SM121_GPU major=%d minor=%d name=%s\n", prop.major, prop.minor, prop.name);

    const VProbe vps[] = {
        {"v_f_kv0",  8, 2,  0, 128, 6, 13, 3, 0}, {"v_f_neg", 8, 4, -2, 128, 6, 13, 3, 0},
        {"v_f_lt",   8, 1,  2, 128, 6, 13, 3, 0}, {"v_f_mod", 8, 3,  2, 128, 6, 13, 3, 0},
        {"v_b_kv0", 10, 2,  0, 129, 5, 11, 3, 0}, {"v_b_lt",  10, 1,  2, 129, 5, 11, 3, 0},
        {"v_b_mod", 10, 3,  2, 129, 5, 11, 3, 0},
        {"v_f_ok",   8, 8,  2, 128, 6, 13, 3, 1}, {"v_b_ok",  10, 8,  2, 129, 5, 11, 3, 1},
    };
    const DProbe dps[] = {
        {"d_f_kv0", 1, 2,  0, 128, 64, 0}, {"d_f_neg", 1, 4, -2, 128, 64, 0},
        {"d_f_lt",  1, 1,  2, 128, 64, 0}, {"d_f_mod", 1, 3,  2, 128, 64, 0},
        {"d_b_kv0", 1, 2,  0, 129, 32, 0}, {"d_b_mod", 1, 3,  2, 129, 32, 0},
        {"d_f_ok",  1, 4,  2, 128, 64, 1}, {"d_b_ok",  1, 4,  2, 129, 32, 1},
    };
    for (const VProbe& p : vps) probe_verify(&p);
    for (const DProbe& p : dps) probe_decode(&p);

    printf("GEO_COUNT invalid=%d valid=%d fail=%d\n", g_invalid_run, g_valid_run, g_fail);
    if (g_fail || g_invalid_run != 13 || g_valid_run != 4) return 1;
    printf("ALL_QSA_LAUNCH_GEOMETRY_PASS\n");
    return 0;
}
"""


class TestQsaLaunchGeometry(unittest.TestCase):
    def test_grouped_query_geometry_guards_sm121(self) -> None:
        proc = _run_cuda_harness(
            HARNESS,
            {
                "champion.cu": CHAMPION_CU.read_text(encoding="utf-8"),
                "decode_champion.cu": _decode_src_namespaced(),
            },
        )
        combined = proc.stdout + proc.stderr
        self.assertIn("SM121_GPU major=12 minor=1", combined, msg=combined)
        self.assertNotIn("runtime error", combined, msg="UBSan: " + combined)
        self.assertEqual(combined.count("kind=invalid"), _INVALID_PROBES, msg=combined)
        self.assertEqual(combined.count("kind=valid"), _VALID_PROBES, msg=combined)
        self.assertEqual(combined.count("sentinel_intact=1"), _INVALID_PROBES, msg=combined)
        self.assertEqual(combined.count("sentinel_left=0"), _VALID_PROBES, msg=combined)
        self.assertIn("GEO_COUNT invalid=%d valid=%d fail=0" % (_INVALID_PROBES, _VALID_PROBES), combined, msg=combined)
        self.assertIn("ERROR SUMMARY: 0 errors", combined, msg=combined)
        spills = [int(x) for x in re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", combined)]
        self.assertGreater(len(spills), 0, msg=combined)
        self.assertEqual(sum(spills), 0, msg=combined)
        self.assertIn("ALL_QSA_LAUNCH_GEOMETRY_PASS", combined, msg=combined)


if __name__ == "__main__":
    unittest.main()
