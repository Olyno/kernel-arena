"""Tests for the unified scripts/arena.py workflow and multi-typed CUDA parity."""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import arena  # noqa: E402
import bench  # noqa: E402
import new_algorithm  # noqa: E402


def _make_temp_arena(tmp_root: Path) -> Path:
    (tmp_root / "algorithms").mkdir(parents=True, exist_ok=True)
    data_dir = tmp_root / "src" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "challenges.json").write_text("[]\n", encoding="utf-8")
    (data_dir / "submissions.json").write_text("[]\n", encoding="utf-8")
    (data_dir / "history.json").write_text("[]\n", encoding="utf-8")
    return tmp_root


class TestArenaWorkflow(unittest.TestCase):
    def test_scaffold_auto_registers_and_passes_sync_and_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_temp_arena(Path(tmp))
            primary_dir = new_algorithm.scaffold_algorithm(
                category="gemm",
                algo_id="demo_base",
                title="Demo Base",
                priority="sm121_priority",
                backends=["cuda_sm121"],
                arena_root=root,
            )
            new_algorithm.scaffold_algorithm(
                category="gemm",
                algo_id="demo_fast",
                title="Demo Fast",
                priority="sm121_priority",
                backends=["cuda_sm121"],
                route="gemm/demo_base",
                arena_root=root,
            )
            sync_rep = bench.run_sync_check(root, root.parent)
            self.assertTrue(sync_rep["ok"], f"sync failed: {sync_rep['errors']}")

            challenges = json.loads((root / "src/data/challenges.json").read_text(encoding="utf-8"))
            self.assertEqual([c["issue"] for c in challenges], ["CH-01", "CH-02"])
            self.assertEqual(challenges[1]["route"], "gemm/demo_base")

            spec_base = json.loads((primary_dir / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec_base["c_abi"]["cuda_symbol"], "demo_base_cuda_launch")

            if shutil.which("gcc") or shutil.which("clang"):
                res = bench.run_benchmark(
                    algo_id="gemm/demo_base",
                    submission_path=primary_dir / "backends/cpu/champion.c",
                    backend="cpu",
                    arena_root=root,
                    warmup=1,
                    iters=3,
                )
                self.assertTrue(res["passed"])

    def test_sync_detects_drift_and_preserves_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_temp_arena(Path(tmp))
            new_algorithm.scaffold_algorithm(
                category="norms",
                algo_id="demo_norm",
                title="Demo Norm",
                backends=["cuda_sm121"],
                arena_root=root,
                register=False,
            )
            check = arena.sync_catalog(root, check_only=True)
            self.assertFalse(check["ok"])
            self.assertEqual(check["added"], ["norms/demo_norm"])

            applied = arena.sync_catalog(root)
            self.assertEqual(applied["added"], ["norms/demo_norm"])

            ch_path = root / "src/data/challenges.json"
            catalog = json.loads(ch_path.read_text(encoding="utf-8"))
            catalog[0]["baselines"]["cuda_sm121"] = {
                "hardware": "Test SM121",
                "latency_us": 12.5,
                "throughput": "100 GB/s",
                "champion_file": "algorithms/norms/demo_norm/backends/cuda_sm121/champion.cu",
            }
            ch_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

            spec_path = root / "algorithms/norms/demo_norm/spec.json"
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            spec["title"] = "Spec Title That Should Not Overwrite Curated"
            spec["tolerances"]["max_abs_err"] = 0.005
            spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

            resync = arena.sync_catalog(root)
            self.assertEqual(resync["updated"], ["norms/demo_norm"])
            catalog_after = json.loads(ch_path.read_text(encoding="utf-8"))
            self.assertEqual(catalog_after[0]["title"], "Demo Norm")
            self.assertEqual(catalog_after[0]["tolerances"]["max_abs_err"], 0.005)
            self.assertEqual(catalog_after[0]["baselines"]["cuda_sm121"]["latency_us"], 12.5)
            self.assertTrue(arena.sync_catalog(root, check_only=True)["ok"])

    def test_record_baseline_promote_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_temp_arena(Path(tmp))
            new_algorithm.scaffold_algorithm(
                category="gemm",
                algo_id="alpha",
                title="Alpha",
                priority="sm121_priority",
                backends=["cuda_sm121"],
                arena_root=root,
            )
            new_algorithm.scaffold_algorithm(
                category="gemm",
                algo_id="beta",
                title="Beta",
                priority="sm121_priority",
                backends=["cuda_sm121"],
                route="gemm/alpha",
                arena_root=root,
            )
            base_res = {
                "algo": "gemm/alpha",
                "challenge": "alpha",
                "category": "gemm",
                "priority": "sm121_priority",
                "backend": "cuda_sm121",
                "hardware": "NVIDIA GB10 (SM121)",
                "exec_mode": "cuda_sm121_native_compiled",
                "compile": {"spills_bytes": 0},
                "passed": True,
                "projected_latency_us": 100.0,
                "throughput": "20.0 GB/s",
                "max_abs_err": 0.0,
                "rel_l2": 0.0,
            }
            rec1 = arena.record_benchmark_result(base_res, root, date_str="2026-12-20")
            self.assertTrue(rec1["recorded"])
            self.assertEqual(rec1["verdict"], "NEW_BACKEND_TARGET")
            self.assertEqual(rec1["speedup_x"], 1.0)
            self.assertEqual(rec1["gain_label"], "Baseline")

            slower = dict(base_res, projected_latency_us=110.0)
            rec_slow = arena.record_benchmark_result(slower, root, date_str="2026-12-20")
            self.assertFalse(rec_slow["recorded"])

            faster = dict(base_res, projected_latency_us=50.0, throughput="40.0 GB/s")
            rec2 = arena.record_benchmark_result(faster, root, date_str="2026-12-20")
            self.assertTrue(rec2["recorded"])
            self.assertEqual(rec2["verdict"], "NEW_CHAMPION")
            self.assertEqual(rec2["speedup_x"], 2.0)

            subs = json.loads((root / "src/data/submissions.json").read_text(encoding="utf-8"))
            self.assertFalse(subs[0]["is_champion"])
            self.assertTrue(subs[1]["is_champion"])

            beta_res = dict(base_res, algo="gemm/beta", challenge="beta", projected_latency_us=25.0, throughput="80.0 GB/s")
            self.assertTrue(arena.record_benchmark_result(beta_res, root, date_str="2026-12-20")["recorded"])

            cmp_rep = arena.build_comparison_report(["gemm/alpha"], backend="cuda_sm121", arena_root=root)
            self.assertEqual(len(cmp_rep["rows"]), 2)
            self.assertEqual(cmp_rep["rows"][0]["speedup_vs_primary"], 1.0)
            self.assertEqual(cmp_rep["rows"][1]["speedup_vs_primary"], 2.0)

    def test_multityped_parity_nonfinite_and_byte_offsets(self) -> None:
        spec = {
            "id": "mix_out",
            "category": "spec",
            "seed": 7,
            "c_abi": {
                "symbol": "mix_out_run",
                "cuda_symbol": "mix_out_cuda_launch",
                "args": [
                    {"name": "n", "type": "int"},
                    {"name": "out_i32", "type": "int32*", "role": "output", "len_expr": "n"},
                    {"name": "out_u8", "type": "uint8*", "role": "output", "len_expr": "n*2"},
                    {"name": "out_f32", "type": "float*", "role": "output", "len_expr": "n"},
                ],
            },
        }
        shape = {"n": 2}
        raw_ok = struct.pack("<ii", -1, -1) + b"\xFF\xFF\x7F\xFF" + struct.pack("<ff", 1.5, -2.0)
        self.assertEqual(bench._first_nonfinite_for_spec(raw_ok, spec, shape), -1)

        raw_bad = struct.pack("<ii", -1, -1) + b"\xFF\xFF\x7F\xFF" + struct.pack("<ff", 1.5, float("nan"))
        self.assertEqual(bench._first_nonfinite_for_spec(raw_bad, spec, shape), 7)

        src = bench.generate_cuda_runner_source("mix_out", spec, "mix_out_cuda_launch")
        self.assertIn("uint8_t* parity_bytes = reinterpret_cast<uint8_t*>(parity_out);", src)
        self.assertIn("parity_bytes + h_byte_off", src)
        self.assertIn("h_byte_off += nbytes;", src)

        gxx = shutil.which("g++")
        if gxx:
            stub_hdr = (
                "#pragma once\n#include <stddef.h>\n"
                "typedef int cudaError_t;\n"
                "typedef struct CUstream_st* cudaStream_t;\n"
                "typedef struct CUevent_st* cudaEvent_t;\n"
                "struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
                "extern dim3 gridDim, blockDim;\nstruct uint3 { unsigned x,y,z; };\nextern uint3 blockIdx, threadIdx;\n"
                "#define __global__\n#define __device__\n#define __forceinline__ inline\n"
                "enum { cudaSuccess=0, cudaErrorNoDevice=100, cudaErrorInsufficientDriver=35, "
                "cudaErrorStubLibrary=34, cudaErrorMemoryAllocation=2, cudaErrorInvalidValue=1 };\n"
                "enum cudaMemcpyKind { cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2 };\n"
                'inline const char* cudaGetErrorString(cudaError_t){return "ok";}\n'
                "inline cudaError_t cudaGetDeviceCount(int* c){*c=1;return 0;}\n"
                "inline cudaError_t cudaStreamCreate(cudaStream_t*){return 0;}\n"
                "inline cudaError_t cudaStreamDestroy(cudaStream_t){return 0;}\n"
                "inline cudaError_t cudaStreamSynchronize(cudaStream_t){return 0;}\n"
                "inline cudaError_t cudaEventCreate(cudaEvent_t*){return 0;}\n"
                "inline cudaError_t cudaEventDestroy(cudaEvent_t){return 0;}\n"
                "inline cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t){return 0;}\n"
                "inline cudaError_t cudaEventSynchronize(cudaEvent_t){return 0;}\n"
                "inline cudaError_t cudaEventElapsedTime(float* ms,cudaEvent_t,cudaEvent_t){*ms=1.0f;return 0;}\n"
                "inline cudaError_t cudaMalloc(void**,size_t){return 0;}\n"
                "inline cudaError_t cudaFree(void*){return 0;}\n"
                "inline cudaError_t cudaMemsetAsync(void*,int,size_t,cudaStream_t){return 0;}\n"
                "inline cudaError_t cudaMemcpyAsync(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t){return 0;}\n"
                "inline cudaError_t cudaMemcpy(void*,const void*,size_t,cudaMemcpyKind){return 0;}\n"
                "inline cudaError_t cudaPeekAtLastError(){return 0;}\n"
            )
            with tempfile.TemporaryDirectory() as tmp:
                tdp = Path(tmp)
                (tdp / "cuda_runtime.h").write_text(stub_hdr, encoding="utf-8")
                cpp_path = tdp / "mix_out.cpp"
                cpp_path.write_text(re.sub(r"<<<[^>]+>>>", "", src), encoding="utf-8")
                proc = subprocess.run(
                    [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tdp), str(cpp_path)],
                    capture_output=True,
                    text=True,
                    env={"CCACHE_DISABLE": "1", "PATH": "/usr/bin:/bin"},
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
