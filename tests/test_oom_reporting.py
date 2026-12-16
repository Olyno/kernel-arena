"""Regression tests for CUDA OOM rejection and geometry-mismatch checks in bench & sweep."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402
import context_sweep  # noqa: E402


class _FakeErrBuf:
    def __init__(self, msg: bytes) -> None:
        self.value = msg


class TestOomReporting(unittest.TestCase):
    def test_execute_cuda_runner_rejects_oom_without_fallback(self) -> None:
        _cat, _short_id, _dir, spec = bench.resolve_algorithm("attention/qsa_decode", ARENA_ROOT)
        verify_inputs = bench.generate_inputs_from_spec(spec, spec["shapes"]["verify"])
        target_shape = dict(spec["shapes"]["target"])

        calls: list[int] = []

        class _FakeFn:
            def __init__(self, handler):
                self._handler = handler
                self.argtypes: list = []
                self.restype = None

            def __call__(self, *args):
                return self._handler(*args)

        class _FakeLib:
            arena_run_verify = _FakeFn(lambda *args: 0)

            @staticmethod
            def _bench_oom(*args):
                counts = args[-7]
                calls.append(int(counts[1]))
                err_buf = args[-2]
                err_buf.value = b"cudaMalloc failed: out of memory"
                return 3

            arena_run_bench = _FakeFn(_bench_oom)

        with mock.patch.object(bench.ctypes, "CDLL", return_value=_FakeLib()):
            res = bench.execute_cuda_runner(
                Path("/tmp/fake_runner.so"),
                spec,
                verify_inputs,
                target_shape,
                warmup=1,
                iters=1,
                verify_shape=spec["shapes"]["verify"],
            )

        self.assertFalse(res["ok"])
        self.assertTrue(res.get("oom"))
        self.assertEqual(res.get("attempted_shape"), target_shape)
        self.assertEqual(len(calls), 1, "Must not retry with smaller verify shape after OOM")

    def test_benchmark_rejects_challenger_and_champion_oom_and_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_cu = root / "cand.cu"
            cand_cu.write_text("__global__ void k() {}\n", encoding="utf-8")

            mock_compile = {
                "compiled": True,
                "compiler": "nvcc",
                "so_path": str(root / "fake.so"),
                "spills_bytes": 0,
                "ptx_spill_rejected": False,
            }

            with (
                mock.patch.object(bench.shutil, "which", return_value="/usr/local/cuda/bin/nvcc"),
                mock.patch.object(bench, "_load_or_run_oracle", return_value=(100.0, [0.0] * 1024)),
                mock.patch.object(bench, "compile_cuda_shared_runner", return_value=mock_compile),
            ):
                # 1. Challenger OOM rejected without fabricated score
                with mock.patch.object(
                    bench,
                    "execute_cuda_runner",
                    return_value={
                        "device_available": True,
                        "ok": False,
                        "oom": True,
                        "attempted_shape": {"seq_len": 999999},
                        "reason": "cudaMalloc failed: out of memory",
                    },
                ):
                    r_oom = bench.run_benchmark(
                        algo_id="gemm/nvfp4_gemv",
                        submission_path=cand_cu,
                        backend="cuda_sm121",
                        cache_dir=root / "cache",
                    )
                self.assertFalse(r_oom["passed"])
                self.assertEqual(r_oom["verdict"], "REJECTED")
                self.assertIn("oom", r_oom["exec_mode"])
                self.assertEqual(r_oom["attempted_shape"], {"seq_len": 999999})

                # 2. Challenger shape mismatch rejected
                with mock.patch.object(
                    bench,
                    "execute_cuda_runner",
                    return_value={
                        "device_available": True,
                        "ok": True,
                        "out": [0.0] * 1024,
                        "verify_gpu_us": 10.0,
                        "bench_gpu_us": 5.0,
                        "bench_shape_used": {"wrong": 1},
                    },
                ):
                    r_mis = bench.run_benchmark(
                        algo_id="gemm/nvfp4_gemv",
                        submission_path=cand_cu,
                        backend="cuda_sm121",
                        cache_dir=root / "cache",
                    )
                self.assertFalse(r_mis["passed"])
                self.assertIn("shape_mismatch", r_mis["exec_mode"])

                # 3. Champion OOM rejected
                _cat, _sid, _dir, spec = bench.resolve_algorithm("gemm/nvfp4_gemv", ARENA_ROOT)
                target = bench.resolve_bench_shape(spec)
                vshape = spec["shapes"]["verify"]
                v_out = [0.0] * max(1, len(bench.generate_inputs_from_spec(spec, vshape).get("out", [])) or 4096)

                def _side_effect(so_path, sp, inputs, shape, **kwargs):
                    if kwargs.get("tag") or "cand_gpu" in str(so_path):
                        return {
                            "device_available": True,
                            "ok": True,
                            "out": v_out,
                            "verify_gpu_us": 10.0,
                            "bench_gpu_us": 10.0,
                            "bench_shape_used": dict(target),
                        }
                    return {
                        "device_available": True,
                        "ok": False,
                        "oom": True,
                        "attempted_shape": dict(target),
                        "reason": "champion OOM",
                    }

                with (
                    mock.patch.object(
                        bench,
                        "compile_cuda_shared_runner",
                        side_effect=[
                            {**mock_compile, "so_path": str(root / "cand_gpu.so")},
                            {**mock_compile, "so_path": str(root / "champ_gpu.so")},
                        ],
                    ),
                    mock.patch.object(bench, "execute_cuda_runner", side_effect=_side_effect),
                ):
                    r_champ_oom = bench.run_benchmark(
                        algo_id="gemm/nvfp4_gemv",
                        submission_path=cand_cu,
                        backend="cuda_sm121",
                        cache_dir=root / "cache",
                    )
                self.assertFalse(r_champ_oom["passed"])
                self.assertIn("champion_oom", r_champ_oom["exec_mode"])

    def test_context_sweep_rejects_oom_and_continues_next_context(self) -> None:
        fake_builders = {
            "attention/qsa_decode": lambda ctx, base: {**base, "seq_len": ctx},
        }

        def _fake_exec(so_path, spec, inputs, shape, **kwargs):
            if shape["seq_len"] == 64:
                return {
                    "device_available": True,
                    "ok": False,
                    "oom": True,
                    "attempted_shape": dict(shape),
                    "reason": "injected OOM at 64",
                }
            return {
                "device_available": True,
                "ok": True,
                "out": [],
                "verify_gpu_us": 1.0,
                "bench_gpu_us": 12.5,
                "bench_shape_used": dict(shape),
            }

        with (
            mock.patch.object(context_sweep, "CTX_ALGO_BUILDERS", fake_builders),
            mock.patch.object(bench, "compile_cuda_shared_runner", return_value={"compiled": True, "so_path": "/tmp/x.so", "spills_bytes": 0}),
            mock.patch.object(bench, "execute_cuda_runner", side_effect=_fake_exec),
        ):
            sweeps = context_sweep.sweep_context_lengths(ctx_lengths=[64, 4096], backend="cuda_sm121")

        pts = sweeps["attention/qsa_decode"]
        self.assertEqual(len(pts), 2)
        self.assertEqual(pts[0]["status"], "oom")
        self.assertIsNone(pts[0]["latency_us"])
        self.assertEqual(pts[0]["attempted_shape"]["seq_len"], 64)
        self.assertEqual(pts[1]["status"], "ok")
        self.assertEqual(pts[1]["latency_us"], 12.5)


if __name__ == "__main__":
    unittest.main()
