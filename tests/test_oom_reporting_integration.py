"""Integrated regression: OOM and geometry-mismatch must never yield timings, speedups or promotion.

Companion to tests/test_oom_reporting.py (which stubs ``execute_cuda_runner`` and the
sweep executor at the Python-function seam). This module keeps the integrated pipeline
real — ``bench.execute_cuda_runner`` with its ctypes packing, ``run_benchmark``'s
champion/challenger comparison and verdict logic, and ``context_sweep.sweep_context_lengths``'
per-context accounting — and injects failures only at the true external boundaries:

* the ctypes-loaded arena runner library (what the compiled CUDA ``.so`` would expose),
* the nvcc toolchain + oracle, which cannot run on a GPU-less host anyway.

The shape-mismatch cases replay the historical failure mode this guard was built for:
a runner boundary that silently times on a smaller shape than requested and reports it.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402
import context_sweep  # noqa: E402

# Outcome labels: ("ok", timed_us) or ("oom", error_message).
DeviceDecision = tuple[str, Any]
DevicePolicy = Callable[[str, tuple[Any, ...]], DeviceDecision]

# Keys that only ever appear when a comparison produced real device timings.
TIMING_KEYS = (
    "speedup_x",
    "speedup_vs_champion_x",
    "cand_gpu_us",
    "champ_gpu_us",
    "bench_shape",
    "beats_champion",
)


class _FakeFn:
    """Stand-in for a ctypes function pointer on a fake shared library."""

    def __init__(self, handler: Callable[..., int]) -> None:
        self._handler = handler
        self.argtypes: list = []
        self.restype = None

    def __call__(self, *args):  # noqa: ANN204 - mirrors ctypes call protocol
        return self._handler(*args)


def make_fake_cdll(
    spec: dict[str, Any],
    policy: DevicePolicy,
    tag_of: Callable[[str], str],
    loads: list[str],
    bench_calls: list[tuple[str, tuple[Any, ...]]],
) -> Callable[[str], Any]:
    """Return a ``ctypes.CDLL`` replacement faithful to the generated runner ABI.

    ``arena_run_verify`` always succeeds on the small verify shape (like a device that
    has room for verification but not for the full timing arena). ``arena_run_bench``
    consults ``policy(tag, scalars)`` for every timing attempt, so an OOM is produced
    exactly where the real allocator would report it: rc=3 plus an error message.
    """
    n_scalars = sum(1 for a in spec["c_abi"]["args"] if a["type"] in ("int", "float"))

    def _load(so_path: str) -> Any:
        path = str(so_path)
        loads.append(path)
        tag = tag_of(path)

        def _verify(*args: Any) -> int:
            # Trailing args: counts*, verify_us*, err_buf*, capacity.
            args[-3]._obj.value = 7.5
            return 0

        def _run_bench(*args: Any) -> int:
            scalars = tuple(args[:n_scalars])
            bench_calls.append((tag, scalars))
            # Trailing args: counts*, mods*, warmup, iters, bench_us*, err_buf*, capacity.
            decision = policy(tag, scalars)
            if decision[0] == "oom":
                args[-2].value = str(decision[1]).encode("utf-8")
                return 3
            args[-3]._obj.value = float(decision[1])
            return 0

        def _parity(*args: Any) -> int:
            # Unmeasured timed-shape replay for the dispatch-parity gate. Trailing args:
            # counts*, mods*, parity_out*, err_buf*, capacity. Leaving the harness's
            # zero-filled output buffer untouched makes every replay (both tags) bitwise
            # identical and finite: the gate's equality/finiteness checks pass and the
            # verdict stays decided by the injected policy above.
            return 0

        class _Lib:
            pass

        lib = _Lib()
        lib.arena_run_verify = _FakeFn(_verify)
        lib.arena_run_bench = _FakeFn(_run_bench)
        lib.arena_run_parity = _FakeFn(_parity)
        return lib

    return _load


class IntegratedComparisonTest(unittest.TestCase):
    """OOM or lying geometry from either contender must reject before any score exists."""

    def setUp(self) -> None:
        self._cat, self._short_id, self._dir, self.spec = bench.resolve_algorithm(
            "gemm/nvfp4_gemv", ARENA_ROOT
        )
        self.bench_shape = bench.resolve_bench_shape(self.spec)
        # run_benchmark verifies at the spec verify shape (out length == N there).
        self.ref_len = int(self.spec["shapes"]["verify"]["N"])
        self.target_n = int(self.bench_shape["N"])

    @staticmethod
    def _tag_of(so_path: str) -> str:
        return "cand" if "cand" in so_path else "champ"

    def _run(
        self,
        policy: DevicePolicy,
        runner_wrapper: Callable[..., dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], list[str], list[tuple[str, tuple[Any, ...]]]]:
        loads: list[str] = []
        bench_calls: list[tuple[str, tuple[Any, ...]]] = []

        def _fake_compile(algo_id, spec, backend, kernel_path, tmp_dir, tag=None, **kw):  # noqa: ANN001
            return {
                "compiled": True,
                "compiler": "nvcc",
                "so_path": str(Path(tmp_dir) / f"{tag}.so"),
                "spills_bytes": 0,
                "ptx_spill_rejected": False,
            }

        with tempfile.TemporaryDirectory() as td:
            cand = Path(td) / "cand.cu"
            cand.write_text("__global__ void arena_candidate() {}\n", encoding="utf-8")
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.object(bench.shutil, "which", return_value="/usr/local/cuda/bin/nvcc")
                )
                stack.enter_context(
                    mock.patch.object(bench, "_load_or_run_oracle", return_value=(100.0, [0.0] * self.ref_len))
                )
                stack.enter_context(
                    mock.patch.object(bench, "compile_cuda_shared_runner", side_effect=_fake_compile)
                )
                stack.enter_context(
                    mock.patch.object(
                        bench.ctypes,
                        "CDLL",
                        side_effect=make_fake_cdll(self.spec, policy, self._tag_of, loads, bench_calls),
                    )
                )
                if runner_wrapper is not None:
                    stack.enter_context(
                        mock.patch.object(bench, "execute_cuda_runner", side_effect=runner_wrapper)
                    )
                result = bench.run_benchmark(
                    algo_id="gemm/nvfp4_gemv",
                    submission_path=cand,
                    backend="cuda_sm121",
                )
        return result, loads, bench_calls

    def _assert_rejected_without_score(self, result: dict[str, Any]) -> None:
        self.assertFalse(result["passed"])
        self.assertEqual(result["verdict"], "REJECTED")
        for key in TIMING_KEYS:
            self.assertNotIn(key, result, f"rejected comparison must not publish {key}")

    def test_challenger_oom_is_rejected_without_fallback_or_fabricated_timing(self) -> None:
        def policy(tag: str, scalars: tuple[Any, ...]) -> DeviceDecision:
            if tag == "cand":
                return ("oom", "cudaMalloc failed: out of memory (challenger arena)")
            return ("ok", 20.0)

        result, loads, bench_calls = self._run(policy)

        self._assert_rejected_without_score(result)
        self.assertIn("oom", result["exec_mode"])
        self.assertIn("out of memory", result["reason"])
        self.assertEqual(result["attempted_shape"], self.bench_shape, "must retain the attempted shape")
        # Real boundary proof: the challenger timed once, at the requested N, and never
        # fell back to a smaller shape; the champion was never even executed.
        cand_calls = [c for c in bench_calls if c[0] == "cand"]
        self.assertEqual(len(cand_calls), 1, "OOM must not trigger a smaller-shape retry")
        self.assertEqual(cand_calls[0][1][0], self.target_n)
        self.assertFalse(any("champ" in p for p in loads), "champion must not run after challenger OOM")

    def test_champion_oom_is_rejected_without_speedup_or_promotion(self) -> None:
        def policy(tag: str, scalars: tuple[Any, ...]) -> DeviceDecision:
            if tag == "champ":
                return ("oom", "cudaMalloc failed: out of memory (champion arena)")
            return ("ok", 8.0)

        result, loads, bench_calls = self._run(policy)

        self._assert_rejected_without_score(result)
        self.assertIn("champion_oom", result["exec_mode"])
        self.assertIn("out of memory", result["reason"])
        self.assertEqual(result["attempted_shape"], self.bench_shape)
        champ_calls = [c for c in bench_calls if c[0] == "champ"]
        self.assertEqual(len(champ_calls), 1, "champion OOM must not retry at a smaller shape")
        self.assertEqual(champ_calls[0][1][0], self.target_n)
        self.assertTrue(any("champ" in p for p in loads))

    def _lying_runner(self, liar_tag: str) -> Callable[..., dict[str, Any]]:
        """Wrap the real runner so one contender reports a shrunken timed shape.

        This reproduces the historical misbehavior (time on a smaller allocation, report
        the smaller geometry) at the runner boundary, while packing, verify, timing
        plumbing and the whole comparison logic below the seam stay real.
        """
        real_exec = bench.execute_cuda_runner

        def _wrapper(so_path: Path, spec, inputs, shape, **kw):  # noqa: ANN001
            res = real_exec(so_path, spec, inputs, shape, **kw)
            if self._tag_of(str(so_path)) == liar_tag and res.get("ok"):
                res = {**res, "bench_shape_used": {**shape, "N": shape["N"] // 2}}
            return res

        return _wrapper

    def test_challenger_shape_mismatch_rejected_before_champion_timing(self) -> None:
        result, loads, bench_calls = self._run(
            lambda tag, scalars: ("ok", 8.0), runner_wrapper=self._lying_runner("cand")
        )

        self._assert_rejected_without_score(result)
        self.assertIn("shape_mismatch", result["exec_mode"])
        self.assertNotIn("champion", result["exec_mode"])
        self.assertIn(str(self.target_n), result["reason"])
        self.assertFalse(any("champ" in p for p in loads), "champion must not be timed after a challenger mismatch")

    def test_champion_shape_mismatch_rejected_before_promotion(self) -> None:
        result, loads, bench_calls = self._run(
            lambda tag, scalars: ("ok", 8.0), runner_wrapper=self._lying_runner("champ")
        )

        self._assert_rejected_without_score(result)
        self.assertIn("champion_shape_mismatch", result["exec_mode"])
        self.assertIn(str(self.target_n), result["reason"])

    def test_control_valid_faster_challenger_still_promotes(self) -> None:
        """Without injected faults the same integrated harness does certify promotion,

        proving the rejections above are attributable to OOM/mismatch, not a
        blanket-rejecting harness."""
        result, loads, bench_calls = self._run(
            lambda tag, scalars: ("ok", 8.0 if tag == "cand" else 20.0)
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["verdict"], "NEW_CHAMPION")
        self.assertEqual(result["exec_mode"], "cuda_sm121_gpu_head_to_head")
        self.assertEqual(result["cand_gpu_us"], 8.0)
        self.assertEqual(result["champ_gpu_us"], 20.0)
        self.assertEqual(result["bench_shape"], self.bench_shape)
        self.assertTrue(result["beats_champion"])
        self.assertEqual(len(bench_calls), 2)


class IntegratedContextSweepTest(unittest.TestCase):
    """Sweep points must never publish latency for a failed context and must keep going."""

    ALGO = "attention/qsa_decode"
    POISON_CTX = 131072
    MISMATCH_CTX = 65536
    VALID_CTX = 4096

    def setUp(self) -> None:
        self._cat, self._short_id, self._dir, self.spec = bench.resolve_algorithm(
            self.ALGO, ARENA_ROOT
        )
        # c_abi int-argument order: B, Q_heads, KV_heads, D, seq_len
        self.seq_index = 4

    def _sweep(
        self,
        ctx_lengths: list[int],
        spy: Callable[..., dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[int]]:
        loads: list[str] = []
        bench_calls: list[tuple[str, tuple[Any, ...]]] = []

        def policy(tag: str, scalars: tuple[Any, ...]) -> DeviceDecision:
            seq_len = scalars[self.seq_index]
            if seq_len == self.POISON_CTX:
                return ("oom", "cudaMalloc 512MB KV arena failed: out of memory")
            return ("ok", 0.002 * seq_len)

        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    context_sweep,
                    "CTX_ALGO_BUILDERS",
                    {self.ALGO: lambda ctx, base: {**base, "seq_len": ctx}},
                )
            )
            stack.enter_context(
                mock.patch.object(
                    bench,
                    "compile_cuda_shared_runner",
                    return_value={"compiled": True, "so_path": "/tmp/arena_ctx_sweep.so", "spills_bytes": 0},
                )
            )
            stack.enter_context(
                mock.patch.object(
                    bench.ctypes,
                    "CDLL",
                    side_effect=make_fake_cdll(
                        self.spec, policy, lambda p: "champ", loads, bench_calls
                    ),
                )
            )
            if spy is not None:
                stack.enter_context(
                    mock.patch.object(bench, "execute_cuda_runner", side_effect=spy)
                )
            sweeps = context_sweep.sweep_context_lengths(
                ctx_lengths=ctx_lengths, backend="cuda_sm121"
            )
        return sweeps[self.ALGO], [c[1][self.seq_index] for c in bench_calls]

    def test_oom_point_has_no_latency_and_next_valid_context_still_runs(self) -> None:
        # Fully integrated: no executor stub — the OOM arrives as rc=3 from the
        # injected device boundary and the real sweep loop must absorb it.
        points, timed_seqs = self._sweep([self.POISON_CTX, self.VALID_CTX])

        self.assertEqual([p["ctx"] for p in points], [self.POISON_CTX, self.VALID_CTX])
        oom_pt, ok_pt = points
        self.assertEqual(oom_pt["status"], "oom")
        self.assertIsNone(oom_pt["latency_us"], "failed context must not publish latency")
        self.assertIsNone(oom_pt["gbps"], "failed context must not publish throughput")
        self.assertEqual(oom_pt["attempted_shape"]["seq_len"], self.POISON_CTX)
        self.assertIn("out of memory", oom_pt["note"], "attempted context keeps its error")

        self.assertEqual(ok_pt["status"], "ok")
        self.assertEqual(ok_pt["latency_us"], round(0.002 * self.VALID_CTX, 2))
        # gbps comes from the real estimate_bytes_for_ctx math, not an injected constant.
        self.assertEqual(ok_pt["gbps"], 512.0)
        self.assertEqual(timed_seqs, [self.POISON_CTX, self.VALID_CTX], "one timing attempt per context")

    def test_shape_mismatch_point_is_flagged_and_next_valid_context_still_runs(self) -> None:
        real_exec = bench.execute_cuda_runner

        def spy(so_path, spec, inputs, shape, **kw):  # noqa: ANN001
            res = real_exec(so_path, spec, inputs, shape, **kw)
            if res.get("ok") and shape["seq_len"] == self.MISMATCH_CTX:
                res = {
                    **res,
                    "bench_shape_used": {**shape, "seq_len": shape["seq_len"] // 2},
                }
            return res

        points, timed_seqs = self._sweep(
            [self.MISMATCH_CTX, self.POISON_CTX, self.VALID_CTX], spy=spy
        )

        mismatch_pt, oom_pt, ok_pt = points
        self.assertEqual(mismatch_pt["status"], "shape_mismatch")
        self.assertIsNone(mismatch_pt["latency_us"])
        self.assertIsNone(mismatch_pt["gbps"])
        self.assertEqual(mismatch_pt["attempted_shape"]["seq_len"], self.MISMATCH_CTX)
        self.assertEqual(mismatch_pt["bench_shape_used"]["seq_len"], self.MISMATCH_CTX // 2)
        self.assertEqual(oom_pt["status"], "oom")
        self.assertEqual(ok_pt["status"], "ok")
        self.assertEqual(ok_pt["latency_us"], round(0.002 * self.VALID_CTX, 2))
        self.assertEqual(timed_seqs, [self.MISMATCH_CTX, self.POISON_CTX, self.VALID_CTX])


if __name__ == "__main__":
    unittest.main()
