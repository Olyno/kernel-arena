"""Peak live-allocation tests for the shim-tracked replay pass in scripts/bench.py."""

from __future__ import annotations
import json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from typing import Any
from unittest import mock
ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402
def trace_text(rows: list[str], *, unified: str = "1", pid: str = "4242", terminated: bool = True) -> str:
    out = ["arena_peak_trace v1", f"pid {pid}"] + ([f"unified {unified}"] if unified is not None else [])
    out.extend(row.replace("{seq}", str(i)) for i, row in enumerate(rows, start=1))
    return "\n".join(out + (["end"] if terminated else [])) + "\n"
def A(seq_ptr: str, nbytes: int, space: str = "D") -> str: return f"A {{seq}} {seq_ptr} {nbytes} {space}"
def F(ptr: str, space: str = "D") -> str: return f"F {{seq}} {ptr} {space}"
L = "L {seq}"
PEAK_NUMBERS = ("peak_live_bytes", "cold_peak_bytes", "warm_peak_bytes",
                "persistent_peak_bytes", "incremental_peak_bytes", "end_live_bytes")
TWO_BUF_SPEC = {"c_abi": {"args": [
    {"name": "x", "type": "float*", "len_expr": "n", "role": "input"},
    {"name": "y", "type": "float*", "len_expr": "n", "role": "output"},
    {"name": "n", "type": "int"},
]}}
TWO_BUF_SHAPE = {"n": 8}

class PeakLiveReplayTest(unittest.TestCase):
    def replay(self, rows: list[str], **kw: Any) -> dict[str, Any]:
        return bench.compute_peak_memory_report(trace_text(rows), **kw)

    def test_overlapping_buffers_stack(self) -> None:
        report = self.replay([A("0x1000", 100), A("0x2000", 150), F("0x1000"), F("0x2000")])
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["peak_live_bytes"], 250, "live blocks coexist; their bytes are concurrent")
        self.assertEqual(report["end_live_bytes"], 0)

    def test_non_overlapping_buffers_never_stack(self) -> None:
        report = self.replay([A("0x1000", 100), F("0x1000"), A("0x1000", 100)])
        self.assertEqual(report["peak_live_bytes"], 100, "the second lifecycle starts after the first ended; peak is live max, never end - start")
        self.assertEqual(report["end_live_bytes"], 100)

    def test_true_peak_exceeds_persistent_and_incremental_alone(self) -> None:
        report = self.replay([A("0x100", 1000), L, A("0x400", 5000, "S"), F("0x400", "S")])
        self.assertEqual((report["persistent_peak_bytes"], report["incremental_peak_bytes"]), (1000, 5000))
        self.assertEqual(report["peak_live_bytes"], 6000, "peak overlaps persistent and incremental live bytes")
    def test_retained_scratch_raises_every_later_peak(self) -> None:
        report = self.replay([
            A("0x100", 640), A("0x200", 2560), A("0x300", 512, "S"), L,
            A("0x400", 300, "S"), L, F("0x400", "S"), A("0x500", 300, "S"), L,
        ])
        self.assertEqual(report["cold_peak_bytes"], 3712, "cold phase ends at the first launch")
        self.assertEqual(report["warm_peak_bytes"], 4012, "iteration workspace and retained scratch raise the warm peak")
        self.assertEqual((report["persistent_peak_bytes"], report["incremental_peak_bytes"]), (3712, 300))
        self.assertEqual((report["peak_live_bytes"], report["end_live_bytes"]), (4012, 4012))
    def test_cold_and_warm_peaks_are_separate(self) -> None:
        report = self.replay([A("0x100", 4096), A("0x200", 512), L, F("0x100"), A("0x300", 128, "S"), L])
        self.assertEqual((report["cold_peak_bytes"], report["warm_peak_bytes"]), (4608, 640))
        self.assertEqual(report["warm_peak_bytes"], 640, "init-time bytes freed after launch never inflate the warm peak")
    def test_missing_launch_boundary_is_none_not_zero(self) -> None:
        report = self.replay([A("0x1", 100), A("0x2", 50)])
        self.assertEqual(report["status"], "ok")
        self.assertIsNone(report["cold_peak_bytes"])
        self.assertIsNone(report["warm_peak_bytes"])
        self.assertIn("launch boundary", str(report["phase_reason"]))
        self.assertEqual(report["peak_live_bytes"], 150)
    def test_unified_memory_counts_host_and_device_views_once(self) -> None:
        rows = [A("0x900", 1024, "H"), A("0x900", 1024, "D"), L, F("0x900", "D"), F("0x900", "H")]
        report = bench.compute_peak_memory_report(trace_text(rows, unified="1"))
        self.assertEqual((report["status"], report["unified_memory"]), ("ok", True))
        self.assertEqual(report["peak_live_bytes"], 1024, "views of one physical block are counted once")
        self.assertEqual(report["end_live_bytes"], 0)
    def test_discrete_memory_keeps_host_and_device_apart(self) -> None:
        rows = [A("0x900", 1024, "H"), A("0x900", 1024, "D"), L, F("0x900", "D"), F("0x900", "H")]
        report = bench.compute_peak_memory_report(trace_text(rows, unified="0"))
        self.assertEqual((report["status"], report["unified_memory"], report["peak_live_bytes"]), ("ok", False, 2048))
    def test_unknown_memory_model_refuses_ambiguous_views(self) -> None:
        rows = [A("0x900", 1024, "H"), A("0x900", 1024, "D"), L]
        report = bench.compute_peak_memory_report(trace_text(rows, unified="-1"))
        self.assertEqual(report["status"], "unavailable")
        for key in PEAK_NUMBERS:
            self.assertIsNone(report[key])
        self.assertIn("memory model is unknown", report["reason"])

    def test_honest_failures_never_become_zero(self) -> None:
        broken = [
            ("no header", "pid 1\nunified 0\nend\n", "missing arena_peak_trace v1 header"),
            ("no end", "arena_peak_trace v1\npid 1\nunified 0\n", "truncated"),
            ("no unified", "arena_peak_trace v1\npid 1\nend\n", "no pid/unified header"),
            ("negative bytes", trace_text([A("0x1", -5)]), "negative"),
            ("seq gap", "arena_peak_trace v1\npid 1\nunified 0\nA 3 0x1 5 D\nend\n", "sequence"),
            ("unknown line", trace_text([A("0x1", 8), "Z {seq}"]), "unknown event line"),
            ("free first", trace_text([F("0x777"), A("0x777", 8)]), "free of never-allocated"),
            ("double alloc", trace_text([A("0x1", 8), A("0x1", 8)]), "covers a live block"),
            ("bad pid", "arena_peak_trace v1\npid x\nunified 0\nend\n", "pid header"),
        ]
        for label, text, expected in broken:
            with self.subTest(case=label):
                report = bench.compute_peak_memory_report(text)
                self.assertEqual(report["status"], "unavailable")
                self.assertIn(expected, report["reason"])
                for key in PEAK_NUMBERS:
                    self.assertIsNone(report[key])
                self.assertIsNone(report["components"]["inputs_bytes"])

class PeakComponentAttributionTest(unittest.TestCase):
    def test_abi_buffers_scratch_and_globals_are_separate_fields(self) -> None:
        rows = [A("0x100", 32), A("0x200", 32), A("0x300", 512, "S"), L, L, F("0x100"), F("0x200"), F("0x300", "S")]
        report = bench.compute_peak_memory_report(trace_text(rows), spec=TWO_BUF_SPEC, timed_shape=TWO_BUF_SHAPE, expected_launches=2)
        comp = report["components"]
        self.assertEqual(report["status"], "ok")
        self.assertEqual((comp["inputs_bytes"], comp["outputs_bytes"]), (32, 32))
        self.assertEqual((comp["scratch_reusable_bytes"], comp["temp_workspace_peak_bytes"]), (512, 0))
        self.assertIsNone(comp["device_globals_bytes"], "static globals stay None -- never 0, never an estimate")
        self.assertIn("invisible to allocator", comp["reason"])
        self.assertEqual(report["expected_launches"], 2)
        self.assertEqual(report["launch_events"], 2)

    def test_transient_staging_is_not_an_abi_buffer(self) -> None:
        rows = [A("0x100", 32), A("0x900", 128), A("0x200", 32), F("0x900"), A("0x300", 512, "S"), L, L]
        report = bench.compute_peak_memory_report(trace_text(rows), spec=TWO_BUF_SPEC, timed_shape=TWO_BUF_SHAPE)
        comp = report["components"]
        self.assertEqual((comp["inputs_bytes"], comp["outputs_bytes"]), (32, 32), "a staging copy freed before the first launch never claims an ABI role")
        self.assertEqual(comp["scratch_reusable_bytes"], 512)

    def test_attribution_mismatch_refuses_instead_of_guessing(self) -> None:
        rows = [A("0x100", 33), A("0x200", 32), A("0x300", 512, "S"), L, L]
        report = bench.compute_peak_memory_report(trace_text(rows), spec=TWO_BUF_SPEC, timed_shape=TWO_BUF_SHAPE)
        comp = report["components"]
        self.assertEqual(report["status"], "ok", "totals were measured even where attribution refuses")
        self.assertIsNone(comp["inputs_bytes"])
        self.assertIsNone(comp["outputs_bytes"])
        self.assertIn("never guessed", comp["reason"])
        self.assertEqual(report["peak_live_bytes"], 577)

    def test_iteration_workspace_is_temporary_and_reusable_scratch_is_zero(self) -> None:
        rows = [A("0x100", 32), A("0x200", 32), L, A("0x400", 128, "S"), F("0x400", "S"), L]
        report = bench.compute_peak_memory_report(trace_text(rows), spec=TWO_BUF_SPEC, timed_shape=TWO_BUF_SHAPE)
        comp = report["components"]
        self.assertEqual((comp["scratch_reusable_bytes"], comp["temp_workspace_peak_bytes"]), (0, 128))
        self.assertEqual(report["incremental_peak_bytes"], 128)

class PeakShimAndDriverTest(unittest.TestCase):
    def test_shim_source_interposes_the_wrapper_allocators(self) -> None:
        src = bench._PEAK_SHIM_SOURCE
        for symbol in ("cudaMalloc", "cudaFree", "cudaMallocAsync", "cudaFreeAsync",
                       "cudaMallocManaged", "cudaHostAlloc", "cudaLaunchKernel", "ARENA_PEAK_TRACE"):
            self.assertIn(symbol, src)

    @unittest.skipUnless(shutil.which("cc") or shutil.which("gcc"), "shim build needs a C compiler")
    def test_shim_builds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so, note = bench.build_peak_memory_shim(Path(tmp))
            self.assertIsNotNone(so, note)
            self.assertTrue(so.is_file())

    def test_peak_driver_is_hidden_entry(self) -> None:
        with mock.patch.object(bench, "_peak_memory_driver_main", return_value=9) as driver:
            self.assertEqual(bench.main(["--peak-memory-driver", "a", "b", "c", "d", "e", "f"]), 9)
            driver.assert_called_once_with(["a", "b", "c", "d", "e", "f"])

    def test_peak_driver_child_writes_honest_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result_file = Path(tmp) / "driver_result.json"
            proc = subprocess.run([sys.executable, str(ARENA_ROOT / "scripts" / "bench.py"), "--peak-memory-driver",
                                   str(Path(tmp) / "no_such_runner.so"), "{}", "{}", "1", "1", str(result_file)],
                                  capture_output=True, text=True, timeout=120)
            payload = json.loads(result_file.read_text(encoding="utf-8"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotEqual(payload["rc"], 0)
        self.assertIsNone(payload["median_us"])
        self.assertIn("peak driver failed", payload["reason"])

def fake_traced_run(trace_for: Any, driver_rc: int = 0) -> Any:
    def _run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        trace_path = Path(kw["env"]["ARENA_PEAK_TRACE"])
        trace_path.write_text(trace_for(cmd), encoding="utf-8")
        Path(cmd[-1]).write_text(json.dumps({"rc": driver_rc, "median_us": 100.0, "reason": ""}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return _run

class PeakMeasureTest(unittest.TestCase):
    def measure(self, so: Path | None = None, **kw: Any) -> dict[str, Any]:
        return bench.measure_peak_memory(so, TWO_BUF_SPEC, TWO_BUF_SHAPE, warmup=1, iters=3, **kw)

    def test_unavailable_without_compiled_wrapper(self) -> None:
        with mock.patch.object(bench.subprocess, "run") as runner:
            report = self.measure()
        runner.assert_not_called()
        self.assertEqual((report["status"], report["availability"], report["backend"]), ("unavailable", "unavailable", "none"))
        for key in PEAK_NUMBERS:
            self.assertIsNone(report[key])
        self.assertIn("no compiled launch wrapper", report["reason"])

    def test_unavailable_without_c_compiler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "cand_gpu.so"
            so.write_bytes(b"\x7fELF")
            with mock.patch.object(bench, "build_peak_memory_shim", return_value=(None, "no C compiler (cc/gcc) found for the allocation-tracking shim")), \
                    mock.patch.object(bench.subprocess, "run") as runner:
                report = self.measure(so)
        runner.assert_not_called()
        self.assertEqual(report["status"], "unavailable")
        self.assertIn("no C compiler", report["reason"])
        self.assertIsNone(report["peak_live_bytes"])

    def test_child_and_trace_failures_are_unavailable(self) -> None:
        def raise_timeout(cmd: list[str], **_kw: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd, 600)
        good = trace_text([A("0x100", 32), A("0x200", 32), L, L, F("0x100"), F("0x200")])
        def _run_writes_no_trace(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            Path(cmd[-1]).write_text(json.dumps({"rc": 0, "median_us": 1.0, "reason": ""}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        cases = [
            (mock.patch.object(bench.subprocess, "run", side_effect=raise_timeout), "exceeded"),
            (mock.patch.object(bench.subprocess, "run", side_effect=OSError("not permitted")), "could not start"),
            (mock.patch.object(bench.subprocess, "run", side_effect=fake_traced_run(lambda _c: good, driver_rc=3)), "failed under tracking"),
            (mock.patch.object(bench.subprocess, "run", side_effect=_run_writes_no_trace), "no allocation trace"),
            (mock.patch.object(bench.subprocess, "run", side_effect=fake_traced_run(lambda _c: "not a trace\n")), "header"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "cand_gpu.so"
            so.write_bytes(b"\x7fELF")
            for patcher, expected in cases:
                with self.subTest(expected=expected), patcher:
                    report = self.measure(so)
                self.assertEqual(report["status"], "unavailable")
                self.assertIsNone(report["peak_live_bytes"])
                self.assertIn(expected, report["reason"])

    def test_ok_report_contract_and_isolation(self) -> None:
        cand_trace = trace_text([A("0x100", 32), A("0x200", 32), L, L, F("0x100"), F("0x200")])
        champ_trace = trace_text([A("0x100", 64), A("0x200", 64), L, L, F("0x100"), F("0x200")])
        def trace_for(cmd: list[str]) -> str:
            return cand_trace if "cand" in cmd[cmd.index("--peak-memory-driver") + 1] else champ_trace
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand_gpu.so"
            champ = Path(tmp) / "champ_gpu.so"
            cand.write_bytes(b"\x7fELF")
            champ.write_bytes(b"\x7fELF")
            with mock.patch.object(bench.subprocess, "run", side_effect=fake_traced_run(trace_for)) as runner:
                first = self.measure(cand)
                second = self.measure(champ)
            cmd = runner.call_args_list[0][0][0]
            env0, env1 = (call[1]["env"] for call in runner.call_args_list)
        self.assertEqual((first["status"], first["peak_live_bytes"]), ("ok", 64))
        self.assertEqual((second["status"], second["peak_live_bytes"]), ("ok", 128))
        self.assertEqual(cmd[:3], [sys.executable, str(Path(bench.__file__).resolve()), "--peak-memory-driver"])
        self.assertEqual(cmd[cmd.index("--peak-memory-driver") + 1], str(cand))
        self.assertEqual(cmd[-3:-1], ["1", "3"], "warmup and iters reach the traced child")
        self.assertTrue(any(p.endswith("arena_peak_trace.so") for p in env0["LD_PRELOAD"].split(":")))
        self.assertTrue(env0["ARENA_PEAK_TRACE"].startswith(tempfile.gettempdir()))
        self.assertNotEqual(env0["ARENA_PEAK_TRACE"], env1["ARENA_PEAK_TRACE"], "each contender gets a fresh private child session")
        self.assertFalse(Path(env0["ARENA_PEAK_TRACE"]).exists(), "the tracked session is destroyed before the report returns")

    def test_reports_are_independent_across_contenders(self) -> None:
        def trace_for(cmd: list[str]) -> str:
            small = trace_text([A("0x1", 100), A("0x2", 150), L, F("0x1"), F("0x2")])
            big = trace_text([A("0x1", 700), L, A("0x2", 800, "S")])
            return small if "cand" in cmd[cmd.index("--peak-memory-driver") + 1] else big
        with tempfile.TemporaryDirectory() as tmp:
            cand, champ = Path(tmp) / "cand_gpu.so", Path(tmp) / "champ_gpu.so"
            cand.write_bytes(b"\x7fELF"); champ.write_bytes(b"\x7fELF")
            with mock.patch.object(bench.subprocess, "run", side_effect=fake_traced_run(trace_for)):
                c = self.measure(cand)
                h = self.measure(champ)
        self.assertEqual((c["peak_live_bytes"], c["end_live_bytes"]), (250, 0))
        self.assertEqual((h["peak_live_bytes"], h["end_live_bytes"]), (1500, 1500))

class PeakCliWiringTest(unittest.TestCase):
    def test_flag_reaches_run_benchmark(self) -> None:
        with mock.patch.object(bench, "run_benchmark", return_value={"passed": True}) as run_fn:
            self.assertEqual(bench.main(["--algo", "quantization/wht_hadamard", "--submission", "champion.cu", "--peak-memory"]), 0)
            self.assertTrue(run_fn.call_args.kwargs["peak_memory"])
            bench.main(["--algo", "quantization/wht_hadamard", "--submission", "champion.cu"])
            self.assertFalse(run_fn.call_args.kwargs["peak_memory"])

class RunBenchmarkPeakIntegrationTest(unittest.TestCase):
    champ_cu = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cuda_sm121" / "champion.cu"

    def fake_exec(self, so_path: Path, spec: dict, inputs: dict, shape: dict, **_kw: Any) -> dict:
        return {"device_available": True, "ok": True, "out": [0.5, -0.25], "bench_gpu_us": 10.0, "bench_shape_used": dict(shape)}

    def run_cuda_bench(self, tmp: str, submission: Path, *, peak_memory: bool, traced: Any = None) -> tuple[dict[str, Any], Any, Any]:
        files: dict[str, Path] = {}
        def fake_compile(*args: Any, tag: str = "cand_gpu", **_kw: Any) -> dict[str, Any]:
            so = Path(tmp) / f"{tag}.so"
            so.write_bytes(b"\x7fELF")
            files[tag] = so
            return {"compiled": True, "compiler": "nvcc", "spills_bytes": 0, "so_path": str(so)}
        patches = {
            "which": mock.patch.object(bench.shutil, "which", side_effect=lambda name: "/usr/local/bin/nvcc" if name == "nvcc" else None),
            "oracle": mock.patch.object(bench, "_load_or_run_oracle", return_value=(8.0, [0.5, -0.25])),
            "compile": mock.patch.object(bench, "compile_cuda_shared_runner", side_effect=fake_compile),
            "execute": mock.patch.object(bench, "execute_cuda_runner", side_effect=self.fake_exec),
            "parity": mock.patch.object(bench, "run_dispatch_parity_gate", return_value={"status": "self_deterministic"}),
            "subprocess": mock.patch.object(bench.subprocess, "run", side_effect=traced if traced is not None else []),
        }
        handles = {name: p.start() for name, p in patches.items()}
        try:
            result = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=submission, backend="cuda_sm121",
                                         arena_root=ARENA_ROOT, warmup=1, iters=3, peak_memory=peak_memory)
        finally:
            for p in reversed(list(patches.values())):
                p.stop()
        return result, handles["subprocess"], files

    def cand_trace(self) -> str:
        return trace_text([A("0x100", 2048), A("0x200", 2048), L, L, F("0x100"), F("0x200")])

    def champ_trace(self) -> str:
        return trace_text([A("0x100", 3072), A("0x200", 2048), L, L, F("0x100"), F("0x200")])

    def traced_for(self) -> Any:
        def _run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            so = cmd[cmd.index("--peak-memory-driver") + 1]
            trace = self.cand_trace() if "cand" in so else self.champ_trace()
            Path(kw["env"]["ARENA_PEAK_TRACE"]).write_text(trace, encoding="utf-8")
            Path(cmd[-1]).write_text(json.dumps({"rc": 0, "median_us": 10.0, "reason": ""}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return _run

    def test_peak_report_absent_unless_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, sub, _f = self.run_cuda_bench(tmp, self.champ_cu, peak_memory=False)
            self.assertTrue(result["passed"], result.get("reason"))
            self.assertNotIn("peak_memory", result)
            self.assertIsNone(result["peak_memory_bytes"])
            sub.assert_not_called()

    def test_measured_report_is_attached_outside_event_timing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            submission = Path(tmp) / "challenger.cu"
            submission.write_text("// challenger\n", encoding="utf-8")
            result, sub, files = self.run_cuda_bench(tmp, submission, peak_memory=True, traced=self.traced_for())
            self.assertTrue(result["passed"], result.get("reason"))
            summary = result["peak_memory"]
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["contenders"]["candidate"]["peak_live_bytes"], 4096)
            self.assertEqual(summary["contenders"]["champion"]["peak_live_bytes"], 5120, "the champion peak comes from the champion's own trace")
            self.assertEqual(result["peak_memory_bytes"], 4096, "the top-line peak is the contender under verification")
            self.assertEqual((result["cand_gpu_us"], result["champ_gpu_us"]), (10.0, 10.0), "the event-timed pass is never re-measured or altered")
            self.assertEqual(sub.call_count, 2, "one tracked child per contender")
            tracked_sos = {call[0][0][call[0][0].index("--peak-memory-driver") + 1] for call in sub.call_args_list}
            self.assertEqual(tracked_sos, {str(files["cand_gpu"]), str(files["champ_gpu"])})

    def test_self_submission_tracks_only_the_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, sub, _f = self.run_cuda_bench(tmp, self.champ_cu, peak_memory=True, traced=self.traced_for())
            self.assertEqual(list(result["peak_memory"]["contenders"]), ["candidate"])
            self.assertEqual(sub.call_count, 1)

    def test_untracked_cpu_pass_stays_honestly_unavailable(self) -> None:
        champ_c = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cpu" / "champion.c"
        result = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=champ_c, backend="cpu",
                                     arena_root=ARENA_ROOT, warmup=1, iters=3, peak_memory=True)
        self.assertTrue(result["passed"], result.get("reason"))
        report = result["peak_memory"]["contenders"]["candidate"]
        self.assertEqual(report["status"], "unavailable")
        self.assertIn("no compiled launch wrapper", report["reason"])
        self.assertIsNone(result["peak_memory_bytes"])
        for key in PEAK_NUMBERS:
            self.assertIsNone(report[key])

@unittest.skipUnless(shutil.which("nvcc") and (shutil.which("cc") or shutil.which("gcc")), "real peak pass needs nvcc + a C compiler + a CUDA GPU")
class RealPeakMemoryTest(unittest.TestCase):
    def test_champion_peak_report_is_measured_or_explicitly_unavailable(self) -> None:
        result = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=self.champ_cu, backend="cuda_sm121",
                                     arena_root=ARENA_ROOT, warmup=1, iters=3, peak_memory=True)
        self.assertIn("peak_memory", result)
        self.assertIn(result["peak_memory"]["status"], ("ok", "unavailable"))
RealPeakMemoryTest.champ_cu = RunBenchmarkPeakIntegrationTest.champ_cu
if __name__ == "__main__":
    unittest.main()
