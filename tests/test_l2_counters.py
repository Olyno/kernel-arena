"""L2-counter tests for the profiler replay pass in scripts/bench.py."""

from __future__ import annotations

import csv, io, json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from typing import Any
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402

NCU_COLUMNS = ("ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value")
HIT_METRIC, REQUEST_METRIC = bench.L2_NCU_METRICS

def ncu_table(rows: list[tuple[str, ...]], columns: tuple[str, ...] = NCU_COLUMNS) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(list(columns))
    writer.writerows(rows)
    return buf.getvalue()

def cold_csv() -> str:
    rows = []
    for inst in range(4):
        rows.extend([
            (str(inst), "arena_fill_uniform_f32", HIT_METRIC, "sector", "900000"),
            (str(inst), "[CUDA memcpy HtoD]", REQUEST_METRIC, "sector", "800000"),
            (str(inst), "wht_hadamard_kernel", HIT_METRIC, "sector", "1,048,576"),
            (str(inst), "wht_hadamard_kernel", REQUEST_METRIC, "sector", "1,310,720"),
        ])
    return ncu_table(rows)

def fake_profiler_run(stdout: str, driver_rc: int = 0, returncode: int = 0, stderr: str = "") -> Any:
    def _run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        Path(cmd[-1]).write_text(json.dumps({"rc": driver_rc, "median_us": 100.0, "reason": "no CUDA device"}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)
    return _run

def which_via(mapping: dict[str, str]) -> Any:
    return lambda name: mapping.get(name)

class L2CounterParseTest(unittest.TestCase):
    def test_sums_wrapper_rows_and_divides_by_launches(self) -> None:
        parsed = bench.parse_l2_counter_output(cold_csv(), 4)
        self.assertTrue(parsed["ok"], parsed["reason"])
        self.assertEqual(parsed["l2_hit_sectors"], 1048576, "fill/copy rows excluded, sums / 4 launches")
        self.assertEqual(parsed["l2_request_sectors"], 1310720)
        self.assertAlmostEqual(parsed["l2_hit_rate_pct"], 80.0)
        self.assertEqual(parsed["kernel_instances"], 4)

    def test_hit_rate_aggregates_before_dividing(self) -> None:
        table = ncu_table([
            ("0", "k", HIT_METRIC, "sectors", "10"), ("0", "k", REQUEST_METRIC, "sectors", "20"),
            ("1", "k", HIT_METRIC, "sectors", "90"), ("1", "k", REQUEST_METRIC, "sectors", "900"),
        ])
        parsed = bench.parse_l2_counter_output(table, 2)
        self.assertTrue(parsed["ok"], parsed["reason"])
        self.assertAlmostEqual(parsed["l2_hit_rate_pct"], 10000.0 / 920.0, delta=1e-9,
                               msg="rate divides aggregated totals, never averages per-launch rates")
        self.assertGreater(abs(parsed["l2_hit_rate_pct"] - 30.0), 1.0, "per-launch rate average (30%) must not appear")
        self.assertEqual((parsed["l2_hit_sectors"], parsed["l2_request_sectors"]), (50, 460))

    def test_zero_requests_never_become_a_zero_ratio(self) -> None:
        table = ncu_table([("0", "k", HIT_METRIC, "sector", "0"), ("0", "k", REQUEST_METRIC, "sector", "0")])
        parsed = bench.parse_l2_counter_output(table, 1)
        self.assertFalse(parsed["ok"])
        self.assertIn("zero L2 request sectors", parsed["reason"])
        self.assertIsNone(parsed["l2_hit_rate_pct"])
        self.assertIsNone(parsed["l2_hit_sectors"])
        self.assertIsNone(parsed["l2_request_sectors"])

    def test_honest_failures_never_become_zero(self) -> None:
        rows2 = lambda a, b: ncu_table([("0", "k", *a), ("0", "k", *b)])
        broken_cases = [
            ("", "no profiler metric table"),
            (ncu_table([("0", "k", "lts__t_sector_hit_rate.pct", "pct", "80")]), "lts__t_sectors counter rows"),
            (rows2((HIT_METRIC, "sector", "N/A"), (REQUEST_METRIC, "sector", "1")), "unparseable counter value"),
            (rows2((HIT_METRIC, "sector", "-5"), (REQUEST_METRIC, "sector", "1")), "non-finite or negative"),
            (rows2((HIT_METRIC, "sector", "inf"), (REQUEST_METRIC, "sector", "1")), "non-finite or negative"),
            (rows2((HIT_METRIC, "pct", "5"), (REQUEST_METRIC, "sector", "1")), "unsupported unit"),
            (rows2((HIT_METRIC, "sector", "5"), (REQUEST_METRIC, "wat", "1")), "unsupported unit"),
            (rows2((HIT_METRIC, "sector", "500"), (REQUEST_METRIC, "sector", "400")), "exceed request sectors"),
        ]
        for text, expected_reason in broken_cases:
            with self.subTest(reason=expected_reason):
                parsed = bench.parse_l2_counter_output(text, 1)
                self.assertFalse(parsed["ok"])
                self.assertIn(expected_reason, parsed["reason"])
                self.assertIsNone(parsed["l2_hit_sectors"])
                self.assertIsNone(parsed["l2_request_sectors"])
                self.assertIsNone(parsed["l2_hit_rate_pct"])

    def test_zero_invocations_is_rejected(self) -> None:
        for invocations in (0, -3):
            with self.subTest(invocations=invocations), self.assertRaises(ValueError):
                bench.parse_l2_counter_output(cold_csv(), invocations)

class L2CounterMeasureTest(unittest.TestCase):
    def measure(self, *, so: Path | None = None, **kw: Any) -> dict[str, Any]:
        return bench.measure_l2_counters(so, {"c_abi": {"args": []}}, {"num_vectors": 4096, "block_size": 64}, **kw)

    def test_unavailable_without_backend_is_never_a_zero_estimate(self) -> None:
        with mock.patch.object(bench.shutil, "which", return_value=None), mock.patch.object(bench.subprocess, "run") as runner:
            report = self.measure()
        runner.assert_not_called()
        for k, v in (("status", "unavailable"), ("availability", "unavailable"), ("backend", "none"),
                     ("cache_control", "all"), ("scope", "cold-input")):
            self.assertEqual(report[k], v)
        for k in ("l2_hit_sectors", "l2_request_sectors", "l2_hit_rate_pct"):
            self.assertIsNone(report[k])
        self.assertEqual(report["timed_shape"], {"num_vectors": 4096, "block_size": 64})
        self.assertIn("never estimated", report["reason"])

    def test_unavailable_without_compiled_wrapper(self) -> None:
        with mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})), mock.patch.object(bench.subprocess, "run") as runner:
            self.assertIn("no compiled launch wrapper", self.measure()["reason"])
        runner.assert_not_called()

    def test_launch_and_child_failures_are_unavailable(self) -> None:
        def raise_timeout(cmd: list[str], **_kw: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd, 600)
        def raise_oserror(cmd: list[str], **_kw: Any) -> Any:
            raise OSError("profiler not permitted")
        zero_request_csv = ncu_table([("0", "k", HIT_METRIC, "sector", "0"), ("0", "k", REQUEST_METRIC, "sector", "0")])
        cases = [
            (raise_timeout, "exceeded"), (raise_oserror, "could not start"),
            (fake_profiler_run("", returncode=7, stderr="ERR: bad counter set"), "exit 7"),
            (fake_profiler_run("", driver_rc=2), "launch wrapper failed under profiling"),
            (fake_profiler_run(zero_request_csv), "zero L2 request sectors"),
        ]
        with tempfile.NamedTemporaryFile(suffix=".so") as so, mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})):
            for side_effect, expected in cases:
                with self.subTest(expected=expected), mock.patch.object(bench.subprocess, "run", side_effect=side_effect):
                    report = self.measure(so=Path(so.name))
                self.assertEqual(report["status"], "unavailable")
                self.assertIsNone(report["l2_hit_rate_pct"])
                self.assertIsNone(report["l2_hit_sectors"])
                self.assertIsNone(report["l2_request_sectors"])
                self.assertIn(expected, report["reason"])

    def test_ok_report_carries_measured_sectors_and_cmd_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "cand_gpu.so"
            so.write_bytes(b"\x7fELF")
            timed_shape = {"num_vectors": 4096, "block_size": 64}
            with mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})), \
                    mock.patch.object(bench.subprocess, "run", side_effect=fake_profiler_run(cold_csv())) as runner:
                report = bench.measure_l2_counters(so, {"c_abi": {"args": []}}, timed_shape, warmup=1, iters=3)
            cmd = runner.call_args[0][0]
            self.assertEqual(cmd[0], "/usr/bin/ncu")
            self.assertEqual(cmd[cmd.index("--metrics") + 1], ",".join(bench.L2_NCU_METRICS))
            self.assertIn("--csv", cmd)
            self.assertEqual(cmd[cmd.index("--cache-control") + 1], "all")
            self.assertEqual(cmd[cmd.index("--target-processes") + 1], "all")
            self.assertEqual(cmd[cmd.index("--l2-driver") + 1], str(so))
            self.assertEqual(cmd[cmd.index("--l2-driver") - 2: cmd.index("--l2-driver")], [sys.executable, str(Path(bench.__file__).resolve())])
            for k, v in (("status", "ok"), ("availability", "ok"), ("backend", "ncu"), ("timed_shape", timed_shape),
                         ("cache_control", "all"), ("scope", "cold-input"), ("wrapper_launches", 4), ("kernel_instances", 4),
                         ("l2_hit_sectors", 1048576), ("l2_request_sectors", 1310720)):
                self.assertEqual(report[k], v)
            self.assertAlmostEqual(report["l2_hit_rate_pct"], 80.0)

    def test_steady_reuse_scope_is_distinct_from_cold_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "cand_gpu.so"
            so.write_bytes(b"\x7fELF")
            with mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})), \
                    mock.patch.object(bench.subprocess, "run", side_effect=fake_profiler_run(cold_csv())) as runner:
                report = self.measure(so=so, cache_control="none")
            self.assertEqual(runner.call_args[0][0][runner.call_args[0][0].index("--cache-control") + 1], "none")
            self.assertEqual((report["status"], report["cache_control"], report["scope"]), ("ok", "none", "steady-reuse"))

class L2ReportAndDriverTest(unittest.TestCase):
    def test_apply_ok_report_attaches_aggregated_rate(self) -> None:
        report = bench._l2_report("ncu", {"num_vectors": 4096}, "all", status="ok", reason="ok",
                                  l2_hit_sectors=1048576, l2_request_sectors=1310720, l2_hit_rate_pct=80.0,
                                  wrapper_launches=4, kernel_instances=4)
        result: dict[str, Any] = {"l2_hit_rate_pct": None}
        bench._apply_l2_report(result, report)
        self.assertEqual((result["l2_cache"], result["l2_hit_rate_pct"]), (report, 80.0))

    def test_apply_unavailable_keeps_rate_none_never_zero(self) -> None:
        report = bench._l2_report("none", {}, "all", status="unavailable", reason="no backend")
        result: dict[str, Any] = {"l2_hit_rate_pct": None}
        bench._apply_l2_report(result, report)
        self.assertEqual(result["l2_cache"]["status"], "unavailable")
        for v in (result["l2_cache"]["l2_hit_rate_pct"], result["l2_hit_rate_pct"]):
            self.assertIsNone(v)

    def test_l2_driver_is_hidden_entry_sharing_the_profiler_child(self) -> None:
        with mock.patch.object(bench, "_dram_driver_main", return_value=9) as driver:
            self.assertEqual(bench.main(["--l2-driver", "a", "b", "c", "d", "e", "f"]), 9)
            driver.assert_called_once_with(["a", "b", "c", "d", "e", "f"])
        with tempfile.TemporaryDirectory() as tmp:
            result_file = Path(tmp) / "driver_result.json"
            proc = subprocess.run([sys.executable, str(ARENA_ROOT / "scripts" / "bench.py"), "--l2-driver",
                                   str(Path(tmp) / "no_such_runner.so"), "{}", "{}", "1", "1", str(result_file)],
                                  capture_output=True, text=True, timeout=120)
            payload = json.loads(result_file.read_text(encoding="utf-8"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotEqual(payload["rc"], 0)
        self.assertIsNone(payload["median_us"])
        self.assertIn("driver failed", payload["reason"])

class L2CliWiringTest(unittest.TestCase):
    def test_flags_reach_run_benchmark(self) -> None:
        with mock.patch.object(bench, "run_benchmark", return_value={"passed": True}) as run_fn:
            bench.main(["--algo", "quantization/wht_hadamard", "--submission", "champion.cu", "--l2-counters"])
            self.assertTrue(run_fn.call_args.kwargs["l2_counters"])
            self.assertEqual(run_fn.call_args.kwargs["l2_cache_control"], "all", "cold input runs are the declared default scope")
            bench.main(["--algo", "quantization/wht_hadamard", "--submission", "champion.cu",
                        "--l2-counters", "--l2-cache-control", "none"])
            self.assertEqual(run_fn.call_args.kwargs["l2_cache_control"], "none", "steady reuse must be selectable")
            bench.main(["--algo", "quantization/wht_hadamard", "--submission", "champion.cu"])
            self.assertFalse(run_fn.call_args.kwargs["l2_counters"])

class RunBenchmarkL2IntegrationTest(unittest.TestCase):
    champ_cu = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cuda_sm121" / "champion.cu"

    def fake_exec(self, so_path: Path, spec: dict, inputs: dict, shape: dict, **_kw: Any) -> dict:
        return {"device_available": True, "ok": True, "out": [0.5, -0.25], "bench_gpu_us": 10.0, "bench_shape_used": dict(shape)}

    def run_cuda_bench(self, tmp: str, *, l2_counters: bool, which_map: dict[str, str], profiler_run: Any = None, l2_cache_control: str = "all") -> tuple[dict[str, Any], dict[str, Any]]:
        so = Path(tmp) / "cand_gpu.so"
        so.write_bytes(b"\x7fELF")
        fake_compile = lambda *a, **_kw: {"compiled": True, "compiler": "nvcc", "spills_bytes": 0, "so_path": str(so)}
        patches = {
            "which": mock.patch.object(bench.shutil, "which", side_effect=which_via(which_map)),
            "oracle": mock.patch.object(bench, "_load_or_run_oracle", return_value=(8.0, [0.5, -0.25])),
            "compile": mock.patch.object(bench, "compile_cuda_shared_runner", side_effect=fake_compile),
            "execute": mock.patch.object(bench, "execute_cuda_runner", side_effect=self.fake_exec),
            "parity": mock.patch.object(bench, "run_dispatch_parity_gate", return_value={"status": "self_deterministic"}),
            "subprocess": (mock.patch.object(bench.subprocess, "run", side_effect=profiler_run) if profiler_run is not None else mock.patch.object(bench.subprocess, "run")),
        }
        handles = {name: p.start() for name, p in patches.items()}
        try:
            result = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=self.champ_cu, backend="cuda_sm121",
                                         arena_root=ARENA_ROOT, warmup=1, iters=3, l2_counters=l2_counters, l2_cache_control=l2_cache_control)
        finally:
            for p in reversed(list(patches.values())): p.stop()
        return result, handles

    def test_l2_report_absent_unless_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, h = self.run_cuda_bench(tmp, l2_counters=False, which_map={"nvcc": "/usr/local/bin/nvcc", "ncu": "/usr/bin/ncu"})
            self.assertTrue(result["passed"], result.get("reason"))
            self.assertNotIn("l2_cache", result)
            self.assertIsNone(result["l2_hit_rate_pct"])
            h["subprocess"].assert_not_called()

    def test_measured_report_is_attached_outside_event_timing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, h = self.run_cuda_bench(tmp, l2_counters=True, profiler_run=fake_profiler_run(cold_csv()),
                                            which_map={"nvcc": "/usr/local/bin/nvcc", "ncu": "/usr/bin/ncu"})
            report = result["l2_cache"]
            self.assertEqual((report["status"], report["backend"], report["timed_shape"], report["cache_control"], report["scope"]),
                             ("ok", "ncu", {"num_vectors": 4096, "block_size": 64}, "all", "cold-input"))
            self.assertEqual((report["l2_hit_sectors"], report["l2_request_sectors"]), (1048576, 1310720))
            self.assertAlmostEqual(result["l2_hit_rate_pct"], 80.0)
            self.assertEqual((result["cand_gpu_us"], result["logical_gbps"]), (10.0, 209.7), "event-timed pass is untouched")
            self.assertEqual((h["subprocess"].call_count, h["execute"].call_count), (1, 1), "one profiler replay, timing pass never re-run")

    def test_steady_reuse_scope_flows_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, h = self.run_cuda_bench(tmp, l2_counters=True, profiler_run=fake_profiler_run(cold_csv()), l2_cache_control="none",
                                            which_map={"nvcc": "/usr/local/bin/nvcc", "ncu": "/usr/bin/ncu"})
            cmd = h["subprocess"].call_args[0][0]
            self.assertEqual(cmd[cmd.index("--cache-control") + 1], "none")
            self.assertEqual((result["l2_cache"]["cache_control"], result["l2_cache"]["scope"]), ("none", "steady-reuse"))

    def test_missing_profiler_reports_unavailable_never_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, h = self.run_cuda_bench(tmp, l2_counters=True, which_map={"nvcc": "/usr/local/bin/nvcc"})
            report = result["l2_cache"]
            self.assertEqual((report["status"], report["scope"]), ("unavailable", "cold-input"))
            for v in (report["l2_hit_sectors"], report["l2_request_sectors"], report["l2_hit_rate_pct"], result["l2_hit_rate_pct"]):
                self.assertIsNone(v)
            self.assertTrue(result["passed"])
            h["subprocess"].assert_not_called()

    def test_cpu_submission_has_no_wrapper_to_profile(self) -> None:
        champ_c = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cpu" / "champion.c"
        real_which = shutil.which
        with mock.patch.object(bench.shutil, "which", side_effect=lambda name: "/usr/bin/ncu" if name == "ncu" else real_which(name)):
            result = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=champ_c, backend="cpu",
                                         arena_root=ARENA_ROOT, warmup=1, iters=3, l2_counters=True)
        self.assertTrue(result["passed"], result.get("reason"))
        report = result["l2_cache"]
        self.assertEqual(report["status"], "unavailable")
        self.assertIn("no compiled launch wrapper", report["reason"])
        for v in (report["l2_hit_sectors"], report["l2_request_sectors"], report["l2_hit_rate_pct"], result["l2_hit_rate_pct"]):
            self.assertIsNone(v)

@unittest.skipUnless(shutil.which("nvcc") and bench.detect_dram_profiler_backend()[0] is not None, "real L2-counter pass needs nvcc + a CUPTI/Nsight profiler + a CUDA GPU")
class RealProfilerL2Test(unittest.TestCase):
    def test_champion_counters_and_cache_hot_decode_cross_check(self) -> None:
        algo_dir = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard"
        spec = json.loads((algo_dir / "spec.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            compile_res = bench.compile_cuda_shared_runner("wht_hadamard", spec, "cuda_sm121",
                                                           algo_dir / "backends" / "cuda_sm121" / "champion.cu", Path(tmp), "l2_real")
            self.assertTrue(compile_res.get("compiled"), compile_res.get("reason"))
            shape = bench.resolve_bench_shape(spec)
            cold = bench.measure_l2_counters(Path(compile_res["so_path"]), spec, shape)
            if cold["status"] != "ok" and any(tok in cold["reason"].lower() for tok in ("device", "err_nvgpuctrperm", "permission")):
                self.skipTest(f"GPU profiler unavailable on this host: {cold['reason']}")
            self.assertEqual(cold["status"], "ok", cold["reason"])
            self.assertGreater(cold["l2_request_sectors"], 0)
            self.assertGreater(cold["l2_hit_rate_pct"], 0.0)
            steady = bench.measure_l2_counters(Path(compile_res["so_path"]), spec, shape, cache_control="none")
            self.assertEqual(steady["status"], "ok", steady["reason"])
            self.assertEqual((cold["cache_control"], cold["scope"], steady["scope"]), ("all", "cold-input", "steady-reuse"))
            self.assertGreaterEqual(steady["l2_hit_rate_pct"], cold["l2_hit_rate_pct"], "steady reuse must not look worse than a cold flush")

if __name__ == "__main__":
    unittest.main()
