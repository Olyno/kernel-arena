"""Physical DRAM-counter tests for the profiler replay pass in scripts/bench.py."""

from __future__ import annotations

import csv, io, json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from typing import Any
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402

NCU_COLUMNS = ("ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value")
READ_METRIC, WRITE_METRIC, TIME_METRIC = bench.DRAM_NCU_METRICS

def ncu_table(rows: list[tuple[str, str, str, str, str]], columns: tuple[str, ...] = NCU_COLUMNS) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(list(columns))
    writer.writerows(rows)
    return buf.getvalue()

def cold_csv() -> str:
    rows = []
    for inst in range(4):
        rows.extend([
            (str(inst), "arena_fill_uniform_f32", READ_METRIC, "byte", "50000000"),
            (str(inst), "[CUDA memcpy HtoD]", WRITE_METRIC, "byte", "60000000"),
            (str(inst), "wht_hadamard_kernel", READ_METRIC, "byte", "2,097,152"),
            (str(inst), "wht_hadamard_kernel", WRITE_METRIC, "byte", "65536"),
            (str(inst), "wht_hadamard_kernel", TIME_METRIC, "us", "100"),
        ])
    return ncu_table(rows)

def fake_profiler_run(stdout: str, driver_rc: int = 0, returncode: int = 0, stderr: str = "") -> Any:
    def _run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        Path(cmd[-1]).write_text(json.dumps({"rc": driver_rc, "median_us": 100.0, "reason": "no CUDA device"}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)
    return _run

def which_via(mapping: dict[str, str]) -> Any:
    return lambda name: mapping.get(name)

class DramCounterParseTest(unittest.TestCase):
    def test_sums_wrapper_rows_and_divides_by_launches(self) -> None:
        parsed = bench.parse_dram_counter_output(cold_csv(), 4)
        self.assertTrue(parsed["ok"], parsed["reason"])
        self.assertEqual(parsed["dram_read_bytes"], 2097152, "fill/copy rows excluded, sums / 4 launches")
        self.assertEqual(parsed["dram_write_bytes"], 65536)
        self.assertAlmostEqual(parsed["time_us_per_invocation"], 100.0)
        self.assertEqual(parsed["kernel_instances"], 4)

    def test_units_are_scaled_per_row(self) -> None:
        table = ncu_table([("0", "k", READ_METRIC, "Kbyte", "2048"), ("0", "k", WRITE_METRIC, "Mbyte", "1"), ("0", "k", TIME_METRIC, "ns", "250000")])
        parsed = bench.parse_dram_counter_output(table, 1)
        self.assertTrue(parsed["ok"], parsed["reason"])
        self.assertEqual(parsed["dram_read_bytes"], 2048000, "kbyte scales decimally")
        self.assertEqual(parsed["dram_write_bytes"], 1000000)
        self.assertAlmostEqual(parsed["time_us_per_invocation"], 250.0)

    def test_idless_rows_still_count_as_instances(self) -> None:
        table = ncu_table([("k", READ_METRIC, "byte", "10"), ("k", WRITE_METRIC, "byte", "1")], columns=NCU_COLUMNS[1:])
        parsed = bench.parse_dram_counter_output(table, 1)
        self.assertTrue(parsed["ok"], parsed["reason"])
        self.assertEqual(parsed["kernel_instances"], 2)

    def test_honest_failures_never_become_zero(self) -> None:
        rows2 = lambda a, b: ncu_table([("0", "k", *a), ("0", "k", *b)])
        broken_cases = [
            ("", "no profiler metric table"),
            (ncu_table([("0", "k", TIME_METRIC, "us", "10")]), "dram__bytes counter rows"),
            (rows2((READ_METRIC, "byte", "N/A"), (WRITE_METRIC, "byte", "1")), "unparseable counter value"),
            (rows2((READ_METRIC, "byte", "-5"), (WRITE_METRIC, "byte", "1")), "non-finite or negative"),
            (rows2((READ_METRIC, "byte", "inf"), (WRITE_METRIC, "byte", "1")), "non-finite or negative"),
            (rows2((READ_METRIC, "furlong", "5"), (WRITE_METRIC, "byte", "1")), "unsupported unit"),
            (rows2((READ_METRIC, "byte", "5"), (WRITE_METRIC, "wat", "1")), "unsupported unit"),
        ]
        for text, expected_reason in broken_cases:
            with self.subTest(reason=expected_reason):
                parsed = bench.parse_dram_counter_output(text, 1)
                self.assertFalse(parsed["ok"])
                self.assertIn(expected_reason, parsed["reason"])
                self.assertIsNone(parsed["dram_read_bytes"])
                self.assertIsNone(parsed["dram_write_bytes"])

    def test_zero_invocations_is_rejected(self) -> None:
        for invocations in (0, -3):
            with self.subTest(invocations=invocations), self.assertRaises(ValueError):
                bench.parse_dram_counter_output(cold_csv(), invocations)

class DramProfilerBackendDetectTest(unittest.TestCase):
    def test_resolution_rules(self) -> None:
        found = {"ncu": "/usr/bin/ncu", "/opt/tools/ncu-2024": "/opt/tools/ncu-2024"}
        with mock.patch.object(bench.shutil, "which", side_effect=which_via(found)):
            self.assertEqual(bench.detect_dram_profiler_backend(), ("ncu", "/usr/bin/ncu"))
            self.assertEqual(bench.detect_dram_profiler_backend(""), (None, None), "explicit disable")
            self.assertEqual(bench.detect_dram_profiler_backend("absent-tool"), (None, None))
            self.assertEqual(bench.detect_dram_profiler_backend("/opt/tools/ncu-2024"), ("ncu-2024", "/opt/tools/ncu-2024"))
        with mock.patch.object(bench.shutil, "which", return_value=None):
            self.assertEqual(bench.detect_dram_profiler_backend(), (None, None))

class DramCounterMeasureTest(unittest.TestCase):
    def measure(self, *, so: Path | None = None, **kw: Any) -> dict[str, Any]:
        return bench.measure_dram_counters(so, {"c_abi": {"args": []}}, {"num_vectors": 4096, "block_size": 64}, effective_gb_s=209.7, **kw)

    def test_unavailable_without_backend_is_never_a_zero_estimate(self) -> None:
        with mock.patch.object(bench.shutil, "which", return_value=None), mock.patch.object(bench.subprocess, "run") as runner:
            report = self.measure()
        runner.assert_not_called()
        for k, v in (("status", "unavailable"), ("availability", "unavailable"), ("backend", "none"), ("effective_gb_s", 209.7)):
            self.assertEqual(report[k], v)
        for k in ("dram_read_bytes", "dram_write_bytes", "physical_gb_s"):
            self.assertIsNone(report[k])
        self.assertEqual(report["timed_shape"], {"num_vectors": 4096, "block_size": 64})
        self.assertIn("never estimated", report["reason"])

    def test_unavailable_without_compiled_wrapper(self) -> None:
        with mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})), mock.patch.object(bench.subprocess, "run") as runner:
            self.assertIn("no compiled launch wrapper", self.measure()["reason"])
            with tempfile.NamedTemporaryFile(suffix=".so") as missing:
                Path(missing.name).unlink()
                report = self.measure(so=Path(missing.name))
            self.assertIn("no compiled launch wrapper", report["reason"])
            self.assertEqual(report["status"], "unavailable")
            self.assertIsNone(report["dram_read_bytes"])
        runner.assert_not_called()

    def test_launch_and_child_failures_are_unavailable(self) -> None:
        def raise_timeout(cmd: list[str], **_kw: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd, 600)
        def raise_oserror(cmd: list[str], **_kw: Any) -> Any:
            raise OSError("profiler not permitted")
        cases = [
            (raise_timeout, "exceeded"), (raise_oserror, "could not start"),
            (fake_profiler_run("", returncode=7, stderr="ERR: bad counter set"), "exit 7"),
            (fake_profiler_run("", driver_rc=2), "launch wrapper failed under profiling"),
        ]
        with tempfile.NamedTemporaryFile(suffix=".so") as so, mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})):
            for side_effect, expected in cases:
                with self.subTest(expected=expected), mock.patch.object(bench.subprocess, "run", side_effect=side_effect):
                    report = self.measure(so=Path(so.name))
                self.assertEqual(report["status"], "unavailable")
                self.assertIsNone(report["dram_read_bytes"])
                self.assertIsNone(report["dram_write_bytes"])
                self.assertIn(expected, report["reason"])

    def test_ok_report_carries_measured_bytes_and_cmd_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "cand_gpu.so"
            so.write_bytes(b"\x7fELF")
            timed_shape = {"num_vectors": 4096, "block_size": 64}
            with mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})), \
                    mock.patch.object(bench.subprocess, "run", side_effect=fake_profiler_run(cold_csv())) as runner:
                report = bench.measure_dram_counters(so, {"c_abi": {"args": []}}, timed_shape, warmup=1, iters=3, effective_gb_s=209.7)
            cmd = runner.call_args[0][0]
            self.assertEqual(cmd[0], "/usr/bin/ncu")
            self.assertEqual(cmd[cmd.index("--metrics") + 1], ",".join(bench.DRAM_NCU_METRICS))
            self.assertIn("--csv", cmd)
            self.assertEqual(cmd[cmd.index("--cache-control") + 1], "all")
            self.assertEqual(cmd[cmd.index("--target-processes") + 1], "all")
            self.assertEqual(cmd[cmd.index("--dram-driver") + 1], str(so))
            self.assertEqual(cmd[cmd.index("--dram-driver") - 2: cmd.index("--dram-driver")], [sys.executable, str(Path(bench.__file__).resolve())])
            for k, v in (("status", "ok"), ("availability", "ok"), ("backend", "ncu"), ("timed_shape", timed_shape),
                         ("wrapper_launches", 4), ("kernel_instances", 4), ("dram_read_bytes", 2097152),
                         ("dram_write_bytes", 65536), ("effective_gb_s", 209.7)):
                self.assertEqual(report[k], v)
            self.assertAlmostEqual(report["physical_gb_s"], (2097152 + 65536) / 100.0 / 1e3)

    def test_cache_control_hook_selects_cache_hot_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "cand_gpu.so"
            so.write_bytes(b"\x7fELF")
            with mock.patch.object(bench.shutil, "which", side_effect=which_via({"ncu": "/usr/bin/ncu"})), \
                    mock.patch.object(bench.subprocess, "run", side_effect=fake_profiler_run(cold_csv())) as runner:
                report = self.measure(so=so, cache_control="none")
            self.assertEqual(runner.call_args[0][0][runner.call_args[0][0].index("--cache-control") + 1], "none")
            self.assertEqual(report["status"], "ok")

class DramReportAndDriverTest(unittest.TestCase):
    def test_apply_ok_report_separates_physical_from_effective(self) -> None:
        report = bench._dram_report("ncu", {"num_vectors": 4096}, status="ok", reason="ok", effective_gb_s=209.7,
                                    dram_read_bytes=2097152, dram_write_bytes=65536, physical_gb_s=21.6, wrapper_launches=4, kernel_instances=4)
        result: dict[str, Any] = {"physical_dram_bytes": None, "physical_dram_gbps": None}
        bench._apply_dram_report(result, report)
        self.assertEqual((result["physical_dram"], result["effective_gb_s"], result["physical_dram_bytes"], result["physical_dram_gbps"]), (report, 209.7, 2162688, 21.6))

    def test_apply_unavailable_keeps_physical_unknown(self) -> None:
        report = bench._dram_report("none", {}, status="unavailable", reason="no backend", effective_gb_s=209.7)
        result: dict[str, Any] = {"physical_dram_bytes": None, "physical_dram_gbps": None}
        bench._apply_dram_report(result, report)
        self.assertEqual(result["physical_dram"]["status"], "unavailable")
        for v in (result["physical_dram"]["dram_read_bytes"], result["physical_dram_bytes"], result["physical_dram_gbps"]):
            self.assertIsNone(v)

    def test_physical_rate_uses_counters_only(self) -> None:
        self.assertAlmostEqual(bench._dram_physical_gb_s(2000000, 1000000, 1000.0), 3.0)
        for args in ((None, 700, 200.0), (300, None, 200.0), (300, 700, None), (0, 0, 200.0)):
            self.assertIsNone(bench._dram_physical_gb_s(*args))

    def test_dram_driver_is_hidden_entry_and_writes_honest_result(self) -> None:
        with mock.patch.object(bench, "_dram_driver_main", return_value=9) as driver:
            self.assertEqual(bench.main(["--dram-driver", "a", "b", "c", "d", "e", "f"]), 9)
            driver.assert_called_once_with(["a", "b", "c", "d", "e", "f"])
        with tempfile.TemporaryDirectory() as tmp:
            result_file = Path(tmp) / "driver_result.json"
            proc = subprocess.run([sys.executable, str(ARENA_ROOT / "scripts" / "bench.py"), "--dram-driver",
                                   str(Path(tmp) / "no_such_runner.so"), "{}", "{}", "1", "1", str(result_file)],
                                  capture_output=True, text=True, timeout=120)
            payload = json.loads(result_file.read_text(encoding="utf-8"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotEqual(payload["rc"], 0)
        self.assertIsNone(payload["median_us"])
        self.assertIn("dram driver failed", payload["reason"])

class DramCliWiringTest(unittest.TestCase):
    def test_flag_reaches_run_benchmark(self) -> None:
        with mock.patch.object(bench, "run_benchmark", return_value={"passed": True}) as run_fn:
            self.assertEqual(bench.main(["--algo", "quantization/wht_hadamard", "--submission", "champion.cu", "--dram-counters"]), 0)
            self.assertTrue(run_fn.call_args.kwargs["dram_counters"])
            bench.main(["--algo", "quantization/wht_hadamard", "--submission", "champion.cu"])
            self.assertFalse(run_fn.call_args.kwargs["dram_counters"])

class RunBenchmarkDramIntegrationTest(unittest.TestCase):
    champ_cu = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cuda_sm121" / "champion.cu"

    def fake_exec(self, so_path: Path, spec: dict, inputs: dict, shape: dict, **_kw: Any) -> dict:
        return {"device_available": True, "ok": True, "out": [0.5, -0.25], "bench_gpu_us": 10.0, "bench_shape_used": dict(shape)}

    def run_cuda_bench(self, tmp: str, *, dram_counters: bool, which_map: dict[str, str], profiler_run: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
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
                                         arena_root=ARENA_ROOT, warmup=1, iters=3, dram_counters=dram_counters)
        finally:
            for p in reversed(list(patches.values())): p.stop()
        return result, handles

    def test_physical_report_absent_unless_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, h = self.run_cuda_bench(tmp, dram_counters=False, which_map={"nvcc": "/usr/local/bin/nvcc", "ncu": "/usr/bin/ncu"})
            self.assertTrue(result["passed"], result.get("reason"))
            self.assertNotIn("physical_dram", result)
            self.assertIsNone(result["physical_dram_bytes"])
            self.assertIsNone(result["physical_dram_gbps"])
            h["subprocess"].assert_not_called()

    def test_measured_report_is_attached_outside_event_timing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, h = self.run_cuda_bench(tmp, dram_counters=True, profiler_run=fake_profiler_run(cold_csv()),
                                            which_map={"nvcc": "/usr/local/bin/nvcc", "ncu": "/usr/bin/ncu"})
            report = result["physical_dram"]
            self.assertEqual((report["status"], report["backend"], report["timed_shape"], report["dram_read_bytes"]),
                             ("ok", "ncu", {"num_vectors": 4096, "block_size": 64}, 2097152))
            self.assertEqual(result["physical_dram_bytes"], 2162688)
            self.assertAlmostEqual(result["physical_dram_gbps"], (2097152 + 65536) / 100.0 / 1e3)
            self.assertEqual(result["effective_gb_s"], result["logical_gbps"])
            self.assertNotEqual(result["physical_dram_gbps"], result["logical_gbps"])
            self.assertEqual((result["cand_gpu_us"], result["logical_gbps"]), (10.0, 209.7))
            self.assertEqual((h["subprocess"].call_count, h["execute"].call_count), (1, 1))

    def test_missing_profiler_reports_unavailable_never_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, h = self.run_cuda_bench(tmp, dram_counters=True, which_map={"nvcc": "/usr/local/bin/nvcc"})
            report = result["physical_dram"]
            self.assertEqual((report["status"], report["effective_gb_s"]), ("unavailable", 209.7))
            for v in (report["dram_read_bytes"], report["dram_write_bytes"], result["physical_dram_bytes"]):
                self.assertIsNone(v)
            self.assertTrue(result["passed"])
            h["subprocess"].assert_not_called()

    def test_cpu_submission_has_no_wrapper_to_profile(self) -> None:
        champ_c = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cpu" / "champion.c"
        real_which = shutil.which
        with mock.patch.object(bench.shutil, "which", side_effect=lambda name: "/usr/bin/ncu" if name == "ncu" else real_which(name)):
            result = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=champ_c, backend="cpu",
                                         arena_root=ARENA_ROOT, warmup=1, iters=3, dram_counters=True)
        self.assertTrue(result["passed"], result.get("reason"))
        report = result["physical_dram"]
        self.assertEqual(report["status"], "unavailable")
        self.assertIn("no compiled launch wrapper", report["reason"])
        for v in (report["dram_read_bytes"], report["dram_write_bytes"], result["physical_dram_bytes"]):
            self.assertIsNone(v)

@unittest.skipUnless(shutil.which("nvcc") and bench.detect_dram_profiler_backend()[0] is not None, "real DRAM-counter pass needs nvcc + a CUPTI/Nsight profiler + a CUDA GPU")
class RealProfilerDramTest(unittest.TestCase):
    def test_champion_counters_and_cache_hot_decode_cross_check(self) -> None:
        algo_dir = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard"
        spec = json.loads((algo_dir / "spec.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            compile_res = bench.compile_cuda_shared_runner("wht_hadamard", spec, "cuda_sm121",
                                                           algo_dir / "backends" / "cuda_sm121" / "champion.cu", Path(tmp), "dram_real")
            self.assertTrue(compile_res.get("compiled"), compile_res.get("reason"))
            shape = bench.resolve_bench_shape(spec)
            effective = bench.logical_gbps(bench.logical_bytes_moved(spec), 10.0)
            cold = bench.measure_dram_counters(Path(compile_res["so_path"]), spec, shape, effective_gb_s=effective)
            if cold["status"] != "ok" and any(tok in cold["reason"].lower() for tok in ("device", "err_nvgpuctrperm", "permission")):
                self.skipTest(f"GPU profiler unavailable on this host: {cold['reason']}")
            self.assertEqual(cold["status"], "ok", cold["reason"])
            self.assertGreater(cold["dram_read_bytes"], 0)
            hot = bench.measure_dram_counters(Path(compile_res["so_path"]), spec, shape, cache_control="none")
            self.assertEqual(hot["status"], "ok", hot["reason"])
            self.assertLessEqual(hot["dram_read_bytes"], cold["dram_read_bytes"])

if __name__ == "__main__":
    unittest.main()
