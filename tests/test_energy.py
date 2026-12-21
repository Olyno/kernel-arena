"""Energy-per-completed-operation tests for the counter replay pass in scripts/bench.py."""
from __future__ import annotations
import json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from typing import Any
from unittest import mock
ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))
import bench  # noqa: E402
MJ_PER_OP_02, PER_OP_02 = bench.ENERGY_MIN_COUNTS, 0.2
def sample(ops: int, before: int, after: int, rc: int = 0) -> dict[str, Any]:
    return {"ops": ops, "before": before, "after": after, "rc": rc, "reason": ""}
def consistent_samples(unit_scale: float, pairs: tuple[tuple[int, float], ...]) -> list[dict[str, Any]]:
    samples, cursor = [], 0
    for ops, joules in pairs:
        delta = int((joules * ops) / unit_scale)
        samples.append(sample(ops, cursor, cursor + delta))
        cursor += delta
    return samples
class LibWithEnergy:
    def nvmlDeviceGetTotalEnergyConsumption(self) -> None: ...
class LibWithoutEnergy:
    pass
class FakeNvmlInitFails:
    def nvmlInit_v2(self) -> int: return 9
    def nvmlDeviceGetHandleByIndex_v2(self) -> None: ...
    def nvmlDeviceGetTotalEnergyConsumption(self) -> None: ...
    def nvmlShutdown(self) -> None: ...
def fake_child(samples: list[dict[str, Any]], unit: str = "mj", rc: int = 0, reason: str = "ok") -> Any:
    def _run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        Path(cmd[7]).write_text(json.dumps({"rc": rc, "samples": samples, "unit": unit, "reason": reason}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return _run
class EnergyAnalyzeUnitConversionTest(unittest.TestCase):
    def test_every_declared_unit_scales_to_joules(self) -> None:
        for unit in ("mj", "uj", "J", "wh", "kj"):
            scale = bench.ENERGY_JOULES_PER_COUNT[unit.lower()]
            analyzed = bench.analyze_energy_batches([sample(2000, 0, 2_000_000), sample(6000, 2_000_000, 8_000_000)], unit=unit)
            with self.subTest(unit=unit):
                self.assertEqual(analyzed["status"], "ok", analyzed["reason"])
                self.assertAlmostEqual(analyzed["energy_per_op_j"], 1000 * scale)
                self.assertAlmostEqual(analyzed["total_joules"], 8_000_000 * scale)
    def test_unknown_unit_is_refused_not_guessed(self) -> None:
        a = bench.analyze_energy_batches([sample(2000, 0, 200000)], unit="furlongs")
        self.assertEqual((a["status"], a["energy_per_op_j"], a["total_joules"], a["completed_operations"]), ("unsupported", None, None, 2000))
        self.assertIn("furlongs", a["reason"])
class EnergyAnalyzeHonestyTest(unittest.TestCase):
    def test_failed_launch_refuses_the_whole_measurement(self) -> None:
        for rc in (1, -7):
            with self.subTest(rc=rc):
                a = bench.analyze_energy_batches([sample(2000, 0, 40_000_000), sample(2000, 40_000_000, 80_000_000, rc=rc)], unit="mj")
                self.assertEqual((a["status"], a["energy_per_op_j"], a["completed_operations"]), ("failed", None, None))
                self.assertIn(f"rc={rc}", a["reason"])
                self.assertTrue(all(b["ops_completed"] is None or b["rc"] != rc for b in a["batches"]))
    def test_counter_wrap_or_reset_never_reconstructs_joules(self) -> None:
        a = bench.analyze_energy_batches([sample(2000, 0, 40_000_000), sample(2000, 80_000_000, 1234)], unit="mj")
        self.assertEqual((a["status"], a["energy_per_op_j"], a["batch_spread"], a["completed_operations"]), ("wrapped", None, None, 4000))
        self.assertIn("wrap or reset", a["reason"])
        self.assertIsNone(a["batches"][1]["delta_counts"])
    def test_below_resolution_intervals_are_refused(self) -> None:
        floor = bench.ENERGY_MIN_COUNTS
        for delta, expected in ((floor - 1, "below_resolution"), (floor, "ok")):
            with self.subTest(delta=delta):
                self.assertEqual(bench.analyze_energy_batches([sample(2000, 0, delta)], unit="mj")["status"], expected)
        a = bench.analyze_energy_batches([sample(2000, 0, floor - 1)], unit="mj")
        self.assertEqual((a["energy_per_op_j"], a["completed_operations"]), (None, 2000))
        self.assertIn("below the", a["reason"])
    def test_batch_shorter_than_the_minimum_is_below_resolution(self) -> None:
        a = bench.analyze_energy_batches([sample(1, 0, 10_000_000)], unit="mj")
        self.assertEqual((a["status"], a["energy_per_op_j"]), ("below_resolution", None))
    def test_empty_and_malformed_samples_raise(self) -> None:
        with self.assertRaises(ValueError):
            bench.analyze_energy_batches([], unit="mj")
        for broken in ({}, {"ops": 5, "before": 0, "after": 10, "rc": False}):
            with self.subTest(sample=broken), self.assertRaises(ValueError):
                bench.analyze_energy_batches([broken], unit="mj")
class EnergyAnalyzeBatchComparisonTest(unittest.TestCase):
    def test_different_length_batches_agree_on_energy_per_op(self) -> None:
        a = bench.analyze_energy_batches(consistent_samples(bench.ENERGY_JOULES_PER_COUNT["mj"], ((2000, PER_OP_02), (8000, PER_OP_02), (8000, PER_OP_02))), unit="mj")
        self.assertEqual((a["status"], a["completed_operations"], [b["ops_completed"] for b in a["batches"]]), ("ok", 18000, [2000, 8000, 8000]))
        self.assertAlmostEqual(a["batch_spread"], 1.0)
        self.assertAlmostEqual(a["energy_per_op_j"], PER_OP_02)
    def test_weighted_aggregate_uses_completed_operations(self) -> None:
        a = bench.analyze_energy_batches(consistent_samples(bench.ENERGY_JOULES_PER_COUNT["mj"], ((1000, 0.1), (3000, 0.3))), unit="mj", tolerance=3.0)
        self.assertEqual(a["status"], "ok")
        self.assertAlmostEqual(a["total_joules"], 1000.0)
        self.assertAlmostEqual(a["energy_per_op_j"], 0.25, places=9)
    def test_disagreeing_batches_are_inconsistent_never_averaged(self) -> None:
        a = bench.analyze_energy_batches(consistent_samples(bench.ENERGY_JOULES_PER_COUNT["mj"], ((2000, 0.2), (8000, 0.35))), unit="mj", tolerance=bench.ENERGY_BATCH_TOLERANCE)
        self.assertEqual((a["status"], a["energy_per_op_j"], a["total_joules"]), ("inconsistent", None, None))
        self.assertAlmostEqual(a["batch_spread"], 1.75)
        self.assertIn("spread", a["reason"])
        self.assertEqual([b["energy_per_op_j"] for b in a["batches"]], [0.2, 0.35])
    def test_spread_within_tolerance_is_certified(self) -> None:
        a = bench.analyze_energy_batches(consistent_samples(bench.ENERGY_JOULES_PER_COUNT["mj"], ((2000, 0.2), (8000, 0.24))), unit="mj", tolerance=0.25)
        self.assertEqual(a["status"], "ok")
        self.assertLessEqual(a["batch_spread"], 1.25)
class EnergyBackendDetectTest(unittest.TestCase):
    def patched(self, nvml: Any, files: dict[str, list[str]]):
        return (mock.patch.object(bench, "_load_nvml_library", return_value=nvml), mock.patch.object(bench.glob, "glob", side_effect=lambda p: files.get(p, [])))
    def test_auto_prefers_the_device_counter(self) -> None:
        lib, files = self.patched(LibWithEnergy(), {bench.RAPL_ENERGY_GLOB: ["/sys/class/powercap/intel-rapl:0/energy_uj"]})
        with lib, files:
            self.assertEqual(bench.detect_energy_backend("auto")[:3], ("nvml", None, "device"))
    def test_auto_falls_back_to_the_system_integrator(self) -> None:
        rapl = {bench.RAPL_ENERGY_GLOB: ["/sys/class/powercap/intel-rapl:0/energy_uj"]}
        lib, files = self.patched(None, rapl)
        with lib, files:
            self.assertEqual(bench.detect_energy_backend("auto")[:3], ("rapl", rapl[bench.RAPL_ENERGY_GLOB][0], "system"))
    def test_nvml_without_energy_symbol_is_unsupported_telemetry(self) -> None:
        lib, files = self.patched(LibWithoutEnergy(), {bench.RAPL_ENERGY_GLOB: ["/x/energy_uj"]})
        with lib, files:
            self.assertEqual(bench.detect_energy_backend("auto")[:1], ("rapl",))
            backend, _, _, reason = bench.detect_energy_backend("device")
            self.assertIsNone(backend)
            self.assertIn("nvmlDeviceGetTotalEnergyConsumption", reason)
            self.assertIn("never substituted", reason)
    def test_system_scope_never_becomes_a_device_claim(self) -> None:
        rapl = {bench.RAPL_ENERGY_GLOB: ["/sys/class/powercap/intel-rapl:0/energy_uj"]}
        lib, files = self.patched(LibWithEnergy(), rapl)
        with lib, files:
            self.assertEqual(bench.detect_energy_backend("system")[:3], ("rapl", rapl[bench.RAPL_ENERGY_GLOB][0], "system"))
    def test_hwmon_energy_files_are_system_scope(self) -> None:
        hwmon = {bench.HWMON_ENERGY_GLOB: ["/sys/class/hwmon/hwmon3/energy1_input"]}
        lib, files = self.patched(None, hwmon)
        with lib, files:
            self.assertEqual(bench.detect_energy_backend("system")[:3], ("hwmon", hwmon[bench.HWMON_ENERGY_GLOB][0], "system"))
    def test_nothing_supported_is_a_reason_never_an_estimate(self) -> None:
        lib, files = self.patched(None, {})
        with lib, files:
            backend, _, scope, reason = bench.detect_energy_backend("auto")
        self.assertEqual((backend, scope), (None, None))
        self.assertIn("never substituted by TDP", reason)
    def test_unknown_scope_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bench.detect_energy_backend("rack")
class EnergyCounterReadTest(unittest.TestCase):
    def test_integrator_files_read_as_raw_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            counter = Path(tmp) / "energy_uj"
            counter.write_text("  441000000\n", encoding="utf-8")
            self.assertEqual(bench.read_energy_counts("rapl", str(counter)), (441000000, "ok"))
            counter.write_text("not-a-number", encoding="utf-8")
            self.assertIsNone(bench.read_energy_counts("rapl", str(counter))[0])
            self.assertIn("not an integer", bench.read_energy_counts("rapl", str(counter))[1])
        counts, reason = bench.read_energy_counts("hwmon", str(Path(tempfile.mkdtemp()) / "absent" / "energy_uj"))
        self.assertIsNone(counts)
        self.assertIn("cannot read", reason)
        counts, reason = bench.read_energy_counts("rapl")
        self.assertIsNone(counts)
        self.assertIn("requires an energy counter file path", reason)
    def test_nvml_runtime_failures_are_reasons(self) -> None:
        with mock.patch.object(bench, "_load_nvml_library", return_value=None):
            self.assertIn("libnvidia-ml", bench.read_energy_counts("nvml")[1])
        with mock.patch.object(bench, "_load_nvml_library", return_value=LibWithoutEnergy()):
            self.assertIn("nvmlDeviceGetTotalEnergyConsumption", bench.read_energy_counts("nvml")[1])
        with mock.patch.object(bench, "_load_nvml_library", return_value=FakeNvmlInitFails()):
            c, r = bench.read_energy_counts("nvml")
            self.assertIsNone(c)
            self.assertIn("nvmlInit_v2 failed (rc=9)", r)
    def test_unknown_backend_has_no_reader(self) -> None:
        c, r = bench.read_energy_counts("watts-app")
        self.assertIsNone(c)
        self.assertIn("unsupported energy backend", r)
class EnergyMeasureTest(unittest.TestCase):
    def measure(self, so: Path | None = None, **kw: Any) -> dict[str, Any]:
        return bench.measure_energy(so, {"c_abi": {"args": []}}, {"num_vectors": 4096}, **kw)
    def test_unsupported_telemetry_is_unavailable_never_tdp(self) -> None:
        detect = mock.patch.object(bench, "detect_energy_backend", return_value=(None, None, None, "no counters; energy is never substituted by TDP"))
        with tempfile.NamedTemporaryFile(suffix=".so") as so, detect, mock.patch.object(bench.subprocess, "run") as runner:
            r = self.measure(Path(so.name))
        runner.assert_not_called()
        self.assertEqual((r["status"], r["backend"], r["scope"], r["total_joules"], r["energy_per_op_j"], r["batch_spread"]), ("unavailable", "none", None, None, None, None))
        self.assertIn("never substituted by TDP", r["reason"])
    def test_missing_wrapper_is_refused_before_any_replay(self) -> None:
        detect = mock.patch.object(bench, "detect_energy_backend", return_value=("nvml", None, "device", "ok"))
        with detect, mock.patch.object(bench.subprocess, "run") as runner:
            for missing in (None, Path("/definitely/absent.so")):
                r = self.measure(missing)
                self.assertEqual(r["status"], "unavailable")
                self.assertIn("no compiled launch wrapper", r["reason"])
        runner.assert_not_called()
    def test_bad_batch_declaration_is_refused_before_any_replay(self) -> None:
        with mock.patch.object(bench.subprocess, "run") as runner:
            for raw in ("1,4000", "abc", "", "0"):
                r = self.measure(Path("/whatever.so"), batches_raw=raw)
                self.assertEqual(r["status"], "unavailable")
                self.assertIn("--energy-batches", r["reason"])
        runner.assert_not_called()
    def test_child_failures_are_all_unavailable_never_zero(self) -> None:
        def raise_timeout(cmd: list[str], **_kw: Any) -> Any: raise subprocess.TimeoutExpired(cmd, 600)
        def raise_oserror(cmd: list[str], **_kw: Any) -> Any: raise OSError("child refused to start")
        def leaves_nothing(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]: return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="import failed")
        def leaves_garbage(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]: Path(cmd[7]).write_text("{not json", encoding="utf-8"); return subprocess.CompletedProcess(cmd, 0)
        cases = [
            (raise_timeout, "exceeded"), (raise_oserror, "could not start"),
            (leaves_nothing, "left no result file"), (leaves_garbage, "unreadable result file"),
            (fake_child([], rc=-7, reason="energy driver failed: warmup wrapper call failed"), "warmup wrapper call failed"),
            (fake_child([], rc=0), "no measured batches"),
        ]
        detect = mock.patch.object(bench, "detect_energy_backend", return_value=("nvml", None, "device", "ok"))
        with tempfile.NamedTemporaryFile(suffix=".so") as so, detect:
            for side_effect, expected in cases:
                with self.subTest(expected=expected), mock.patch.object(bench.subprocess, "run", side_effect=side_effect):
                    r = self.measure(Path(so.name))
                self.assertEqual((r["status"], r["energy_per_op_j"], r["total_joules"]), ("unavailable", None, None))
                self.assertIn(expected, r["reason"])
    def test_ok_device_report_and_cmd_contract(self) -> None:
        samples = consistent_samples(bench.ENERGY_JOULES_PER_COUNT["mj"], ((4000, PER_OP_02), (8000, PER_OP_02)))
        detect = mock.patch.object(bench, "detect_energy_backend", return_value=("nvml", None, "device", "ok"))
        with tempfile.NamedTemporaryFile(suffix=".so") as so, detect, mock.patch.object(bench.subprocess, "run", side_effect=fake_child(samples)) as runner:
            r = self.measure(Path(so.name), batches_raw="4000,8000", device_index=2)
        cmd = runner.call_args[0][0]
        self.assertEqual((cmd[:4], cmd[6], cmd[8:], json.loads(cmd[5])), ([sys.executable, str(Path(bench.__file__).resolve()), "--energy-driver", str(so.name)], "4000,8000", ["nvml", "", "2"], {"num_vectors": 4096}))
        self.assertEqual((r["status"], r["backend"], r["scope"], r["device_scoped"], r["unit"], r["completed_operations"]), ("ok", "nvml", "device", True, "mj", 12000))
        self.assertAlmostEqual(r["joules_per_count"], 1e-3)
        self.assertAlmostEqual(r["energy_per_op_j"], PER_OP_02)
        self.assertIn("device scope", r["scope_note"])
    def test_system_scope_is_never_relabeled_gpu_energy(self) -> None:
        samples = consistent_samples(bench.ENERGY_JOULES_PER_COUNT["uj"], ((4000, PER_OP_02),))
        detect = mock.patch.object(bench, "detect_energy_backend", return_value=("rapl", "/sys/class/powercap/intel-rapl:0/energy_uj", "system", "ok"))
        with tempfile.NamedTemporaryFile(suffix=".so") as so, detect, mock.patch.object(bench.subprocess, "run", side_effect=fake_child(samples, unit="uj")):
            r = self.measure(Path(so.name))
        self.assertEqual((r["status"], r["scope"], r["device_scoped"]), ("ok", "system", False))
        self.assertIn("never relabeled as isolated GPU joules", r["scope_note"])
    def test_child_reported_wrap_propagates_as_wrapped(self) -> None:
        detect = mock.patch.object(bench, "detect_energy_backend", return_value=("nvml", None, "device", "ok"))
        with tempfile.NamedTemporaryFile(suffix=".so") as so, detect, mock.patch.object(bench.subprocess, "run", side_effect=fake_child([sample(4000, 0, 40_000_000), sample(8000, 80_000_000, 5)])):
            r = self.measure(Path(so.name))
        self.assertEqual((r["status"], r["energy_per_op_j"]), ("wrapped", None))
class EnergyReportApplyTest(unittest.TestCase):
    def test_only_certified_reports_lift_top_level_numbers(self) -> None:
        ok = bench._energy_report("nvml", "device", {}, status="ok", reason="ok", total_joules=1.5, energy_per_op_j=2.5e-4)
        res: dict[str, Any] = {"energy_joules_total": None, "energy_joules_per_op": None}
        bench._apply_energy_report(res, ok)
        self.assertEqual((res["energy_joules_total"], res["energy_joules_per_op"]), (1.5, 2.5e-4))
        refused = bench._energy_report("none", None, {}, status="below_resolution", reason="too short")
        res = {"energy_joules_total": None, "energy_joules_per_op": None}
        bench._apply_energy_report(res, refused)
        self.assertEqual((res["energy"], res["energy_joules_total"], res["energy_joules_per_op"]), (refused, None, None))
class EnergyCliWiringTest(unittest.TestCase):
    base = ["--algo", "quantization/wht_hadamard", "--submission", "champion.cu"]
    def test_flags_reach_run_benchmark(self) -> None:
        with mock.patch.object(bench, "run_benchmark", return_value={"passed": True}) as run_fn:
            self.assertEqual(bench.main(self.base + ["--energy"]), 0)
            kw = run_fn.call_args.kwargs
            self.assertEqual((kw["energy"], kw["energy_scope"], kw["energy_batches"], kw["energy_device"]), (True, "auto", bench.ENERGY_DEFAULT_BATCHES, 0))
            bench.main(self.base)
            self.assertFalse(run_fn.call_args.kwargs["energy"])
    def test_short_batches_are_a_usage_error(self) -> None:
        with mock.patch.object(bench, "run_benchmark", return_value={"passed": True}), self.assertRaises(SystemExit) as raised:
            bench.main(self.base + ["--energy", "--energy-batches", "1,4000"])
        self.assertEqual(raised.exception.code, 2)
    def test_energy_driver_is_a_hidden_entry(self) -> None:
        with mock.patch.object(bench, "_energy_driver_main", return_value=9) as driver:
            argv = [str(a) for a in range(8)]
            self.assertEqual(bench.main(["--energy-driver", *argv]), 9)
            driver.assert_called_once_with(argv)
    def test_energy_driver_child_leaves_an_honest_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rf = Path(tmp) / "driver_result.json"
            proc = subprocess.run([sys.executable, str(ARENA_ROOT / "scripts" / "bench.py"), "--energy-driver", str(Path(tmp) / "no_such_runner.so"), "{}", "{}", "4000,8000", str(rf), "rapl", "", "0"], capture_output=True, text=True, timeout=120)
            payload = json.loads(rf.read_text(encoding="utf-8"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotEqual(payload["rc"], 0)
        self.assertIn("energy driver failed", payload["reason"])
class RunBenchmarkEnergyIntegrationTest(unittest.TestCase):
    champ_cu = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cuda_sm121" / "champion.cu"
    def run_cuda_bench(self, tmp: str, *, energy: bool, detect: Any, child: Any = None) -> tuple[dict[str, Any], Any]:
        so = Path(tmp) / "cand_gpu.so"
        so.write_bytes(b"\x7fELF")
        patches = {
            "which": mock.patch.object(bench.shutil, "which", side_effect=lambda name: "/usr/local/bin/nvcc" if name == "nvcc" else shutil.which(name)),
            "oracle": mock.patch.object(bench, "_load_or_run_oracle", return_value=(8.0, [0.5, -0.25])),
            "compile": mock.patch.object(bench, "compile_cuda_shared_runner", side_effect=lambda *a, **_kw: {"compiled": True, "compiler": "nvcc", "spills_bytes": 0, "so_path": str(so)}),
            "execute": mock.patch.object(bench, "execute_cuda_runner", side_effect=lambda _s, _sp, _i, shape, **_kw: {"device_available": True, "ok": True, "out": [0.5, -0.25], "bench_gpu_us": 10.0, "bench_shape_used": dict(shape)}),
            "parity": mock.patch.object(bench, "run_dispatch_parity_gate", return_value={"status": "self_deterministic"}),
            "detect": mock.patch.object(bench, "detect_energy_backend", return_value=detect),
            "subprocess": mock.patch.object(bench.subprocess, "run", side_effect=child) if child is not None else mock.patch.object(bench.subprocess, "run"),
        }
        handles = {k: p.start() for k, p in patches.items()}
        try:
            res = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=self.champ_cu, backend="cuda_sm121", arena_root=ARENA_ROOT, warmup=1, iters=3, energy=energy)
        finally:
            for p in reversed(list(patches.values())):
                p.stop()
        return res, handles["subprocess"]
    def test_energy_report_absent_unless_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res, runner = self.run_cuda_bench(tmp, energy=False, detect=("nvml", None, "device", "ok"))
            self.assertTrue(res["passed"], res.get("reason"))
            self.assertNotIn("energy", res)
            self.assertIsNone(res["energy_joules_per_op"])
            runner.assert_not_called()
    def test_certified_energy_lands_beside_an_untouched_latency_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res, runner = self.run_cuda_bench(tmp, energy=True, detect=("nvml", None, "device", "ok"), child=fake_child(consistent_samples(bench.ENERGY_JOULES_PER_COUNT["mj"], ((4000, PER_OP_02), (8000, PER_OP_02)))))
            self.assertEqual((runner.call_count, res["cand_gpu_us"], res["passed"]), (1, 10.0, True))
            rep = res["energy"]
            self.assertEqual((rep["status"], rep["scope"], rep["timed_shape"]), ("ok", "device", {"num_vectors": 4096, "block_size": 64}))
            self.assertAlmostEqual(res["energy_joules_per_op"], PER_OP_02)
            self.assertAlmostEqual(res["energy_joules_total"], 12000 * PER_OP_02)
    def test_unsupported_counters_attach_a_refusal_without_failing_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res, runner = self.run_cuda_bench(tmp, energy=True, detect=(None, None, None, "no counters; energy is never substituted by TDP"))
            self.assertTrue(res["passed"])
            self.assertEqual((res["energy"]["status"], res["energy_joules_per_op"]), ("unavailable", None))
            runner.assert_not_called()
    def test_cpu_submission_has_no_gpu_batch_to_bracket(self) -> None:
        champ_c = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cpu" / "champion.c"
        res = bench.run_benchmark(algo_id="quantization/wht_hadamard", submission_path=champ_c, backend="cpu", arena_root=ARENA_ROOT, warmup=1, iters=3, energy=True)
        self.assertTrue(res["passed"], res.get("reason"))
        self.assertEqual((res["energy"]["status"], res["energy_joules_per_op"]), ("unavailable", None))
        self.assertIn("no compiled launch wrapper", res["energy"]["reason"])
@unittest.skipUnless(bench.detect_energy_backend("auto")[0] is not None, "needs real energy telemetry (NVML device counter or a platform integrator)")
class RealEnergyTelemetryTest(unittest.TestCase):
    def test_real_counter_is_monotonic_and_scope_is_declared(self) -> None:
        backend, path, scope, _ = bench.detect_energy_backend("auto")
        self.assertIn(scope, ("device", "system"))
        first, why_a = bench.read_energy_counts(backend, path)
        second, why_b = bench.read_energy_counts(backend, path, device_index=0)
        if first is None or second is None:
            self.assertIn("Permission denied", (why_a or why_b))
            return
        self.assertLessEqual(first, second)
if __name__ == "__main__":
    unittest.main()
