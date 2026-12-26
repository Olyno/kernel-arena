"""Per-kernel compiler resource report: registers exposed beside spill diagnostics.

Covers the ptxas resource parser (multi-entry and multi-architecture logs,
missing data), the cache replay of retained reports, and the ARENA_STRICT_PTX
zero-spill gate refusing both nonzero spills and uncertifiable unknowns.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402

KERNEL = ARENA_ROOT / "algorithms" / "quantization" / "kv_quant_pack" / "backends" / "cuda_sm121" / "champion.cu"
SPEC = json.loads((ARENA_ROOT / "algorithms" / "quantization" / "kv_quant_pack" / "spec.json").read_text())
_ORIG_WHICH = shutil.which

CLEAN_LOG = """\
ptxas info    : Compiling entry function 'kv_pack_wide' for 'sm_121a'
ptxas info    : Function properties for kv_pack_wide
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'kv_pack_narrow' for 'sm_121a'
ptxas info    : Function properties for kv_pack_narrow
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 376 bytes cmem[0]
"""

SPILLING_LOG = """\
ptxas info    : Compiling entry function 'kv_pack_wide' for 'sm_121a'
ptxas info    : Function properties for kv_pack_wide
    8 bytes stack frame, 64 bytes spill stores, 80 bytes spill loads
ptxas info    : Used 168 registers, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'kv_pack_narrow' for 'sm_121a'
ptxas info    : Function properties for kv_pack_narrow
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 376 bytes cmem[0]
"""

MULTI_ARCH_LOG = """\
ptxas info    : Compiling entry function 'kv_pack_wide' for 'sm_90'
ptxas info    : Function properties for kv_pack_wide
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers
ptxas info    : Compiling entry function 'kv_pack_wide' for 'sm_121a'
ptxas info    : Function properties for kv_pack_wide
    0 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 96 registers
"""

COMBINED_LOG = "ptxas info : Used 128 registers, 16 bytes spill stores, 32 bytes spill loads"


def _strict() -> mock._patch_dict:
    return mock.patch.dict(os.environ, {"ARENA_STRICT_PTX": "1"})


def _relaxed() -> mock._patch_dict:
    return mock.patch.dict(os.environ, {"ARENA_STRICT_PTX": "0"})


def _fake_which(cmd: str) -> str | None:
    return "/usr/bin/nvcc" if cmd == "nvcc" else _ORIG_WHICH(cmd)


class FakeNvcc:
    """Stands in for nvcc: writes fake outputs and replays a chosen kernel log."""

    def __init__(self, kernel_stderr: str, other_stderr: str = "") -> None:
        self.kernel_stderr = kernel_stderr
        self.other_stderr = other_stderr
        self.calls: list[list[str]] = []

    def run(self, cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        stderr = self.kernel_stderr if "_kernel.o" in " ".join(cmd) else self.other_stderr
        if "-o" in cmd:
            out = Path(cmd[cmd.index("-o") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"fake-object")
        return subprocess.CompletedProcess(list(cmd), 0, stdout="", stderr=stderr)


class ParseResourceReportTest(unittest.TestCase):
    def test_keeps_registers_and_spills_per_specialization(self) -> None:
        records = bench.parse_ptxas_resource_report(SPILLING_LOG)
        self.assertEqual([r["function"] for r in records], ["kv_pack_wide", "kv_pack_narrow"])
        self.assertEqual(records[0]["registers"], 168)
        self.assertEqual(records[0]["spill_stores"], 64)
        self.assertEqual(records[0]["spill_loads"], 80)
        self.assertEqual(records[1]["registers"], 24)
        self.assertEqual(records[1]["spill_stores"], 0)
        self.assertEqual(records[1]["spill_loads"], 0)
        summary = bench._summarize_ptxas_records(records)
        self.assertEqual(summary["spills_bytes"], 64 + 80)
        self.assertEqual(summary["registers"], 168)

    def test_keeps_architectures_as_separate_specializations(self) -> None:
        records = bench.parse_ptxas_resource_report(MULTI_ARCH_LOG)
        self.assertEqual([r["arch"] for r in records], ["sm_90", "sm_121a"])
        self.assertEqual([r["function"] for r in records], ["kv_pack_wide", "kv_pack_wide"])
        self.assertEqual([r["registers"] for r in records], [32, 96])
        self.assertEqual([r["spill_stores"] for r in records], [0, 8])
        summary = bench._summarize_ptxas_records(records)
        self.assertEqual(summary["spills_bytes"], 16)
        self.assertEqual(summary["registers"], 96)

    def test_single_line_resource_report_is_retained(self) -> None:
        records = bench.parse_ptxas_resource_report(COMBINED_LOG)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["registers"], 128)
        self.assertEqual(records[0]["spill_stores"], 16)
        self.assertEqual(records[0]["spill_loads"], 32)
        self.assertEqual(bench._summarize_ptxas_records(records)["spills_bytes"], 48)

    def test_missing_report_is_unknown_never_zero(self) -> None:
        self.assertEqual(bench.parse_ptxas_resource_report("ptxas warning : unused variable\n"), [])
        summary = bench._summarize_ptxas_records([])
        self.assertIsNone(summary["spills_bytes"])
        self.assertIsNone(summary["registers"])

    def test_entry_without_spill_fields_is_unknown_never_zero(self) -> None:
        log = (
            "ptxas info    : Compiling entry function 'kv_pack_wide' for 'sm_121a'\n"
            "ptxas info    : Used 32 registers\n"
        )
        records = bench.parse_ptxas_resource_report(log)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["registers"], 32)
        self.assertIsNone(records[0]["spill_stores"])
        self.assertIsNone(records[0]["spill_loads"])
        self.assertIsNone(bench._summarize_ptxas_records(records)["spills_bytes"])


class StrictGateTest(unittest.TestCase):
    def test_zero_spills_certifies_nonzero_and_unknown_refuse(self) -> None:
        self.assertIsNone(bench._strict_ptx_refusal(0))
        refusal = bench._strict_ptx_refusal(64)
        self.assertIsNotNone(refusal)
        self.assertIn("ARENA_STRICT_PTX=1", refusal)
        self.assertIn("64 spill bytes", refusal)
        missing = bench._strict_ptx_refusal(None)
        self.assertIsNotNone(missing)
        self.assertIn("ARENA_STRICT_PTX=1", missing)
        self.assertIn("not zero spills", missing)


class SharedRunnerResourceReportTest(unittest.TestCase):
    def _compile(self, fake: FakeNvcc, cache_dir: Path, tmp: Path, env: mock._patch_dict) -> dict:
        with env, mock.patch("bench._get_tool_version", return_value="13.0"), mock.patch(
            "bench.shutil.which", side_effect=_fake_which
        ), mock.patch("bench.subprocess.run", side_effect=fake.run):
            return bench.compile_cuda_shared_runner(
                "kv_quant_pack", SPEC, "cuda_sm121", KERNEL, tmp, "t", cache_dir=cache_dir
            )

    def test_fresh_build_exposes_registers_per_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "cache"
            fake = FakeNvcc(CLEAN_LOG)
            res = self._compile(fake, cache_dir, tmp_path, _relaxed())
            self.assertTrue(res["compiled"], res.get("reason"))
            self.assertFalse(res["cache_hit"])
            self.assertEqual(res["spills_bytes"], 0)
            self.assertEqual(res["registers"], 40)
            self.assertEqual([e["function"] for e in res["ptxas_entries"]], ["kv_pack_wide", "kv_pack_narrow"])
            self.assertEqual([e["registers"] for e in res["ptxas_entries"]], [40, 24])
            kernel_cmd = next(cmd for cmd in fake.calls if "_kernel.o" in " ".join(cmd))
            self.assertIn("-Xptxas", kernel_cmd)
            self.assertIn("-v", kernel_cmd)

    def test_cache_reuse_replays_identical_resource_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "cache"
            first = self._compile(FakeNvcc(CLEAN_LOG), cache_dir, tmp_path, _relaxed())
            replay = FakeNvcc("ptxas info : Used 1 registers, 999 bytes spill stores, 999 bytes spill loads")
            second = self._compile(replay, cache_dir, tmp_path, _relaxed())
            self.assertTrue(second["cache_hit"])
            self.assertEqual(second["ptxas_entries"], first["ptxas_entries"])
            self.assertEqual(second["registers"], first["registers"])
            self.assertEqual(second["spills_bytes"], first["spills_bytes"])
            self.assertEqual(replay.calls, [], "cached build must not recompile the kernel")

    def test_strict_cache_cannot_certify_inconsistent_spill_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            self._compile(FakeNvcc(CLEAN_LOG), cache, root, _relaxed())
            metadata = next((cache / "cuda").glob("k_*.meta.json"))
            clean = json.loads(metadata.read_text())["ptxas_entries"]
            corrupted = [
                {"spills_bytes": -1},
                {"spills_bytes": False},
                {"spills_bytes": 0, "ptxas_entries": []},
                {"spills_bytes": 0, "ptxas_entries": [*clean, None]},
                {"spills_bytes": 1, "ptxas_entries": clean},
                {"spills_bytes": 0, "ptxas_entries": bench.parse_ptxas_resource_report(SPILLING_LOG)},
                {"spills_bytes": 0, "ptxas_entries": [dict(clean[0], spill_loads=-1, spill_stores=1)]},
                {"spills_bytes": 0, "ptxas_entries": [dict(clean[0], spill_loads=None, spill_stores=None)]},
            ]
            for shared in (True, False):
                if not shared:
                    next((cache / "cuda").glob("s_*.so")).unlink()

                for evidence in corrupted:
                    with self.subTest(shared=shared, evidence=evidence):
                        metadata.write_text(json.dumps(evidence))
                        replay = self._compile(FakeNvcc(CLEAN_LOG), cache, root, _strict())
                        self.assertTrue(replay["cache_hit"])
                        self.assertTrue(replay["ptx_spill_rejected"])
                        self.assertFalse(replay["compiled"])

    def test_strict_gate_rejects_spilling_variant_with_detail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res = self._compile(FakeNvcc(SPILLING_LOG), tmp_path / "cache", tmp_path, _strict())
            self.assertFalse(res["compiled"])
            self.assertTrue(res["ptx_spill_rejected"])
            self.assertEqual(res["spills_bytes"], 144)
            self.assertIn("ARENA_STRICT_PTX=1", res["reason"])
            self.assertIn("144 spill bytes", res["reason"])
            self.assertEqual([e["spill_stores"] for e in res["ptxas_entries"]], [64, 0])
            self.assertEqual(res["registers"], 168)

    def test_strict_gate_refuses_missing_resource_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res = self._compile(FakeNvcc("ptxas warning : nothing to see\n"), tmp_path / "cache", tmp_path, _strict())
            self.assertFalse(res["compiled"])
            self.assertTrue(res["ptx_spill_rejected"])
            self.assertIsNone(res["spills_bytes"])
            self.assertIn("ARENA_STRICT_PTX=1", res["reason"])
            self.assertIn("not zero spills", res["reason"])

    def test_relaxed_build_reports_unknown_without_inventing_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res = self._compile(
                FakeNvcc("ptxas warning : nothing to see\n"), tmp_path / "cache", tmp_path, _relaxed()
            )
            self.assertTrue(res["compiled"])
            self.assertIsNone(res["spills_bytes"])
            self.assertIsNone(res["registers"])
            self.assertEqual(res["ptxas_entries"], [])

    def test_legacy_cache_meta_zero_certifies_without_invented_registers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "cache"
            cuda_cache = cache_dir / "cuda"
            cuda_cache.mkdir(parents=True)
            k_key = hashlib.sha256(
                f"13.0|cuda_sm121|{'-arch=sm_121a'}|.cu|".encode("utf-8") + KERNEL.read_bytes()
            ).hexdigest()[:24]
            (cuda_cache / f"k_{k_key}.o").write_bytes(b"fake-obj")
            (cuda_cache / f"k_{k_key}.meta.json").write_text(
                json.dumps({"spills_bytes": 0, "launch_symbol": "kv_quant_pack_cuda_launch"}),
                encoding="utf-8",
            )
            fake = FakeNvcc("this stderr is never parsed: kernel comes from cache")
            res = self._compile(fake, cache_dir, tmp_path, _strict())
            self.assertTrue(res["compiled"], res.get("reason"))
            self.assertEqual(res["spills_bytes"], 0)
            self.assertIsNone(res["registers"], "legacy meta must not invent register counts")
            self.assertEqual(res["ptxas_entries"], [])
            self.assertEqual(
                [cmd for cmd in fake.calls if "-c" in cmd and "_kernel.o" in " ".join(cmd)],
                [],
                "cached kernel object must not be recompiled",
            )

    def test_legacy_cache_meta_unknown_spills_cannot_certify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "cache"
            cuda_cache = cache_dir / "cuda"
            cuda_cache.mkdir(parents=True)
            k_key = hashlib.sha256(
                f"13.0|cuda_sm121|{'-arch=sm_121a'}|.cu|".encode("utf-8") + KERNEL.read_bytes()
            ).hexdigest()[:24]
            (cuda_cache / f"k_{k_key}.o").write_bytes(b"fake-obj")
            (cuda_cache / f"k_{k_key}.meta.json").write_text(
                json.dumps({"spills_bytes": None, "launch_symbol": "kv_quant_pack_cuda_launch"}),
                encoding="utf-8",
            )
            res = self._compile(FakeNvcc(CLEAN_LOG), cache_dir, tmp_path, _strict())
            self.assertFalse(res["compiled"])
            self.assertTrue(res["ptx_spill_rejected"])
            self.assertIsNone(res["spills_bytes"])
            self.assertIn("not zero spills", res["reason"])


class GpuKernelCompileResourceTest(unittest.TestCase):
    def _compile(self, stderr: str, env: mock._patch_dict, tmp: Path) -> dict:
        with env, mock.patch("bench.shutil.which", side_effect=_fake_which), mock.patch(
            "bench.subprocess.run", side_effect=FakeNvcc(stderr, other_stderr=stderr).run
        ):
            return bench.compile_gpu_kernel("cuda_sm121", KERNEL, tmp, tag="cand_gpu")

    def test_exposes_registers_beside_spills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = self._compile(CLEAN_LOG, _relaxed(), Path(tmp))
            self.assertTrue(res["compiled"], res.get("reason"))
            self.assertEqual(res["spills_bytes"], 0)
            self.assertEqual(res["registers"], 40)
            self.assertEqual([e["registers"] for e in res["ptxas_entries"]], [40, 24])

    def test_strict_refuses_missing_report_instead_of_certifying_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = self._compile("remark : no resources here\n", _strict(), Path(tmp))
            self.assertFalse(res["compiled"])
            self.assertTrue(res["ptx_spill_rejected"])
            self.assertIsNone(res["spills_bytes"])
            self.assertIn("not zero spills", res["reason"])


if __name__ == "__main__":
    unittest.main()
