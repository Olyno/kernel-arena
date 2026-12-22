"""Public-catalog boundary tests: this checkout is the whole arena.

The published catalog, the generators that write it, and the tooling that scores kernels
must never carry a mapping to files outside this repository, must speak only the
``ARENA_`` environment namespace, and must publish only arena-scoped tags and
measurements. Each test here is a behaviour check on the shipped artifacts and code paths,
not a text grep for a specific word.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import arena as arena_cli  # noqa: E402
import bench  # noqa: E402
import new_algorithm  # noqa: E402

# The vocabulary a published artifact is allowed to carry. Anything outside these sets is
# an undeclared channel for out-of-repo bookkeeping, so it may not reach the catalog.
PUBLIC_SPEC_KEYS = {
    "bytes_moved_target",
    "c_abi",
    "category",
    "companion_symbols",
    "id",
    "metric_unit",
    "priority",
    "roofline_target",
    "route",
    "seed",
    "shapes",
    "summary",
    "target_backends",
    "title",
    "tolerances",
}
PUBLIC_CARD_KEYS = {
    "accent",
    "algo",
    "baselines",
    "category",
    "category_label",
    "champion_files",
    "geometry",
    "id",
    "issue",
    "metric_unit",
    "priority",
    "roofline_target",
    "route",
    "subtitle",
    "title",
    "tolerances",
}
PUBLIC_BADGES = {"CHAMPION", "FIRST-ON-ARCH", "FREE-GAIN", "SM121-PRIORITY", "ZERO-SPILL"}
PUBLIC_SWEEP_KEYS = {"algo_sweep_history", "algo_sweeps", "metadata"}
PUBLIC_SWEEP_METADATA_KEYS = {"hardware"}
PUBLIC_SCAFFOLD_PARAMS = {
    "algo_id",
    "arena_root",
    "backends",
    "category",
    "metric_unit",
    "priority",
    "register",
    "route",
    "summary",
    "title",
}
# Toolchain variables the arena hands to native compilers; every arena-owned knob must
# live under the ARENA_ prefix instead.
PUBLIC_TOOLCHAIN_ENV = {"CC", "CCACHE_DISABLE", "CXX", "OMP_NUM_THREADS", "PATH"}

# Check provenance leaks without embedding a private project list in the public tests.
FOREIGN_MARKERS = (
    "(informed " "by ",
    "extracted from " "../",
    "source: " "../",
    "implementation: " "../",
)

KERNEL_PATH_TOKEN = re.compile(
    r"(?<![\w./-])([A-Za-z0-9_][\w.+~-]*(?:/[\w.+~-]+)+\.(?:cu|cuh|hip|metal|hpp|comp|c))(?![\w])"
)
ENV_READ = re.compile(
    r"""os\.environ\.get\(\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]"""
    r"""|os\.environ\[\s*['\"]([A-Za-z_][A-Za-z0-9_]*)"""
    r"""|os\.environ\.setdefault\(\s*['\"]([A-Za-z_][A-Za-z0-9_]*)"""
    r"""|^\s*(?:export\s+)?([A-Z_][A-Z0-9_]*)="""
)


def _json_strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _json_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _json_strings(value)


def _load(relative: str):
    return json.loads((ARENA_ROOT / relative).read_text(encoding="utf-8"))


class TestPublishedDataStaysInCheckout(unittest.TestCase):
    def test_specs_declare_only_arena_owned_keys(self) -> None:
        specs = sorted((ARENA_ROOT / "algorithms").glob("*/*/spec.json"))
        self.assertGreaterEqual(len(specs), 20, "expected a populated algorithm catalog")
        for spec_path in specs:
            with self.subTest(spec=spec_path.relative_to(ARENA_ROOT).as_posix()):
                extra = set(json.loads(spec_path.read_text(encoding="utf-8"))) - PUBLIC_SPEC_KEYS
                self.assertEqual(extra, set(), f"{spec_path.name} declares {sorted(extra)}")

    def test_catalog_cards_carry_only_arena_owned_keys(self) -> None:
        for card in _load("src/data/challenges.json"):
            with self.subTest(algo=card.get("algo")):
                extra = set(card) - PUBLIC_CARD_KEYS
                self.assertEqual(extra, set(), f"card {card.get('id')} declares {sorted(extra)}")

    def test_recorded_tags_are_arena_scoped(self) -> None:
        for sub in _load("src/data/submissions.json"):
            with self.subTest(sub=sub["id"]):
                self.assertLessEqual(set(sub.get("badges") or []), PUBLIC_BADGES)

    def test_no_text_field_points_outside_the_checkout(self) -> None:
        """Any kernel/source path quoted in the catalog must resolve inside this repo."""
        targets = sorted((ARENA_ROOT / "algorithms").glob("*/*/spec.json"))
        targets += sorted((ARENA_ROOT / "src" / "data").glob("*.json"))
        unresolved = []
        for artifact in targets:
            for text in _json_strings(json.loads(artifact.read_text(encoding="utf-8"))):
                for token in KERNEL_PATH_TOKEN.findall(text):
                    if not (ARENA_ROOT / token).is_file():
                        unresolved.append(f"{artifact.relative_to(ARENA_ROOT)}: {token}")
        self.assertEqual(unresolved, [], f"quoted paths that do not exist in this checkout: {unresolved}")

    def test_sweeps_publish_only_arena_kernel_measurements(self) -> None:
        sweeps = _load("src/data/context_sweeps.json")
        self.assertLessEqual(set(sweeps), PUBLIC_SWEEP_KEYS)
        self.assertLessEqual(set(sweeps.get("metadata") or {}), PUBLIC_SWEEP_METADATA_KEYS)
        known = {entry["algo"] for entry in bench.discover_algorithms(ARENA_ROOT)}
        for series in sweeps.get("algo_sweeps") or {}:
            self.assertIn(series, known, f"sweep series {series} has no algorithm in the catalog")

    def test_checked_in_catalog_is_in_sync(self) -> None:
        report = arena_cli.sync_catalog(ARENA_ROOT, check_only=True)
        self.assertTrue(report["ok"], f"catalog drift: {report}")


class TestToolingStaysInCheckout(unittest.TestCase):
    def test_sync_check_result_is_independent_of_the_parent_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            root = parent / "arena"
            new_algorithm.scaffold_algorithm(
                category="gemm",
                algo_id="probe_kernel",
                title="Probe Kernel",
                backends=["cuda_sm121"],
                arena_root=root,
                register=False,
            )
            first = bench.run_sync_check(root)
            self.assertTrue(first["ok"], f"sync-check errors: {first['errors']}")

            for decoy_dir, decoy_file in (
                ("external_tree", "probe_kernel.cu"),
                ("private_sources", "probe_kernel.cuh"),
            ):
                (parent / decoy_dir / "cuda").mkdir(parents=True, exist_ok=True)
                (parent / decoy_dir / "cuda" / decoy_file).write_text("// decoy\n", encoding="utf-8")

            second = bench.run_sync_check(root)
            self.assertEqual(second, first, "sync-check results changed with the parent tree")

    def test_sync_check_accepts_no_root_outside_the_checkout(self) -> None:
        params = inspect.signature(bench.run_sync_check).parameters
        self.assertEqual(list(params), ["arena_root"], f"unexpected sync-check inputs: {list(params)}")

    def test_bench_exposes_no_root_above_the_checkout(self) -> None:
        for name, value in vars(bench).items():
            if isinstance(value, Path) and name.isupper():
                self.assertTrue(
                    value == ARENA_ROOT or ARENA_ROOT in value.parents,
                    f"bench.{name} resolves outside the checkout: {value}",
                )

    def test_scaffolder_has_no_channel_for_external_source_files(self) -> None:
        params = set(inspect.signature(new_algorithm.scaffold_algorithm).parameters)
        self.assertLessEqual(params, PUBLIC_SCAFFOLD_PARAMS, f"unexpected inputs: {sorted(params - PUBLIC_SCAFFOLD_PARAMS)}")

    def test_generator_drops_unknown_spec_keys_from_published_cards(self) -> None:
        """Cards are whitelist-copied, so a stray spec key can never reach the site."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "arena"
            new_algorithm.scaffold_algorithm(
                category="moe",
                algo_id="probe_probe",
                title="Probe Probe",
                backends=["cuda_sm121"],
                arena_root=root,
                register=False,
            )
            spec_path = root / "algorithms" / "moe" / "probe_probe" / "spec.json"
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            spec["external_sources"] = ["external_tree/cuda/probe_probe.cu"]
            spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

            report = arena_cli.sync_catalog(root)
            self.assertIn("moe/probe_probe", report["added"])
            self.assertTrue(arena_cli.sync_catalog(root, check_only=True)["ok"], "second sync must be a no-op")
            cards = json.loads((root / "src" / "data" / "challenges.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cards), 1)
            self.assertLessEqual(set(cards[0]), PUBLIC_CARD_KEYS)
            self.assertNotIn("probe_probe.cu", (root / "src" / "data" / "challenges.json").read_text(encoding="utf-8"))

    def test_scripts_read_only_arena_prefixed_or_toolchain_env(self) -> None:
        read_names: set[str] = set()
        for script in sorted((ARENA_ROOT / "scripts").iterdir()):
            if script.suffix not in (".py", ".sh"):
                continue
            for line in script.read_text(encoding="utf-8").splitlines():
                match = ENV_READ.search(line)
                if match:
                    read_names.add(next(g for g in match.groups() if g))
        self.assertIn("ARENA_STRICT_PTX", read_names, "the zero-spill gate lost its ARENA_-prefixed switch")
        leaked = {n for n in read_names if not n.startswith("ARENA_") and n not in PUBLIC_TOOLCHAIN_ENV}
        self.assertEqual(leaked, set(), f"non-arena env names in scripts/: {sorted(leaked)}")


class TestPublicTextCarriesNoForeignMarkers(unittest.TestCase):
    SCAN_ROOTS = (
        "algorithms",
        "submissions",
        "scripts",
        "src",
        "tests",
        ".github",
        "README.md",
        "ADD_ALGORITHM.md",
    )
    SKIP_SUFFIXES = {".png", ".jpg", ".ico", ".pyc", ".lock"}

    def test_no_artifact_quotes_a_foreign_identifier(self) -> None:
        hits = []
        for rel in self.SCAN_ROOTS:
            target = ARENA_ROOT / rel
            files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
            for artifact in files:
                if artifact.suffix in self.SKIP_SUFFIXES:
                    continue
                text = artifact.read_text(encoding="utf-8", errors="ignore").lower()
                for marker in FOREIGN_MARKERS:
                    if marker in text:
                        hits.append(f"{artifact.relative_to(ARENA_ROOT)}: {marker}")
        self.assertEqual(hits, [], f"artifacts naming another codebase: {hits}")


if __name__ == "__main__":
    unittest.main()
