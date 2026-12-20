"""Unit tests for Kernel Arena (Arena-First Kernel Policy, 20 engine algos, bench.py, new_algorithm.py, ci_bot.py)."""

from __future__ import annotations

import ctypes
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ARENA_ROOT.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402
import ci_bot  # noqa: E402
import new_algorithm  # noqa: E402

EXPECTED_ALGORITHMS = [
    ("gemm/nvfp4_gemv", "sm121_priority"),
    ("gemm/nvfp4_gemm", "sm121_priority"),
    ("gemm/nvfp4_fused_qkvg_mlp", "sm121_priority"),
    ("gemm/cert_nvfp4_lmhead", "sm121_priority"),
    ("gemm/fp8_gemv_gemm", "sm121_priority"),
    ("gemm/bf16_gemv_gemm", "sm121_priority"),
    ("moe/grouped_moe_fp4", "sm121_priority"),
    ("moe/mxfp4_eaq_moe_gemv", "sm121_priority"),
    ("moe/sym_bw16_gemv", "sm121_priority"),
    ("moe/coal4_sqrtsoftplus_router", "sm121_priority"),
    ("moe/proteus_trellis_gemv", "sm121_priority"),
    ("moe/vera_kbvq_epilogue", "sm121_priority"),
    ("moe/topk_router", "general"),
    ("moe/rvq_emeans_gemv", "sm121_priority"),
    ("moe/llvq_leech_gemv", "sm121_priority"),
    ("moe/cats_masked_fold", "sm121_priority"),
    ("moe/zipserv_tca_gemv", "sm121_priority"),
    ("moe/cptc_bw16_gemv", "sm121_priority"),
    ("moe/subspec_verify_gemv", "sm121_priority"),
    ("moe/tile_rans_gemv", "sm121_priority"),
    ("moe/cosvq_barq_gemv", "sm121_priority"),
    ("attention/csa2_indexer_sparse_attn", "sm121_priority"),
    ("attention/gated_swa_gqa_nvfp4kv", "sm121_priority"),
    ("attention/loom_aqua_kv", "sm121_priority"),
    ("attention/qsa_decode", "sm121_priority"),
    ("attention/qsa_prefill_fa2", "sm121_priority"),
    ("attention/qsa_verify_sparse", "sm121_priority"),
    ("recurrence/gdn_step", "sm121_priority"),
    ("recurrence/gdn_prefill_flashqla", "sm121_priority"),
    ("recurrence/short_conv", "general"),
    ("norms/hc4_sinkhorn_rmsnorm_quant", "sm121_priority"),
    ("norms/rmsnorm_rope", "sm121_priority"),
    ("norms/hyper_mixer", "sm121_priority"),
    ("norms/sandwich_norm_pdl", "sm121_priority"),
    ("norms/adaptive_layer_gate", "sm121_priority"),
    ("sampling/headk4_2bit_screen", "sm121_priority"),
    ("sampling/cert_int8_lmhead", "sm121_priority"),
    ("sampling/vhead_bitplane", "sm121_priority"),
    ("sampling/fused_sampler", "general"),
    ("quantization/c12_bf16_gemv", "sm121_priority"),
    ("quantization/kv_quant_pack", "sm121_priority"),
    ("quantization/mxs2_scale_pack", "sm121_priority"),
    ("quantization/wht_hadamard", "sm121_priority"),
    ("spec/dflash2_dspine", "sm121_priority"),
    ("spec/dflash2_nvfp4_block", "sm121_priority"),
    ("spec/markov_draft_tree", "sm121_priority"),
    ("spec/flagship_microloop", "sm121_priority"),
    ("vision_media/vit_vision", "general"),
    ("vision_media/dit_video_attn", "sm121_priority"),
]

FORBIDDEN_INTERNAL_TOKENS = re.compile(
    r"\b("
    + "".join(["m", "si"])
    + "|"
    + "".join(["g", "x10"])
    + "|"
    + "".join(["P", "0"])
    + "|"
    + "".join(["P", "1"])
    + "|"
    + "".join(["Mile", "stone"])
    + r")\b|"
    + "".join(["PL", "AN", r"\.md"])
    + "|"
    + "".join(["LED", "GER", r"\.md"])
)


class TestArenaPolicyAndSync(unittest.TestCase):
    def test_sync_check_passes_for_all_20_engine_algorithms(self) -> None:
        report = bench.run_sync_check(ARENA_ROOT, REPO_ROOT)
        self.assertTrue(report["ok"], f"sync-check errors: {report['errors']}")
        self.assertGreaterEqual(report["algorithm_count"], len(EXPECTED_ALGORITHMS))

    def test_zero_python_files_in_algorithms_or_submissions(self) -> None:
        py_in_algos = list((ARENA_ROOT / "algorithms").rglob("*.py"))
        py_in_subs = list((ARENA_ROOT / "submissions").rglob("*.py"))
        self.assertEqual(py_in_algos, [], f"Disallowed .py files in algorithms/: {py_in_algos}")
        self.assertEqual(py_in_subs, [], f"Disallowed .py files in submissions/: {py_in_subs}")

    def test_discovery_matches_expected_20_algorithms_and_engine_sources(self) -> None:
        discovered = bench.discover_algorithms(ARENA_ROOT)
        algo_map = {entry["algo"]: entry for entry in discovered}
        self.assertGreaterEqual(len(algo_map), len(EXPECTED_ALGORITHMS))
        engine_tree_present = (REPO_ROOT / "engine").is_dir()

        for algo_path, expected_priority in EXPECTED_ALGORITHMS:
            with self.subTest(algo=algo_path):
                self.assertIn(algo_path, algo_map)
                self.assertEqual(algo_map[algo_path]["spec"]["priority"], expected_priority)

        for algo_path, entry in algo_map.items():
            with self.subTest(algo=algo_path):
                spec = entry["spec"]
                self.assertIn(spec["priority"], ("sm121_priority", "general"))
                if engine_tree_present:
                    for rel in spec.get("engine_sources", []):
                        self.assertTrue((REPO_ROOT / rel).exists(), f"{algo_path}: missing {rel}")
                self.assertIn("cpu", spec["target_backends"])
                for b in spec["target_backends"]:
                    champ_file = bench.BACKEND_CHAMPION_FILE[b]
                    self.assertTrue(
                        (entry["dir"] / "backends" / b / champ_file).exists(),
                        f"Missing {b}/{champ_file} in {algo_path}",
                    )

    def test_zero_internal_identifiers_in_arena(self) -> None:
        scan_roots = [
            ARENA_ROOT / "algorithms",
            ARENA_ROOT / "scripts",
            ARENA_ROOT / "src",
            ARENA_ROOT / "README.md",
            ARENA_ROOT / "ADD_ALGORITHM.md",
            ARENA_ROOT / "submissions",
        ]
        hits: list[str] = []
        for root in scan_roots:
            files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
            for f in files:
                if f.suffix in (".pyc", ".ico", ".png"):
                    continue
                txt = f.read_text(encoding="utf-8", errors="ignore")
                m = FORBIDDEN_INTERNAL_TOKENS.search(txt)
                if m:
                    hits.append(f"{f.relative_to(ARENA_ROOT)}: '{m.group(0)}'")
        self.assertEqual(hits, [], f"Forbidden internal identifiers found: {hits}")


class TestAllTwentyCpuChampions(unittest.TestCase):
    def test_all_20_cpu_champions_compile_and_pass_head_to_head(self) -> None:
        if not (shutil.which("gcc") or shutil.which("clang")):
            self.skipTest("No C compiler installed")
        expected_priorities = dict(EXPECTED_ALGORITHMS)
        for entry in bench.discover_algorithms(ARENA_ROOT):
            algo_path = entry["algo"]
            with self.subTest(algo=algo_path):
                c_champ = entry["dir"] / "backends" / "cpu" / "champion.c"
                res = bench.run_benchmark(
                    algo_id=algo_path,
                    submission_path=c_champ,
                    backend="cpu",
                    hardware="Zen5",
                    arena_root=ARENA_ROOT,
                    warmup=1,
                    iters=3,
                )
                self.assertTrue(res["passed"], f"{algo_path} champion.c failed: {res['reason']}")
                self.assertEqual(res["exec_mode"], "c_native_head_to_head")
                if algo_path in expected_priorities:
                    self.assertEqual(res["priority"], expected_priorities[algo_path])
                self.assertLessEqual(res["max_abs_err"], res["tolerances"]["max_abs_err"])
                self.assertLessEqual(res["rel_l2"], res["tolerances"]["rel_l2"])


class TestMxs2ScalePackRoundtrip(unittest.TestCase):
    """Deterministic lossless encode/decode roundtrip and boundary exponents for
    quantization/mxs2_scale_pack oracle semantics.

    The fixed-stride 10-byte record is lossless by construction: a compressible tile
    (span <= 3, equal pairs, base != 0xFF) restores every exponent as base + delta_j,
    and the raw escape copies the tile byte-for-byte. The fused pack+unpack pass must
    therefore reproduce the UE8M0 expansion of every input byte bit-exactly, including
    the reserved exponents 0x00 (2^-127) and 0xFF (0.0f) and the span-3 compressible
    limit.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise unittest.SkipTest("No C compiler installed")
        cls._tmp = tempfile.TemporaryDirectory()
        src = ARENA_ROOT / "algorithms" / "quantization" / "mxs2_scale_pack" / "backends" / "cpu" / "champion.c"
        so = Path(cls._tmp.name) / "mxs2_ref.so"
        env = os.environ.copy()
        env["CCACHE_DISABLE"] = "1"
        proc = subprocess.run(
            [cc, "-O2", "-fPIC", "-shared", str(src), "-lm", "-o", str(so)],
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            raise AssertionError(f"mxs2_scale_pack champion.c failed to build: {proc.stderr[-400:]}")
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        lib = ctypes.CDLL(str(so))
        lib.mxs2_scale_pack_run.argtypes = [ctypes.c_int, u8p, f32p]
        lib.mxs2_scale_pack_run.restype = None
        lib.mxs2_pack_tile.argtypes = [u8p, u8p]
        lib.mxs2_pack_tile.restype = ctypes.c_int
        lib.mxs2_unpack_tile.argtypes = [u8p, f32p]
        lib.mxs2_unpack_tile.restype = None
        cls.lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    BOUNDARY_TILES = [
        [120] * 8,                                  # span 0, trivially compressible
        [128, 128, 129, 129, 130, 130, 131, 131],   # span 3: 2-bit delta-field limit
        [120, 120, 121, 121, 122, 122, 123, 124],   # span 4: raw escape
        [128, 129, 128, 128, 128, 128, 128, 128],   # unequal pair: raw escape
        [0, 0, 1, 1, 2, 2, 3, 3],                   # exponent-0 boundary inside a compressible tile
        [252, 252, 253, 253, 254, 254, 255, 255],   # exponent-255 -> 0.0f inside a compressible tile
        [255] * 8,                                  # base == 0xFF: escape by reserved byte
        [254] * 8,                                  # max finite scale 2**127
        [0] * 8,                                    # all 2**-127 subnormal scales
    ]

    @staticmethod
    def _ue8m0_bits(e: int) -> int:
        if e == 0:
            return 0x00400000  # 2**-127, smallest subnormal
        if e >= 255:
            return 0x00000000  # reserved escape exponent -> +0.0f
        return e << 23

    @staticmethod
    def _float_bits(x: float) -> int:
        return struct.unpack("<I", struct.pack("<f", x))[0]

    @staticmethod
    def _u8(tile: list[int]):
        return (ctypes.c_uint8 * len(tile))(*tile)

    def _fused(self, tiles: list[list[int]]) -> list[float]:
        flat = [b for tile in tiles for b in tile]
        out_arr = (ctypes.c_float * len(flat))()
        self.lib.mxs2_scale_pack_run(len(tiles), self._u8(flat), out_arr)
        return list(out_arr)

    def test_fused_roundtrip_is_bitwise_lossless(self) -> None:
        rng = random.Random(4319)
        stream = self.BOUNDARY_TILES + [[rng.randrange(256) for _ in range(8)] for _ in range(4096)]
        got = [self._float_bits(v) for v in self._fused(stream)]
        want = [self._ue8m0_bits(e) for tile in stream for e in tile]
        self.assertEqual(got, want, "fused pack+unpack must reproduce every exponent bit-exactly")

    def test_boundary_exponent_values(self) -> None:
        out = self._fused([[0] * 8, [255] * 8, [254] * 8])
        self.assertEqual(self._float_bits(out[0]), 0x00400000, "exponent 0 must dequantize to 2**-127")
        self.assertEqual(out[0], 2.0**-127)
        self.assertEqual(out[8:16], [0.0] * 8, "exponent 255 must dequantize to +0.0, never +inf")
        self.assertEqual(self._float_bits(out[16]), 0x7F000000, "exponent 254 is the max finite scale 2**127")

    def test_record_paths_and_record_level_losslessness(self) -> None:
        rec = (ctypes.c_uint8 * 10)()
        pack = self.lib.mxs2_pack_tile
        # Compressible header: base plus four 2-bit pair deltas (0, 1, 2, 3).
        self.assertEqual(pack(self._u8([128, 128, 129, 129, 130, 130, 131, 131]), rec), 1)
        self.assertEqual(rec[0], 128)
        self.assertEqual(rec[1], (0 << 0) | (1 << 2) | (2 << 4) | (3 << 6))
        # Span 4, an unequal pair, and a 0xFF base each take the raw escape.
        self.assertEqual(pack(self._u8([120, 120, 121, 121, 122, 122, 123, 124]), rec), 0)
        self.assertEqual(rec[0], 0xFF)
        self.assertEqual(list(rec[2:10]), [120, 120, 121, 121, 122, 122, 123, 124])
        self.assertEqual(pack(self._u8([128, 129, 128, 128, 128, 128, 128, 128]), rec), 0)
        self.assertEqual(pack(self._u8([255] * 8), rec), 0)
        self.assertEqual(rec[0], 0xFF)
        # Unpacking any tile's record reproduces the original exponents as power-of-two floats.
        for tile in self.BOUNDARY_TILES:
            pack(self._u8(tile), rec)
            unpacked = (ctypes.c_float * 8)()
            self.lib.mxs2_unpack_tile(rec, unpacked)
            with self.subTest(tile=tile):
                self.assertEqual(
                    [self._float_bits(v) for v in unpacked],
                    [self._ue8m0_bits(e) for e in tile],
                    "encode/decode must be lossless at the record level",
                )


class TestCatsMaskedFoldSemantics(unittest.TestCase):
    """Deterministic closed-gate mask and static-mean bias fold semantics of the
    moe/cats_masked_fold ABI (hand-built inputs; the CUDA challenger must match)."""

    HIDDEN = 8
    INTER = 8
    N_EXPERTS = 4
    X_FILL = 0.25
    GATE_THR = 1.5
    SILU_2 = 2.0 / (1.0 + math.exp(-2.0))
    OPEN_CONTRIB = 8 * SILU_2 * 1.0 * 0.5  # one open slot: sum_j h_j * s_down

    @classmethod
    def setUpClass(cls) -> None:
        if not (shutil.which("gcc") or shutil.which("clang")):
            raise unittest.SkipTest("No C compiler installed")
        cls.algo_dir = ARENA_ROOT / "algorithms" / "moe" / "cats_masked_fold"
        cls.spec = json.loads((cls.algo_dir / "spec.json").read_text(encoding="utf-8"))
        cls._tmp = tempfile.TemporaryDirectory()
        prepare, run_c = bench.compile_c_runner(
            "cats_masked_fold",
            cls.spec,
            cls.algo_dir / "backends" / "cpu" / "champion.c",
            Path(cls._tmp.name),
            tag="cats_semantics",
        )
        cls.prepare = staticmethod(prepare)
        cls.run_c = staticmethod(run_c)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @staticmethod
    def build_inputs(gate_thr: float, route: list[int]) -> dict:
        inter, hidden, n_e = TestCatsMaskedFoldSemantics.INTER, TestCatsMaskedFoldSemantics.HIDDEN, TestCatsMaskedFoldSemantics.N_EXPERTS
        # Expert 0 is the closed expert (gate response 0.2), expert 1 the open one
        # (gate response 2.0 > gate_thr); experts 2/3 are never routed to.
        w_gate = [1] * (inter * hidden) + [10] * (inter * hidden) + [3] * (2 * inter * hidden)
        s_gate = [0.1] * (2 * inter) + [0.25, -0.5] * inter
        w_up = [0] * (inter * hidden) + [1] * (inter * hidden) + [7] * (2 * inter * hidden)
        s_up = [0.5] * (n_e * inter)
        w_down = [0] * (hidden * inter) + [1] * (hidden * inter) + [5] * (2 * hidden * inter)
        s_down = [0.5] * (n_e * hidden)
        static_bias = (
            [0.125 * (i + 1) for i in range(hidden)]
            + [-0.5 * (i + 1) for i in range(hidden)]
            + [9.0] * (2 * hidden)
        )
        return {
            "tokens": 1,
            "hidden": hidden,
            "inter": inter,
            "n_experts": n_e,
            "top_k": len(route),
            "gate_thr": gate_thr,
            "x": [TestCatsMaskedFoldSemantics.X_FILL] * hidden,
            "w_gate": w_gate,
            "s_gate": s_gate,
            "w_up": w_up,
            "s_up": s_up,
            "w_down": w_down,
            "s_down": s_down,
            "static_bias": static_bias,
            "route": route,
        }

    def run_cpu(self, inputs: dict) -> list[float]:
        return list(self.run_c(self.prepare(inputs)))

    def test_open_slot_runs_swiglu_and_closed_slot_folds_static_bias(self) -> None:
        out = self.run_cpu(self.build_inputs(self.GATE_THR, [0, 1]))
        self.assertEqual(len(out), self.HIDDEN)
        for h in range(self.HIDDEN):
            expected = 0.125 * (h + 1) + self.OPEN_CONTRIB
            self.assertAlmostEqual(out[h], expected, delta=1e-5, msg=f"slot fold at h={h}")

    def test_mask_sparsity_all_slots_closed_folds_bias_only(self) -> None:
        out = self.run_cpu(self.build_inputs(100.0, [0, 1]))
        for h in range(self.HIDDEN):
            expected = 0.125 * (h + 1) - 0.5 * (h + 1)
            self.assertAlmostEqual(out[h], expected, delta=1e-6, msg=f"closed fold at h={h}")

    def test_closed_bias_folds_per_slot_including_duplicate_experts(self) -> None:
        out = self.run_cpu(self.build_inputs(100.0, [0, 0]))
        for h in range(self.HIDDEN):
            self.assertAlmostEqual(out[h], 2 * 0.125 * (h + 1), delta=1e-6)

    def test_open_slots_accumulate_without_bias_leak(self) -> None:
        out = self.run_cpu(self.build_inputs(-100.0, [1, 1]))
        for h in range(self.HIDDEN):
            self.assertAlmostEqual(out[h], 2 * self.OPEN_CONTRIB, delta=1e-5)


class TestBenchRunnerHeadToHead(unittest.TestCase):
    def test_rejects_python_and_non_kernel_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            py_sub = Path(tmp) / "submission.py"
            py_sub.write_text("def run(inputs):\n    return []\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                bench.run_benchmark(
                    algo_id="gemm/nvfp4_gemv",
                    submission_path=py_sub,
                    backend="cpu",
                    arena_root=ARENA_ROOT,
                )
            self.assertIn("Rejected non-kernel-language submission", str(ctx.exception))

    def test_synthetic_faster_c_challenger_beats_champion(self) -> None:
        if not (shutil.which("gcc") or shutil.which("clang")):
            self.skipTest("No C compiler installed")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            algo_dir = new_algorithm.scaffold_algorithm(
                category="quantization",
                algo_id="fast_scale",
                title="Fast Vector Scale",
                priority="sm121_priority",
                backends=["cuda_sm121"],
                arena_root=tmp_root,
            )
            # Slow down the baseline champion with redundant volatile math loop
            slow_champ = algo_dir / "backends" / "cpu" / "champion.c"
            slow_champ.write_text(
                "void fast_scale_run(int batch, int N, const float* x, float* out) {\n"
                "    const int total = batch * N;\n"
                "    for (int i = 0; i < total; ++i) {\n"
                "        volatile float acc = x[i];\n"
                "        for (int r = 0; r < 64; ++r) { acc = acc + 0.0f; }\n"
                "        out[i] = acc;\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            fast_challenger = Path(tmp) / "fast_challenger.c"
            fast_challenger.write_text(
                "void fast_scale_run(int batch, int N, const float* x, float* out) {\n"
                "    const int total = batch * N;\n"
                "    for (int i = 0; i < total; ++i) out[i] = x[i];\n"
                "}\n",
                encoding="utf-8",
            )
            res = bench.run_benchmark(
                algo_id="quantization/fast_scale",
                submission_path=fast_challenger,
                backend="cpu",
                hardware="Zen5",
                arena_root=tmp_root,
                warmup=2,
                iters=9,
            )
            self.assertTrue(res["passed"])
            self.assertTrue(res["beats_champion"], f"Expected faster challenger to beat champion: {res}")
            self.assertEqual(res["verdict"], "NEW_CHAMPION")
            self.assertGreater(res["speedup_vs_champion_x"], 1.0)
            self.assertIn("% faster", res["champion_gain_label"])

    def test_rejects_out_of_tolerance_and_nan_c_challenger(self) -> None:
        if not (shutil.which("gcc") or shutil.which("clang")):
            self.skipTest("No C compiler installed")
        with tempfile.TemporaryDirectory() as tmp:
            bad_tol = Path(tmp) / "bad_tol.c"
            bad_tol.write_text(
                "#include <stdint.h>\n"
                "void nvfp4_gemv_run(int N, int K, int gs, const float* x, const uint8_t* w, const float* s, float* out) {\n"
                "    (void)K; (void)gs; (void)x; (void)w; (void)s;\n"
                "    for (int i = 0; i < N; ++i) out[i] = 999.0f;\n"
                "}\n",
                encoding="utf-8",
            )
            res_tol = bench.run_benchmark(
                algo_id="gemm/nvfp4_gemv",
                submission_path=bad_tol,
                backend="cpu",
                arena_root=ARENA_ROOT,
                warmup=1,
                iters=2,
            )
            self.assertFalse(res_tol["passed"])
            self.assertEqual(res_tol["verdict"], "REJECTED")

            bad_nan = Path(tmp) / "bad_nan.c"
            bad_nan.write_text(
                "#include <math.h>\n#include <stdint.h>\n"
                "void nvfp4_gemv_run(int N, int K, int gs, const float* x, const uint8_t* w, const float* s, float* out) {\n"
                "    (void)K; (void)gs; (void)x; (void)w; (void)s;\n"
                "    for (int i = 0; i < N; ++i) out[i] = NAN;\n"
                "}\n",
                encoding="utf-8",
            )
            res_nan = bench.run_benchmark(
                algo_id="nvfp4_gemv",
                submission_path=bad_nan,
                backend="cpu",
                arena_root=ARENA_ROOT,
                warmup=1,
                iters=2,
            )
            self.assertFalse(res_nan["passed"])
            self.assertEqual(res_nan["verdict"], "REJECTED")
            self.assertIn("Non-finite", res_nan["reason"])


class TestScaffolder(unittest.TestCase):
    def test_new_algorithm_scaffolder_generates_kernel_languages_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            algo_dir = new_algorithm.scaffold_algorithm(
                category="attention",
                algo_id="zen_qsa",
                title="Zen QSA Attention",
                priority="sm121_priority",
                backends=["cuda_sm121", "rocm"],
                arena_root=tmp_root,
            )
            self.assertTrue((algo_dir / "spec.json").exists())
            self.assertTrue((algo_dir / "backends" / "cpu" / "champion.c").exists())
            self.assertTrue((algo_dir / "backends" / "cuda_sm121" / "champion.cu").exists())
            self.assertTrue((algo_dir / "backends" / "rocm" / "champion.hip").exists())
            self.assertEqual(list(algo_dir.rglob("*.py")), [], "Scaffolder must create zero .py files")

            if shutil.which("gcc") or shutil.which("clang"):
                res_c = bench.run_benchmark(
                    algo_id="attention/zen_qsa",
                    submission_path=algo_dir / "backends" / "cpu" / "champion.c",
                    backend="cpu",
                    arena_root=tmp_root,
                    warmup=1,
                    iters=2,
                )
                self.assertTrue(res_c["passed"])
                self.assertEqual(res_c["priority"], "sm121_priority")


class TestCiBot(unittest.TestCase):
    def test_pr_comment_and_leaderboard_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            subs_copy = tmp_dir / "submissions.json"
            hist_copy = tmp_dir / "history.json"
            subs_copy.write_text(
                (ARENA_ROOT / "src" / "data" / "submissions.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            hist_copy.write_text(
                (ARENA_ROOT / "src" / "data" / "history.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            orig_subs = json.loads(subs_copy.read_text(encoding="utf-8"))
            orig_hist = json.loads(hist_copy.read_text(encoding="utf-8"))

            mock_champion = {
                "algo": "gemm/nvfp4_gemv",
                "challenge": "nvfp4_gemv",
                "category": "gemm",
                "priority": "sm121_priority",
                "backend": "cuda_sm121",
                "hardware": "SM121",
                "exec_mode": "cuda_sm121_native_compiled",
                "passed": True,
                "verdict": "NEW_CHAMPION",
                "reason": "ok",
                "max_abs_err": 0.004,
                "rel_l2": 0.001,
                "projected_latency_us": 45.0,
                "throughput": "650 GB/s",
                "speedup_x": 1.45,
                "gain_label": "+45.0% faster",
                "speedup_vs_champion_x": 1.45,
                "champion_gain_label": "+45.0% faster",
            }
            mock_rejected = {
                "algo": "norms/rmsnorm_rope",
                "challenge": "rmsnorm_rope",
                "category": "norms",
                "priority": "sm121_priority",
                "backend": "cpu",
                "hardware": "Zen5",
                "passed": False,
                "verdict": "REJECTED",
                "reason": "Tolerance exceeded",
                "max_abs_err": 0.5,
                "rel_l2": 0.2,
            }

            md = ci_bot.format_pr_comment([mock_champion, mock_rejected], pr_number=201, contributor="@tester")
            self.assertIn("PR #201", md)
            self.assertIn("gemm/nvfp4_gemv", md)
            self.assertIn("SM121 PRIORITY", md)
            self.assertIn("PASS - NEW CHAMPION", md)
            self.assertIn("+45.0% faster", md)
            self.assertIn("REJECTED - VERIFICATION FAILED", md)

            summary = ci_bot.apply_leaderboard_update(
                results=[mock_champion, mock_rejected],
                submissions_path=subs_copy,
                history_path=hist_copy,
                contributor="@tester",
                pr_number=201,
                date_str="2026-12-13",
            )
            self.assertEqual(summary["added_submissions"], 1)
            self.assertEqual(summary["added_history"], 1)

            updated_subs = json.loads(subs_copy.read_text(encoding="utf-8"))
            updated_hist = json.loads(hist_copy.read_text(encoding="utf-8"))
            self.assertEqual(len(updated_subs), len(orig_subs) + 1)
            self.assertEqual(len(updated_hist), len(orig_hist) + 1)

            nvfp4_sm121 = [
                s for s in updated_subs if s["challenge"] == "nvfp4_gemv" and s["backend"] == "cuda_sm121"
            ]
            champs = [s for s in nvfp4_sm121 if s["is_champion"]]
            self.assertEqual(len(champs), 1)
            self.assertEqual(champs[0]["contributor"], "@tester")
            self.assertEqual(champs[0]["owner"], "tester")
            self.assertNotIn("model", champs[0])

            astra_md = ci_bot.format_pr_comment(
                [mock_champion],
                pr_number=202,
                contributor="@Olyno",
                owner="Olyno",
                model="Astra 6.3",
            )
            self.assertIn("Owner: **@Olyno**", astra_md)
            self.assertIn("Model: **Astra 6.3**", astra_md)

            astra_summary = ci_bot.apply_leaderboard_update(
                results=[mock_champion],
                submissions_path=subs_copy,
                history_path=hist_copy,
                contributor="Olyno",
                owner="Olyno",
                model="Astra 6.3",
                pr_number=202,
                date_str="2026-12-16",
            )
            self.assertEqual(astra_summary["added_submissions"], 1)
            updated_subs2 = json.loads(subs_copy.read_text(encoding="utf-8"))
            updated_hist2 = json.loads(hist_copy.read_text(encoding="utf-8"))
            self.assertEqual(updated_subs2[-1]["owner"], "Olyno")
            self.assertEqual(updated_subs2[-1]["model"], "Astra 6.3")
            self.assertEqual(updated_hist2[-1]["owner"], "Olyno")
            self.assertEqual(updated_hist2[-1]["model"], "Astra 6.3")

            for base_row in orig_subs:
                self.assertEqual(base_row.get("owner"), "Olyno")
                if base_row.get("model") is not None:
                    self.assertIn(base_row.get("model"), ("Neon", "Astra 6.3"))


class TestCudaRunnerAndSpillPolicy(unittest.TestCase):
    def test_cuda_runner_generation_and_bench_params_for_all_20_algos(self) -> None:
        discovered = bench.discover_algorithms(ARENA_ROOT)
        self.assertGreaterEqual(len(discovered), len(EXPECTED_ALGORITHMS))

        stub_hdr = (
            "#pragma once\n#include <stddef.h>\n"
            "typedef int cudaError_t;\n"
            "typedef struct CUstream_st* cudaStream_t;\n"
            "typedef struct CUevent_st* cudaEvent_t;\n"
            "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
            "extern dim3 gridDim, blockDim;\n"
            "struct uint3 { unsigned x,y,z; };\n"
            "extern uint3 blockIdx, threadIdx;\n"
            "#define __global__\n#define __device__\n#define __forceinline__ inline\n"
            "enum { cudaSuccess = 0, cudaErrorNoDevice = 100, cudaErrorInsufficientDriver = 35, "
            "cudaErrorStubLibrary = 34, cudaErrorMemoryAllocation = 2, cudaErrorInvalidValue = 1 };\n"
            "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };\n"
            'inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }\n'
            "inline cudaError_t cudaGetDeviceCount(int* c) { *c = 1; return 0; }\n"
            "inline cudaError_t cudaStreamCreate(cudaStream_t*) { return 0; }\n"
            "inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }\n"
            "inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }\n"
            "inline cudaError_t cudaEventCreate(cudaEvent_t*) { return 0; }\n"
            "inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }\n"
            "inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }\n"
            "inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }\n"
            "inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 1.0f; return 0; }\n"
            "inline cudaError_t cudaMalloc(void**, size_t) { return 0; }\n"
            "inline cudaError_t cudaMallocAsync(void**, size_t, cudaStream_t) { return 0; }\n"
            "inline cudaError_t cudaFree(void*) { return 0; }\n"
            "inline cudaError_t cudaFreeAsync(void*, cudaStream_t) { return 0; }\n"
            "inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }\n"
            "inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }\n"
            "inline cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return 0; }\n"
            "inline cudaError_t cudaPeekAtLastError() { return 0; }\n"
            "inline cudaError_t cudaGetLastError() { return 0; }\n"
        )
        gxx = shutil.which("g++")
        with tempfile.TemporaryDirectory() as tmp:
            tdp = Path(tmp)
            (tdp / "cuda_runtime.h").write_text(stub_hdr, encoding="utf-8")
            for entry in discovered:
                spec = entry["spec"]
                algo_dir = entry["dir"]
                primary_backend = "cuda_sm121" if "cuda_sm121" in spec["target_backends"] else "cuda"
                champ_cu = algo_dir / "backends" / primary_backend / "champion.cu"
                with self.subTest(algo=entry["algo"], backend=primary_backend):
                    self.assertTrue(champ_cu.exists())
                    sym = bench.resolve_cuda_launch_symbol(champ_cu, spec, entry["id"])
                    self.assertIsNotNone(sym)
                    assert sym is not None
                    src = bench.generate_cuda_runner_source(entry["id"], spec, sym)
                    self.assertIn("arena_run_verify", src)
                    self.assertIn("arena_run_bench", src)
                    self.assertIn("cudaEventElapsedTime", src)
                    self.assertIn(sym, src)

                    bench_shape = bench.resolve_bench_shape(spec)
                    scalars, counts, mods = bench._build_bench_shape_params(spec, bench_shape)
                    self.assertTrue(counts)
                    self.assertEqual(len(counts), len(mods))
                    self.assertGreater(len(scalars), 0)

                    if gxx:
                        host_src = re.sub(r"<<<[^>]+>>>", "", src)
                        cpp_path = tdp / f"{entry['id']}_{primary_backend}.cpp"
                        cpp_path.write_text(host_src, encoding="utf-8")
                        env = os.environ.copy()
                        env["CCACHE_DISABLE"] = "1"
                        proc = subprocess.run(
                            [gxx, "-std=c++17", "-fsyntax-only", "-I", str(tdp), str(cpp_path)],
                            capture_output=True,
                            text=True,
                            env=env,
                        )
                        self.assertEqual(proc.returncode, 0, f"C++ syntax check failed for {entry['algo']}:\n{proc.stderr}")

    def test_cuda_toolchain_unavailable_and_strict_ptx_spill_and_verdicts(self) -> None:
        sub_cu = (
            ARENA_ROOT
            / "submissions"
            / "attention"
            / "qsa_prefill_fa2"
            / "cuda_sm121"
            / "paired_fa2"
            / "challenger.cu"
        )
        orig_which = shutil.which

        def no_nvcc(cmd: str) -> str | None:
            return None if cmd == "nvcc" else orig_which(cmd)

        with mock.patch("bench.shutil.which", side_effect=no_nvcc):
            res_unavail = bench.run_benchmark(
                algo_id="attention/qsa_prefill_fa2",
                submission_path=sub_cu,
                backend="cuda_sm121",
                arena_root=ARENA_ROOT,
                warmup=1,
                iters=2,
            )
            self.assertFalse(res_unavail["passed"])
            self.assertEqual(res_unavail["verdict"], "TOOLCHAIN_UNAVAILABLE")

        real_run = subprocess.run

        def fake_nvcc_with_spill(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if isinstance(cmd, list) and cmd and "nvcc" in cmd[0]:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="",
                    stderr="ptxas info : Used 128 registers, 32 bytes spill stores, 32 bytes spill loads",
                )
            return real_run(cmd, **kwargs)  # type: ignore[arg-type]

        def fake_which_nvcc(cmd: str) -> str | None:
            return "/usr/bin/nvcc" if cmd == "nvcc" else orig_which(cmd)

        with mock.patch("bench.shutil.which", side_effect=fake_which_nvcc), mock.patch.dict(
            os.environ, {"NIE_STRICT_PTX": "1"}
        ):
            with mock.patch("bench.subprocess.run", side_effect=fake_nvcc_with_spill):
                res_spill = bench.run_benchmark(
                    algo_id="attention/qsa_prefill_fa2",
                    submission_path=sub_cu,
                    backend="cuda_sm121",
                    arena_root=ARENA_ROOT,
                    warmup=1,
                    iters=2,
                )
                self.assertFalse(res_spill["passed"])
                self.assertEqual(res_spill["verdict"], "REJECTED")
                self.assertIn("NIE_STRICT_PTX=1", res_spill["reason"])

            # Verify champion spill is also enforced under NIE_STRICT_PTX=1
            call_count = {"n": 0}

            def fake_nvcc_champ_spill(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if isinstance(cmd, list) and cmd and "nvcc" in cmd[0]:
                    call_count["n"] += 1
                    # First nvcc compile (cand_kernel) passes cleanly, runner compiles, champ_kernel spills
                    if "champ_gpu_kernel.o" in " ".join(cmd):
                        return subprocess.CompletedProcess(
                            args=cmd,
                            returncode=0,
                            stdout="",
                            stderr="ptxas info : 16 bytes spill stores, 16 bytes spill loads",
                        )
                    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="ptxas info : 0 bytes spill stores")
                return real_run(cmd, **kwargs)  # type: ignore[arg-type]

            with mock.patch("bench.subprocess.run", side_effect=fake_nvcc_champ_spill):
                res_champ_spill = bench.run_benchmark(
                    algo_id="attention/qsa_prefill_fa2",
                    submission_path=sub_cu,
                    backend="cuda_sm121",
                    arena_root=ARENA_ROOT,
                    warmup=1,
                    iters=2,
                )
                self.assertFalse(res_champ_spill["passed"])
                self.assertEqual(res_champ_spill["verdict"], "REJECTED")
                self.assertIn("Champion check failed", res_champ_spill["reason"])
                self.assertIn("NIE_STRICT_PTX=1", res_champ_spill["reason"])

        # Verify real GPU timing & throughput & NEW_CHAMPION (>= 1.001x zero-con free-gain) logic
        spec = json.loads((ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "spec.json").read_text())
        oracle_inputs = bench.generate_inputs_from_spec(spec)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            prep, run_c = bench.compile_c_runner(
                "wht_hadamard",
                spec,
                ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cpu" / "champion.c",
                tdp,
                tag="ref",
            )
            exact_out = [float(v) for v in run_c(prep(oracle_inputs))]

        def fake_compile_runner(
            algo_id: str, spec_arg: dict, backend: str, kernel_path: Path, tmp_dir: Path, tag: str
        ) -> dict:
            return {
                "compiled": True,
                "compiler": "nvcc",
                "spills_bytes": 0,
                "launch_symbol": "wht_hadamard_cuda_launch",
                "so_path": str(tmp_dir / f"{tag}.so"),
                "reason": "ok",
            }

        def make_exec(champ_us: float, cand_us: float):
            def _exec(
                so_path: Path, spec_arg: dict, verify_inputs: dict, bench_shape: dict, warmup: int, iters: int, verify_shape: dict | None = None
            ) -> dict:
                is_champ = so_path.name.startswith("champ")
                return {
                    "device_available": True,
                    "ok": True,
                    "out": exact_out,
                    "verify_gpu_us": 10.0,
                    "bench_gpu_us": champ_us if is_champ else cand_us,
                    "bench_shape_used": bench_shape,
                }
            return _exec

        _real_cdll = ctypes.CDLL

        def _fake_parity_lib(so_path: str = "", *args: Any, **kw: Any) -> Any:
            # Runner double for the dispatch-parity boundary only: rc 0 with the
            # zero-filled output buffer the harness hands in (deterministic, bitwise-equal
            # per replay). Real shared objects (the C oracle) load untouched.
            p = str(so_path)
            if not p.endswith("_gpu.so"):
                return _real_cdll(p, *args, **kw)

            class _ParityFn:
                def __init__(self) -> None:
                    self.argtypes: list = []
                    self.restype = None

                def __call__(self, *args2: Any) -> int:
                    return 0

            lib = type("_FakeParityLib", (), {})()
            lib.arena_run_parity = _ParityFn()
            return lib

        with tempfile.TemporaryDirectory() as td:
            wht_sub = Path(td) / "cand.cu"
            wht_sub.write_text(
                (ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cuda_sm121" / "champion.cu").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            with mock.patch("bench.shutil.which", side_effect=fake_which_nvcc), mock.patch(
                "bench.compile_cuda_shared_runner", side_effect=fake_compile_runner
            ), mock.patch("bench.execute_cuda_runner", side_effect=make_exec(20.0, 10.0)), mock.patch(
                "bench.ctypes.CDLL", side_effect=_fake_parity_lib
            ):
                res_win = bench.run_benchmark(
                    algo_id="quantization/wht_hadamard",
                    submission_path=wht_sub,
                    backend="cuda_sm121",
                    arena_root=ARENA_ROOT,
                    warmup=1,
                    iters=3,
                )
                self.assertTrue(res_win["passed"])
                self.assertTrue(res_win["beats_champion"])
                self.assertEqual(res_win["verdict"], "NEW_CHAMPION")
                self.assertEqual(res_win["exec_mode"], "cuda_sm121_gpu_head_to_head")
                self.assertEqual(res_win["champ_gpu_us"], 20.0)
                self.assertEqual(res_win["cand_gpu_us"], 10.0)
                self.assertEqual(res_win["speedup_vs_champion_x"], 2.0)
                expected_gbps = round((spec["bytes_moved_target"] / (10.0 * 1e-6)) / 1e9, 1)
                self.assertEqual(res_win["throughput"], f"{expected_gbps} GB/s")

            # Verify zero-con +0.7% gain (4.608 -> 4.576 us) promotes as NEW_CHAMPION (>= 1.001x)
            with mock.patch("bench.shutil.which", side_effect=fake_which_nvcc), mock.patch(
                "bench.compile_cuda_shared_runner", side_effect=fake_compile_runner
            ), mock.patch("bench.execute_cuda_runner", side_effect=make_exec(4.608, 4.576)), mock.patch(
                "bench.ctypes.CDLL", side_effect=_fake_parity_lib
            ):
                res_free_gain = bench.run_benchmark(
                    algo_id="quantization/wht_hadamard",
                    submission_path=wht_sub,
                    backend="cuda_sm121",
                    arena_root=ARENA_ROOT,
                    warmup=1,
                    iters=3,
                )
                self.assertTrue(res_free_gain["passed"])
                self.assertTrue(res_free_gain["beats_champion"])
                self.assertEqual(res_free_gain["verdict"], "NEW_CHAMPION")

            # Verify within-noise +0.05% (10.005 -> 10.000 us) stays VERIFIED
            with mock.patch("bench.shutil.which", side_effect=fake_which_nvcc), mock.patch(
                "bench.compile_cuda_shared_runner", side_effect=fake_compile_runner
            ), mock.patch("bench.execute_cuda_runner", side_effect=make_exec(10.005, 10.000)), mock.patch(
                "bench.ctypes.CDLL", side_effect=_fake_parity_lib
            ):
                res_noise = bench.run_benchmark(
                    algo_id="quantization/wht_hadamard",
                    submission_path=wht_sub,
                    backend="cuda_sm121",
                    arena_root=ARENA_ROOT,
                    warmup=1,
                    iters=3,
                )
                self.assertTrue(res_noise["passed"])
                self.assertFalse(res_noise["beats_champion"])
                self.assertEqual(res_noise["verdict"], "VERIFIED")

    def test_paired_fa2_challenger_avoids_register_spill_bounds(self) -> None:
        challenger_path = (
            ARENA_ROOT
            / "submissions"
            / "attention"
            / "qsa_prefill_fa2"
            / "cuda_sm121"
            / "paired_fa2"
            / "challenger.cu"
        )
        txt = challenger_path.read_text(encoding="utf-8")
        self.assertIn("__launch_bounds__(256, 1)\npaired_qsa_prefill_fa2_4h_kernel", txt)
        self.assertIn("unsigned q_reg[K_SLICES][4];", txt)
        self.assertIn("float qtmp[VPL];", txt)
        self.assertIn("float o_acc[T_TILES][4];", txt)


class TestBenchCacheAndBatchMode(unittest.TestCase):
    def test_c_oracle_cache_and_batch_mode(self) -> None:
        if not (shutil.which("gcc") or shutil.which("clang")):
            self.skipTest("No C compiler installed")
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            batch1 = bench.run_batch_benchmark(
                ["norms/rmsnorm_rope", "quantization/kv_quant_pack"],
                backend="cpu",
                warmup=1,
                iters=2,
                cache_dir=cache_dir,
                jobs=2,
            )
            self.assertTrue(batch1["all_passed"])
            self.assertEqual(batch1["count"], 2)
            self.assertTrue(list((cache_dir / "oracle").glob("*.f32.bin")))
            self.assertTrue(list((cache_dir / "cpu").glob("*.so")))

            batch2 = bench.run_batch_benchmark(
                ["norms/rmsnorm_rope", "quantization/kv_quant_pack"],
                backend="cpu",
                warmup=1,
                iters=2,
                cache_dir=cache_dir,
                jobs=2,
            )
            self.assertTrue(batch2["all_passed"])
            self.assertEqual(batch2["count"], 2)

    def test_cuda_cache_still_enforces_strict_ptx_spills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cuda_cache"
            sub_cu = (
                ARENA_ROOT
                / "algorithms"
                / "quantization"
                / "kv_quant_pack"
                / "backends"
                / "cuda_sm121"
                / "champion.cu"
            )
            spec = json.loads(
                (ARENA_ROOT / "algorithms" / "quantization" / "kv_quant_pack" / "spec.json").read_text()
            )
            fake_k = sub_cu.read_bytes()
            nvcc_ver = ""
            arch_flags = ["-arch=sm_121a"]
            import hashlib
            k_key = hashlib.sha256(
                f"{nvcc_ver}|cuda_sm121|{' '.join(arch_flags)}|.cu|".encode("utf-8") + fake_k
            ).hexdigest()[:24]
            (cache_dir / "cuda").mkdir(parents=True, exist_ok=True)
            (cache_dir / "cuda" / f"k_{k_key}.o").write_bytes(b"fake_obj")
            (cache_dir / "cuda" / f"k_{k_key}.meta.json").write_text(
                json.dumps({"spills_bytes": 16, "launch_symbol": "kv_quant_pack_cuda_launch"}),
                encoding="utf-8",
            )
            orig_which = shutil.which

            def fake_nvcc(cmd: str) -> str | None:
                return "/usr/bin/nvcc" if cmd == "nvcc" else orig_which(cmd)

            with mock.patch("bench.shutil.which", side_effect=fake_nvcc), mock.patch.dict(
                os.environ, {"NIE_STRICT_PTX": "1"}
            ), mock.patch("bench._get_tool_version", return_value=""):
                res = bench.compile_cuda_shared_runner(
                    "kv_quant_pack", spec, "cuda_sm121", sub_cu, Path(tmp), "t", cache_dir=cache_dir
                )
            self.assertFalse(res["compiled"])
            self.assertTrue(res.get("ptx_spill_rejected"))
            self.assertIn("NIE_STRICT_PTX=1", res["reason"])

    def test_remote_sync_uses_ssh_mux_and_targeted_files(self) -> None:
        sub_rel = "algorithms/norms/rmsnorm_rope/backends/cuda_sm121/champion.cu"
        fwd = ["--algo", "norms/rmsnorm_rope", "--backend", "cuda_sm121", "--submission", sub_rel]
        paths = bench._build_remote_sync_paths(fwd, ARENA_ROOT)
        self.assertIsNotNone(paths)
        assert paths is not None
        self.assertIn("scripts/bench.py", paths)
        self.assertIn(sub_rel, paths)
        self.assertIn("algorithms/norms/rmsnorm_rope/spec.json", paths)

        with tempfile.TemporaryDirectory() as tmp:
            stamp = Path(tmp) / "sync.ok"
            calls: list[tuple[list[str], str | None]] = []

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                calls.append((list(cmd), kwargs.get("input")))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("bench._remote_sync_stamp", return_value=stamp), mock.patch(
                "bench.subprocess.run", side_effect=fake_run
            ):
                rc1 = bench._run_remote_benchmark(
                    "testhost", fwd, remote_dir="~/arena", remote_lock="/tmp/t.lock"
                )
                rc2 = bench._run_remote_benchmark(
                    "testhost", fwd, remote_dir="~/arena", remote_lock="/tmp/t.lock"
                )
                stamp.write_text("fp:stale_digest\n", encoding="utf-8")
                rc3 = bench._run_remote_benchmark(
                    "testhost", fwd, remote_dir="~/arena", remote_lock="/tmp/t.lock"
                )
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertEqual(rc3, 0)
            self.assertTrue(stamp.is_file())
            self.assertTrue(stamp.read_text(encoding="utf-8").startswith("fp:"))
            # Run 1: full exclude rsync + ssh (2 calls);
            # Run 2: unchanged fingerprint skips rsync -> ssh only (1 call);
            # Run 3: changed fingerprint uses targeted --files-from=- rsync + ssh (2 calls).
            self.assertEqual(len(calls), 5)
            self.assertIn("--exclude", calls[0][0])
            self.assertIn("ControlMaster=auto", " ".join(calls[0][0]))
            self.assertIn("ControlMaster=auto", " ".join(calls[1][0]))
            self.assertEqual(calls[2][0][0], "ssh")
            self.assertIn("--files-from=-", calls[3][0])
            self.assertIsNotNone(calls[3][1])
            self.assertIn(sub_rel, calls[3][1] or "")
            self.assertEqual(calls[4][0][0], "ssh")

    def test_cuda_compile_runs_kernel_and_runner_concurrently(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cuda_cache"
            sub_cu = (
                ARENA_ROOT
                / "algorithms"
                / "quantization"
                / "kv_quant_pack"
                / "backends"
                / "cuda_sm121"
                / "champion.cu"
            )
            spec = json.loads(
                (ARENA_ROOT / "algorithms" / "quantization" / "kv_quant_pack" / "spec.json").read_text()
            )
            orig_which = shutil.which
            recorded: list[list[str]] = []

            def fake_nvcc(cmd: str) -> str | None:
                return "/usr/bin/nvcc" if cmd == "nvcc" else orig_which(cmd)

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                recorded.append(list(cmd))
                if "-o" in cmd:
                    out_path = Path(cmd[cmd.index("-o") + 1])
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(b"obj")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("bench.shutil.which", side_effect=fake_nvcc), mock.patch(
                "bench._get_tool_version", return_value="13.5"
            ), mock.patch("bench.subprocess.run", side_effect=fake_run):
                res = bench.compile_cuda_shared_runner(
                    "kv_quant_pack", spec, "cuda_sm121", sub_cu, Path(tmp), "t", cache_dir=cache_dir
                )
            self.assertTrue(res["compiled"])
            self.assertEqual(len(recorded), 3)

    def test_cli_runs_batches_in_process_and_strict_propagation(self) -> None:
        sub_cu = (
            ARENA_ROOT
            / "algorithms"
            / "norms"
            / "rmsnorm_rope"
            / "backends"
            / "cuda_sm121"
            / "champion.cu"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_ok = Path(tmp) / "ok.json"
            pass_runs = [
                {
                    "algo": "norms/rmsnorm_rope",
                    "passed": True,
                    "verdict": "VERIFIED",
                    "cand_verify_us": 4.2,
                    "champion_verify_us": 4.3,
                    "speedup_vs_champion_x": 1.02,
                    "beats_champion": False,
                    "cand_gpu_us": 4.2,
                    "champ_gpu_us": 4.3,
                },
                {
                    "algo": "norms/rmsnorm_rope",
                    "passed": True,
                    "verdict": "VERIFIED",
                    "cand_verify_us": 4.1,
                    "champion_verify_us": 4.3,
                    "speedup_vs_champion_x": 1.05,
                    "beats_champion": False,
                    "cand_gpu_us": 4.1,
                    "champ_gpu_us": 4.3,
                },
            ]
            with mock.patch("bench.run_benchmark", side_effect=pass_runs), mock.patch(
                "builtins.print"
            ):
                rc = bench.main(
                    [
                        "--algo",
                        "norms/rmsnorm_rope",
                        "--backend",
                        "cuda_sm121",
                        "--submission",
                        str(sub_cu),
                        "--runs",
                        "2",
                        "--strict",
                        "--output",
                        str(out_ok),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(out_ok.read_text(encoding="utf-8"))
            self.assertEqual(payload["run_count"], 2)
            self.assertTrue(payload["all_runs_passed"])
            self.assertEqual(len(payload["runs"]), 2)
            self.assertEqual(payload["runs"][0]["cand_gpu_us"], 4.2)

            out_fail = Path(tmp) / "fail.json"
            mixed_runs = [
                {
                    "algo": "norms/rmsnorm_rope",
                    "passed": False,
                    "verdict": "REJECTED",
                    "cand_verify_us": 4.9,
                    "champion_verify_us": 4.3,
                    "speedup_vs_champion_x": 0.88,
                    "beats_champion": False,
                },
                pass_runs[1],
            ]
            with mock.patch("bench.run_benchmark", side_effect=mixed_runs), mock.patch(
                "builtins.print"
            ):
                rc_fail = bench.main(
                    [
                        "--algo",
                        "norms/rmsnorm_rope",
                        "--backend",
                        "cuda_sm121",
                        "--submission",
                        str(sub_cu),
                        "--runs",
                        "2",
                        "--strict",
                        "--output",
                        str(out_fail),
                    ]
                )
            self.assertEqual(rc_fail, 1)
            fail_payload = json.loads(out_fail.read_text(encoding="utf-8"))
            self.assertFalse(fail_payload["all_runs_passed"])
            self.assertEqual(fail_payload["verdict"], "REJECTED")


if __name__ == "__main__":
    unittest.main()
