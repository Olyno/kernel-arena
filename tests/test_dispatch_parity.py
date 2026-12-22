"""Dispatch-parity gate regression tests.

The CUDA runner verifies on the small verify shape but times a separate (target) shape.
These tests pin the exact bitwise differential gate that replays the *actual timed
workload* outside every timed region, against the frozen champion, before any score is
computed: no tolerance, no substituted shape, and no missing/skipped/failed replay may
certify a promotion.

Offline classes drive ``run_benchmark`` through a fake runner library faithful to the
generated ``arena_run_*`` ABI. The SM121 hardware class (requires ``ARENA_GPU_HOST``)
runs the same gate end-to-end on the device host through ``scripts/bench.py --remote``
with ``ARENA_STRICT_PTX=1``, covering D32/128 attention, multi-chunk GDN, the split/ILP
GEMV reduction path, and the MoE routing tail, each with a faithful clone (must pass)
and a timed-shape-only poison mutant (must be rejected).
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ARENA_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import bench  # noqa: E402

# Keys that must never appear once the parity gate rejects (mirrors the no-score rule of
# the integrated OOM suite: a rejected comparison publishes no timing and no promotion).
TIMING_KEYS = (
    "speedup_x",
    "speedup_vs_champion_x",
    "cand_gpu_us",
    "champ_gpu_us",
    "bench_shape",
    "beats_champion",
)


class _FakeFn:
    def __init__(self, handler: Callable[..., int]) -> None:
        self._handler = handler
        self.argtypes: list = []
        self.restype = None

    def __call__(self, *args):  # noqa: ANN204 - mirrors ctypes call protocol
        return self._handler(*args)


ParityDecision = Callable[[str, tuple[Any, ...], int], None]


def make_fake_cdll(
    spec: dict[str, Any],
    *,
    bench_times: dict[str, float],
    parity_writer: ParityDecision,
    parity_calls: list[tuple[str, tuple[Any, ...], tuple[int, ...]]],
    with_parity: bool = True,
    parity_rc: int = 0,
    parity_error: bytes = b"cudaMalloc failed: out of memory (parity replay)",
) -> Callable[[str], Any]:
    """Fake ctypes library faithful to the generated arena_run_verify/bench/parity ABI."""
    arg_specs = spec["c_abi"]["args"]
    n_scalars = sum(1 for a in arg_specs if a["type"] in ("int", "float"))
    out_arg_pos = n_scalars + 2  # scalars..., counts, mods, parity_out, err, cap
    state: dict[str, int] = {}

    def _load(so_path: str) -> Any:
        tag = "cand" if "cand" in str(so_path) else "champ"

        def _verify(*args: Any) -> int:
            args[-3]._obj.value = 7.5
            return 0

        def _bench(*args: Any) -> int:
            args[-3]._obj.value = float(bench_times[tag])
            return 0

        def _parity(*args: Any) -> int:
            scalars = tuple(args[:n_scalars])
            counts = tuple(int(v) for v in args[n_scalars])
            idx = state.get(tag, 0)
            state[tag] = idx + 1
            parity_calls.append((tag, scalars, counts))
            if parity_rc != 0:
                args[-2].value = parity_error
                return parity_rc
            parity_writer(tag, scalars, idx, args[out_arg_pos])
            return 0

        lib = type("_FakeLib", (), {})()
        lib.arena_run_verify = _FakeFn(_verify)
        lib.arena_run_bench = _FakeFn(_bench)
        if with_parity:
            lib.arena_run_parity = _FakeFn(_parity)
        return lib

    return _load


class _GateFixture(unittest.TestCase):
    """Shared wiring: real spec + real run_benchmark, faults injected only at boundaries."""

    ALGO = "gemm/nvfp4_gemv"

    def setUp(self) -> None:
        _cat, self._short_id, _dir, self.spec = bench.resolve_algorithm(self.ALGO, ARENA_ROOT)
        self.bench_shape = bench.resolve_bench_shape(self.spec)
        self.ref_len = int(self.spec["shapes"]["verify"]["N"])
        self.expected_scalars, self.expected_counts, _mods = bench._build_bench_shape_params(
            self.spec, dict(self.bench_shape)
        )

    def _run(
        self,
        bench_times: dict[str, float],
        parity_writer: ParityDecision,
        *,
        with_parity: bool = True,
        parity_rc: int = 0,
        submission: Path | None = None,
        champion_override: str | None = None,
    ) -> tuple[dict[str, Any], list[tuple[str, tuple[Any, ...], tuple[int, ...]]]]:
        parity_calls: list[tuple[str, tuple[Any, ...], tuple[int, ...]]] = []
        own_tmp: str | None = None
        cand = submission
        if cand is None:
            own_tmp = tempfile.mkdtemp()
            cand = Path(own_tmp) / "cand.cu"
            cand.write_text("__global__ void arena_candidate() {}\n", encoding="utf-8")

        def _fake_compile(algo_id, spec, backend, kernel_path, tmp_dir, tag=None, **kw):  # noqa: ANN001
            return {
                "compiled": True,
                "compiler": "nvcc",
                "so_path": str(Path(tmp_dir) / f"{tag}.so"),
                "spills_bytes": 0,
                "ptx_spill_rejected": False,
            }

        def _exec_ok(so_path, sp, inputs, shape, **kw):  # noqa: ANN001
            return {
                "device_available": True,
                "ok": True,
                "out": [0.0] * self.ref_len,
                "verify_gpu_us": 5.0,
                "bench_gpu_us": float(bench_times["cand"] if "cand" in str(so_path) else bench_times["champ"]),
                "bench_shape_used": dict(shape),
                "attempted_shape": dict(shape),
            }

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(bench.shutil, "which", return_value="/usr/local/cuda/bin/nvcc"))
            stack.enter_context(mock.patch.object(bench, "_load_or_run_oracle", return_value=(100.0, [0.0] * self.ref_len)))
            stack.enter_context(mock.patch.object(bench, "compile_cuda_shared_runner", side_effect=_fake_compile))
            stack.enter_context(mock.patch.object(bench, "execute_cuda_runner", side_effect=_exec_ok))
            stack.enter_context(
                mock.patch.object(
                    bench.ctypes,
                    "CDLL",
                    side_effect=make_fake_cdll(
                        self.spec,
                        bench_times=bench_times,
                        parity_writer=parity_writer,
                        parity_calls=parity_calls,
                        with_parity=with_parity,
                        parity_rc=parity_rc,
                    ),
                )
            )
            if champion_override is not None:
                stack.enter_context(
                    mock.patch.dict(bench.BACKEND_CHAMPION_FILE, {"cuda_sm121": champion_override})
                )
            result = bench.run_benchmark(
                algo_id=self.ALGO,
                submission_path=cand,
                backend="cuda_sm121",
            )
        if own_tmp is not None:
            shutil.rmtree(own_tmp, ignore_errors=True)
        return result, parity_calls

    @staticmethod
    def _assert_no_score(result: dict[str, Any]) -> None:
        assert not result["passed"]
        assert result["verdict"] == "REJECTED"
        for key in TIMING_KEYS:
            assert key not in result, f"parity-rejected comparison must not publish {key}"


def _write_floats(buf: Any, floats: list[float]) -> None:
    for i, v in enumerate(floats):
        buf[i] = v


def _default_payload(scalars: tuple[Any, ...], n: int) -> list[float]:
    base = float(scalars[0])
    return [base] * n


class TestDispatchParityOffline(_GateFixture):
    def test_bitwise_equal_challenger_promotes_with_parity_attestation(self) -> None:
        result, calls = self._run(
            {"cand": 8.0, "champ": 20.0},
            lambda tag, scalars, idx, buf: _write_floats(buf, _default_payload(scalars, int(buf._length_))),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["verdict"], "NEW_CHAMPION")
        self.assertTrue(result["beats_champion"])
        gate = result["dispatch_parity"]
        self.assertEqual(gate["status"], "bitwise_equal_to_champion")
        self.assertEqual(gate["shape"], self.bench_shape)
        self.assertEqual(gate["out_sha256"], gate["champion_out_sha256"])
        self.assertEqual(len(calls), 4, "two fresh replays per side, no more")

    def test_wrongness_confined_to_timed_shape_rejected_despite_verify_pass(self) -> None:
        target_n = int(self.bench_shape["N"])

        def writer(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            floats = _default_payload(scalars, int(buf._length_))
            if tag == "cand" and int(scalars[0]) == target_n:
                # Challenger is bit-exact everywhere the verify oracle checks, and deviates
                # only on the specialization that is actually timed.
                floats[0] = floats[0] + 1e-3
            _write_floats(buf, floats)

        result, calls = self._run({"cand": 8.0, "champ": 20.0}, writer)
        self._assert_no_score(result)
        self.assertEqual(result["exec_mode"], "cuda_sm121_dispatch_parity_mismatch")
        self.assertIn("Bitwise dispatch parity mismatch", result["reason"])
        self.assertIn(str(target_n), result["dispatch_parity"]["reason"])
        self.assertEqual(len(calls), 4, "gate must reject after the diff, never retry a smaller shape")

    def test_one_bit_perturbation_rejected_no_approximate_acceptance(self) -> None:
        def writer(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            floats = _default_payload(scalars, int(buf._length_))
            if tag == "cand":
                # Flip the LSB of the raw bits of the first element: one bit, any tolerance
                # would swallow it, a bitwise gate must not.
                perturbed = (ctypes.c_float * 1)(floats[0])
                raw = bytes(perturbed)
                flipped = bytes([raw[0] ^ 0x01]) + raw[1:]
                floats[0] = (ctypes.c_float * 1).from_buffer_copy(flipped)[0]
            _write_floats(buf, floats)

        result, _ = self._run({"cand": 8.0, "champ": 20.0}, writer)
        self._assert_no_score(result)
        self.assertIn("dispatch_parity_mismatch", result["exec_mode"])
        self.assertIn("1 of ", result["dispatch_parity"]["reason"])

    def test_nan_payloads_compared_bitwise_and_nonfinite_rejected(self) -> None:
        import struct

        def writer_nan_equal(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            floats = _default_payload(scalars, int(buf._length_))
            for i in range(0, len(floats), 7):
                floats[i] = float("nan")
            _write_floats(buf, floats)

        # Bit-identical NaN replays compare equal (no false reject from NaN != NaN), but a
        # non-finite timed-shape result stays uncertifiable under the spec's finite
        # tolerances: equality must never promote garbage.
        result, _ = self._run({"cand": 8.0, "champ": 20.0}, writer_nan_equal)
        self._assert_no_score(result)
        self.assertEqual(result["exec_mode"], "cuda_sm121_parity_nonfinite_output")

        def writer_inf_output(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            floats = _default_payload(scalars, int(buf._length_))
            floats[1] = float("inf")
            _write_floats(buf, floats)

        result, _ = self._run({"cand": 8.0, "champ": 20.0}, writer_inf_output)
        self._assert_no_score(result)
        self.assertIn("non-finite at element 1", result["reason"])

        def writer_nan_payload(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            n = int(buf._length_)
            floats = _default_payload(scalars, n)
            for i in range(0, n, 7):
                floats[i] = float("nan")
            _write_floats(buf, floats)
            if tag == "cand":
                # Same quiet-NaN-ness, different payload bits: tolerance-equal, bitwise unequal.
                raw = bytearray(bytes(buf))
                j = 0
                payload = struct.pack("<I", 0x7FC00001)
                raw[j : j + 4] = payload
                ctypes.memmove(buf, bytes(raw), len(raw))

        # Differential mismatch outranks the finiteness verdict: bitwise comparison is the
        # primary gate and sees NaN payloads as data.
        result, _ = self._run({"cand": 8.0, "champ": 20.0}, writer_nan_payload)
        self._assert_no_score(result)
        self.assertIn("dispatch_parity_mismatch", result["exec_mode"])

    def test_tie_break_divergence_rejected(self) -> None:
        def writer(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            n = int(buf._length_)
            floats = [0.0] * n
            # Two tied winners: the frozen baseline keeps the smaller index, the challenger
            # breaks the tie toward the larger one. Values agree; identities do not.
            floats[3], floats[4] = (5.0, 6.0) if tag == "champ" else (6.0, 5.0)
            _write_floats(buf, floats)

        result, _ = self._run({"cand": 8.0, "champ": 20.0}, writer)
        self._assert_no_score(result)
        self.assertIn("dispatch_parity_mismatch", result["exec_mode"])
        self.assertIn("2 of ", result["dispatch_parity"]["reason"])

    def test_stateful_challenger_divergence_rejected(self) -> None:
        def writer(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            floats = _default_payload(scalars, int(buf._length_))
            if tag == "cand" and idx == 1:
                # Second replay on byte-identical fresh inputs moved: the binary depends on
                # mutated input or device-resident state, so it cannot be certified lossless.
                floats[0] = floats[0] + 1.0
            _write_floats(buf, floats)

        result, calls = self._run({"cand": 8.0, "champ": 20.0}, writer)
        self._assert_no_score(result)
        self.assertEqual(result["exec_mode"], "cuda_sm121_parity_nondeterministic")
        self.assertIn("mutated input or device-resident state", result["reason"])
        self.assertEqual(len(calls), 2, "gate must stop before champion work once challenger diverges")

    def test_parity_oom_rejects_with_attempted_shape_and_no_score(self) -> None:
        result, calls = self._run(
            {"cand": 8.0, "champ": 20.0},
            lambda tag, scalars, idx, buf: _write_floats(buf, _default_payload(scalars, int(buf._length_))),
            parity_rc=3,
        )
        self._assert_no_score(result)
        self.assertIn("parity_oom_error", result["exec_mode"])
        self.assertIn("out of memory", result["reason"])
        self.assertEqual(result["attempted_shape"], self.bench_shape)
        self.assertEqual(len(calls), 1, "no retry at a smaller shape after OOM")

    def test_stale_runner_without_parity_entry_never_certifies(self) -> None:
        result, _ = self._run(
            {"cand": 8.0, "champ": 20.0},
            lambda tag, scalars, idx, buf: _write_floats(buf, _default_payload(scalars, int(buf._length_))),
            with_parity=False,
        )
        self._assert_no_score(result)
        self.assertEqual(result["exec_mode"], "cuda_sm121_parity_unavailable")

    def test_gate_workload_is_the_exact_timed_shape_with_no_mutation_or_fallback(self) -> None:
        shape_snapshot = deepcopy(self.bench_shape)
        spec_snapshot = deepcopy(self.spec)
        result, calls = self._run(
            {"cand": 8.0, "champ": 20.0},
            lambda tag, scalars, idx, buf: _write_floats(buf, _default_payload(scalars, int(buf._length_))),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(self.bench_shape, shape_snapshot, "gate must not mutate the timing shape")
        self.assertEqual(self.spec, spec_snapshot, "gate must not mutate the algorithm spec")
        self.assertEqual(result["dispatch_parity"]["shape"], self.bench_shape)
        self.assertEqual(len(calls), 4)
        for _tag, scalars, counts in calls:
            self.assertEqual(scalars, tuple(self.expected_scalars))
            self.assertEqual(counts, tuple(self.expected_counts))

    def test_self_submission_gated_self_deterministically(self) -> None:
        champion = (
            ARENA_ROOT / "algorithms" / "gemm" / "nvfp4_gemv" / "backends" / "cuda_sm121" / "champion.cu"
        )
        result, calls = self._run(
            {"cand": 8.0, "champ": 8.0},
            lambda tag, scalars, idx, buf: _write_floats(buf, _default_payload(scalars, int(buf._length_))),
            submission=champion,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["verdict"], "VERIFIED")
        self.assertFalse(result["beats_champion"])
        self.assertEqual(result["dispatch_parity"]["status"], "self_deterministic")
        self.assertEqual(len(calls), 2)

    def test_missing_baseline_stays_ineligible_for_promotion(self) -> None:
        # A repeatable, deterministic result with no frozen baseline to diff against must
        # never reach passed=True / NEW_BACKEND_TARGET: ci_bot turns those rows into
        # champions, and nothing here has proven losslessness.
        result, calls = self._run(
            {"cand": 8.0, "champ": 8.0},
            lambda tag, scalars, idx, buf: _write_floats(buf, _default_payload(scalars, int(buf._length_))),
            champion_override="champion_absent_for_this_test.cu",
        )
        self._assert_no_score(result)
        self.assertEqual(result["exec_mode"], "cuda_sm121_parity_baseline_missing")
        self.assertNotEqual(result["verdict"], "NEW_BACKEND_TARGET")
        self.assertEqual(result["dispatch_parity"]["status"], "baseline_missing")
        self.assertEqual(len(calls), 0, "no baseline means no comparison to replay")

    def test_execute_cuda_parity_reports_oom_flag(self) -> None:
        calls_seen: list[int] = []

        def writer(tag: str, scalars: tuple[Any, ...], idx: int, buf: Any) -> None:
            calls_seen.append(1)

        parity_calls: list[tuple[str, tuple[Any, ...], tuple[int, ...]]] = []
        loader = make_fake_cdll(
            self.spec,
            bench_times={"cand": 1.0, "champ": 1.0},
            parity_writer=writer,
            parity_calls=parity_calls,
            parity_rc=3,
        )
        with mock.patch.object(bench.ctypes, "CDLL", side_effect=loader):
            res = bench.execute_cuda_parity(Path("/tmp/fake_runner.so"), self.spec, dict(self.bench_shape))
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("oom"))
        self.assertEqual(res.get("attempted_shape"), self.bench_shape)


# ---------------------------------------------------------------------------
# SM121 hardware coverage: same gate, real kernels, real device, ARENA_STRICT_PTX=1.
# ---------------------------------------------------------------------------

POISON_KERNEL = """
__global__ void arena_parity_poison(float* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float(__float_as_uint(out[i]) ^ 1u);
}
"""


def _add_poison(src: str) -> str:
    anchor = "#include <cuda_runtime.h>"
    assert src.count(anchor) >= 1
    return src.replace(anchor, anchor + "\n" + POISON_KERNEL, 1)


def _mutate_qsa_decode(src: str) -> str:
    src = _add_poison(src)
    anchor = (
        "        }\n"
        "    } else {\n"
        "        qsa_decode_fallback_kernel<<<total_bh, 32, 0, stream>>>("
    )
    assert src.count(anchor) == 1, "qsa_decode dispatch anchor moved"
    poisoned = (
        "        }\n"
        "        if (D == 128) arena_parity_poison<<<(B * Q_heads * 128 + 255) / 256, 256, 0, stream>>>(\n"
        "            out, static_cast<size_t>(B) * Q_heads * 128\n"
        "        );\n"
        "    } else {\n"
        "        qsa_decode_fallback_kernel<<<total_bh, 32, 0, stream>>>("
    )
    return src.replace(anchor, poisoned, 1)


def _mutate_gdn(src: str) -> str:
    src = _add_poison(src)
    anchor = (
        "        flash_gdn2_recur_fp16_pipe_kernel<<<rec_grid, 256, 0, stream>>>(\n"
        "            seq_len, H, state0, fq_q, fq_k, fq_u, fq_w, g_fg_a, g_fg_cg, out\n"
        "        );\n"
        "        return;"
    )
    assert src.count(anchor) == 1, "gdn multi-chunk anchor moved"
    poison_call = (
        "        );\n"
        "        if (seq_len > 128) arena_parity_poison<<<(H * FG_D128 + 255) / 256, 256, 0, stream>>>(\n"
        "            out, static_cast<size_t>(H) * FG_D128\n"
        "        );\n"
        "        return;"
    )
    return src.replace(anchor, anchor.replace("        );\n        return;", poison_call, 1), 1)


def _mutate_nvfp4_gemv(src: str) -> str:
    pattern = "const float p0 = nvfp4_warp_sum(acc0);"
    hits = src.count(pattern)
    assert hits >= 1, "nvfp4_gemv warp-reduction anchor moved"
    poisoned = "const float p0 = __uint_as_float(__float_as_uint(nvfp4_warp_sum(acc0)) ^ 1u);"
    return src.replace(pattern, poisoned)


def _mutate_topk_router(src: str) -> str:
    src = _add_poison(src)
    anchor = (
        "    } else {\n"
        "        topk_router_opt_kernel<16, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);\n"
        "    }\n"
        "}"
    )
    assert src.count(anchor) == 1, "topk_router launcher tail moved"
    poisoned = (
        "    } else {\n"
        "        topk_router_opt_kernel<16, false><<<grid, 64, 0, stream>>>(num_tokens, num_experts, top_k, logits, out);\n"
        "    }\n"
        "    if (num_tokens >= 128) arena_parity_poison<<<(top_k * 2 + 255) / 256, 256, 0, stream>>>(\n"
        "        out + static_cast<size_t>(num_tokens - 1) * top_k * 2, static_cast<size_t>(top_k) * 2\n"
        "    );\n"
        "}"
    )
    return src.replace(anchor, poisoned, 1)


HW_CASES: list[tuple[str, Callable[[str], str]]] = [
    ("attention/qsa_decode", _mutate_qsa_decode),          # D32 verify vs D128 timed attention
    ("recurrence/gdn_prefill_flashqla", _mutate_gdn),      # multi-chunk GDN timed path
    ("gemm/nvfp4_gemv", _mutate_nvfp4_gemv),               # split/ILP warp-reduction GEMV path
    ("moe/topk_router", _mutate_topk_router),              # MoE routing tail (last token row)
]


class TestDispatchParitySM121(unittest.TestCase):
    """End-to-end gate evidence on the device host (requires ARENA_GPU_HOST)."""

    remote_dir: str = ""
    work_dir: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.host = os.environ.get("ARENA_GPU_HOST", "").strip()
        if not cls.host:
            raise unittest.SkipTest("Set ARENA_GPU_HOST to run SM121 dispatch-parity hardware cases")
        proc = subprocess.run(
            ["ssh", cls.host, "mktemp -d /tmp/arena_dispatch_parity.XXXXXXXX"],
            capture_output=True, text=True, check=True,
        )
        cls.remote_dir = proc.stdout.strip()
        cls.work_dir = ARENA_ROOT / ".parity_tests_tmp"
        if cls.work_dir.exists():
            shutil.rmtree(cls.work_dir)
        cls.work_dir.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.work_dir is not None:
            shutil.rmtree(cls.work_dir, ignore_errors=True)
        if cls.remote_dir:
            subprocess.run(
                ["ssh", cls.host, f"rm -rf {cls.remote_dir!r}"],
                capture_output=True, check=False,
            )

    def _remote_run(self, algo: str, submission: Path) -> dict[str, Any]:
        assert submission.is_absolute()
        rel = submission.relative_to(ARENA_ROOT).as_posix()
        env = dict(os.environ, ARENA_STRICT_PTX="1")
        proc = subprocess.run(
            [
                sys.executable, str(SCRIPTS / "bench.py"),
                "--remote", self.host,
                "--remote-dir", self.remote_dir,
                "--remote-lock", f"{self.remote_dir}/gpu.lock",
                "--algo", algo,
                "--submission", rel,
                "--backend", "cuda_sm121",
                "--hardware", "SM121",
                "--warmup", "1",
                "--iters", "3",
            ],
            cwd=str(ARENA_ROOT),
            capture_output=True,
            text=True,
            env=env,
            timeout=2400,
        )
        assert proc.returncode == 0, f"remote bench failed: {proc.stderr[-2000:]}"
        text = proc.stdout
        return json.loads(text[text.index("{"):])

    def _assert_zero_spills(self, result: dict[str, Any]) -> None:
        self.assertEqual(result["compile"].get("spills_bytes"), 0, "ARENA_STRICT_PTX: challenger spills")
        champ = result.get("champion_compile") or {}
        self.assertEqual(champ.get("spills_bytes"), 0, "ARENA_STRICT_PTX: champion spills")

    def test_faithful_clone_passes_bitwise_gate_on_timed_shape(self) -> None:
        assert self.work_dir is not None
        for algo, _m in HW_CASES:
            champ_src = bench.resolve_algorithm(algo, ARENA_ROOT)[2] / "backends" / "cuda_sm121" / "champion.cu"
            clone = self.work_dir / (champ_src.parent.parent.parent.name + "_clone.cu")
            clone.write_bytes(champ_src.read_bytes())
            result = self._remote_run(algo, clone)
            self.assertTrue(
                result["passed"],
                f"{algo}: faithful clone rejected: {result.get('exec_mode')} {result.get('reason')}",
            )
            self.assertEqual(
                result["dispatch_parity"]["status"],
                "bitwise_equal_to_champion",
                f"{algo}: clone must pass the differential gate, got {result['dispatch_parity']}",
            )
            self.assertEqual(result["dispatch_parity"]["shape"], bench.resolve_bench_shape(bench.resolve_algorithm(algo, ARENA_ROOT)[3]))
            self._assert_zero_spills(result)

    def test_timed_shape_only_poison_rejected_without_score(self) -> None:
        assert self.work_dir is not None
        for algo, mutate in HW_CASES:
            champ_src = bench.resolve_algorithm(algo, ARENA_ROOT)[2] / "backends" / "cuda_sm121" / "champion.cu"
            mutant = self.work_dir / (champ_src.parent.parent.parent.name + "_poison.cu")
            mutant.write_text(mutate(champ_src.read_text(encoding="utf-8")), encoding="utf-8")
            result = self._remote_run(algo, mutant)
            self.assertFalse(
                result["passed"],
                f"{algo}: timed-shape poison was not rejected: {result.get('verdict')}",
            )
            self.assertEqual(
                result["exec_mode"],
                f"{result['backend']}_dispatch_parity_mismatch",
                f"{algo}: unexpected rejection mode {result.get('exec_mode')} ({result.get('reason')})",
            )
            self.assertIn("Bitwise dispatch parity mismatch", result["dispatch_parity"]["reason"])
            for key in ("speedup_x", "speedup_vs_champion_x", "cand_gpu_us", "champ_gpu_us", "beats_champion"):
                self.assertNotIn(key, result, f"{algo}: parity-rejected run published {key}")
            self._assert_zero_spills(result)


if __name__ == "__main__":
    unittest.main()
