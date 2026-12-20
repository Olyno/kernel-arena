"""Exact logical-traffic accounting shared by scripts/bench.py and scripts/context_sweep.py.

Validates the one shared convention across every registered arena spec (target geometry),
at least two geometries per scaling family, the named verification points (FP32 LM-head
weights, INT8 decode scales, FP32 KV roundtrip), and the separated `logical_gbps` vs
unknown physical DRAM traffic labeling.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ARENA_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARENA_ROOT / "scripts"))

import bench  # noqa: E402
import context_sweep  # noqa: E402

FP32 = 4

# Per-spec logical traffic at shapes.target under the shared convention, written term by
# term so every buffer's storage type is independently checkable. Gather pools count their
# worst-case-distinct touched slots only.
EXPECTED_TARGET_BYTES: dict[str, Any] = {
    "attention/csa2_indexer_sparse_attn": lambda: (
        4 * 64 * 512 * FP32
        + 4 * min(640, 512) * 512 * FP32  # kv gather: q_tokens x distinct top-k rows
        + 64 * FP32  # attn_sink
        + 2 * (4 * 64 // 2) * FP32  # rope cos + sin
        + 4 * 512 * 4  # topk_idxs int32
        + 4 * 64 * 512 * FP32  # out
    ),
    "attention/qsa_decode": lambda: (
        1 * 32 * 128 * FP32  # q
        + 2 * (1 * 4 * 4096 * 128 * 1)  # k_q + v_q int8 KV
        + 2 * (1 * 4 * 4096 * FP32)  # k_scale + v_scale (per-token FP32)
        + 1 * 32 * 128 * FP32  # out
    ),
    "attention/qsa_prefill_fa2": lambda: (
        2048 * 32 * 128 * FP32  # q
        + 2 * (2048 * 4 * 128 * FP32)  # k + v fp32 roundtrip reads
        + 2048 * 32 * 128 * FP32  # out
    ),
    "attention/qsa_verify_sparse": lambda: (
        8 * 32 * 128 * FP32  # q
        + 2 * (4 * 16 * 64 * 128 * FP32)  # selected pages: KV_heads x n_sel x page x D
        + 4 * 16 * 4  # sel_pages int32
        + 8 * 32 * 128 * FP32  # out
    ),
    "gemm/bf16_gemv_gemm": lambda: (
        4 * 4096 * FP32 + 4096 * 4096 * FP32 + 4 * 4096 * FP32
    ),
    "gemm/fp8_gemv_gemm": lambda: (
        16 * 4096 * FP32
        + 4096 * 4096 * 1
        + (4096 * 4096 // 128) * FP32
        + 16 * 4096 * FP32
    ),
    "gemm/nvfp4_gemm": lambda: (
        64 * 4096 * FP32
        + (4096 * 4096 // 2)
        + (4096 * 4096 // 16) * FP32
        + 64 * 4096 * FP32
    ),
    "gemm/nvfp4_gemv": lambda: (
        4096 * FP32 + (14336 * 4096 // 2) + (14336 * 4096 // 16) * FP32 + 14336 * FP32
    ),
    "gemm/nvfp4_fused_qkvg_mlp": lambda: 75825152,
    "gemm/cert_nvfp4_lmhead": lambda: 757382912,
    "attention/loom_aqua_kv": lambda: 2490624,
    "attention/gated_swa_gqa_nvfp4kv": lambda: 5021696,
    "norms/sandwich_norm_pdl": lambda: 1544192,
    "norms/adaptive_layer_gate": lambda: 409764,
    "spec/dflash2_nvfp4_block": lambda: 25772032,
    "spec/markov_draft_tree": lambda: 16512,
    "moe/cats_masked_fold": lambda: (
        4 * 2048 * FP32  # x
        + 3 * 64 * 1152 * 2048  # w_gate + w_up + w_down INT8, full pool (no gather scaling)
        + 2 * 64 * 1152 * FP32  # s_gate + s_up row scales
        + 2 * 64 * 2048 * FP32  # s_down scales + static_bias fold vector
        + 4 * 6 * 4  # route int32
        + 4 * 2048 * FP32  # out
    ),
    "moe/coal4_sqrtsoftplus_router": lambda: (
        16 * 384 * FP32 + 384 * FP32 + 16 * 6 * 2 * FP32
    ),
    "moe/zipserv_tca_gemv": lambda: (
        129280 * 4096  # sm sign+mantissa bitplane byte (1 B/weight)
        + 129280 * 4096 * 3 // 8  # tile-local 3-bit exponent-delta bitplanes
        + 2 * (129280 * 4096 // 32)  # per-tile eb + ctrl
        + 4096 * FP32  # x
        + 129280 * FP32  # out
    ),
    "moe/grouped_moe_fp4": lambda: (
        8 * 2048 * FP32  # x
        + 8 * 4 * 4  # expert_ids int32
        + 8 * 4 * FP32  # expert_weights
        + min(64, 8 * 4) * ((1024 * 2048 // 2) + (1024 * 2048 // 16) * FP32) * 2  # gate + up
        + min(64, 8 * 4) * ((2048 * 1024 // 2) + (2048 * 1024 // 16) * FP32)  # down
        + 8 * 2048 * FP32  # out
    ),
    "moe/mxfp4_eaq_moe_gemv": lambda: (
        4 * 2048 * FP32  # x
        + 4 * 6 * 4  # expert_ids int32
        + 4 * 6 * FP32  # expert_wts
        + min(64, 4 * 6) * (1152 * 2048 + 1152 * 2048 // 16 + 2048 * 1152 // 2 + 2048 * 1152 // 32)
        + 4 * 2048 * FP32  # out
    ),
    "moe/sym_bw16_gemv": lambda: 5120 * FP32 + (18432 * 5120 // 5) + 18432 * FP32 * 2,
    "moe/subspec_verify_gemv": lambda: (
        8 * 5120 * FP32  # x: activations for B speculative tokens
        + (2304 * 5120) // 2  # native MXFP4 packed nibble stream
        + (2304 * 5120) // 32  # per-32 UE8M0 scale bytes
        + 2304  # per-row verify mask
        + 8 * 2304 * FP32  # out: B*N
    ),
    "moe/llvq_leech_gemv": lambda: (
        4 * 1920 * FP32  # x
        + 2048 * 1920 * 39 // 192  # packed 39-bit Golay/shell index stream
        + 2048 * FP32  # row_scale
        + 4 * 2048 * FP32  # out
    ),
    "moe/cptc_bw16_gemv": lambda: (
        4 * 2048 * FP32  # x
        + 1152 * 2048 * 5 // 16  # union-sized CPTC/BW16 payload stream
        + 1152 * 2048 // 16  # UE8M0 scale bytes
        + 4 * 1152 * FP32  # out
    ),
    "moe/tile_rans_gemv": lambda: (
        5120 * FP32  # x
        + 2304 * (5120 // 128) * 96 * 4  # rANS word stream: lane states + renorm planes
        + 2304 * (5120 // 128) * 4  # tile offsets int32
        + 17 * 4  # uint16 CDF carried as int32 words
        + 16 * FP32  # decode LUT
        + 2 * 2304 * FP32  # row_scale + out
    ),
    "moe/rvq_emeans_gemv": lambda: (
        4 * 2048 * FP32  # x
        + 256 * 8 * 1  # stage-1 codebook int8
        + 32 * 8 * 1  # stage-2 residual codebook int8
        + 2048 * FP32  # row_scale
        + 2048 * 2048 * 13 // 64  # packed 13-bit dual-index stream
        + 4 * 2048 * FP32  # out
    ),
    "moe/cosvq_barq_gemv": lambda: (
        5120 * FP32  # x
        + 256 * 16 * FP32  # shared 256x16 unit direction codebook
        + 2304 * 5120 // 16  # codebook index bytes (0.5 bpw)
        + 2304 * 5120 // 32  # packed 4-bit radial-gain nibbles (0.25 bpw)
        + 2304 * FP32  # row_scale
        + 2304 * 5120 // 8  # BARQ residual sign bitplane (1.0 bpw)
        + 2304 * (5120 // 128) * FP32  # per-group residual alpha
        + 2304 * FP32  # out
    ),
    "moe/proteus_trellis_gemv": lambda: (
        4 * 2048 * FP32  # x
        + 4 * 6 * 4  # expert_ids int32
        + 4 * 6 * FP32  # expert_wts
        + min(64, 4 * 6)
        * (1152 * 2048 * 4 // 16 + 2 * 1152 * 64 * FP32 + 1152 * FP32)  # w_bits + mu + sigma + kappa gather
        + 4 * 1152 * FP32  # out
    ),
    "moe/vera_kbvq_epilogue": lambda: (
        4 * 1152 * FP32  # y
        + 4 * 2048 * FP32  # x
        + 1152 * 8 * FP32  # u
        + 2048 * 8 * FP32  # v
        + min(64, 4 * 6) * (8 * FP32 + 2 * 1152 * FP32)  # d + bias + gain gather
        + 4 * 6 * 4  # expert_ids int32
        + 11520 * (3 * 4 + FP32)  # COO outlier triplets: expert/row/col int32 + val FP32
        + 11 * 1024 * FP32  # thetas
        + 4 * 1152 * FP32  # out
    ),
    "moe/topk_router": lambda: 128 * 128 * FP32 + 128 * 8 * 2 * FP32,
    "norms/hc4_sinkhorn_rmsnorm_quant": lambda: (
        4 * 4 * 5120 * FP32
        + (2 + 4) * 4 * 4 * 5120 * FP32
        + 3 * FP32
        + (2 + 4) * 4 * FP32
        + 5120 * FP32
        + 4 * 4 * FP32
        + 4 * (5120 + (2 + 4) * 4) * FP32
    ),
    "norms/hyper_mixer": lambda: (
        32 * 4 * 2048 * FP32 + 4 * 2048 * FP32 + 32 * 4 * 2048 * FP32 + 32 * 32 * FP32
    ),
    "norms/rmsnorm_rope": lambda: (
        4 * 32 * 128 * FP32 + 128 * FP32 + 2 * (4 * 64 // 2) * FP32 + 4 * 32 * 128 * FP32
    ),
    "quantization/c12_bf16_gemv": lambda: 129280 * 4096 + 129280 * 4096 // 2 + 129280 + 4096 * FP32 + 129280 * FP32,
    "quantization/kv_quant_pack": lambda: (
        64 * 4 * 128 * FP32 + 64 * 4 * 128 * FP32  # fp32 KV read + fp32 KV write
    ),
    "quantization/mxs2_scale_pack": lambda: (
        131072 * 8 * 1  # UE8M0 scale bytes read once
        + 131072 * 8 * FP32  # dequantized FP32 scale stream written once
    ),
    "quantization/wht_hadamard": lambda: 4096 * 64 * FP32 + 4096 * 64 * FP32,
    "recurrence/gdn_prefill_flashqla": lambda: (
        16 * 128 * 128 * FP32  # state0 (read-only ABI: counted once, no state write)
        + 3 * (1024 * 16 * 128 * FP32)  # q + k + v
        + 2 * (1024 * 16 * FP32)  # alpha + beta
        + 1024 * 16 * 128 * FP32  # out
    ),
    "recurrence/gdn_step": lambda: (
        1 * 16 * 128 * 128 * FP32  # state read (kernel does not write it back)
        + 3 * (1 * 16 * 128 * FP32)
        + 2 * (1 * 16 * FP32)
        + 1 * 16 * 128 * FP32
    ),
    "recurrence/short_conv": lambda: (
        64 * 4096 * FP32 + 3 * 4096 * FP32 + 4096 * 4 * FP32 + 64 * 4096 * FP32
    ),
    "sampling/cert_int8_lmhead": lambda: 4 * 5120 * FP32 + 129280 * 5120 + 129280 * FP32 + 4 * 2 * FP32,
    "sampling/fused_sampler": lambda: 8 * 151936 * FP32 + 8 * 2 * FP32,
    "sampling/headk4_2bit_screen": lambda: (
        4 * 5120 * FP32 + 129280 * 5120 * FP32 + 4 * 2 * FP32
    ),
    "sampling/vhead_bitplane": lambda: (
        4 * 2048 * FP32 + 151936 * 2048 * FP32 + 4 * 2 * FP32
    ),
    "spec/dflash2_dspine": lambda: 32 * 2048 * FP32 + 32 * 4 + 32 * 2 * FP32,
    "spec/flagship_microloop": lambda: (
        2048 * FP32
        + 2048 * FP32
        + 3 * (2048 * 2048 * FP32)
        + 4 * 2048 * FP32
        + 4 * (2048 * 2048 * FP32)
        + 2048 * FP32
    ),
    "vision_media/dit_video_attn": lambda: (
        2048 * 16 * 128 * FP32
        + 2 * (2048 * 16 * 128 * 1)  # int8 k_q + v_q
        + 2 * ((2048 // 32) * 16 * FP32)  # per-tile k_scale + v_scale
        + (2048 // 32) * 16 * 1  # tile_prec uint8
        + 2048 * 16 * 128 * FP32  # out
    ),
    "vision_media/vit_vision": lambda: (
        64 * 1024 * FP32 + 1024 * 1024 * FP32 + 1024 * FP32 + 64 * 1024 * FP32
    ),
}

# Scaling families at a second (and third) geometry beyond shapes.target.
SECOND_GEOMETRY_BYTES: dict[str, Any] = {
    "attention/qsa_decode": [
        ({"seq_len": 64}, lambda sh: 1 * 32 * 128 * FP32 * 2 + (2 * 4 * 128 * 1 + 2 * 4 * FP32) * sh["seq_len"]),
        ({"seq_len": 262144}, lambda sh: 1 * 32 * 128 * FP32 * 2 + (2 * 4 * 128 * 1 + 2 * 4 * FP32) * sh["seq_len"]),
    ],
    "attention/qsa_prefill_fa2": [
        ({"seq_len": 64}, lambda sh: sh["seq_len"] * 128 * FP32 * (32 + 4 + 4 + 32)),
        ({"seq_len": 32768}, lambda sh: sh["seq_len"] * 128 * FP32 * (32 + 4 + 4 + 32)),
    ],
    "attention/qsa_verify_sparse": [
        (
            {"page_tokens": 64, "n_pages": 1, "n_sel_pages": 1},
            lambda sh: 8 * 32 * 128 * FP32 * 2
            + 2 * (4 * min(1, 1) * 64 * 128 * FP32)
            + 4 * 1 * 4,
        ),
        (
            {"page_tokens": 64, "n_pages": 2048, "n_sel_pages": 16},
            lambda sh: 8 * 32 * 128 * FP32 * 2
            + 2 * (4 * min(2048, 16) * 64 * 128 * FP32)
            + 4 * 16 * 4,
        ),
    ],
    "attention/csa2_indexer_sparse_attn": [
        (
            {"q_tokens": 2, "n_kv": 256, "top_k": 64},
            lambda sh: (
                2 * 64 * 512 * FP32
                + 2 * min(256, 64) * 512 * FP32
                + 64 * FP32
                + 2 * (2 * 64 // 2) * FP32
                + 2 * 64 * 4
                + 2 * 64 * 512 * FP32
            ),
        ),
    ],
    "recurrence/gdn_prefill_flashqla": [
        (
            {"seq_len": 64},
            lambda sh: 16 * 128 * 128 * FP32 + 4 * (sh["seq_len"] * 16 * 128 * FP32) + 2 * (sh["seq_len"] * 16 * FP32),
        ),
        (
            {"seq_len": 262144},
            lambda sh: 16 * 128 * 128 * FP32 + 4 * (sh["seq_len"] * 16 * 128 * FP32) + 2 * (sh["seq_len"] * 16 * FP32),
        ),
    ],
    "recurrence/gdn_step": [
        (
            {"B": 2},
            lambda sh: 2 * 16 * 128 * 128 * FP32 + 3 * (2 * 16 * 128 * FP32) + 2 * (2 * 16 * FP32) + 2 * 16 * 128 * FP32,
        ),
    ],
    "quantization/kv_quant_pack": [
        ({"rows": 4096}, lambda sh: 2 * (sh["rows"] * 4 * 128 * FP32)),
        ({"rows": 262144}, lambda sh: 2 * (sh["rows"] * 4 * 128 * FP32)),
    ],
    "moe/grouped_moe_fp4": [
        (
            {"tokens": 16},
            lambda sh: sh["tokens"] * 2048 * FP32 * 2
            + sh["tokens"] * 4 * (4 + FP32)
            + 64 * ((1024 * 2048 // 2) + (1024 * 2048 // 16) * FP32) * 2
            + 64 * ((2048 * 1024 // 2) + (2048 * 1024 // 16) * FP32),
        ),
    ],
    "moe/mxfp4_eaq_moe_gemv": [
        (
            {"num_tokens": 32},
            lambda sh: sh["num_tokens"] * 2048 * FP32 * 2
            + sh["num_tokens"] * 6 * (4 + FP32)
            + 64 * (1152 * 2048 + 1152 * 2048 // 16 + 2048 * 1152 // 2 + 2048 * 1152 // 32),
        ),
    ],
    "moe/proteus_trellis_gemv": [
        (
            {"num_tokens": 32, "rate2": 3, "variant": 1},
            lambda sh: sh["num_tokens"] * 2048 * FP32
            + sh["num_tokens"] * 6 * (4 + FP32)
            + 64 * (1152 * 2048 * sh["rate2"] // 16 + 2 * 1152 * 64 * FP32 + 1152 * FP32)
            + sh["num_tokens"] * 1152 * FP32,
        ),
    ],
    "moe/vera_kbvq_epilogue": [
        (
            {"rank": 16, "nnz": 0, "rotate": 0},
            lambda sh: 4 * 1152 * FP32
            + 4 * 2048 * FP32
            + 1152 * sh["rank"] * FP32
            + 2048 * sh["rank"] * FP32
            + min(64, 4 * 6) * (sh["rank"] * FP32 + 2 * 1152 * FP32)
            + 4 * 6 * 4
            + sh["nnz"] * (3 * 4 + FP32)
            + 11 * 1024 * FP32
            + 4 * 1152 * FP32,
        ),
    ],
    "gemm/nvfp4_gemm": [
        ({"M": 128}, lambda sh: 2 * (sh["M"] * 4096 * FP32) + (4096 * 4096 // 2) + (4096 * 4096 // 16) * FP32),
    ],
    "sampling/vhead_bitplane": [
        ({"rows": 8}, lambda sh: sh["rows"] * 2048 * FP32 + sh["rows"] * 2 * FP32 + 151936 * 2048 * FP32),
    ],
    "quantization/wht_hadamard": [
        ({"num_vectors": 1024}, lambda sh: 2 * (sh["num_vectors"] * 64 * FP32)),
    ],
}


class LogicalTrafficTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = {entry["algo"]: entry for entry in bench.discover_algorithms(ARENA_ROOT)}

    def spec_of(self, algo_key: str) -> dict[str, Any]:
        return self.entries[algo_key]["spec"]

    def test_every_registered_spec_has_exact_accounting(self) -> None:
        self.assertTrue(
            set(EXPECTED_TARGET_BYTES).issubset(set(self.entries)),
            f"pinned specs missing: {sorted(set(EXPECTED_TARGET_BYTES) - set(self.entries))}",
        )
        for algo_key, expected_fn in EXPECTED_TARGET_BYTES.items():
            with self.subTest(algo=algo_key):
                self.assertEqual(bench.logical_bytes_moved(self.spec_of(algo_key)), expected_fn())
        for algo_key, entry in self.entries.items():
            with self.subTest(algo=algo_key, check="positive"):
                self.assertGreater(bench.logical_bytes_moved(entry["spec"]), 0)

    def test_fp32_lm_head_weights_count_full_size(self) -> None:
        weight_bytes = 151936 * 2048 * FP32
        self.assertEqual(weight_bytes, 1244659712)
        self.assertEqual(
            bench.logical_bytes_moved(self.spec_of("sampling/vhead_bitplane")),
            weight_bytes + 4 * 2048 * FP32 + 4 * 2 * FP32,
            "logical total must include the full FP32 151936x2048 head weight",
        )
        headk4_weight = 129280 * 5120 * FP32
        self.assertEqual(
            bench.logical_bytes_moved(self.spec_of("sampling/headk4_2bit_screen")),
            headk4_weight + 4 * 5120 * FP32 + 4 * 2 * FP32,
        )

    def test_int8_decode_scales_are_accounted(self) -> None:
        spec = self.spec_of("attention/qsa_decode")
        shape = spec["shapes"]["target"]
        kv_bytes = 2 * shape["B"] * shape["KV_heads"] * shape["seq_len"] * shape["D"] * 1
        scale_bytes = 2 * shape["B"] * shape["KV_heads"] * shape["seq_len"] * FP32
        qo_bytes = 2 * shape["B"] * shape["Q_heads"] * shape["D"] * FP32
        self.assertEqual(scale_bytes, 131072, "per-token FP32 INT8-decode scales must be counted")
        self.assertEqual(bench.logical_bytes_moved(spec), kv_bytes + scale_bytes + qo_bytes)

    def test_fp32_kv_roundtrip_is_accounted(self) -> None:
        spec = self.spec_of("quantization/kv_quant_pack")
        shape = spec["shapes"]["target"]
        one_way = shape["rows"] * shape["n_kv_heads"] * shape["head_dim"] * FP32
        self.assertEqual(bench.logical_bytes_moved(spec), 2 * one_way, "read + write at FP32")
        self.assertEqual(bench.logical_bytes_moved(spec), int(spec["bytes_moved_target"]))
        prefill = self.spec_of("attention/qsa_prefill_fa2")
        p_shape = prefill["shapes"]["target"]
        kv_reads = 2 * p_shape["seq_len"] * p_shape["KV_heads"] * p_shape["D"] * FP32
        qo_traffic = 2 * p_shape["seq_len"] * p_shape["Q_heads"] * p_shape["D"] * FP32
        self.assertEqual(bench.logical_bytes_moved(prefill), kv_reads + qo_traffic)

    def test_gather_pools_cap_at_full_extent(self) -> None:
        grouped = self.spec_of("moe/grouped_moe_fp4")
        shape = {**grouped["shapes"]["target"], "tokens": 16}
        dense = bench.logical_bytes_moved(grouped, {**shape, "tokens": 64})
        self.assertEqual(
            bench.logical_bytes_moved(grouped, shape),
            dense - 2 * (64 - 16) * 2048 * FP32 - (64 - 16) * 4 * (4 + FP32),
            "tokens*top_k >= n_experts touches the entire expert pool exactly once",
        )
        self.assertEqual(bench.logical_bytes_moved(grouped, {**shape, "tokens": 16}), 302252544)
        mxfp4 = self.spec_of("moe/mxfp4_eaq_moe_gemv")
        self.assertEqual(
            bench.logical_bytes_moved(mxfp4, {**mxfp4["shapes"]["target"], "num_tokens": 32}),
            241174016,
            "slots beyond n_experts must not double-count experts",
        )

    def test_scaling_families_at_second_geometry(self) -> None:
        for algo_key, variants in SECOND_GEOMETRY_BYTES.items():
            spec = self.spec_of(algo_key)
            for override, expected_fn in variants:
                shape = {**spec["shapes"]["target"], **override}
                with self.subTest(algo=algo_key, shape=override):
                    self.assertEqual(bench.logical_bytes_moved(spec, shape), expected_fn(shape))

    def test_sweep_base_geometry_reconciles_with_bench_target(self) -> None:
        base_ctx = {
            "attention/qsa_decode": 4096,
            "attention/qsa_prefill_fa2": 2048,
            "attention/qsa_verify_sparse": 4096,
            "recurrence/gdn_prefill_flashqla": 1024,
            "quantization/kv_quant_pack": 64,
        }
        for algo_key, ctx in base_ctx.items():
            spec = self.spec_of(algo_key)
            built = context_sweep.CTX_ALGO_BUILDERS[algo_key](ctx, dict(spec["shapes"]["target"]))
            with self.subTest(algo=algo_key):
                self.assertEqual(
                    bench.logical_bytes_moved(spec, built),
                    bench.logical_bytes_moved(spec),
                )

    def test_logical_gbps_rate_and_unknown_counts(self) -> None:
        self.assertAlmostEqual(bench.logical_gbps(2097152, 10.0), 209.7152)
        self.assertIsNone(bench.logical_gbps(2097152, None))
        self.assertIsNone(bench.logical_gbps(2097152, 0.0))
        self.assertIsNone(bench.logical_gbps(0, 10.0))

    def test_sweep_publishes_logical_label_with_physical_unknown(self) -> None:
        lat_us = 8.0
        spec = self.spec_of("attention/qsa_decode")

        def fake_exec(so_path: Path, spec_arg: dict, verify_inputs: dict, shape: dict, **kw: Any) -> dict:
            return {"device_available": True, "ok": True, "out": [], "bench_gpu_us": lat_us, "bench_shape_used": shape}

        builders = {"attention/qsa_decode": lambda ctx, base: {**base, "seq_len": ctx}}
        compile_res = {"compiled": True, "so_path": "/tmp/arena_logical.so", "spills_bytes": 0}
        with mock.patch.object(context_sweep, "CTX_ALGO_BUILDERS", builders), \
                mock.patch.object(bench, "compile_cuda_shared_runner", return_value=compile_res), \
                mock.patch.object(bench, "execute_cuda_runner", side_effect=fake_exec):
            points = context_sweep.sweep_context_lengths(ctx_lengths=[4096])["attention/qsa_decode"]

        self.assertEqual(len(points), 1)
        point = points[0]
        logical_bytes = bench.logical_bytes_moved(spec, {**spec["shapes"]["target"], "seq_len": 4096})
        self.assertEqual(point["logical_bytes_moved"], logical_bytes)
        self.assertEqual(point["logical_gbps"], round((logical_bytes / lat_us) / 1e3, 2))
        self.assertIsNone(point["physical_dram_gbps"], "unmeasured physical traffic must stay None")
        self.assertEqual(point["gbps"], 524.29, "legacy gbps label keeps its historical basis")

    def test_benchmark_result_separates_logical_from_physical(self) -> None:
        champ = ARENA_ROOT / "algorithms" / "quantization" / "wht_hadamard" / "backends" / "cuda_sm121" / "champion.cu"
        spec = self.spec_of("quantization/wht_hadamard")
        bench_shape = bench.resolve_bench_shape(spec)
        ref_out = [0.5, -0.25]

        def fake_exec(so_path: Path, spec_arg: dict, verify_inputs: dict, shape: dict, **kw: Any) -> dict:
            return {"device_available": True, "ok": True, "out": ref_out, "bench_gpu_us": 10.0, "bench_shape_used": shape}

        def fake_compile(algo_id: str, spec_arg: dict, backend: str, kernel_path: Path, tmp_dir: Path, tag: str) -> dict:
            return {"compiled": True, "compiler": "nvcc", "spills_bytes": 0, "so_path": str(tmp_dir / f"{tag}_gpu.so")}

        with mock.patch("bench.shutil.which", return_value="/usr/local/bin/nvcc"), \
                mock.patch("bench._load_or_run_oracle", return_value=(8.0, ref_out)), \
                mock.patch("bench.compile_cuda_shared_runner", side_effect=fake_compile), \
                mock.patch("bench.execute_cuda_runner", side_effect=fake_exec), \
                mock.patch("bench.run_dispatch_parity_gate", return_value={"status": "self_deterministic"}):
            res = bench.run_benchmark(
                algo_id="quantization/wht_hadamard",
                submission_path=champ,
                backend="cuda_sm121",
                arena_root=ARENA_ROOT,
                warmup=1,
                iters=3,
            )

        self.assertTrue(res["passed"], res.get("reason"))
        self.assertEqual(res["logical_bytes_moved"], 2097152)
        self.assertEqual(res["logical_gbps"], 209.7)
        self.assertEqual(res["throughput"], "209.7 GB/s")
        self.assertEqual(res["bytes_moved_target"], 2097152, "spec constant stays informational, unmodified")
        self.assertIsNone(res["physical_dram_bytes"])
        self.assertIsNone(res["physical_dram_gbps"])


if __name__ == "__main__":
    unittest.main()
