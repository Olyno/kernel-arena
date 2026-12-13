# Kernel Arena

An **Arena-First**, kernel-language-only optimization benchmark and Neo-Brutalist Astro leaderboard covering **21 real engine kernel domains across 9 categories** (`gemm`, `moe`, `attention`, `recurrence`, `norms`, `sampling`, `quantization`, `spec`, `vision_media`), with a highlighted **`SM121 (DGX Spark)` high-priority** tier alongside **CUDA**, **ROCm**, **Metal**, **SYCL**, and **CPU**.

## Arena-First Kernel Policy

1. **Existing Engine Algo Sync:** Every algorithm in `algorithms/<category>/<algo_id>/` maps directly in `spec.json` `"engine_sources"` to real implementations and houses standalone kernel-language champions (`champion.cu`, `champion.hip`, `champion.metal`, `champion.hpp`, `champion.c`) only for backends with real kernel code.
2. **Kernel Languages Only:** Submissions and champions MUST be written in kernel languages (`.cu`, `.cuh`, `.c`, `.hip`, `.metal`, `.hpp`, `.comp`). Python (`.py`) submissions and templates are strictly rejected.
3. **Head-to-Head vs Current Champion:** Every challenger in `submissions/<category>/<algo_id>/<backend>/<handle>/submission.<ext>` is compiled natively and benchmarked head-to-head against the current arena champion (`backends/<backend>/champion.<ext>`) and verified against the C99 reference oracle (`backends/cpu/champion.c`) before entering the engine.

## Active Engine Algorithms (21 across 9 Categories)

| Category / ID | Kernel | Priority | Backends |
| :--- | :--- | :--- | :--- |
| `gemm/nvfp4_gemv` | NVFP4 Group-Quantized GEMV | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `gemm/nvfp4_gemm` | NVFP4 Tensor-Core GEMM | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `gemm/fp8_gemv_gemm` | FP8 E4M3 / MXFP8 GEMV & GEMM | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `sycl`, `cpu` |
| `gemm/bf16_gemv_gemm` | BF16 Batched GEMV & Prefill GEMM | `sm121_priority` | `cuda_sm121`, `rocm`, `sycl`, `cpu` |
| `moe/grouped_moe_fp4` | Grouped MoE FP4 SwiGLU FFN | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `moe/topk_router` | Fused Softmax + Top-K Expert Router | `general` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `attention/qsa_decode` | Quantized Sparse-KV Decode Attn | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `attention/qsa_prefill_fa2` | Causal GQA FlashAttention-2 Prefill | `sm121_priority` | `cuda_sm121`, `cuda`, `metal`, `cpu` |
| `attention/qsa_verify_sparse` | Sparse Block-Indexed QSA Verify Attn | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `recurrence/gdn_step` | Gated DeltaNet Recurrence Step | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `recurrence/gdn_prefill_flashqla` | Chunked WY FlashQLA GDN Prefill | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `recurrence/short_conv` | 4-Tap Causal Depthwise Short Conv + SiLU | `general` | `cuda_sm121`, `cuda`, `metal`, `cpu` |
| `norms/rmsnorm_rope` | Fused RMSNorm + Partial RoPE | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `sycl`, `cpu` |
| `norms/hyper_mixer` | Fused Hyper-Connection Norm + Down Mix | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `sampling/vhead_bitplane` | Bitplane-Exact Vocab Head Argmax | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `sampling/fused_sampler` | Fused Temperature + Top-K + Top-P Sampler | `general` | `cuda_sm121`, `cuda`, `cpu` |
| `quantization/kv_quant_pack` | Per-Group Symmetric KV Quant & Pack (`KVCC` ABI) | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `quantization/wht_hadamard` | Fast Walsh-Hadamard Transform (Block-64) | `sm121_priority` | `cuda_sm121`, `cpu` |
| `spec/dflash2_dspine` | Speculative Tree Verification & Early Probe | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |
| `vision_media/vit_vision` | ViT Bilinear Pos-Embed + Fused Linear GELU | `general` | `cuda_sm121`, `cuda`, `rocm`, `cpu` |
| `vision_media/dit_video_attn` | Streaming Video DiT Mixed 4/8-Bit Attention (`ZenAttention`) | `sm121_priority` | `cuda_sm121`, `rocm`, `metal`, `cpu` |

## Local Testing & Workflow

1. **Sync-check all 20 algorithms & `engine_sources`:**
   ```bash
   python3 scripts/bench.py --sync-check
   python3 scripts/bench.py --list
   ```

2. **Benchmark a kernel-language challenger head-to-head against the current champion:**
   ```bash
   python3 scripts/bench.py \
     --algo gemm/nvfp4_gemv \
     --submission algorithms/gemm/nvfp4_gemv/backends/cpu/champion.c \
     --backend cpu \
     --hardware Zen5 \
     --strict
   ```

3. **Scaffold a brand-new kernel-language algorithm:**
   ```bash
   python3 scripts/new_algorithm.py \
     --category attention \
     --id zen_qsa \
     --title "Zen QSA Attention" \
     --priority sm121_priority \
     --backends cuda_sm121 rocm
   ```

4. **Run the unit test suite & build the Astro site:**
   ```bash
   python3 -m unittest discover -s tests -v
   bun install
   ASTRO_TELEMETRY_DISABLED=1 bun run build
   ```
