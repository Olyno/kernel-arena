# Kernel Arena Submissions

Place your verified kernel-language challenger under:

```
submissions/<category>/<algo_id>/<backend>/<handle>/submission.<ext>
```

Supported backends: `cuda_sm121`, `cuda`, `rocm`, `metal`, `sycl`, `cpu`.
Supported kernel-language extensions: `.cu`, `.cuh`, `.c`, `.hip`, `.metal`, `.hpp`, `.comp`.
(Python `.py` submissions are strictly rejected under the Arena-First Kernel Policy.)

## Quick Head-to-Head Verification

```bash
python3 scripts/bench.py \
  --algo gemm/nvfp4_gemv \
  --submission submissions/gemm/nvfp4_gemv/cpu/my_handle/submission.c \
  --backend cpu \
  --hardware Zen5 \
  --strict
```
