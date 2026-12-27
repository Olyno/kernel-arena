# Cauchy-Schwarz Ball-Bound Page Pruning, Prefill Preemption, and S3-FIFO NVMe KV Design

SPDX-License-Identifier: Apache-2.0

## 1. 0-ULP Cauchy-Schwarz Ball-Bound Page Pruning

For each fixed-size KV page $p$ containing keys $\{k_{p,j}\}_{j=0}^{m-1} \subset \mathbb{R}^D$, the page builder precomputes and stores:

- Centroid $c_p = \frac{1}{m} \sum_j k_{p,j}$ (accumulated in FP64, rounded to FP32).
- Centroid norm $\|c_p\|_2$ rounded upward via `nextafterf`.
- Enclosing ball radius $r_p = \max_j \|k_{p,j} - c_p\|_2$ against the stored FP32 centroid, rounded upward via `nextafterf`.

For any query $q \in \mathbb{R}^D$ and any key $k \in B(c_p, r_p)$:

$$q^\top k = q^\top c_p + q^\top (k - c_p) \le q^\top c_p + \|q\|_2 \, r_p.$$

To guarantee strict 0-ULP safety under IEEE-754 FP32 rounding, the runtime adds Higham's reduction rounding slack $\gamma_D = \frac{D u}{1 - D u}$ ($u = 2^{-24}$, scaled with a $4\times$ safety factor) and rounds the final bound upward by 4 ULPs:

$$\mathrm{ub}_p(q) = \mathrm{round\_up}\!\left(q^\top c_p + \|q\|_2 r_p + \gamma_D \|q\|_2 (\|c_p\|_2 + r_p)\right).$$

**Pruning invariant:** A seed pass selects the highest-centroid-score pages, evaluates exact FP32 scores on those seed tokens, and sets $\tau$ to the exact $k$-th largest score among them (or $-\infty$ when fewer than $k$ seed tokens exist). Because any $k$-th largest value over a subset is $\le$ the global $k$-th largest value, any page satisfying $\mathrm{ub}_p(q) < \tau$ (strict inequality, preserving exact ties) cannot contain any global top-$k$ token. Surviving pages are evaluated with the exact same `warp_dot_f32` reduction as the full scan, yielding bit-identical FP32 scores and 1.0000 recall across all distributions (clustered, uniform, and adversarial hidden-outlier pages).

**Caller-owned workspace:** All intermediates (`c_scores`, `ub_scores`, `survivor_ids`, `survivor_count`, `q_norm`, `tau`, `is_seed`) live in a single 256-byte-aligned workspace sized by `csa2_ball_workspace_bytes(num_pages)`, keeping the kernel pipeline CUDA Graph capture-safe and multi-stream isolated.

## 2. Short-Request Prefill-Chunk Preemption

Long prefills (e.g., 20K–128K tokens) can monopolize unified-memory bandwidth and stall interactive decode or short incoming prompts for seconds. The scheduler prevents head-of-line blocking with bounded chunk preemption:

1. **Chunk budget (`C_prefill`):** Split every prefill request into fixed-size chunks (e.g., 256–512 tokens) whose wall-clock duration stays within the target interactive decode round budget.
2. **Safe preemption boundaries:** Preemption occurs strictly *between* completed chunks after the chunk's KV pages and page-ball metadata (`centroid`, `c_norm`, `radius`) are committed and visible on the request's stream. No mid-layer activation checkpointing is required.
3. **Priority & anti-starvation:**
   - Interactive decode requests and short prefills (`remaining_tokens <= S_short`) take priority over suspended long prefills at every chunk boundary.
   - Each yielded long prefill accumulates a deterministic aging credit per skipped quantum; once credit exceeds `max_wait_quanta`, it unconditionally executes one chunk to guarantee bounded tail progress and zero starvation.
4. **KV-page pinning:** Active KV pages of a suspended request stay pinned (or marked `in_flight` to prevent eviction). If host/NVMe pressure forces demotion, only sealed pages behind the active sliding window may spill asynchronously.

## 3. S3-FIFO NVMe KV-Cache Policy

Long-context serving exhibits heavy one-hit scan pollution where traditional LRU wastes DRAM/NVMe cache capacity on single-use prompt blocks and suffers lock contention. An S3-FIFO (Small + Main + Ghost) cache eliminates both issues with $O(1)$ amortized transitions:

- **Small queue (`S`, ~10% of capacity):** FIFO queue admitting all newly sealed KV pages with a 2-bit saturating visit counter `freq` initialized to `0`.
- **Main queue (`M`, ~90% of capacity):** FIFO queue for reused pages.
- **Ghost queue (`G`, metadata only, sized to `M`):** Stores only page hash signatures of evicted `S` pages (no KV payload).

### Eviction & Promotion Rules
1. **Hit:** Increment `freq = min(freq + 1, 3)`. No list relinking or write lock required.
2. **Insert (miss):**
   - If the page signature is in `G`, insert directly into `M` (re-referenced page).
   - Otherwise insert into `S`.
3. **Evict from `S` (when `S` is full):**
   - Pop head page `p`.
   - If `p.freq >= 1`, reset `p.freq = 0` and promote `p` to the tail of `M`.
   - Otherwise record `p`'s signature in `G` and evict `p` (writing out to NVMe if dirty, coalesced into 4 KiB / 2 MiB aligned extents).
4. **Evict from `M` (when `M` is full):**
   - Pop head page `p`.
   - If `p.freq > 0`, decrement `p.freq -= 1` and re-insert at the tail of `M`.
   - Otherwise evict `p`.

### Interaction with Ball-Bound Pruning
Keep page ball metadata (`centroid`, `c_norm`, `radius`) resident in GPU/DRAM even when the full KV payload of a cold page is demoted to NVMe. The GPU evaluates `csa2_ball_ub_k` directly against resident metadata and issues NVMe reads **only** for unpruned surviving pages, eliminating wasted PCIe/NVMe bandwidth on provably non-top-$k$ pages.
