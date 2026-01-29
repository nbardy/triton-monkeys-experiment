# PixelDiT Swarm Brief (Overnight ROI)

Goal: maximize **end-to-end training throughput** (it/s) by fixing the *boring high-ROI stuff* first:
`torch.compile` stability, graph breaks, CPU↔GPU syncs, shape bucketing, and optimizer step time.

This brief is injected into every attempt. Treat it as the source of truth for “what to do next”.

## Highest ROI targets (in order)

1. **Kill GPU sync + graph breaks in the hot path**
   - Typical culprits: per-step `.item()` / scalar extraction, Python branches depending on GPU values.
   - Rule: compute scalar metrics only on `log_every` steps, and keep bucket decisions on CPU.

2. **Make shapes static for `torch.compile` (avoid “many graphs”)**
   - Dynamic shapes + many variants can explode compile time and runtime variants.
   - If dynamic behavior is required: **bucket it** (keep-ratio buckets, timestep buckets, etc.) and compile per-bucket.

3. **Optimize the optimizer step**
   - 8-bit optimizers help memory more than speed in many regimes; don’t assume they’re fastest.
   - Add an `optimizer_type` switch and benchmark:
     - `bnb.optim.AdamW8bit` (baseline if memory-limited)
     - `torch.optim.AdamW(fused=True)` (often fastest if you have headroom)
     - optionally `torch.optim.AdamW(foreach=True)` (sometimes close)

4. **Confirm memory-bound, then reduce memory traffic**
   - If memory-bound: prioritize fewer reads/writes (fusion), bf16/fp16 activations, fewer materialized intermediates.

5. **Tile-mode specific bottleneck: pointwise projections / 1×1 convs**
   - Many-small-tiles patterns often get dominated by launch overhead + pointwise kernels.
   - Try reshape/stack tricks and layout fixes before writing new Triton kernels.

6. **Cut embedding I/O**
   - If embeddings are fp32 mmap and loaded every step: fp16 (or quantized) storage can reduce bandwidth.
   - Ensure dedup/broadcast paths are used (broadcast text ctx across tiles, avoid per-tile reload).

## What each attempt must report (scorecard)

- Before/after: `it/s` (or `step_ms`) in steady state (after warmup).
- Timer breakdown moved: `data`, `forward`, `backward`, `opt` (whatever the train loop logs).
- Graph status: graph-break count + top break reasons (if available).
- Correctness: no obvious loss/grad divergence vs baseline.

## Suggested concrete file targets (update for your repo)

If your codebase has known hot-path syncs (example pattern):
- `pixel_dit/train_fast.py`: per-step `.item()` / keep-ratio/bucket logic causing syncs and graph breaks.
- Bucketed compile logic: ensure it’s actually used and bucket count stays small.

