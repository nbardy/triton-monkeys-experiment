# PixelDiT Hourglass Microbench Brief (Overnight)

Goal: improve **H100 fwd+bwd latency** (lower `total_ms`) for representative PixelDiT
HourglassTileDiT blocks at real sheet-mode shapes (B=104 tiles; token grids 24/12/6/3).

This repo’s “PixelDiT” benchmark is the Modal microbench harness:
- `bench_hourglass_base_modal.py`
- Context doc: `docs/HOURGLASS_CONTEXT.md`

## Benchmark commands (use these; keep runs cheap)

Pick **one primary benchmark** for your attempt, and optionally run 1–2 secondary checks.

Primary (recommended):
```bash
modal run bench_hourglass_base_modal.py --case convmixer --stage k24 --objective train
```

Secondary (optional):
```bash
modal run bench_hourglass_base_modal.py --case global_attn --stage k12 --objective train
modal run bench_hourglass_base_modal.py --case token_mixer --stage k3 --objective train
modal run bench_hourglass_base_modal.py --case text_adapter --ctx-batch 1 --objective train
modal run bench_hourglass_base_modal.py --case perceiver_q --ctx-batch 1 --objective train
```

If you need more stable numbers, increase iters/warmup (but keep it reasonable):
```bash
modal run bench_hourglass_base_modal.py --case convmixer --stage k24 --objective train --iters 80 --warmup 20
```

## Score (required; higher is better)

The harness prints:
`fwd: X ms  bwd: Y ms  total: Z ms`

Compute:
- `score = 1000.0 / total_ms`  (metric: `1/ms`)

If you do an explicit A/B in the same run (preferred for tiny deltas):
- `score = baseline_total_ms / candidate_total_ms`  (metric: `speedup`)

## Correctness gate (required)

No “wins” without correctness.

Minimum bar for this target:
- if you implement a custom kernel or rewrite math, compare outputs (and grads if training) vs the PyTorch reference at the same shape and dtype.

Cache-policy-only changes (`cache_modifier`, `eviction_policy`) should preserve exact numerics; treat any diff as a bug.

## Scope / rules

- Default: keep changes inside your attempt folder under `<RUN_DIR>/attempts/...` (copy the bench into your attempt if needed).
- If you must touch shared files (e.g. `bench_hourglass_base_modal.py`), you must:
  - explain why in your note
  - include them in `ralph record` via `--extra-file`
