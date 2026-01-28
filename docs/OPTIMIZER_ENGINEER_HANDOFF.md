# Optimizer Engineer Handoff (ralph_loop / harness)

**Date:** 2026-01-27  
**Repo:** `font_maker_2` (`triton_attempts/`)  
**Goal:** Make the benchmark harness enforce “no cheating” for precision/packing ideas while keeping the search space **open-ended** (not a fixed lane enum), and support both SANA + PixelDiT Hourglass workloads.

## TL;DR

- The loop now has explicit **objective mode**: `train` (fwd+bwd) vs `infer` (fwd only).
- Prompts use an open-ended **strategy contract**: `axis` (free tags) + `hypothesis` (falsifiable) + `novelty` (low/medium/high), with a **forced novelty** rule when a kernel plateaus.
- “No-cheat” for quant/packing is enforced by a **prepare/run benchmark contract** (hot vs amortized) instead of requiring agents to manually log sub-timers.
- Current microbenches do **not** include optimizer step by default; we have a helper (`bench_contract.py`) to add true **full-step** timing cleanly when needed.

## Key files changed/added

- Prompts:
  - `triton_attempts/prompt_template.md`
  - `triton_attempts/prompt_template_hourglass.md`
- Contract doc:
  - `triton_attempts/HARNESS_CONTRACT.md`
- New helper (prepare/run contract + anti-cache cycling):
  - `triton_attempts/bench_contract.py`
- Loop injection improvements:
  - `triton_attempts/run_agent_loop.sh` (prints `recent_axis=...` per kernel from `short_description axis=...`)
- Objective support in benches:
  - `triton_attempts/bench_base_modal.py` (already had objective; baseline sweep verified)
  - `triton_attempts/bench_hourglass_base_modal.py` (objective support already)
  - `triton_attempts/bench_sana_attn_modal.py` (added `--objective train|infer`, CUDA-event timing)

## What “objective” means (important)

- `objective=train`
  - Bench times **forward + backward** per iteration (e.g. `out.sum().backward()`), typically with `zero_grad(set_to_none=True)` between iterations.
  - This is **NOT** a full training step: it does **not** include `optimizer.step()`.
- `objective=infer`
  - Bench times **forward only**.

If you need **full-step** (optimizer + refresh/pack), use the prepare/run contract below.

## No-cheat benchmark contract (prepare/run)

The key principle is: **anything required per iteration must be inside the timed callable**.

- `prepare()`:
  - Only for state that’s legitimately cacheable (packing static weights for inference; one-time autotune; layout prepack).
- `run()`:
  - Must include all per-iteration overhead: activation quant, casts, layout converts, dequant, etc. (either explicitly or fused into the kernel).

The harness measures:
- **hot_ms**: time of `run()` after one-time `prepare()` (steady state).
- **amortized_ms(K)**: time of `(prepare + K * run) / K` for a fixed K (default guidance: K≈50).

Helper implementation:
- `triton_attempts/bench_contract.py`:
  - `bench_prepare_run(prepare=..., run=..., prepare_each_iter=...)`
  - `cycle_callables([...])` to cycle a small pool of prebuilt input closures (prevents accidental caching without charging input-gen time).

### Dynamic weights (training) rule

If weights change each step (normal training), then any repack/refresh required to keep compute weights in sync must be included **each step**:
- Benchmark as `prepare_each_iter=True` (or add a true full-step function that includes optimizer update).
- Do not allow “prepare outside the clock” across iterations for dynamic weights unless the candidate has an explicit incremental update mechanism (and it’s benchmarked).

## Prompt contract (open-ended strategy discovery)

Each attempt declares:
- `axis`: 1–3 free tags (examples: `layout`, `algorithm`, `precision`, `backend`, `scheduling`, `caching`, `numerics`, etc.)
- `hypothesis`: falsifiable prediction (“If we do X, total ms drops by >=Y% because Z”)
- `novelty`: low/medium/high (tiling vs algorithmic vs new axis/backend idea)

Plateau/forced novelty:
- If `attempts_since_best >= 5` for a kernel, the next attempt must be `novelty: high` and introduce an axis tag not seen recently.
- When plateaued, the prompt now requires proposing **3 hypotheses from 3 different axes** (at least one new), then picking one to implement.

Logging convention (so the loop can surface axes):
- Put `axis=tag1,tag2` in `short_description` in `logs.csv`.

## Smoke test results (Modal H100)

These were run to verify harness plumbing (objective + baseline sweep):

1) SANA GLUMBConv (tiled, train), baseline sweep:
- Command:
  - `modal run triton_attempts/bench_base_modal.py --case glumbconv --shape tiled --baseline-sweep --objective train`
- Best variant:
  - `memfmt=channels_last pwimpl=conv total=0.821 ms`

2) SANA attention (full, infer):
- Command:
  - `modal run triton_attempts/bench_sana_attn_modal.py --case cross_sdpa --shape full --objective infer`
- Result:
  - `total=0.161 ms (infer)`

## What I expect you (optimizer engineer) to add next

1) Add “full_step” timing mode to one or both base benches (SANA + Hourglass)
- Wrap **exactly what training does** inside the timed callable:
  - forward
  - loss
  - backward
  - optimizer.step()
  - zero_grad
  - and any required refresh/prepare for packed weights
- Use CUDA events for GPU time, and optionally wall time for CPU-heavy prepare paths.
- Recommended implementation pattern: use `bench_contract.py` inside the Modal function (cheap).

2) For precision/quant experiments, require candidates to expose `prepare()` and `run()`
- Keep quant/dequant costs inside `run()` (or fused in the kernel).
- For “training” quant: either do `prepare_each_iter` or declare/benchmark refresh cadence.

3) Optional robustness knobs (if you see suspicious wins)
- Cycle between 4–8 prebuilt inputs using `cycle_callables([...])`.
- Randomize order when sweeping configs (already done in `bench_base_modal.py --baseline-sweep`).

## Notes / limitations

- The harness/prompt enforces fairness by contract, but it can’t prevent every trick; if you suspect caching artifacts, use `cycle_callables`.
- Some Modal clients reject `@app.function(..., mounts=...)`; attempt benches often use `image.add_local_dir(...)` as the fallback.

