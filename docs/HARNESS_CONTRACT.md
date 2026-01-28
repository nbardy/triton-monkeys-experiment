# Harness Contract (Design Notes)

This is a lightweight spec for evolving `triton_attempts/` into an **open-ended strategy search**
while keeping benchmarks **fair** and results **comparable**.

## 1) Objective (train vs infer)

Every benchmark/attempt must declare an objective:

- `objective=train`
  - Measure: **forward + backward** (and optionally optimizer step when relevant)
  - Correctness: training-safe (grads check; dW should be exact-ish)
  - Dtypes: bf16/fp16 (master weights may be fp32)

- `objective=infer`
  - Measure: **forward only**
  - Correctness: output tolerance / quality gates (not exact gradients)
  - Dtypes may include fp8/int8/int4 if quality passes

In the ralph loop, set `RALPH_OBJECTIVE=train|infer` (default `train`).

## 2) Strategy declaration (open-ended; encourages new categories)

Avoid freezing the search space with rigid “lanes”. Instead each attempt declares:

- **axis** (1-3 free-text tags): what changed.
  - Examples (non-exhaustive): `layout`, `algorithm`, `backend`, `precision`, `scheduling`,
    `numerics`, `compilation`, `dataflow`, `memory`, `caching`, `autograd`.
- **hypothesis** (falsifiable): “If we do X, total ms drops by >=Y% because Z.”
- **novelty**: `low|medium|high`
  - low: tiling/warps/stages retune
  - medium: algorithmic variant within same op family
  - high: new axis/backend/precision/layout idea (not just retuning)

Plateau escape (forced novelty):
- If a kernel shows `attempts_since_best >= N` (currently N=5 in the prompts), the next attempt on
  that kernel must be `novelty: high` and introduce an axis tag not seen in the recent-attempts list
  (or invent a new axis and justify it).

## 3) Fairness: “no-cheat” timing via a benchmark contract

Many optimizations build derived/cached state:
- autotune caches
- packed layouts
- quantized / packed weights

The harness should enforce “no cheating” by timing a **contracted step**, not by trusting self-reporting.

### Contract idea: `prepare()` + `run()` and two scores

Candidates that have cacheable setup implement two callables:

1. `prepare(state)` builds any derived representation that is legitimately cacheable.
2. `run(inputs, state)` performs the measured work and must include any per-iteration overhead
   required in real usage (casts, quant/dequant, layout conversions, etc.).

The harness reports two canonical numbers:

- **hot_ms**: time of `run()` in steady state (after one-time `prepare()`).
- **amortized_ms(K)**: time of `(prepare + K * run) / K` under a fixed K (e.g. K=50).

This generalizes beyond quantization (layout prepack, compile warmups, etc.).
Implementation helper: `triton_attempts/bench_contract.py` contains small timing utilities for this pattern.

### Practical anti-cheat note (derived work must live in the contract)

To avoid “hidden work” outside timing:
- Anything that depends on **per-iteration activations** (activation quant, per-iter casts/layout converts,
  dynamic scaling, etc.) must occur inside `run()` (or inside the kernel it calls).
- `prepare()` is only for state that is legitimately cacheable under the objective (typically static weights
  in inference, or one-time autotune/packing). If a candidate needs refresh on changing weights, benchmark it
  as `prepare_each_iter` / `full_step` (next section).

Optional (when you suspect caching shenanigans or want robustness):
- Vary inputs across iterations (cycle through a small precomputed pool) so “cache output from last iter”
  doesn’t look like a speedup.

### Training weights (dynamic): refresh must be inside the clock

For `objective=train`, weights usually change each step. That means:

- If the compute representation depends on weights (fp8/int8/int4 packing, etc.),
  any refresh/repack needed to keep compute weights in sync must be included per step.
- In practice, benchmark one of:
  - `full_step_ms`: time of `prepare(); run(); optimizer_step()` each iter, or
  - `prepare_each_iter_ms`: time of `prepare(); run()` each iter (if you’re excluding optimizer cost)

If a candidate claims it can refresh less frequently (`every_N_steps`), the benchmark must model that
policy explicitly (otherwise it’s not comparable).

## 4) Measurement conventions (sub-millisecond reality)

At sub-ms scale, always:
- warm up (>=1 full fwd+bwd if `train`)
- use CUDA event timing for GPU work; optionally also report wall-clock for CPU-heavy prep paths
- randomize sweep order when evaluating multiple candidates in one run

## 5) Current harness support

- SANA microbench: `triton_attempts/bench_base_modal.py`
  - Supports `--objective train|infer`
  - GLUMBConv supports `--baseline-sweep` and `pwimpl=stacked_conv` (batch->height trick)

- Hourglass microbench: `triton_attempts/bench_hourglass_base_modal.py`
  - Supports `--objective train|infer`
