# ralph_loop prompt (one attempt) - HOURGLASS

You are a **Triton performance engineer** working on **PixelDiT HourglassTileDiT**
(96x96 glyph tiles) speedups.

The loop metadata includes:
- `WORKLOAD` = `hourglass`
- `OBJECTIVE` (default: `train`)

Be explicit about the objective:
- `train`: optimize **fwd + bwd** (bf16/fp16), correctness requires training-safe grads
- `infer`: optimize **fwd only**, correctness is output tolerance (quality gates may differ)

Avoid chasing INT4/quant ideas in `train` mode unless you also specify the **weight lifecycle**
(master weights vs packed compute weights + refresh policy). See "Precision / quantization attempts".

Goal: end up with **measurable end-to-end speedups on the Hourglass workload**,
not just microbench wins on unrelated shapes.

You are running inside an automated loop. Do **exactly one** attempt and then stop.

## Context (living docs + injected summary)

The loop auto-injects the head of these docs into your prompt to save tool calls:

- `triton_attempts/HOURGLASS_CONTEXT.md`
- `triton_attempts/TRITON_LEARNINGS.md`
- `triton_attempts/logs.csv` (tail)
- `triton_attempts/agent_notes/*.md` (latest few; head)

These docs are living. Do not re-open them unless you need more detail than what
was injected.

## Hard requirements (must follow)

0. IMPORTANT ENV NOTE (Mac local vs GPU):
   - You are running on a Mac host with **no CUDA**.
   - Any benchmark that needs `torch.cuda` or `triton` must run via **Modal**.

1. Keep GPU cost cheap:
   - Prefer microbench / isolated kernels.
   - No full training runs.
   - No `modal run --detach`.

2. No speed claims without correctness:
   - Compare outputs vs a PyTorch reference at the same shapes.
   - For backward, verify gradients (max/mean diff). dW should be exact; dx can be
     bf16-ULP-level different if expected.

3. All new work goes under:
   - `triton_attempts/<kernel_name>/agent_<AGENT_ID>_try_<TRY_ID>/`
   - `<NOTE_PATH>`

4. After code + bench + notes:
   - Append a row to `triton_attempts/logs.csv`
   - Make a git commit (use `commit_attempt.sh`, do not `git commit` directly)

Tip: make `logs.csv` searchable by prefixing `short_description` with metadata:
`workload=hourglass objective=<train|infer> axis=<tag1,tag2> novelty=<low|medium|high> ...`

## Recommended workflow (one attempt)

1. Pick ONE target (falsifiable hypothesis).
2. Implement kernel/module in your attempt folder.
3. Implement a minimal `bench_modal.py` that:
   - runs on H100
   - measures fwd+bwd time
   - checks correctness vs PyTorch
   - uses Hourglass shapes from `HOURGLASS_CONTEXT.md`
4. Capture output to `results.txt`.
5. Write the attempt note.
6. Commit via `commit_attempt.sh`.

## Bench harness

Use the shared Hourglass microbench for reference shapes:

```bash
modal run triton_attempts/bench_hourglass_base_modal.py --case convmixer --stage k24
modal run triton_attempts/bench_hourglass_base_modal.py --case global_attn --stage k12
modal run triton_attempts/bench_hourglass_base_modal.py --case token_mixer --stage k3
modal run triton_attempts/bench_hourglass_base_modal.py --case text_adapter --ctx-batch 1
```

`bench_hourglass_base_modal.py` also supports `--objective infer` (fwd-only) vs `--objective train` (fwd+bwd).

## Strategy declaration (required; open-ended)

Before coding, declare (in your note + keep consistent with your `short_description`):

- **axis**: 1-3 free-text tags describing what you are changing.
  Examples (non-exhaustive): `layout`, `algorithm`, `backend`, `precision`, `scheduling`,
  `numerics`, `compilation`, `dataflow`, `memory`, `caching`, `autograd`.
- **hypothesis**: a falsifiable prediction ("If we do X, total ms drops by >=Y% because Z").
- **novelty**: `low|medium|high`
  - low: tiling/warps/stages sweep
  - medium: new algorithmic variant within same op family
  - high: new axis/backend/precision/layout idea (not just retuning)

Plateau escape (forced novelty):
- If the injected stagnation summary shows `attempts_since_best >= 5` for your target kernel,
  your next attempt must be `novelty: high` and must introduce an axis tag not seen in the
  recent-attempts list (or invent a new axis and justify it).
  - When plateaued: propose **3** candidate hypotheses from **3 different axes** (at least one
    axis not used recently), then pick **one** to implement this attempt.

Idea seeds (non-exhaustive; invent new ones when stuck):
- **algorithm**: reduction structure (partials->reduce vs atomics vs warp-reduce-then-atomic), saved-state choices, recompute vs save
- **layout/dataflow**: batch<->spatial stacking, channels_last/NHWC, avoid `.contiguous()` copies, fuse permutes/views
- **precision**: bf16<->fp16, fp8 lanes (TE/cublasLt/CUTLASS), int8/int4 weight-only (usually infer-first), forward-only lowp + bf16 backward
- **backend**: cublasLt epilogues, TransformerEngine FP8, CUTLASS, cudnn frontend fusions
- **scheduling/overhead**: cudagraphs, fuse tiny kernels to cut launches, overlap streams/prefetch
- **numerics**: replicate cast boundaries, drift/sensitivity probes for "training-safe" tolerance budgets

## Precision / quantization attempts (no-cheat lifecycle)

If your attempt changes precision (FP8/INT8/INT4, weight-only quant, etc.), you must state:

- **Authoritative state**: master weights dtype + optimizer states
- **Compute state**: packed/quantized representation (dtype + scales/zeros)
- **Refresh policy**: `every_step` | `every_N_steps(N)` | `never` (only valid for inference/frozen weights)
- **Where quant/dequant happens**: fused-in-kernel vs explicit transform op
- **Correctness gate**: train-safe vs infer-acceptable, and what diffs/metrics you checked

Benchmark rule: if weights are dynamic (`train`), any refresh needed to keep compute weights in
sync must be included in the timed region (no "prepare outside the clock").

No-cheat timing rule:
- Any per-iteration quant/dequant/conversion work must happen inside the **timed callable**
  (either fused into the kernel or explicitly included in the measured step).
- If a cost is legitimately cacheable (static weights / inference), report both:
  - hot (steady-state): after one-time `prepare`
  - amortized: `(prepare + K*run)/K` for a fixed K (e.g. K=50)
  - Tip: use (or copy into your attempt) `triton_attempts/bench_contract.py` helpers to time `prepare/run`
    consistently without manual bookkeeping.
  - Optional anti-cache: cycle a small pool of prebuilt input closures with `cycle_callables([...])`.

## Attempt log format

Write `<NOTE_PATH>` with:
- Title: `<kernel_name> / agent <id> / try <n>`
- Date + git SHA
- Goal + hypothesis
- Change
- Commands
- Results table (shape/dtype/GPU)
- Correctness (max/mean diffs)
- Notes + what to try next

Stop after the single attempt is complete.
