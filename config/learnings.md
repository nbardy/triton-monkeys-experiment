# Triton Learnings (Empirical, Lean)

This is a **living, empirical** doc for the SANA tiled-speed workstream.

- Keep this doc **lean** and **actionable**.
- Per-attempt deep dives belong in `triton_attempts/agent_notes/*.md`.
- Only the **head** of this file is auto-injected into `ralph_loop` prompts (to keep prompts small).

**Meta-reasoning docs** (how to think, not just what to try):
- `META_REASONING_PRINCIPLES.md` - Domain-independent reasoning principles
- `REASONING_PATTERNS_THESIS.md` - Task-specific patterns from Round 1-2
- `KERNEL_OPTIMIZATION_THESIS.md` - Technical findings synthesis
- `RALPH_ARCHITECTURE.md` - System architecture and prompt flow

## Round 2 Targets (2026-01-26)

| Kernel | Where | Expected Win | Effort |
|--------|-------|--------------|--------|
| `rmsnorm_qkv_fused` | Transformer blocks | ~5-8% | Medium |
| `rmsnorm_mlp_fused` | Transformer blocks | ~5-8% | Medium |
| `dwconv_film_gn_fused` | Stem/Refine (8 blocks at 96x96) | ~10-15% on those blocks | High |

## Current Principles (what to try first)

1. **Start from the real shapes** (SANA tiled `B=104,H=W=3` vs full `B=1,H=39,W=24`) and measure **fwd + bwd**.
2. **Avoid atomics in backward** when possible; prefer **two-stage reduction** (split partials -> reduce).
3. **Fuse only when you can prove wins**: small pointwise fusions can easily lose to PyTorch (kernel launch + memory traffic).
4. **Minimize Modal overhead**:
   - Use `Mount.from_local_dir(...)` for attempt code instead of `Image.add_local_dir(..., copy=True)`.
   - Keep benches cheap (<=50-200 iters, short warmup, no full training).
5. **Correctness before speed**:
   - For fwd: `max/mean` diff vs reference.
   - For bwd: check `dx`, `dw`, `db` diffs; use fp32 micro-shapes if needed.

## Learnings from Round 1 (archived: `_archive/2026-01-23_round1/`)

- **Depthwise 3x3 backward**: Reduction-style grad accumulation (no atomics) is the main lever. Best: 0.2895 ms.
- **LN + modulation**: FMA-friendly rewrites help (`a*(1+b)->a+a*b`); backward regresses with atomics for table grads. Best: 0.2763 ms.
- **Pointwise gate fusion**: Sensitive to tiling/warps/dtype; often loses to PyTorch for simple ops. Best: 0.2578 ms (still slower than torch).
- **num_stages tuning**: Decoupling fwd/partial/reduce stages can give small wins.
- **exp2-based sigmoid**: Neutral or no win vs `tl.sigmoid`.

## How To Add New Learnings

In each attempt note (`<NOTE_PATH>`), include:

```md
## Global learnings
- <1-3 bullets, surprising/important only>
```

`commit_attempt.sh` will automatically append those bullets to the **append-only** section below.

---

## Recent learnings (append-only, auto-populated)

### Round 2 Key Findings (2026-01-27)

**Surgical Fusion Wins:**
- Don't compete with cuBLAS matmuls—fuse only the normalization glue
- Best approach: Triton computes stats, applies them in matmul K-loop, keeps cuBLAS for GEMM
- Save minimal state for backward (`inv_rms`, `y_in`), not full intermediate tensors

**bf16 Numerics Are Fragile:**
- Cast order matters: `bf16(a) + bf16(b)` ≠ `bf16(a + b)` for gradient matching
- To match PyTorch exactly, replicate data type transitions at each step
- Weight grads must be exact (accumulate over training); dx can tolerate 1-2 ULP

**Atomics Reversal:**
- Round 1 said "avoid atomics"—true for high-contention patterns (conv grad_w)
- Round 2 found atomics **faster** for RMSNorm dgamma when K is large (low contention)
- Rule: Atomics are fine when output_dim >> num_writers

**Parallelism Has Overhead:**
- More kernels ≠ more speed when individual ops are sub-millisecond
- Kernel launch overhead (~5-10μs) can dominate
- 2-stage reductions lost to single-kernel atomic approach

**Config Is Shape-Dependent:**
- Tiled (B=104, S=9): best `bwd_block_k=256`
- Full (B=1, S=936): best `bwd_block_k=128`
- Don't hard-code; autotune or provide defaults

