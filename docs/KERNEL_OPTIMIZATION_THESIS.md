# A Thesis on Triton Kernel Optimization: Lessons from Two Rounds of Systematic Experimentation

**Date:** 2026-01-27
**Scope:** Generalizable reasoning patterns for GPU kernel optimization
**Data Source:** 70+ logged attempts across 2 optimization rounds

---

## Abstract

This document synthesizes lessons learned from two rounds of Triton kernel optimization for the SANA transformer training pipeline. Round 1 targeted depthwise convolutions, LayerNorm+modulation, and gating fusion (55+ attempts). Round 2 targeted RMSNorm+QKV and RMSNorm+MLP fusion (18 attempts). Through systematic experimentation with parallel agents, we discovered several non-obvious patterns about when fusion helps, how bf16 numerics constrain implementation choices, and why some "obvious" optimizations fail. Critically, we found that learnings from one kernel type can **contradict** optimal strategies for another, highlighting the importance of empirical validation over theoretical reasoning.

---

## Part I: The Illusion of Obvious Wins

### 1.1 The cuBLAS Trap

One of the most costly early mistakes was attempting to write a fused matmul kernel from scratch. In try 3 of Round 2, agent 1 wrote a Triton forward pass that computed RMSNorm statistics while performing the QKV matmul. The result was **3x slower** than PyTorch:

```
| Shape | Baseline total (ms) | Triton total (ms) | Speedup |
|-------|---------------------|-------------------|---------|
| tiled | 0.741               | 2.211             | 0.335×  |
```

The fundamental error was assuming that "fusing two operations" automatically beats "two separate operations." cuBLAS matmuls on H100 are extraordinarily optimized—they use tensor cores, sophisticated tiling, and memory access patterns that take years of engineering to match. A naive Triton matmul cannot compete.

**The correct insight:** Don't fuse the matmul. Keep cuBLAS for GEMM operations. Fuse only the parts where PyTorch introduces unnecessary memory traffic—the normalization pass that writes intermediate tensors.

By try 5, both agents had converged on the winning strategy: compute RMSNorm statistics in Triton (avoiding the x_norm tensor write), but let cuBLAS handle the actual matmul. This "surgical fusion" approach yielded the 36% speedup in the final kernel.

### 1.2 The Parallelism Fallacy

A recurring temptation is to increase parallelism by splitting work across more thread blocks. In Round 2 try 8, agent 2 attempted to improve RMSNorm backward by replacing a 1D kernel (`grid=(m_blocks,)`) with a 2D-tiled approach (`grid=(m_blocks, k_blocks)`). The reasoning seemed sound: more blocks = better GPU utilization.

The result was **slower**:
```
| Approach | Bwd (ms) |
|----------|----------|
| 1D kernel (try 7) | 0.3241 |
| 2D-tiled (try 8)  | 0.4304 |
```

The problem: for small shapes (M=936, K=1152), the added kernel launch overhead from the extra reduction pass outweighed any occupancy gains. The GPU was already saturated enough that more parallelism didn't help.

**The lesson:** Parallelism has overhead. On modern GPUs with fast kernels, launch latency (~5-10μs per kernel) can dominate when total compute time is sub-millisecond. Measure before assuming more parallelism helps.

---

## Part II: The bf16 Numerics Minefield

### 2.1 Cast Order Matters More Than You Think

Perhaps the most surprising finding was how sensitive bf16 gradients are to the **order of casting operations**. In try 5, agent 1 discovered that the mathematically equivalent operations:

```python
# Approach A: Cast at end (seems cleaner)
dx = (dx_direct + dx_var).to(torch.bfloat16)

# Approach B: Cast each path (matches PyTorch)
dx = dx_direct.to(torch.bfloat16) + dx_var.to(torch.bfloat16)
```

produce wildly different results:

| Approach | dx max diff | dx mean diff |
|----------|-------------|--------------|
| Cast at end | **4.0** | 5.8e-2 |
| Cast each path | **0.0** | 0.0 |

This is not a bug—it's how floating point works. bf16 has only 7 bits of mantissa, so intermediate fp32 sums can represent values that round differently when cast to bf16 at different points. PyTorch's autograd casts gradients to bf16 after each operation, not at the end of a fused backward.

**The principle:** To match PyTorch numerics exactly, you must replicate not just the mathematical formula, but the **data type transitions** at each step. This often means accepting suboptimal compute patterns (bf16 accumulation is slower than fp32) in exchange for numerical parity.

### 2.2 Acceptable vs. Unacceptable Differences

Not all numerical differences are equal. Through systematic testing with multiple random seeds, we established a practical taxonomy:

| Gradient | Acceptable max diff | Rationale |
|----------|---------------------|-----------|
| Forward output | 0 (exact) | Model predictions must match |
| dW (weight grad) | 0 (exact) | Weight updates accumulate over training |
| dgamma, dbias | ~1e-5 | Small parameters, fp32 accumulation OK |
| dx (activation grad) | ~0.0625-0.125 (1-2 ULP) | Flows backward, doesn't accumulate |

The `dx` gradient can tolerate small bf16 rounding differences because it's used once per backward pass and doesn't accumulate over training. Weight gradients, however, accumulate across thousands of steps—even tiny biases compound into divergent training dynamics.

---

## Part III: When Learnings Contradict

### 3.1 The Atomics Reversal

Round 1 concluded with a clear principle: **"Avoid atomics in backward; prefer two-stage reduction."** This was based on extensive experimentation with depthwise conv backward, where atomic accumulation for `grad_w` and `grad_b` was the dominant bottleneck.

Round 2 directly contradicted this. For RMSNorm `dgamma` accumulation, the atomic approach was **faster**:

```
| Approach | Bwd (ms) | Note |
|----------|----------|------|
| Two-stage reduction | 0.4309 | partials + reduce kernel |
| Atomic accumulation | 0.3844 | tl.atomic_add directly |
```

Why the contradiction? The key difference is **reduction dimension size**:

- Depthwise conv `grad_w`: Reducing over `B*H*W` elements (~8000+) into 9 weights → massive contention
- RMSNorm `dgamma`: Reducing over `M` rows (~936) into `K` (~1152) elements → distributed contention

When the output dimension (K=1152) is large relative to the number of atomic writers (936 rows, but tiled into ~30 blocks), contention is low enough that atomic operations beat the overhead of allocating partials and launching a separate reduce kernel.

**The meta-lesson:** Principles are context-dependent. "Avoid atomics" was correct for one access pattern but wrong for another. Always re-validate assumptions when the problem shape changes.

### 3.2 The FMA Rewrite That Did (And Didn't) Help

Round 1 found that rewriting `a * (1 + b)` as `a + a * b` improved performance for LayerNorm modulation by ~2%. The reasoning: the second form is "FMA-friendly" and can use fused multiply-add instructions more efficiently.

When agents tried similar algebraic rewrites in Round 2, the results were inconsistent—sometimes faster, sometimes slower, often neutral. The original observation may have been specific to the exact tiling and register pressure of that particular kernel.

**The principle:** Micro-optimizations like algebraic rewrites are highly context-dependent. They're worth trying, but don't expect them to generalize. The 2% win in one kernel doesn't predict anything about another.

---

## Part IV: Reasoning Patterns That Work

### 4.1 The Correctness-First Development Cycle

Every successful attempt followed the same pattern:

1. **Implement the forward pass** with explicit correctness checks (max/mean diff vs. PyTorch)
2. **Implement backward pass** with the same rigor, testing against `torch.autograd.grad`
3. **Only then** begin performance optimization
4. **After any change**, re-run correctness checks before benchmarking

Attempts that skipped step 4 (optimizing without re-checking correctness) often produced "wins" that were actually broken kernels. The benchmark runs faster because it's computing the wrong answer.

### 4.2 The Surgical Fusion Strategy

The winning kernels followed a specific fusion pattern:

1. **Identify the memory traffic bottleneck** (e.g., RMSNorm writes `x_norm` tensor that's immediately consumed by the next op)
2. **Keep highly-optimized library calls** (cuBLAS matmul, cuDNN convolutions)
3. **Fuse only the glue** (normalization, activation, small pointwise ops)
4. **Save minimal intermediate state** for backward (e.g., `inv_rms` and `y_in`, not the full `x_norm`)

The final RMSNorm+QKV kernel exemplifies this: it computes RMS statistics in Triton, applies them during the matmul's K-loop, and saves just enough state (`inv_rms`, `y_in`) for the backward pass. The matmul itself still uses optimized paths.

### 4.3 The Incremental Sweep Method

Successful optimization proceeded in small, measurable steps:

| Try | Change | Speed (ms) | Delta |
|-----|--------|------------|-------|
| 3 | Naive fused matmul | 2.211 | baseline |
| 4 | Keep cuBLAS, fuse norm | 0.6335 | -71% |
| 5 | Fix bf16 cast order | 0.7320 | +15% (correctness cost) |
| 9 | Fuse bwd dx+dgamma | 0.5397 | -26% |
| 10 | Tune block sizes | 0.5216 | -3% |
| 12 | Atomic dgamma | 0.5164 | -1% |

Each step changed **one thing** and measured the impact. When performance regressed (try 5), the cause was clear: matching PyTorch's bf16 semantics cost performance, but was necessary for correctness.

### 4.4 The Dual-Agent Exploration

Running two agents in parallel provided natural exploration diversity. When agent 1 pursued one approach (e.g., reduction-based dgamma), agent 2 often tried an alternative (atomic dgamma). This competitive exploration discovered the atomic approach was faster—something neither agent would have found if they'd coordinated to avoid "redundant" work.

The parallel structure also provided implicit replication: when both agents converged on similar solutions independently, confidence in the result was higher.

---

## Part V: Anti-Patterns to Avoid

### 5.1 The "More Kernels = More Parallelism" Fallacy

Splitting work across more kernel launches rarely helps on modern GPUs when individual kernels are already fast. The overhead of launching kernels (~5-10μs each) can dominate sub-millisecond operations.

### 5.2 The "fp32 Is Always Better" Assumption

For pure compute, fp32 accumulation is more accurate. But when the goal is to match PyTorch bf16 training semantics, fp32 accumulation can produce **worse** results by diverging from PyTorch's implicit bf16 casting behavior.

### 5.3 The "Theoretical FLOPS" Trap

Calculating theoretical speedup from FLOP counts is almost always wrong. Memory bandwidth, kernel launch overhead, and library optimization levels dominate real performance. The only valid benchmark is wall-clock time on the target hardware with the target shapes.

### 5.4 The "One Size Fits All" Configuration

Optimal block sizes, warp counts, and num_stages are **shape-dependent**:

```
| Shape | Best bwd_block_k |
|-------|------------------|
| Tiled (B=104, S=9) | 256 |
| Full (B=1, S=936) | 128 |
```

Hard-coding one configuration leaves performance on the table. Production kernels should either autotune or provide shape-dependent defaults.

---

## Part VI: Recommendations for Future Optimization Work

### 6.1 Pre-Optimization Checklist

Before writing any Triton code:

1. Profile the existing PyTorch code to identify the actual bottleneck
2. Verify that the bottleneck is in normalization/pointwise ops, not matmuls
3. Establish a correctness baseline with multiple random seeds
4. Define acceptable numerical tolerances for each gradient

### 6.2 Development Workflow

1. Write the forward kernel with correctness tests
2. Write the backward kernel with correctness tests
3. Benchmark against PyTorch baseline (fwd + bwd separately)
4. If slower, analyze where time is spent (use `triton.testing.do_bench` with `rep=100`)
5. Make one change, re-check correctness, re-benchmark
6. Sweep block sizes, warps, stages with fixed correctness checks

### 6.3 When to Stop

Stop optimizing when:
- The kernel is 20%+ faster than PyTorch end-to-end (fwd+bwd)
- Further improvements require heroic engineering (custom PTX, architecture-specific tuning)
- The kernel represents <10% of total training time (Amdahl's law)

### 6.4 Documentation Requirements

Every optimization attempt should record:
- Exact shapes tested (B, S, D, dtype)
- Hardware and software versions (GPU, CUDA, Triton, PyTorch)
- Correctness metrics (max/mean diff for each gradient)
- Performance metrics (fwd, bwd, total in ms)
- Best configuration found
- What was tried and why it did/didn't work

---

## Conclusion

Triton kernel optimization is empirical engineering, not theoretical computer science. The gap between "should be faster" and "is faster" is enormous, and the only way to cross it is through systematic experimentation with rigorous correctness checking.

The most important insight from 70+ attempts: **measure everything, trust nothing**. Principles that worked for one kernel may fail for another. Algebraic equivalences don't guarantee numerical equivalences. More parallelism doesn't guarantee more speed. The only constant is that the benchmark is the final arbiter of truth.

The second most important insight: **respect the ecosystem**. cuBLAS matmuls are fast. PyTorch's bf16 semantics are what training code expects. Fighting these systems is usually a losing battle. The winning strategy is surgical fusion that removes unnecessary memory traffic while preserving the optimized building blocks.

Future optimization work should start from these principles, but be prepared to abandon them when the data says otherwise. That willingness to update beliefs based on evidence—not theory—is what separates successful kernel optimization from wasted compute.
