# Customizing Ralph Loop for Your Kernels

## Step 1: Define Your Baseline

Create a Python file with your baseline implementation:

```python
# baselines/my_kernel.py
import torch
import torch.nn.functional as F

def baseline_forward(x, weight, bias=None):
    """
    Baseline: separate LayerNorm + Linear
    Shape: x is [B, S, D], weight is [out_dim, D]
    """
    x_norm = F.layer_norm(x, (x.shape[-1],), weight=None, bias=None)
    return F.linear(x_norm, weight, bias)

def baseline_forward_backward(x, weight, bias=None):
    """Full forward + backward for benchmarking."""
    x = x.clone().requires_grad_(True)
    weight = weight.clone().requires_grad_(True)

    out = baseline_forward(x, weight, bias)
    loss = out.sum()
    loss.backward()

    return out, x.grad, weight.grad
```

## Step 2: Create Your Benchmark Script

```python
# baselines/bench_my_kernel.py
import torch
from modal import App, Image, gpu

app = App("my-kernel-bench")
image = Image.debian_slim().pip_install("torch", "triton")

@app.function(gpu=gpu.H100(), image=image)
def benchmark():
    from my_kernel import baseline_forward_backward

    # Your typical shapes
    B, S, D, out_dim = 104, 9, 1152, 1728
    x = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(out_dim, D, device="cuda", dtype=torch.bfloat16)

    # Warmup
    for _ in range(10):
        baseline_forward_backward(x, weight)
    torch.cuda.synchronize()

    # Benchmark
    import time
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(100):
        baseline_forward_backward(x, weight)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / 100 * 1000

    print(f"Baseline: {elapsed:.4f} ms")
    return elapsed
```

## Step 3: Configure the Prompt Template

Edit `config/prompt_template.md`:

```markdown
# ralph_loop prompt

You are a **Triton performance engineer** optimizing GPU kernels.

## Target Kernel
Fused LayerNorm + Linear projection

## Baseline
- File: `baselines/my_kernel.py`
- Current speed: 0.70 ms (fwd + bwd)
- Target: <0.55 ms (20%+ speedup)

## Shapes
- Input: [B=104, S=9, D=1152] bfloat16
- Weight: [out_dim=1728, D=1152] bfloat16
- Output: [B=104, S=9, out_dim=1728] bfloat16

## Constraints
1. **Correctness first**: Match PyTorch gradients exactly for dW, within 1-2 ULP for dx
2. **Keep cuBLAS for matmul**: Don't try to beat cuBLAS; fuse only the normalization
3. **bf16 semantics**: Cast order matters for gradient matching

## What to try
1. Compute norm stats in Triton, avoid writing intermediate tensor
2. Fuse backward dx and dgamma into single kernel
3. Try atomic vs reduction for dgamma accumulation

## Benchmark command
\`\`\`bash
modal run baselines/bench_my_kernel.py
\`\`\`

## Output format
[standard format from prompt_template.md]
```

## Step 4: Initialize Learnings

Create `config/learnings.md`:

```markdown
# Learnings

This is a living document. Agents append learnings after each attempt.

## Initial Principles
1. Start from real shapes, measure fwd + bwd
2. Verify correctness before claiming speedup
3. One change at a time

## Recent Learnings
(auto-populated by agents)
```

## Step 5: Run

```bash
./ralph_loop.sh 25
```

## Tips

### Choosing Good Targets

Good optimization targets have:
- **Clear bottleneck**: Memory-bound ops with unnecessary intermediate tensors
- **Measurable baseline**: You can time it reliably
- **Verifiable correctness**: You can compare outputs/gradients

Bad targets:
- Already highly optimized library calls (cuBLAS, cuDNN)
- Compute-bound with no memory waste
- Complex control flow that's hard to fuse

### Effective Prompts

Include in your prompt:
- Exact shapes and dtypes
- Current timing and target
- Known constraints (numerical precision, memory limits)
- What NOT to try (saves wasted attempts)

### Reading Results

After running, check:
1. `logs.csv` - All attempts with timing
2. `agent_notes/` - Detailed reasoning for each attempt
3. `config/learnings.md` - Accumulated insights
4. `attempts/*/` - Actual kernel code

### When to Stop

Stop optimizing when:
- You hit your target speedup
- Further gains require heroic effort (custom PTX, etc.)
- The kernel is <10% of total runtime (Amdahl's law)
