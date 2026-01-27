# Quick Start: Optimize Your First Kernel

## 1. Fork and Clone

```bash
git clone https://github.com/youruser/ralph-loop.git my-kernel-opt
cd my-kernel-opt
```

## 2. Install Dependencies

```bash
pip install textual plotext  # For TUI
# Or: uv pip install -r requirements.txt
```

## 3. Replace the Example

Delete the example and add your kernel:

```bash
rm -rf baselines/example*
```

Create `baselines/your_kernel.py`:

```python
import torch

def your_baseline(x, weight):
    # Your PyTorch implementation
    return torch.matmul(x, weight.T)

def benchmark_baseline():
    x = torch.randn(128, 512, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(1024, 512, device='cuda', dtype=torch.bfloat16)

    # Warmup
    for _ in range(10):
        your_baseline(x, w)

    # Time it
    torch.cuda.synchronize()
    import time
    start = time.perf_counter()
    for _ in range(100):
        your_baseline(x, w)
    torch.cuda.synchronize()

    ms = (time.perf_counter() - start) / 100 * 1000
    print(f"Baseline: {ms:.4f} ms")
```

## 4. Edit the Prompt

Open `config/prompt_template.md` and update:

```markdown
# Target
[Describe what you're optimizing]

# Baseline
- File: baselines/your_kernel.py
- Speed: X.XX ms
- Goal: Y.YY ms

# Shapes
[Your tensor shapes and dtypes]

# Constraints
[What must be preserved - correctness, precision, etc.]
```

## 5. Run

```bash
# Start the optimization loop (25 iterations per agent)
./ralph_loop.sh 25

# In another terminal, watch progress
python ralph_tui.py
```

## 6. Check Results

```bash
# Best result per kernel
tail -20 logs.csv

# Read the winning kernel
cat attempts/your_kernel/agent_*_best/kernel.py

# Read the reasoning
cat agent_notes/*.md | grep -A 20 "best"
```

## Minimal Config Files

### `config/prompt_template.md` (minimal)

```markdown
# ralph_loop prompt

You are optimizing: **[KERNEL NAME]**

Baseline: `baselines/your_kernel.py`
Current: X.XX ms | Target: <Y.YY ms

Shapes: [B, S, D] dtype

Constraints:
- Match PyTorch output exactly
- [Other constraints]

After each attempt:
1. Write code to `attempts/<kernel>/agent_<ID>_try_<N>/`
2. Run benchmark
3. Write notes to `<NOTE_PATH>`
4. Run `./commit_attempt.sh`
```

### `config/learnings.md` (minimal)

```markdown
# Learnings

## Principles
- Measure before optimizing
- One change at a time
- Correctness before speed

## Recent
(agents append here)
```

That's it. The loop handles everything else.
