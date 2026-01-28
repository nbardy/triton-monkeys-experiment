# triton-monkeys 🐒

> *"A thousand monkeys typing on a keyboard can eventually speed up a kernel. Or just a few smart monkeys."*

**Swarm optimization for GPU kernels with in-context continual learning**

Runs N agents in parallel to optimize your kernels. Each agent explores different approaches while sharing learnings through a structured feedback loop. Insights are captured, injected into future prompts, and accumulated into a living knowledge base—think deep research mode (like Grok DeepSearch or Gemini Deep Think) but for kernel optimization.

**Runs on top of Claude Code CLI** — if you have a Claude subscription, the compute is included.

**Key mechanics:**
- **Multi-agent parallelism**: Default 2 agents (easily extensible), diverge to avoid local optima
- **Shared memory**: Learnings propagate across all agents via injected context
- **Meta-reflection**: Built-in reasoning checklist prevents common cognitive traps
- **Structured logging**: CSV + git commits + markdown notes for full reproducibility

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ ralph_tui  ~/my-project  2026-01-27 18:45:32                                │
│                                                                             │
│ Latest 2 commits                              ┌─────────────────────────┐   │
│   a1b2c3d triton: agent2 try12 rmsnorm (0.51) │   Speed by Attempt      │   │
│   e4f5g6h triton: agent1 try11 rmsnorm (0.56) │   [matplotlib chart]    │   │
│                                               │   via Kitty graphics    │   │
│ Speed by kernel (▁=best ▇=worst)              └─────────────────────────┘   │
│   rmsnorm_qkv  ▇▆▅▄▃▂▂▁  best=0.5164  n=12                                  │
│   rmsnorm_mlp  ▆▅▄▃▃▂▁▁  best=0.4516  n=11                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                    ← Agents 1-2 of 4  →  (Ctrl+←/→ to navigate)             │
├─────────────────────────────────┬───────────────────────────────────────────┤
│ AGENT 1  try=11  IDLE           │ AGENT 2  try=12  RUNNING                  │
│                                 │                                           │
│ [GPU] ✔ modal run bench...      │ [GPU] ▶ modal run bench_modal.py...       │
│ [W] ✔ file_change kernel.py     │ [W] ✔ file_change kernel.py               │
│ [GIT] ✔ commit_attempt.sh       │ [GIT] ✔ commit_attempt.sh                 │
└─────────────────────────────────┴───────────────────────────────────────────┘
                       q=Kill+Quit  d=Detach  Ctrl+←/→=Navigate
```

## Features

- **Swarm exploration**: Agents explore orthogonal approaches simultaneously, avoiding premature convergence
- **In-context continual learning**: Each attempt's learnings are extracted and injected into subsequent prompts
- **Cross-agent knowledge transfer**: All agents share discoveries through injected context
- **Meta-reasoning injection**: Agents receive a falsifiability checklist to avoid confirmation bias and sunk-cost traps
- **Structured provenance**: Every attempt produces git commit + CSV row + markdown notes for full audit trail
- **Zero additional cost**: Runs on Claude Code CLI—uses your existing Claude subscription
- **Live TUI**: Pixel-perfect scatter plots (via Kitty graphics) and sparklines show optimization trajectory in real-time
- **N-agent support**: Navigate between agent pairs with `Ctrl+←/→`

## Quick Start

### 1. Install dependencies

```bash
# Clone the repo
git clone https://github.com/youruser/ralph-loop.git
cd ralph-loop

# Install Python dependencies
pip install -r requirements.txt

# Or with uv (recommended)
uv pip install -r requirements.txt
```

### 2. Configure your optimization target

Edit `config/prompt_template.md` to describe your kernel:

```markdown
# ralph_loop prompt

You are optimizing a **[YOUR KERNEL TYPE]** kernel.

## Baseline code
Located at: `baselines/my_kernel.py`

## Target metrics
- Current: X ms
- Goal: <Y ms (Z% speedup)

## What to optimize
- [Describe the bottleneck]
- [Describe constraints]
```

Put your baseline code in `baselines/`:

```python
# baselines/my_kernel.py
import torch
import triton

def baseline_kernel(x, weight):
    """The kernel you want to optimize."""
    return torch.nn.functional.layer_norm(x, weight.shape, weight)
```

### 3. Run the loop

```bash
# Run 25 iterations per agent (50 total attempts)
./ralph_loop.sh 25

# In another terminal, monitor with TUI
python ralph_tui.py
```

### 4. Review results

```bash
# Check the CSV log
cat logs.csv

# Check best results per kernel
python -c "
import csv
from pathlib import Path
best = {}
for row in csv.DictReader(open('logs.csv')):
    k = row['kernel_name']
    s = float(row.get('speed_ms') or 999)
    if k not in best or s < best[k][0]:
        best[k] = (s, row)
for k, (s, r) in sorted(best.items(), key=lambda x: x[1][0]):
    print(f'{k}: {s:.4f} ms (agent {r[\"agent_id\"]} try {r[\"try_id\"]})')
"

# Check agent notes for insights
ls agent_notes/
```

## How It Works

```
                    ┌─────────────────────────────────┐
                    │      KNOWLEDGE INJECTION        │
                    │  ┌───────────────────────────┐  │
                    │  │ prompt_template.md        │  │
                    │  │ + learnings.md (living)   │  │
                    │  │ + recent agent_notes/*    │  │
                    │  │ + logs.csv best-per-kernel│  │
                    │  │ + reasoning checklist     │  │
                    │  └───────────────────────────┘  │
                    └───────────────┬─────────────────┘
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼                                               ▼
    ┌───────────────┐                               ┌───────────────┐
    │   AGENT 1     │                               │   AGENT 2     │
    │               │                               │               │
    │ 1. Hypothesis │                               │ 1. Hypothesis │
    │ 2. Implement  │                               │ 2. Implement  │
    │ 3. Benchmark  │                               │ 3. Benchmark  │
    │ 4. Reflect    │                               │ 4. Reflect    │
    └───────┬───────┘                               └───────┬───────┘
            │                                               │
            ▼                                               ▼
    ┌───────────────┐                               ┌───────────────┐
    │ agent_note.md │                               │ agent_note.md │
    │ "Global       │                               │ "Global       │
    │  learnings:   │                               │  learnings:   │
    │  - atomics    │                               │  - reduction  │
    │    faster for │                               │    better for │
    │    low contend│                               │    high..."   │
    └───────┬───────┘                               └───────┬───────┘
            │                                               │
            └───────────────────┬───────────────────────────┘
                                ▼
                    ┌─────────────────────────────────┐
                    │      LEARNING CAPTURE           │
                    │  • Append to learnings.md       │
                    │  • Append to logs.csv           │
                    │  • Git commit with metadata     │
                    └───────────────┬─────────────────┘
                                    │
                                    ▼
                        [Next iteration inherits all]
```

The key insight: **learnings compound**. Agent 2's attempt sees Agent 1's discoveries from the same round. The living `learnings.md` accumulates principles across all attempts, forming genuine institutional memory.

## Configuration

### `config/prompt_template.md`

The main prompt sent to agents. Customize:
- Role description
- Baseline code location
- Target metrics
- Constraints and requirements
- Output format

### `config/learnings.md`

Living document of empirical learnings. Agents append to this after each attempt. The head is auto-injected into prompts.

### `config/context_files.txt`

List of files to inject into agent prompts (one per line):
```
baselines/my_kernel.py
docs/architecture.md
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CODEX_MODEL` | `gpt-5.2` | Model to use for agents |
| `RALPH_SANDBOX_MODE` | `workspace-write` | Codex sandbox mode |
| `RALPH_CONTEXT_LINES` | `120` | Lines to inject from each context file |
| `RALPH_SLEEP_SECS` | `2` | Delay between attempts |

## Built-in Reasoning Framework

Ralph Loop includes a reasoning checklist that agents follow:

1. **Hypothesis**: What specific, falsifiable prediction am I testing?
2. **Prior check**: What prior am I relying on? Does it apply here?
3. **Baseline understanding**: Why is the baseline this fast/slow?
4. **Single variable**: What's the ONE thing I'm changing?
5. **Correctness plan**: How will I verify correctness BEFORE speed?
6. **Failure value**: What would I learn if this fails?

See `docs/META_REASONING_PRINCIPLES.md` for the full framework.

## TUI Controls

| Key | Action |
|-----|--------|
| `q` | Kill loop and quit |
| `d` | Detach (quit TUI, keep loop running) |
| `Ctrl+←` | View previous agent pair |
| `Ctrl+→` | View next agent pair |

The TUI shows 2 agents at a time. With N agents running, use `Ctrl+←/→` to navigate between pairs (1-2, 2-3, 3-4, etc.).

**Kitty Graphics**: If your terminal supports the [Kitty graphics protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/), the scatter plot will render as a pixel-perfect matplotlib chart.

## File Structure

```
ralph-loop/
├── ralph_loop.sh           # Main orchestrator
├── run_agent_loop.sh       # Per-agent loop
├── stream_codex_events.py  # Event parser
├── ralph_tui.py            # Monitoring TUI
├── commit_attempt.sh       # Handles git commits with locking
├── new_attempt.sh          # Creates attempt folders
├── requirements.txt
│
├── config/
│   ├── prompt_template.md  # ← Customize this
│   ├── learnings.md        # Auto-updated learnings
│   └── context_files.txt   # Files to inject
│
├── baselines/              # ← Put your code here
│   └── example.py
│
├── attempts/               # Generated: optimization attempts
│   └── kernel_name/
│       └── agent_1_try_1/
│           ├── kernel.py
│           ├── bench.py
│           └── results.txt
│
├── agent_notes/            # Generated: per-attempt notes
├── logs.csv                # Generated: structured results
│
└── docs/
    ├── META_REASONING_PRINCIPLES.md
    ├── ARCHITECTURE.md
    └── CUSTOMIZATION.md
```

## Example: Optimizing RMSNorm + Linear Fusion

See `examples/triton_rmsnorm/` for a complete example that achieved **36% speedup** on H100:

```bash
cd examples/triton_rmsnorm
../../ralph_loop.sh 25
```

Results from 70+ attempts:
- Baseline: 0.70 ms
- Optimized: 0.52 ms
- Key insight: Surgical fusion (keep cuBLAS for matmul, fuse only normalization)

## Requirements

- Python 3.10+
- [Codex CLI](https://github.com/openai/codex) (for running agents)
- Modal account (for GPU benchmarking, or adapt `bench_base.py` for your infra)
- Git (for tracking attempts)

## License

MIT

## Acknowledgments

The meta-reasoning framework was developed through systematic analysis of 70+ optimization attempts, documenting cognitive traps and effective reasoning patterns.
