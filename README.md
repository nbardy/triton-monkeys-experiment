# triton-monkeys 🐒

> *"A thousand monkeys typing on a keyboard can eventually speed up a kernel. Or just a few smart monkeys."*

**Swarm optimization for GPU kernels with in-context continual learning**

Runs N agents in parallel to optimize your kernels. Each agent explores different approaches while sharing learnings through a structured feedback loop. Insights are captured, injected into future prompts, and accumulated into a living knowledge base—think deep research mode (like Grok DeepSearch or Gemini Deep Think) but for kernel optimization.

**Supports Claude Code CLI + Codex CLI** — run on Claude (subscription) and/or Codex (OpenAI) backends.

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
│ [GIT] ✔ ralph record            │ [GIT] ✔ ralph record                      │
└─────────────────────────────────┴───────────────────────────────────────────┘
                       q=Kill+Quit  d=Detach  Ctrl+←/→=Navigate
```

## Features

- **Swarm exploration**: Agents explore orthogonal approaches simultaneously, avoiding premature convergence
- **In-context continual learning**: Each attempt's learnings are extracted and injected into subsequent prompts
- **Cross-agent knowledge transfer**: All agents share discoveries through injected context
- **Meta-reasoning injection**: Agents receive a falsifiability checklist to avoid confirmation bias and sunk-cost traps
- **Structured provenance**: Every attempt produces git commit + CSV row + markdown notes for full audit trail
- **Flexible backends**: Run on Claude Code CLI and/or Codex CLI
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

Recommended: define a **target brief** (one file) and keep the core prompt template generic.

Create a new target folder and edit its brief:

```bash
cp -R targets/_template targets/my_target
$EDITOR targets/my_target/BRIEF.md
```

### 3. Run the loop

```bash
# Example: 2 Claude Opus workers + 1 Codex GPT-5.2 worker (medium reasoning)
# Default iterations: 30 (override with --iters N)
# Codex runs unsandboxed by default; add --codex-safe if you want sandboxed execution.
./ralph.sh --target targets/my_target --workers claude:opus:2 codex:gpt-5.2:medium:1

# (Optional) monitor with the TUI (auto-installs deps via uv)
./ralph_tui.sh targets/my_target
```

### 4. Review results

```bash
# Check the CSV log
cat targets/my_target/logs.csv

# Check best results per topic (higher score is better)
python -c "
import csv
best = {}
for row in csv.DictReader(open('targets/my_target/logs.csv')):
    k = row['topic']
    s = float(row.get('score') or float('-inf'))
    if k not in best or s > best[k][0]:
        best[k] = (s, row)
for k, (s, r) in sorted(best.items(), key=lambda x: x[1][0], reverse=True):
    print(f'{k}: {s} ({r[\"metric\"]}) (agent {r[\"agent_id\"]} try {r[\"try_id\"]})')
"

# Check agent notes for insights
ls targets/my_target/agent_notes/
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

The stable, generic “how to work” prompt. Keep this mostly unchanged; put target specifics in each target brief.

## Targets (bench/task packs)

For non-kernel work (e.g. train-loop optimization, shader optimization), use a **target folder** to keep
artifacts + learnings isolated:

- Each target defines a single injected brief: `targets/<name>/BRIEF.md`
- Each target keeps its own run artifacts: `targets/<name>/{logs.csv,learnings.md,attempts/,agent_notes/,state/,_sessions/}`
  - `learnings.md` is auto-created on first commit

Example (PixelDiT train-loop brief lives at `targets/pixeldt/BRIEF.md`):

```bash
./ralph.sh --target targets/pixeldt --workers claude:opus:2 codex:gpt-5.2:medium:1 --iters 500
./ralph_tui.sh targets/pixeldt
```

To create a new target (e.g. shader optimization), copy `targets/_template/` to `targets/<name>/` and edit `BRIEF.md`.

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
├── ralph.py                # Single Python driver (run/record)
├── ralph.sh                # Thin wrapper (defaults to `run`)
├── requirements.txt
│
├── extras/
│   └── tui/                # Optional TUI (requires extra deps)
│       ├── ralph_tui.py
│       ├── ralph_tui.sh
│       └── requirements.txt
│
├── config/
│   └── prompt_template.md  # Core prompt (generic)
│
├── targets/                # Bench/task packs (recommended)
│   └── <name>/BRIEF.md     # Single injected brief (primary task focus)
│       # Generated per-target: logs.csv, learnings.md, attempts/, agent_notes/, state/, _sessions/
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
../../ralph.sh --target ../../targets/my_target --workers claude:opus:2 --iters 25
```

Results from 70+ attempts:
- Baseline: 0.70 ms
- Optimized: 0.52 ms
- Key insight: Surgical fusion (keep cuBLAS for matmul, fuse only normalization)

## Requirements

- Python 3.10+
- Claude Code CLI and/or Codex CLI (for running agents)
- Modal account (for GPU benchmarking, or adapt `bench_base.py` for your infra)
- Git (for tracking attempts)
- (Optional) TUI: `pip install -r extras/tui/requirements.txt`

## License

MIT

## Acknowledgments

The meta-reasoning framework was developed through systematic analysis of 70+ optimization attempts, documenting cognitive traps and effective reasoning patterns.
