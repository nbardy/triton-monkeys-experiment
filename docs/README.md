# Triton Attempts (ralph_loop)

This folder is an **experiment journal + scratchpad** for rapid Triton/PyTorch speedups.

## Round 2 Goals (2026-01-26)

| Kernel | Location | Expected Win | Effort |
|--------|----------|--------------|--------|
| `rmsnorm_qkv_fused` | Transformer blocks | ~5-8% | Medium |
| `rmsnorm_mlp_fused` | Transformer blocks | ~5-8% | Medium |
| `dwconv_film_gn_fused` | Stem/Refine (8 blocks at 96x96) | ~10-15% on those blocks | High |

**Round 1 archived:** `_archive/2026-01-23_round1/` (dwconv3x3_backward, layernorm_modulate, gating_fused)

## Directory layout (required)

- `triton_attempts/agent_notes/<datetime>_agent_<id>.md`
  - One log per attempt. Must include: intent, change, command, results, next.

- `triton_attempts/<kernel_name>/agent_<id>_try_<n>/`
  - All code + benchmarks + captured outputs for that attempt.

Examples:

- `triton_attempts/rmsnorm_qkv_fused/agent_1_try_3/`
- `triton_attempts/dwconv_film_gn_fused/agent_2_try_5/`

## Running the loop

From repo root:

```bash
./triton_attempts/ralph_loop.sh 25
```

This launches **two Codex exec loops** concurrently (agent 1 + agent 2), each doing `N` attempts.
It also streams a compact view of Codex tool calls to the terminal while logging full JSONL under
`triton_attempts/_sessions/`.

Quick status:

```bash
./triton_attempts/status.sh
```

## TUI dashboard (recommended)

Install deps (once):

```bash
python3 -m pip install -r triton_attempts/requirements_tui.txt
```

Start loop + TUI:

```bash
./triton_attempts/ralph_loop_tui.sh 25
```

Attach TUI to an already-running loop:

```bash
./triton_attempts/ralph_loop_tui.sh --attach
```

## logs.csv + commits (required)

Each attempt should:

1. Write code + run bench
2. Write the attempt note
3. Append a row to `triton_attempts/logs.csv`
4. Create a commit

Agents should use:

```bash
./triton_attempts/commit_attempt.sh <agent_id> <try_id> <kernel_name> <speed_ms_or_NA> \
  "<short_description>" <main_file> <note_file>
```

Tip: make `logs.csv` searchable by prefixing `short_description` with metadata:
`workload=<sana|hourglass> objective=<train|infer> axis=<tag1,tag2> novelty=<low|medium|high> ...`

## Creating an attempt folder

```bash
./triton_attempts/new_attempt.sh <kernel_name> <agent_id> <try_id>
```

Environment knobs:

- `CODEX_MODEL` (default: `gpt-5.2`)
- `RALPH_SLEEP_SECS` (default: `2`)
- `RALPH_SANDBOX_MODE` (default: `workspace-write`)
  - Required for `modal ...` (network) and for agents to write attempt artifacts.
- `RALPH_INJECT_CONTEXT=0/1` (default: `1`)
  - When enabled, the loop injects the head of key docs into each prompt to reduce repetitive file reads.
- `RALPH_CONTEXT_LINES` (default: `120`)
  - Number of lines to inject from each key doc when `RALPH_INJECT_CONTEXT=1`.
- `RALPH_REASONING_EFFORT` (optional)
  - Override `model_reasoning_effort` (e.g. `medium`, `high`) to trade quality vs speed.
- `RALPH_STREAM_REASONING=1` to also stream the agent's "thought" events (more verbose).
- `RALPH_RESET_STATE=1` to reset try counters on startup (or run `./triton_attempts/reset_state.sh --all`).
- `RALPH_WORKLOAD=sana|hourglass` (default: `sana`)
  - `sana`: existing SANA tiled/full microbench + context injection
  - `hourglass`: PixelDiT HourglassTileDiT context injection + benchmark harness:
    `triton_attempts/bench_hourglass_base_modal.py`
- `RALPH_OBJECTIVE=train|infer` (default: `train`)
  - `train`: optimize fwd+bwd (training-safe correctness gates)
  - `infer`: optimize fwd-only (inference tolerance/quality gates)

## Notes

- Global, lean learnings live in `triton_attempts/TRITON_LEARNINGS.md` (auto-updated from attempt notes).
- Prompts are in `triton_attempts/prompt_template.md`.
- The "prepare/run" fairness helpers live in `triton_attempts/bench_contract.py` (useful for precision/packing attempts).
- Loop scripts write per-run artifacts to `triton_attempts/_sessions/` (gitignored).
  - Each try also writes `last_message.txt` which is printed at the end of the streamed logs.
- The TUI consumes per-agent NDJSON streams in `triton_attempts/state/agent_{1,2}_live.jsonl`.
