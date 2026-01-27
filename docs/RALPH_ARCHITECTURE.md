# Ralph Loop Architecture

**Date:** 2026-01-27
**Purpose:** Document the optimization loop architecture and reasoning injection points

---

## System Overview

The ralph_loop is a dual-agent parallel optimization system that runs two independent Codex agents exploring the same problem space concurrently.

```
ralph_loop.sh
    │
    ├──► run_agent_loop.sh (agent 1) ──► codex exec ──► stream_codex_events.py
    │                                         │
    │                                         ▼
    │                                   prompt_template.md
    │                                   + injected context
    │                                         │
    │                                         ▼
    │                                   Agent executes:
    │                                   - Read prior attempts
    │                                   - Write kernel code
    │                                   - Run Modal benchmark
    │                                   - Write notes
    │                                   - commit_attempt.sh
    │
    └──► run_agent_loop.sh (agent 2) ──► [same flow]
```

---

## File Responsibilities

### Orchestration Layer

| File | Purpose |
|------|---------|
| `ralph_loop.sh` | Top-level orchestrator. Launches 2 parallel agents, manages locks, handles cleanup on Ctrl+C. |
| `run_agent_loop.sh` | Per-agent loop. Manages state files, builds prompts, invokes Codex, handles failures. |
| `stream_codex_events.py` | Parses Codex JSON events into human-readable stream + TUI feed. |
| `ralph_tui.py` | Optional TUI for monitoring both agents in real-time. |

### Prompt/Context Layer

| File | Purpose |
|------|---------|
| `prompt_template.md` | **Core prompt**. Defines agent behavior, constraints, and output format. |
| `TRITON_LEARNINGS.md` | Living doc of empirical principles. Auto-injected (head) into prompts. |
| `ROUND2_CONTEXT.md` | Architecture context for current kernel targets. |
| `logs.csv` | Structured results. Tail + best-per-kernel injected into prompts. |
| `agent_notes/*.md` | Per-attempt notes. Latest 2 auto-injected into prompts. |

### Execution Layer

| File | Purpose |
|------|---------|
| `new_attempt.sh` | Creates attempt folder structure. |
| `commit_attempt.sh` | Appends to logs.csv, makes git commit with locking. |
| `bench_base_modal.py` | Baseline benchmark harness (runs on H100 via Modal). |

---

## Prompt Construction Flow

`run_agent_loop.sh` builds the prompt dynamically:

```
1. ralph_loop metadata (AGENT_ID, TRY_ID, NOTE_PATH)
2. prompt_template.md (static)
3. Auto-injected context (if INJECT_CONTEXT=1):
   - SANA_TILED_SPEEDUP_PLAN.md (head, 120 lines)
   - TRITON_OPTIMIZATION_HANDOFF.md (head, 120 lines)
   - agent_notes/2026-01-22_baseline_tiled_speed.md (head)
   - triton_attempts/TRITON_LEARNINGS.md (head)
   - triton_attempts/logs.csv (tail 20 + best per kernel)
   - triton_attempts/agent_notes/*.md (latest 2, head)
```

This context injection is the key leverage point for reasoning principles.

---

## Current Prompt Structure (prompt_template.md)

```
1. Role definition: "Triton performance engineer"
2. Long-term goal: "speedup kernels for everything we need"
3. Multi-agent constraints: file ownership rules
4. Hard requirements:
   - Mac host (no local CUDA)
   - Keep GPU cost cheap
   - No speedup claims without correctness
   - File locations
   - Note writing
   - commit_attempt.sh usage
5. What to do this attempt:
   - Read recent logs
   - Choose one target
   - Implement + benchmark
6. Log format specification
```

**Gap identified:** No explicit reasoning guidance. Agents rely on implicit patterns from prior notes.

---

## Integration Points for Meta-Reasoning

### Option A: Add Reasoning Section to prompt_template.md

Inject a condensed version of META_REASONING_PRINCIPLES.md directly into the prompt template. This ensures every agent invocation sees the principles.

**Pros:** Always present, no extra file reads
**Cons:** Adds ~500-1000 tokens to every prompt

### Option B: Auto-inject META_REASONING_PRINCIPLES.md head

Add it to the INJECT_CONTEXT block in run_agent_loop.sh, similar to TRITON_LEARNINGS.md.

**Pros:** Keeps prompt_template.md lean, principles can be updated without touching the template
**Cons:** Another file to maintain, may get truncated

### Option C: Embed key principles in prompt_template.md as checklist

Convert the most important principles into a pre-attempt checklist that agents must mentally complete.

**Pros:** Actionable, not just informational
**Cons:** May be ignored if too long

---

## Recommended Approach: Option C (Checklist)

Add a "Reasoning Checklist" section to prompt_template.md that distills the meta-principles into actionable questions agents should answer before and after each attempt.

### Pre-Attempt Checklist (add to prompt_template.md)

```markdown
## Reasoning checklist (complete before acting)

Before implementing, answer these questions in your notes:

1. **Hypothesis**: What specific, falsifiable prediction am I testing?
   - Bad: "This should be faster"
   - Good: "Atomic dgamma will reduce bwd time by >5% by eliminating the reduce kernel"

2. **Prior check**: What prior am I relying on? Does it apply here?
   - If TRITON_LEARNINGS.md says "avoid X", ask: "Why? What were the conditions?"
   - The learning may not apply to this shape/dtype/access pattern.

3. **Baseline understanding**: Why is the baseline this fast/slow?
   - Can't optimize what you don't understand.
   - What's the memory bottleneck? Launch overhead? Compute bound?

4. **Single variable**: What's the ONE thing I'm changing?
   - If changing multiple things, you can't attribute outcomes to causes.

5. **Correctness plan**: How will I verify correctness BEFORE measuring speed?
   - Which gradients matter most? (dW exact, dx can have 1-2 ULP)

6. **Failure value**: What would I learn if this fails?
   - Every experiment should be informative, even negative results.
```

### Post-Attempt Checklist (add to log format)

```markdown
## Post-attempt reflection (add to Notes section)

- Did results match prediction? If not, what was wrong in my model?
- What prior beliefs should be updated?
- What would I do differently with hindsight?
- Confidence level in the conclusion (high/medium/low)?
```

---

## Implementation Plan

1. **Update prompt_template.md** with reasoning checklist section
2. **Update log format** to include post-attempt reflection
3. **Add META_REASONING_PRINCIPLES.md to injection** (optional, for reference)
4. **Update TRITON_LEARNINGS.md** with a link to META_REASONING_PRINCIPLES.md

This ensures:
- Agents have explicit reasoning guidance
- Reflection is part of the documented workflow
- Principles are available but not forced into every prompt
- Learning compounds across attempts through the notes → injection loop

---

## Key Files to Modify

| File | Change |
|------|--------|
| `prompt_template.md` | Add reasoning checklist section |
| `run_agent_loop.sh` | (Optional) Add META_REASONING_PRINCIPLES.md to injection |
| `TRITON_LEARNINGS.md` | Add reference to reasoning docs |

---

## Appendix: The Prompt → Execution → Learning Loop

```
┌─────────────────────────────────────────────────────────────────┐
│                        PROMPT INJECTION                         │
│  prompt_template.md + TRITON_LEARNINGS.md + recent agent_notes  │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                         AGENT EXECUTION                         │
│  1. Read prior attempts                                         │
│  2. Apply reasoning checklist                                   │
│  3. Implement kernel                                            │
│  4. Run benchmark                                               │
│  5. Verify correctness                                          │
│  6. Write notes with reflection                                 │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                        LEARNING CAPTURE                         │
│  agent_notes/*.md → Global learnings → TRITON_LEARNINGS.md      │
│  (commit_attempt.sh auto-appends learnings)                     │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
                    [Next iteration sees updated context]
```

The loop is self-improving: good reasoning → better notes → better context → better reasoning.
