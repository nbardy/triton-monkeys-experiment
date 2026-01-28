# dwconv_film_gn_fused / agent 1 / try 16

- Goal: Start `dwconv_film_gn_fused` by fusing AdaGroupNorm-style (GroupNorm + FiLM) forward in Triton.
- Hypothesis: For (B=1,C=384,H=W=96,G=32), a Triton stats+apply implementation that fuses FiLM into the apply pass
  will be faster than `torch.nn.functional.group_norm(...)` + separate pointwise modulation.
- What changed: Added a 2-kernel Triton forward path (`stats` + `apply`) for `y = GN(x) * (1+scale) + shift`.
- How to run:
  - `modal run triton_attempts/dwconv_film_gn_fused/agent_1_try_16/bench_modal.py > triton_attempts/dwconv_film_gn_fused/agent_1_try_16/results.txt 2>&1`

## Files

- `kernel.py` (Triton fwd + torch reference)
- `bench_modal.py` (Modal microbench + correctness)
- `results.txt`
