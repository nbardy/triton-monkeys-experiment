# rmsnorm_mlp_fused / agent 1 / try 10

- Goal: fuse RMSNorm bwd `dx` + `dgamma` partials for `rmsnorm_mlp_fused`
- Hypothesis: drop one kernel launch + one `(x,dy)` read pass in backward
- What changed: `kernel.py` adds `_rmsnorm_dx_dgamma_part_kernel` + reduce; `bench_modal.py` compares `bwd_block_k=128 vs 256`
- How to run:
  - `modal run triton_attempts/rmsnorm_mlp_fused/agent_1_try_10/bench_modal.py --shape both --iters 60 --warmup 15 --repeats 3 > triton_attempts/rmsnorm_mlp_fused/agent_1_try_10/results.txt 2>&1`

## Files

- `kernel.py` (or similar)
- `bench_modal.py`
- `results.txt`
