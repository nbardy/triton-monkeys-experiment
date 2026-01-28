# rmsnorm_qkv_fused / agent 2 / try 9

- Goal: reduce RMSNorm backward launch/overhead by fusing dx + dgamma partial emission.
- Hypothesis: one kernel for dx + dgamma_part (plus small reduce) is faster than separate dgamma_part + dx.
- What changed: new `_rmsnorm_dx_dgamma_part_kernel` emits dgamma partials while computing dinv.
- How to run:
  - `modal run triton_attempts/rmsnorm_qkv_fused/agent_2_try_9/bench_modal.py --shape both --iters 60 --warmup 15 --repeats 3 > triton_attempts/rmsnorm_qkv_fused/agent_2_try_9/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
