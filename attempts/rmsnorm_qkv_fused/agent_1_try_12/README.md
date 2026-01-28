# rmsnorm_qkv_fused / agent 1 / try 12

- Goal: Test `dgamma` fp32 `tl.atomic_add` to remove the part+reduce kernel in RMSNorm backward.
- Hypothesis: For `M≈936, K=1152`, atomic `dgamma` beats partial+reduce (fewer launches, less traffic).
- What changed: Add `use_atomic_dgamma` to `rmsnorm_qkv_fused` backward (reduce vs atomic).
- How to run:
  - `modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_12/bench_modal.py --shape both --iters 60 --warmup 15 --repeats 3 > triton_attempts/rmsnorm_qkv_fused/agent_1_try_12/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
