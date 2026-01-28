# rmsnorm_qkv_fused / agent 1 / try 53

- Goal: Test whether GROUP_M pid scheduling improves total train (fwd+bwd) time on SANA tiled shapes.
- Hypothesis: `fwd_group_m=4` reduces total ms by ≥2% vs baseline 2D grid due to better W reuse / cache locality.
- What changed: Add optional 1D GROUP_M pid mapping in the forward Triton matmul.
- How to run:
  - `modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_53/bench_modal.py --shape tiled --iters 60 --warmup 15 --repeats 3 --bias-mode none > triton_attempts/rmsnorm_qkv_fused/agent_1_try_53/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
