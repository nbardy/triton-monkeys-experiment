# rmsnorm_qkv_fused / agent 1 / try 50

- Goal: tune RMSNorm bwd tiling for fused QKV (train).
- Hypothesis: `bwd_block_m=32` reduces overhead/atomic pressure vs `16`.
- What changed: benchmark compares `bwd_block_m=16` vs `32` (cache hints off).
- How to run:
  - `modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_50/bench_modal.py --shape tiled --iters 60 --warmup 15 --repeats 3 --bias-mode none > triton_attempts/rmsnorm_qkv_fused/agent_1_try_50/results.txt 2>&1`

## Files

- `kernel.py` (or similar)
- `bench_modal.py`
- `results.txt`
