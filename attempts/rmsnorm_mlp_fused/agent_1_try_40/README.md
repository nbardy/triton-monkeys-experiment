# rmsnorm_mlp_fused / agent 1 / try 40

- Goal: Reduce `rmsnorm_mlp_fused` bwd overhead by fusing `dx` + `dgamma` work into one Triton kernel.
- Hypothesis: Atomic `dgamma` inside the `dx` kernel (single pass over x/dy) beats separate `dgamma` kernels.
- What changed: Added fused bwd kernels (`dx + dgamma` reduce/atomic) and a Modal microbench.
- How to run:
  - `modal run triton_attempts/rmsnorm_mlp_fused/agent_1_try_40/bench_modal.py --shape tiled --iters 60 --warmup 15 --repeats 3 > triton_attempts/rmsnorm_mlp_fused/agent_1_try_40/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
