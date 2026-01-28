# rmsnorm_qkv_fused / agent 2 / try 17

- Goal: Test whether RMSNorm bwd `block_k=512` reduces time vs 256 for SANA QKV shapes.
- Hypothesis: Fewer K-loop iterations (512) beats 256 without hurting occupancy too much.
- What changed: Copied kernel from try12; updated `bench_modal.py` to sweep `bwd_block_k=512` configs.
- How to run:
  - `modal run triton_attempts/rmsnorm_qkv_fused/agent_2_try_17/bench_modal.py --shape tiled --iters 60 --warmup 15 --repeats 3 --bias-mode both > triton_attempts/rmsnorm_qkv_fused/agent_2_try_17/results.txt 2>&1`

## Files

- `kernel.py` (or similar)
- `bench.py` (or similar)
- `results.txt`
