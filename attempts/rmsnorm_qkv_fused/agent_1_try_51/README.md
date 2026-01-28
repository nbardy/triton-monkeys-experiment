# rmsnorm_qkv_fused / agent 1 / try 51

- Goal: Improve **train** (fwd+bwd) time for fused RMSNorm+QKV on real SANA tiled shapes.
- Hypothesis: With best-known `bwd_block_m=32`, enabling GROUP_M pid reordering (`group_m>1`) reduces total time by improving fwd weight-tile locality (esp. `qkv_bias=False`).
- What changed: Sweep `group_m ∈ {1,4,8}` with `bwd_block_m=32` fixed.
- How to run: `modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_51/bench_modal.py --shape tiled --bias-mode both > triton_attempts/rmsnorm_qkv_fused/agent_1_try_51/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
