# rmsnorm_mlp_fused / agent 1 / try 46

- Goal: Improve `rmsnorm_mlp_fused` **train** (fwd+bwd) time on SANA tiled shape by reducing forward weight-tile cache thrash.
- Hypothesis: `cache_modifier=".cg"` on **forward weight** loads reduces L1 pollution from the large fc1 weight matrix and improves total time by ≥3%.
- What changed: Added `use_w_cache_cg` flag to apply `.cg` caching only to the forward GEMM weight loads.
- How to run:
  - `modal run triton_attempts/rmsnorm_mlp_fused/agent_1_try_46/bench_modal.py --shape tiled --iters 60 --warmup 15 --repeats 3 > triton_attempts/rmsnorm_mlp_fused/agent_1_try_46/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
