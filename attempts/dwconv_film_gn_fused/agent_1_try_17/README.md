# dwconv_film_gn_fused / agent 1 / try 17

- Goal: add a correct Triton backward for GN+FiLM and measure fwd+bwd vs PyTorch.
- Hypothesis: a 2-kernel bwd (reduce with atomics + dx apply) will be competitive with PyTorch GN bwd at `B=1,C=384,H=W=96,G=32`.
- What changed: added `groupnorm_film` autograd using Triton fwd + bwd.
- How to run:
  - `modal run triton_attempts/dwconv_film_gn_fused/agent_1_try_17/bench_modal.py --iters 80 --warmup 20 --repeats 3 > triton_attempts/dwconv_film_gn_fused/agent_1_try_17/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
