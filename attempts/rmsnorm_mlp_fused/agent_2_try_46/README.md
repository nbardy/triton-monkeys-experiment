# rmsnorm_mlp_fused / agent 2 / try 46

- Goal: Test a hybrid backend for RMSNorm+MLP fc1 (Triton RMSNorm → cuBLAS GEMM) vs fused Triton.
- Hypothesis: For N=4608, cuBLAS GEMM beats Triton `tl.dot` enough to offset the extra `y_in` read/kernel boundary.
- What changed: Added `rmsnorm_mlp_hybrid_cublas()` and a matching RMSNorm-only fwd kernel to `kernel.py`; updated `bench_modal.py` to compare fused vs hybrid.
- How to run:
  - `modal run triton_attempts/rmsnorm_mlp_fused/agent_2_try_46/bench_modal.py --shape tiled --iters 60 --warmup 15 --repeats 3 > triton_attempts/rmsnorm_mlp_fused/agent_2_try_46/results.txt 2>&1`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
