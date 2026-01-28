# rmsnorm_mlp_fused / agent 1 / try 43

- Goal: test cuBLAS GEMM in fwd while keeping Triton for RMSNorm (+ y_in save)
- Hypothesis: for (M=936, K=1152, N=4608) bf16, cuBLAS GEMM beats tl.dot enough to offset the extra y_in read + extra launch
- What changed: add `use_cublas_fwd` path (Triton y_in+inv_rms kernel + `F.linear`)
- How to run: `modal run triton_attempts/rmsnorm_mlp_fused/agent_1_try_43/bench_modal.py --shape tiled`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
