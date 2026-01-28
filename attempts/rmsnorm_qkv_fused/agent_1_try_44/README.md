# rmsnorm_qkv_fused / agent 1 / try 44

- Goal: test whether keeping RMSNorm bwd `dx` accumulation in fp32 (cast once) improves correctness and/or speed.
- Hypothesis: fp32 `dx` accumulation reduces max `dx` diff vs torch and is ~neutral (or slightly faster) vs bf16 intermediate adds.
- What changed: added `bwd_dx_accum_f32` toggle in the RMSNorm backward kernel.
- How to run: `modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_44/bench_modal.py --shape tiled --iters 60 --warmup 15 --repeats 3`

## Files

- `kernel.py`
- `bench_modal.py`
- `results.txt`
