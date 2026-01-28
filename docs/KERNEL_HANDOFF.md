# Triton Kernel Handoff for Model Integration

**Date**: 2026-01-27
**Status**: Ready for integration
**Hardware tested**: NVIDIA H100 80GB HBM3
**Software**: Torch 2.10.0+cu128, Triton 3.6.0

---

## 1. `rmsnorm_qkv_fused` - READY ✅

**Location**: `triton_attempts/rmsnorm_qkv_fused/agent_2_try_12/kernel.py`

### What it does
Fuses `RMSNorm(x, gamma) → Linear(W, bias)` into a single kernel for both forward and backward passes.

### Performance (H100, bf16, B=104 S=9 D=1152 out=1728)

| Mode | Pass | PyTorch | Triton | Speedup |
|------|------|---------|--------|---------|
| bias=False | Forward | 0.1873 ms | 0.1330 ms | **1.41x** |
| bias=False | Backward | 0.5137 ms | 0.3844 ms | **1.34x** |
| bias=False | **Total** | 0.7047 ms | 0.5164 ms | **1.365x** |
| bias=True | Forward | 0.1803 ms | 0.1364 ms | **1.32x** |
| bias=True | Backward | 0.5189 ms | 0.3979 ms | **1.30x** |
| bias=True | **Total** | 0.6991 ms | 0.5343 ms | **1.308x** |

### Accuracy Verification (3 random seeds tested)

| Gradient | Max Diff | Mean Diff | Status |
|----------|----------|-----------|--------|
| `out` (forward) | 0.0 | 0.0 | **EXACT** |
| `dx` (backward) | 0.0625-0.125 | ~1e-7 | ✅ bf16 acceptable (1-2 ULP) |
| `dW` (backward) | 0.0 | 0.0 | **EXACT** |
| `dgamma` (backward) | 3e-5 | ~3e-8 | ✅ negligible |
| `dbias` (backward) | 0.0 | 0.0 | **EXACT** |

### Best Config
```python
{
    'block_m': 64,
    'block_n': 128,
    'block_k': 64,
    'num_warps': 8,
    'num_stages': 3,
    'bwd_block_m': 16,
    'bwd_block_k': 256,
    'bwd_num_warps': 4,
    'bwd_num_stages': 2,
    'use_atomic_dgamma': True,  # key for best perf
}
```

### API
```python
from kernel import rmsnorm_qkv_fused

# x: [B, S, D] input hidden states
# qkv_weight: [out_dim, D] fused QKV projection weight
# rms_weight: [D] RMSNorm gamma parameter
# qkv_bias: [out_dim] optional bias

qkv_out = rmsnorm_qkv_fused(
    x,
    qkv_weight,
    rms_weight,
    qkv_bias=None,  # or bias tensor
    eps=1e-6,
    # Use best config defaults
)
```

### Integration Example
```python
# BEFORE (separate ops):
x_norm = F.rms_norm(x, (x.shape[-1],), self.norm_weight, eps=1e-6)
qkv = F.linear(x_norm, self.qkv_weight, self.qkv_bias)

# AFTER (fused):
from triton_kernels import rmsnorm_qkv_fused
qkv = rmsnorm_qkv_fused(x, self.qkv_weight, self.norm_weight, self.qkv_bias, eps=1e-6)
```

---

## 2. `rmsnorm_mlp_fused` - READY ✅

**Location**: `triton_attempts/rmsnorm_mlp_fused/agent_1_try_7/kernel.py`

### What it does
Fuses `RMSNorm(x, gamma) → Linear(W_fc1, bias)` for the MLP first projection.

### Performance (H100, bf16)

| Shape | Pass | PyTorch | Triton | Speedup |
|-------|------|---------|--------|---------|
| Tiled B=104 S=9 | Forward | 0.1276 ms | 0.1322 ms | 0.97x |
| Tiled B=104 S=9 | Backward | 0.3874 ms | 0.3241 ms | **1.20x** |
| Tiled B=104 S=9 | **Total** | 0.5149 ms | 0.4564 ms | **1.128x** |
| Full B=1 S=936 | Forward | 0.1350 ms | 0.1472 ms | 0.92x |
| Full B=1 S=936 | Backward | 0.3958 ms | 0.3043 ms | **1.30x** |
| Full B=1 S=936 | **Total** | 0.5313 ms | 0.4516 ms | **1.177x** |

### Accuracy Verification

| Gradient | Max Diff | Mean Diff | Status |
|----------|----------|-----------|--------|
| `out` (forward) | 0.0 | 0.0 | **EXACT** |
| `dx` (backward) | 0.03125 | ~4e-8 | ✅ bf16 acceptable |
| `dW` (backward) | 0.0 | 0.0 | **EXACT** |
| `dgamma` (backward) | 0.0 | 0.0 | **EXACT** |
| `dbias` (backward) | 0.0 | 0.0 | **EXACT** |

### Best Config
```python
{
    'block_m': 64,
    'block_n': 128,
    'block_k': 64,
    'num_warps': 4,
    'num_stages': 2,
}
```

---

## Files to Copy

```
triton_attempts/
├── rmsnorm_qkv_fused/agent_2_try_12/
│   ├── kernel.py          # ← COPY THIS (main kernel)
│   ├── bench_modal.py     # benchmark script
│   └── results.txt        # full benchmark results
│
└── rmsnorm_mlp_fused/agent_1_try_7/
    ├── kernel.py          # ← COPY THIS (main kernel)
    ├── bench_modal.py     # benchmark script
    └── results.txt        # full benchmark results
```

---

## Integration Checklist

- [ ] Copy kernel files to model's triton kernels directory
- [ ] Add imports to model's attention/MLP modules
- [ ] Replace separate RMSNorm + Linear calls with fused versions
- [ ] Run training for a few steps to verify no NaN/accuracy issues
- [ ] Benchmark end-to-end training speed improvement

---

## Notes

1. **dx precision**: The dx gradient has small bf16 diffs (max ~0.0625-0.125). This is expected and acceptable - it's 1-2 ULP difference due to different computation order. Training should be unaffected.

2. **Atomic dgamma**: The best config uses `use_atomic_dgamma=True` which eliminates a separate reduction kernel. This is faster but relies on atomic operations being efficient on H100.

3. **Shape flexibility**: Kernels work with any `[..., D]` input shape - they reshape to 2D internally.

4. **Fallback**: If issues arise, the kernels can be disabled by reverting to the separate ops (no code changes needed, just don't call the fused function).
