# PixelDiT Hourglass Context (for Triton Optimization)

This doc is the **shape + hotspot** reference for optimizing the PixelDiT
**HourglassTileDiT** training workload (96x96 grayscale glyph tiles).

Use this when developing kernels/rewrites so microbench numbers match the model
we actually train.

## 1) Data/Batching Reality

We typically train in **sheet mode**:
- One font sheet yields **104 tiles** (glyphs).
- Training batch is usually `B_tiles = 104` (sometimes subsampled, but the goal is 104).

Text conditioning is **broadcast** in sheet mode:
- We fetch text embeddings for the font once: `B_ctx = 1`
- The diffusion batch still has `B_tiles = 104` tiles
- Cross-attn broadcasts K/V across tiles (compute still scales with 104 for attention,
  but *adapter/resampler* work scales with `B_ctx`).

## 2) Core Token Shapes (Hourglass)

Input: `x0 = [B_tiles, 1, 96, 96]`

Patch size is 4, so the 2D token grids are:
- 24x24 = 576 tokens
- 12x12 = 144 tokens
- 6x6 = 36 tokens
- 3x3 = 9 tokens

These stages dominate different parts of compute (24/12 are "big token count"; 6/3 are "deep").

## 3) Typical Model Config We Care About (Current)

Common "fast but capable" config for training:
- `dim = 1024`
- `num_heads = 16` => `head_dim = 64`
- `adaln_rank = 64`

Text conditioning:
- `llm_dim = 2304` (Gemma embeddings)
- `ctx_dim = 1024` (projected into model space)
- `text_seq_len ~= 256` (depends on embedder; keep this configurable)
- `text_latents = 64` (Perceiver resampler output)
- Perceiver: `text_heads=8`, `text_head_dim=64` => inner=512

## 4) Hotspot Patterns Worth Optimizing

The hourglass blocks are mostly compositions of:
- `LayerNorm(x)` + AdaLN modulation `x*(1+gamma)+beta` + residual gating
- `Linear` / `QKV` projections (matmuls)
- Attention (`SDPA` or explicit softmax path depending on block)
- Depthwise `Conv1d` token mixing (N=576/144/36/9)
- MLPs (GELU)

Text path is smaller but still measurable:
- TextAdapter: `RMSNorm(llm_tokens) -> Linear(llm_dim->ctx_dim)`
- Perceiver Q (and potentially K/V): `RMSNorm(tokens) -> Linear(...)`

## 5) Bench Harness

Use:
`triton_attempts/bench_hourglass_base_modal.py`

Examples:
```bash
modal run triton_attempts/bench_hourglass_base_modal.py --case convmixer --stage k24
modal run triton_attempts/bench_hourglass_base_modal.py --case global_attn --stage k12
modal run triton_attempts/bench_hourglass_base_modal.py --case token_mixer --stage k3

# Text path (broadcast; ctx_batch=1):
modal run triton_attempts/bench_hourglass_base_modal.py --case text_adapter --ctx-batch 1
```

If you are optimizing a new Triton kernel, create a per-attempt `bench_modal.py`
that calls the kernel and compares to a PyTorch reference *at the same shapes*.

