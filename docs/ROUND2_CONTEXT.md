# Round 2 Kernel Context

This doc provides **architecture context** for Round 2 targets. Agents should reference this to understand shapes and patterns.

## Target 1: `rmsnorm_qkv_fused` (Transformer Blocks)

**Goal:** Fuse RMSNorm + QKV projection into a single kernel (fwd + bwd).

### Current Implementation

**RMSNorm** (`diffusers/src/diffusers/models/normalization.py:511-568`):
```python
class RMSNorm(nn.Module):
    def forward(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            hidden_states = hidden_states * self.weight
        if self.bias is not None:
            hidden_states = hidden_states + self.bias
        return hidden_states
```

**QKV Projection** (`diffusers/src/diffusers/models/attention_processor.py:50-307`):
```python
self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
self.to_k = nn.Linear(cross_attention_dim, inner_kv_dim, bias=bias)
self.to_v = nn.Linear(cross_attention_dim, inner_kv_dim, bias=bias)
```

### Shapes (SANA Tiled Training)
- **Input**: `[B=104, S, D]` where S=9 (tiles), D=1152 (hidden_dim)
- **After RMSNorm**: `[104, 9, 1152]`
- **Q**: `[104, 9, 1152]` → `[104, 9, heads*head_dim]`
- **K,V**: `[104, 9, 1152]` → `[104, 9, kv_heads*head_dim]`

### Fusion Pattern
```
x → RMSNorm(x) → [Q_proj, K_proj, V_proj] as single fused matmul
```

**Key insight:** The RMS normalization can be computed per-row (per-token), then immediately multiplied by the fused QKV weight matrix.

---

## Target 2: `rmsnorm_mlp_fused` (Transformer Blocks)

**Goal:** Fuse RMSNorm + first MLP projection (GLUMBConv input).

### Current Implementation (GLUMBConv)

**Location:** `diffusers/src/diffusers/models/transformers/sana_transformer.py:38-102`

```python
class GLUMBConv(nn.Module):
    def __init__(self, in_channels, out_channels, expand_ratio=4.0):
        hidden_channels = int(in_channels * expand_ratio)
        self.fc1 = nn.Conv2d(in_channels, hidden_channels * 2, 1, 1, 0)  # Expand + create 2 gates
        self.dwconv = nn.Conv2d(hidden_channels * 2, hidden_channels * 2, 3, 1, 1, groups=hidden_channels * 2)
        self.act = nn.SiLU()
        self.fc2 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0)
        if self.norm_type == "rms_norm":
            self.norm = RMSNorm(out_channels, eps=1e-5, elementwise_affine=True, bias=True)
```

### Transformer Block Pattern
```python
# MLP path in SanaTransformerBlock
norm_hidden = self.norm2(hidden_states)  # LayerNorm (could be RMSNorm)
norm_hidden = norm_hidden * (1 + scale_mlp) + shift_mlp  # Modulation
ff_out = self.ff(norm_hidden)  # GLUMBConv
hidden_states = hidden_states + gate_mlp * ff_out
```

### Shapes
- **Input**: `[104, 9, 1152]` (batch, seq, dim)
- **Reshape for conv**: `[104, 1152, 3, 3]` (batch, channels, H, W)
- **fc1 output**: `[104, 4608, 3, 3]` (expand 2x for gating)

### Fusion Pattern
```
x → Norm(x) → fc1(x) in single pass
```

**Key insight:** The pointwise 1x1 conv (fc1) is just a matmul. Fuse norm → matmul → activation.

---

## Target 3: `dwconv_film_gn_fused` (Stem/Refine Blocks)

**Goal:** Fuse DWConv 3x3 + FiLM conditioning + GroupNorm into one kernel.

### Where It's Used

**Stem/Refine at 96×96 resolution** - these blocks process intermediate representations before entering the transformer.

### Current Implementation (AdaGroupNorm Pattern)

**Location:** `diffusers/src/diffusers/models/normalization.py:270-305`

```python
class AdaGroupNorm(nn.Module):
    def forward(self, x, emb):
        emb = self.linear(emb)  # [B, D] → [B, 2×num_channels]
        scale, shift = emb.chunk(2, dim=1)
        scale = scale[:, :, None, None]  # [B, C, 1, 1]
        shift = shift[:, :, None, None]

        x = F.group_norm(x, self.num_groups, eps=self.eps)
        x = x * (1 + scale) + shift  # FiLM modulation
        return x
```

### FiLM Conditioning Pattern

**Location:** `vector_model/models/blocks.py:47-69`

```python
class FiLMLayer(nn.Module):
    def forward(self, x, cond):
        scale = self.scale_net(cond)  # [B, D]
        shift = self.shift_net(cond)  # [B, D]
        scale = torch.clamp(scale, -2.0, 2.0)
        shift = torch.clamp(shift, -1.0, 1.0)
        return x * (1 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
```

### Depthwise Conv 3x3 Pattern

From GLUMBConv:
```python
self.dwconv = nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1, groups=hidden_channels)
```

### Typical Shape at 96×96
- **Input**: `[B, C, 96, 96]` where C~384-768
- **DWConv**: `[B, C, 96, 96]` → `[B, C, 96, 96]` (groups=C)
- **GroupNorm**: 32 groups, per-group stats
- **FiLM**: scale/shift from timestep embedding `[B, C]`

### Fusion Pattern (Stem/Refine)
```
x → DWConv3x3(x) → GroupNorm(x) → FiLM(x, emb)
```

Can potentially be:
```
x → DWConv3x3_kernel_with_running_stats → FiLM_apply
```

**Key challenge:** GroupNorm requires per-group mean/var across spatial dims (96×96=9216 elements per channel-group). This is a reduction operation that's hard to fuse with the preceding conv.

---

## Benchmark Reference Shapes

### SANA Tiled Training (Primary)
```python
# Transformer shapes
B, S, D = 104, 9, 1152  # batch=104 tiles, seq=9 (3×3), dim=1152
num_heads, head_dim = 16, 72
kv_heads = 4  # GQA

# Stem/Refine shapes (96×96 resolution)
B, C, H, W = 1, 384, 96, 96  # single image with 8 refine blocks
```

### SANA Full Sheet (Comparison)
```python
B, S, D = 1, 936, 1152  # batch=1, seq=39×24=936, dim=1152
```

---

## Existing Triton Attempts to Build On

From Round 1 (`_archive/2026-01-23_round1/`):

- **layernorm_modulate_fused**: Best 0.2763ms with FMA-friendly rewrite
- **dwconv3x3_backward_reduction**: Best 0.2895ms with no-atomics reduction

Key learnings:
- Reduction-style grad accumulation beats atomics
- FMA-friendly rewrites help (`a*(1+b)` → `a + a*b`)
- Decoupling fwd/partial/reduce num_stages can give small wins

---

## Files to Study

| Component | Path |
|-----------|------|
| RMSNorm | `diffusers/src/diffusers/models/normalization.py:511-568` |
| Attention (QKV) | `diffusers/src/diffusers/models/attention_processor.py:50-307` |
| SanaTransformerBlock | `diffusers/src/diffusers/models/transformers/sana_transformer.py:209-393` |
| GLUMBConv | `diffusers/src/diffusers/models/transformers/sana_transformer.py:38-102` |
| AdaGroupNorm | `diffusers/src/diffusers/models/normalization.py:270-305` |
| FiLMLayer | `vector_model/models/blocks.py:47-69` |
