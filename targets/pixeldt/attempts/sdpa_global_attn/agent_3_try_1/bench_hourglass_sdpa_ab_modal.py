#!/usr/bin/env python3
"""
Cheap Modal microbench harness for PixelDiT Hourglass (96x96 glyph tiles).

This is meant to answer: "Is this kernel/block change faster on the workload we
actually train?" without launching full training.

Workload notes (HourglassTileDiT):
- Tile batch: B=104 (one font sheet -> 104 glyph tiles)
- Token grids per stage: 24x24 (576), 12x12 (144), 6x6 (36), 3x3 (9)
- Typical config we care about right now: dim=1024, heads=16, head_dim=64, AdaLN rank=64

Run examples:
  modal run bench_hourglass_base_modal.py --case convmixer --stage k24
  modal run bench_hourglass_base_modal.py --case global_attn --stage k12
  modal run bench_hourglass_base_modal.py --case token_mixer --stage k3

  # Text path (broadcast in sheet-mode training): ctx batch usually 1
  modal run bench_hourglass_base_modal.py --case text_adapter --ctx-batch 1
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "numpy",
)


@app.function(image=image, gpu="H100", timeout=600)
def run(
    case: str = "convmixer",
    stage: str = "k24",
    iters: int = 50,
    warmup: int = 10,
    batch: int = 104,
    dim: int = 1024,
    heads: int = 16,
    adaln_rank: int = 64,
    # Text path knobs (these mirror our training behavior: ctx is usually broadcast)
    ctx_batch: int = 1,
    llm_dim: int = 2304,
    ctx_dim: int = 1024,
    text_seq_len: int = 256,
    text_latents: int = 64,
    text_heads: int = 8,
    text_head_dim: int = 64,
    objective: str = "train",  # train | infer
):
    import time

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    dtype = torch.bfloat16
    if objective not in ("train", "infer"):
        raise ValueError("objective must be one of: train, infer")

    def _stage_tokens(name: str) -> int:
        name = name.lower()
        if name in ("k24", "24", "24x24"):
            return 24 * 24
        if name in ("k12", "12", "12x12"):
            return 12 * 12
        if name in ("k6", "6", "6x6"):
            return 6 * 6
        if name in ("k3", "3", "3x3"):
            return 3 * 3
        raise ValueError("stage must be one of: k24, k12, k6, k3")

    def time_fwd_bwd(mod: nn.Module, fn):
        # Warmup
        for _ in range(warmup):
            if objective == "train":
                mod.zero_grad(set_to_none=True)
            out = fn()
            if objective == "train":
                out.sum().backward()
        torch.cuda.synchronize()

        if objective == "infer":
            total_ms = 0.0
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = fn()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                total_ms += (t1 - t0) * 1000
            total_ms /= iters
            return total_ms, 0.0, total_ms

        fwd_ms = 0.0
        bwd_ms = 0.0
        for _ in range(iters):
            mod.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out.sum().backward()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            fwd_ms += (t1 - t0) * 1000
            bwd_ms += (t2 - t1) * 1000
        fwd_ms /= iters
        bwd_ms /= iters
        return fwd_ms, bwd_ms, fwd_ms + bwd_ms

    class AdaLNModulation(nn.Module):
        """
        DiT-style AdaLN modulation used by the current HourglassTileDiT blocks.

        Returns: (gamma1, beta1, gamma2, beta2, gate1, gate2)
        """

        def __init__(self, cond_dim: int, out_dim: int, rank: int = 0):
            super().__init__()
            rank = int(rank) if rank is not None else 0
            if rank > 0:
                self.proj = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(cond_dim, rank),
                    nn.SiLU(),
                    nn.Linear(rank, out_dim * 6),
                )
                nn.init.zeros_(self.proj[-1].weight)
                nn.init.zeros_(self.proj[-1].bias)
            else:
                self.proj = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(cond_dim, out_dim * 6),
                )
                nn.init.zeros_(self.proj[1].weight)
                nn.init.zeros_(self.proj[1].bias)

        def forward(self, cond: torch.Tensor):
            return self.proj(cond).chunk(6, dim=-1)

    class ConvMixerBlock(nn.Module):
        def __init__(self, d: int, expansion: int = 4, rank: int = 0):
            super().__init__()
            self.norm1 = nn.LayerNorm(d)
            self.dwconv = nn.Conv1d(d, d, kernel_size=7, padding=3, groups=d)
            self.norm2 = nn.LayerNorm(d)
            hid = int(d * expansion)
            self.mlp = nn.Sequential(
                nn.Linear(d, hid),
                nn.GELU(),
                nn.Linear(hid, d),
            )
            self.adaln = AdaLNModulation(d, d, rank=rank)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            g1, b1, g2, b2, gate1, gate2 = self.adaln(cond)

            h = self.norm1(x)
            h = h * (1.0 + g1[:, None, :]) + b1[:, None, :]
            h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
            x = x + torch.sigmoid(gate1)[:, None, :] * h

            h = self.norm2(x)
            h = h * (1.0 + g2[:, None, :]) + b2[:, None, :]
            h = self.mlp(h)
            x = x + torch.sigmoid(gate2)[:, None, :] * h
            return x

    class GlobalAttention(nn.Module):
        def __init__(self, d: int, n_heads: int, rank: int = 0):
            super().__init__()
            if d % n_heads != 0:
                raise ValueError(f"dim must be divisible by heads: dim={d} heads={n_heads}")
            self.d = d
            self.n_heads = n_heads
            self.hd = d // n_heads
            self.scale = self.hd ** -0.5
            self.norm = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, d * 3)
            self.proj = nn.Linear(d, d)
            self.adaln = AdaLNModulation(d, d, rank=rank)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            g1, b1, _, _, gate1, _ = self.adaln(cond)
            x_norm = self.norm(x)
            x_norm = x_norm * (1.0 + g1[:, None, :]) + b1[:, None, :]

            B, N, C = x_norm.shape
            qkv = (
                self.qkv(x_norm)
                .view(B, N, 3, self.n_heads, self.hd)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]

            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(B, N, C)
            out = self.proj(out)
            return x + torch.sigmoid(gate1)[:, None, :] * out

    class GlobalAttentionSDPA(GlobalAttention):
        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            g1, b1, _, _, gate1, _ = self.adaln(cond)
            x_norm = self.norm(x)
            x_norm = x_norm * (1.0 + g1[:, None, :]) + b1[:, None, :]

            B, N, C = x_norm.shape
            qkv = (
                self.qkv(x_norm)
                .view(B, N, 3, self.n_heads, self.hd)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]

            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            out = out.transpose(1, 2).reshape(B, N, C)
            out = self.proj(out)
            return x + torch.sigmoid(gate1)[:, None, :] * out

    class TokenMixerBlock(nn.Module):
        def __init__(self, n_tokens: int, d: int, expansion: int = 4, rank: int = 0):
            super().__init__()
            self.n_tokens = int(n_tokens)
            self.norm1 = nn.LayerNorm(d)
            self.token_mix = nn.Sequential(
                nn.Linear(self.n_tokens, self.n_tokens),
                nn.GELU(),
                nn.Linear(self.n_tokens, self.n_tokens),
            )
            self.norm2 = nn.LayerNorm(d)
            hid = int(d * expansion)
            self.channel_mix = nn.Sequential(
                nn.Linear(d, hid),
                nn.GELU(),
                nn.Linear(hid, d),
            )
            self.adaln = AdaLNModulation(d, d, rank=rank)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            g1, b1, g2, b2, gate1, gate2 = self.adaln(cond)

            h = self.norm1(x)
            h = h * (1.0 + g1[:, None, :]) + b1[:, None, :]
            h = self.token_mix(h.transpose(1, 2)).transpose(1, 2)
            x = x + torch.sigmoid(gate1)[:, None, :] * h

            h = self.norm2(x)
            h = h * (1.0 + g2[:, None, :]) + b2[:, None, :]
            h = self.channel_mix(h)
            x = x + torch.sigmoid(gate2)[:, None, :] * h
            return x

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Case: {case}")
    print(f"dtype: {dtype}")
    print(f"Objective: {objective}")

    case = case.lower()
    if case in ("convmixer", "global_attn", "token_mixer"):
        N = _stage_tokens(stage)
        B = int(batch)
        print(f"Stage: {stage} tokens={N}  batch={B}  dim={dim}  heads={heads}  adaln_rank={adaln_rank}")

        x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
        cond = torch.randn(B, dim, device=device, dtype=dtype)

        if case == "convmixer":
            mod = ConvMixerBlock(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)

            def fn():
                nonlocal x
                x = x.detach().requires_grad_(objective == "train")
                return mod(x, cond)

        elif case == "global_attn":
            mod_ref = GlobalAttention(dim, n_heads=heads, rank=adaln_rank).to(device=device, dtype=dtype)
            mod_opt = GlobalAttentionSDPA(dim, n_heads=heads, rank=adaln_rank).to(device=device, dtype=dtype)
            mod_opt.load_state_dict(mod_ref.state_dict())

            # Correctness check (same shape/dtype) since we changed the attention math path.
            x_ref = x.detach().clone().requires_grad_(objective == "train")
            x_opt = x.detach().clone().requires_grad_(objective == "train")
            out_ref = mod_ref(x_ref, cond)
            out_opt = mod_opt(x_opt, cond)
            if objective == "train":
                out_ref.sum().backward()
                out_opt.sum().backward()
                torch.testing.assert_close(out_opt, out_ref, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=5e-2, atol=5e-2)
                torch.testing.assert_close(
                    mod_opt.qkv.weight.grad, mod_ref.qkv.weight.grad, rtol=2e-1, atol=5e-1
                )
            else:
                torch.testing.assert_close(out_opt, out_ref, rtol=2e-2, atol=2e-2)

            mod_ref.zero_grad(set_to_none=True)
            mod_opt.zero_grad(set_to_none=True)

            def fn_ref():
                x_iter = x.detach().requires_grad_(objective == "train")
                return mod_ref(x_iter, cond)

            def fn_opt():
                x_iter = x.detach().requires_grad_(objective == "train")
                return mod_opt(x_iter, cond)

            fwd_ref, bwd_ref, total_ref = time_fwd_bwd(mod_ref, fn_ref)
            print(f"baseline (manual) fwd: {fwd_ref:.3f} ms  bwd: {bwd_ref:.3f} ms  total: {total_ref:.3f} ms")

            fwd_opt, bwd_opt, total_opt = time_fwd_bwd(mod_opt, fn_opt)
            print(f"candidate (sdpa)  fwd: {fwd_opt:.3f} ms  bwd: {bwd_opt:.3f} ms  total: {total_opt:.3f} ms")
            speedup = total_ref / total_opt
            print(f"speedup: {speedup:.4f}x")
            return {
                "case": case,
                "stage": stage,
                "baseline_total_ms": total_ref,
                "candidate_total_ms": total_opt,
                "speedup": speedup,
            }

        else:
            mod = TokenMixerBlock(n_tokens=N, d=dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)

            def fn():
                nonlocal x
                x = x.detach().requires_grad_(objective == "train")
                return mod(x, cond)

        fwd, bwd, total = time_fwd_bwd(mod, fn)
        print(f"fwd: {fwd:.3f} ms  bwd: {bwd:.3f} ms  total: {total:.3f} ms")
        return {"case": case, "stage": stage, "fwd_ms": fwd, "bwd_ms": bwd, "total_ms": total}

    if case == "text_adapter":
        # Text adapter shape: [B_ctx, S, llm_dim] -> [B_ctx, S, ctx_dim]
        # In sheet-mode training, B_ctx is usually 1 and gets broadcast to the tile batch later.
        Bc = int(ctx_batch)
        S = int(text_seq_len)
        print(f"TextAdapter: ctx_batch={Bc} seq={S} llm_dim={llm_dim} -> ctx_dim={ctx_dim}")

        eps = 1e-6
        x = torch.randn(Bc, S, llm_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

        class TextAdapterBaseline(nn.Module):
            def __init__(self):
                super().__init__()
                self.gamma = nn.Parameter(torch.randn(llm_dim, device=device, dtype=dtype))
                self.w = nn.Parameter(torch.randn(ctx_dim, llm_dim, device=device, dtype=dtype))
                self.b = nn.Parameter(torch.randn(ctx_dim, device=device, dtype=dtype))

            def forward(self, x_ntc: torch.Tensor) -> torch.Tensor:
                inv = (x_ntc.float().pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
                x_norm = (x_ntc.float() * inv).to(dtype=dtype) * self.gamma.to(dtype=dtype)
                return F.linear(x_norm, self.w, self.b)

        mod = TextAdapterBaseline()

        def fn():
            nonlocal x
            x = x.detach().requires_grad_(objective == "train")
            return mod(x)

        fwd, bwd, total = time_fwd_bwd(mod, fn)
        print(f"fwd: {fwd:.3f} ms  bwd: {bwd:.3f} ms  total: {total:.3f} ms")
        return {"case": case, "fwd_ms": fwd, "bwd_ms": bwd, "total_ms": total}

    if case == "perceiver_q":
        # PerceiverResampler q-proj: RMSNorm(latents) + Linear(to_q)
        Bc = int(ctx_batch)
        S = int(text_latents)
        inner = int(text_heads * text_head_dim)  # default: 8*64=512
        print(f"Perceiver q: ctx_batch={Bc} latents={S} ctx_dim={ctx_dim} -> inner={inner}")

        eps = 1e-6
        x = torch.randn(Bc, S, ctx_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

        class PerceiverQBaseline(nn.Module):
            def __init__(self):
                super().__init__()
                self.gamma = nn.Parameter(torch.randn(ctx_dim, device=device, dtype=dtype))
                self.w = nn.Parameter(torch.randn(inner, ctx_dim, device=device, dtype=dtype))

            def forward(self, x_ntc: torch.Tensor) -> torch.Tensor:
                inv = (x_ntc.float().pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
                x_norm = (x_ntc.float() * inv).to(dtype=dtype) * self.gamma.to(dtype=dtype)
                return F.linear(x_norm, self.w, None)

        mod = PerceiverQBaseline()

        def fn():
            nonlocal x
            x = x.detach().requires_grad_(objective == "train")
            return mod(x)

        fwd, bwd, total = time_fwd_bwd(mod, fn)
        print(f"fwd: {fwd:.3f} ms  bwd: {bwd:.3f} ms  total: {total:.3f} ms")
        return {"case": case, "fwd_ms": fwd, "bwd_ms": bwd, "total_ms": total}

    raise ValueError(f"unknown case: {case}")


@app.local_entrypoint()
def main(
    case: str = "convmixer",
    stage: str = "k24",
    iters: int = 50,
    warmup: int = 10,
    batch: int = 104,
    dim: int = 1024,
    heads: int = 16,
    adaln_rank: int = 64,
    ctx_batch: int = 1,
    llm_dim: int = 2304,
    ctx_dim: int = 1024,
    text_seq_len: int = 256,
    text_latents: int = 64,
    text_heads: int = 8,
    text_head_dim: int = 64,
    objective: str = "train",
):
    run.remote(
        case=case,
        stage=stage,
        iters=iters,
        warmup=warmup,
        batch=batch,
        dim=dim,
        heads=heads,
        adaln_rank=adaln_rank,
        ctx_batch=ctx_batch,
        llm_dim=llm_dim,
        ctx_dim=ctx_dim,
        text_seq_len=text_seq_len,
        text_latents=text_latents,
        text_heads=text_heads,
        text_head_dim=text_head_dim,
        objective=objective,
    )
