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

app = modal.App("hourglass-kernel-microbench-compile-sdpa-global-attn-a4t6")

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
        def __init__(self, d: int, n_heads: int, rank: int = 0, use_sdpa: bool = False):
            super().__init__()
            if d % n_heads != 0:
                raise ValueError(f"dim must be divisible by heads: dim={d} heads={n_heads}")
            self.d = d
            self.n_heads = n_heads
            self.hd = d // n_heads
            self.scale = self.hd ** -0.5
            self.use_sdpa = bool(use_sdpa)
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

            if self.use_sdpa:
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                ).transpose(1, 2).reshape(B, N, C)
            else:
                attn = (q @ k.transpose(-2, -1)) * self.scale
                attn = attn.softmax(dim=-1)
                out = (attn @ v).transpose(1, 2).reshape(B, N, C)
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
    if case in (
        "convmixer",
        "global_attn",
        "global_attn_sdpa",
        "global_attn_ab",
        "global_attn_ab_sdpa_compile",
        "token_mixer",
    ):
        N = _stage_tokens(stage)
        B = int(batch)
        print(f"Stage: {stage} tokens={N}  batch={B}  dim={dim}  heads={heads}  adaln_rank={adaln_rank}")

        if case == "convmixer":
            x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
            cond = torch.randn(B, dim, device=device, dtype=dtype)
            mod = ConvMixerBlock(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)

            def fn():
                nonlocal x
                x = x.detach().requires_grad_(objective == "train")
                return mod(x, cond)

        elif case in ("global_attn", "global_attn_sdpa", "global_attn_ab", "global_attn_ab_sdpa_compile"):
            x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
            cond = torch.randn(B, dim, device=device, dtype=dtype)

            def _check_close(
                name: str, a: torch.Tensor, b: torch.Tensor, rtol: float = 5e-2, atol: float = 5e-2
            ) -> None:
                a32 = a.detach().float()
                b32 = b.detach().float()
                abs_max = (a32 - b32).abs().max().item()
                denom = b32.abs().max().item()
                rel_max = abs_max / max(denom, 1e-8)
                print(f"[check] {name}: abs_max={abs_max:.3e} rel_max={rel_max:.3e} (rtol={rtol} atol={atol})")
                torch.testing.assert_close(a32, b32, rtol=rtol, atol=atol)

            def _check_grad_rel_l2(name: str, a: torch.Tensor, b: torch.Tensor, max_rel_l2: float = 5e-2) -> None:
                a32 = a.detach().float().flatten()
                b32 = b.detach().float().flatten()
                ref = b32.norm()
                diff = (a32 - b32).norm()
                rel_l2 = (diff / (ref + 1e-12)).item()
                print(f"[check] {name}: rel_l2={rel_l2:.3e} (max={max_rel_l2:.3e})")
                if rel_l2 > max_rel_l2:
                    raise AssertionError(f"{name} rel_l2 {rel_l2:.3e} exceeded {max_rel_l2:.3e}")

            def _bench_global_attn(mod: nn.Module, impl: str):
                x_local = torch.randn(
                    B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train")
                )

                def fn():
                    nonlocal x_local
                    x_local = x_local.detach().requires_grad_(objective == "train")
                    return mod(x_local, cond)

                fwd, bwd, total = time_fwd_bwd(mod, fn)
                print(f"[{impl}] fwd: {fwd:.3f} ms  bwd: {bwd:.3f} ms  total: {total:.3f} ms")
                return fwd, bwd, total

            if case == "global_attn_ab":
                # A/B: baseline vs SDPA (FlashAttention if selected by torch) + correctness check.
                print("GlobalAttention impl: A/B baseline vs SDPA")
                base_mod = GlobalAttention(dim, n_heads=heads, rank=adaln_rank, use_sdpa=False).to(
                    device=device, dtype=dtype
                )
                sdpa_mod = GlobalAttention(dim, n_heads=heads, rank=adaln_rank, use_sdpa=True).to(
                    device=device, dtype=dtype
                )
                sdpa_mod.load_state_dict(base_mod.state_dict(), strict=True)

                x_chk = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
                x_chk2 = x_chk.detach().clone().requires_grad_(objective == "train")
                cond_chk = torch.randn(B, dim, device=device, dtype=dtype)

                y0 = base_mod(x_chk, cond_chk)
                y1 = sdpa_mod(x_chk2, cond_chk)
                _check_close("out", y1, y0, rtol=5e-2, atol=5e-2)
                if objective == "train":
                    y0.sum().backward()
                    y1.sum().backward()
                    _check_close("x.grad", x_chk2.grad, x_chk.grad, rtol=5e-2, atol=5e-2)
                    for (n0, p0), (n1, p1) in zip(
                        base_mod.named_parameters(), sdpa_mod.named_parameters(), strict=True
                    ):
                        assert n0 == n1
                        _check_grad_rel_l2(f"param.grad.{n1}", p1.grad, p0.grad, max_rel_l2=5e-2)

                torch.cuda.synchronize()
                torch.cuda.synchronize()
                fwd0, bwd0, total0 = _bench_global_attn(base_mod, "baseline")
                torch.cuda.synchronize()
                fwd1, bwd1, total1 = _bench_global_attn(sdpa_mod, "sdpa")
                speedup = total0 / total1
                print(f"[ab] speedup: {speedup:.4f}x (baseline_total={total0:.3f} ms, sdpa_total={total1:.3f} ms)")
                return {
                    "case": case,
                    "stage": stage,
                    "baseline_total_ms": total0,
                    "sdpa_total_ms": total1,
                    "speedup": speedup,
                }

            if case == "global_attn_ab_sdpa_compile":
                # A/B: SDPA eager vs torch.compile(SDPA) + correctness check.
                print("GlobalAttention impl: A/B SDPA eager vs torch.compile(SDPA)")
                base_mod = GlobalAttention(dim, n_heads=heads, rank=adaln_rank, use_sdpa=True).to(
                    device=device, dtype=dtype
                )
                comp_raw = GlobalAttention(dim, n_heads=heads, rank=adaln_rank, use_sdpa=True).to(
                    device=device, dtype=dtype
                )
                comp_raw.load_state_dict(base_mod.state_dict(), strict=True)
                comp_mod = torch.compile(comp_raw)

                x_chk = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
                x_chk2 = x_chk.detach().clone().requires_grad_(objective == "train")
                cond_chk = torch.randn(B, dim, device=device, dtype=dtype)

                y0 = base_mod(x_chk, cond_chk)
                y1 = comp_mod(x_chk2, cond_chk)
                _check_close("out", y1, y0, rtol=5e-2, atol=5e-2)
                if objective == "train":
                    y0.sum().backward()
                    y1.sum().backward()
                    _check_close("x.grad", x_chk2.grad, x_chk.grad, rtol=5e-2, atol=5e-2)
                    for (n0, p0), (n1, p1) in zip(
                        base_mod.named_parameters(), comp_raw.named_parameters(), strict=True
                    ):
                        assert n0 == n1
                        _check_grad_rel_l2(f"param.grad.{n1}", p1.grad, p0.grad, max_rel_l2=5e-2)

                torch.cuda.synchronize()
                torch.cuda.synchronize()
                fwd0, bwd0, total0 = _bench_global_attn(base_mod, "sdpa_eager")
                torch.cuda.synchronize()
                fwd1, bwd1, total1 = _bench_global_attn(comp_mod, "sdpa_compile")
                speedup = total0 / total1
                print(
                    f"[ab] speedup: {speedup:.4f}x (sdpa_eager_total={total0:.3f} ms, sdpa_compile_total={total1:.3f} ms)"
                )
                return {
                    "case": case,
                    "stage": stage,
                    "sdpa_eager_total_ms": total0,
                    "sdpa_compile_total_ms": total1,
                    "speedup": speedup,
                }

            use_sdpa = case == "global_attn_sdpa"
            print(f"GlobalAttention impl: {'sdpa' if use_sdpa else 'baseline'}")
            mod = GlobalAttention(dim, n_heads=heads, rank=adaln_rank, use_sdpa=use_sdpa).to(device=device, dtype=dtype)

            def fn():
                nonlocal x
                x = x.detach().requires_grad_(objective == "train")
                return mod(x, cond)

        else:
            x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
            cond = torch.randn(B, dim, device=device, dtype=dtype)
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
