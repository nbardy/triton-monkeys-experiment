#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass convmixer, with an A/B:
- baseline: eager module
- candidate: torch.compile(module)

Primary run (per brief):
  modal run bench_hourglass_compile_convmixer_ab_modal.py --case convmixer --stage k24 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "numpy",
)


@app.function(image=image, gpu="H100", timeout=900)
def run(
    case: str = "convmixer",
    stage: str = "k24",
    iters: int = 50,
    warmup: int = 10,
    batch: int = 104,
    dim: int = 1024,
    heads: int = 16,
    adaln_rank: int = 64,
    objective: str = "train",  # train | infer
    compile_mode: str = "reduce-overhead",  # default | reduce-overhead | max-autotune
):
    import time

    import torch
    import torch.nn as nn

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

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Case: {case}")
    print(f"dtype: {dtype}")
    print(f"Objective: {objective}")

    case = case.lower()
    if case != "convmixer":
        raise ValueError("This A/B script only supports: --case convmixer")

    N = _stage_tokens(stage)
    B = int(batch)
    print(f"Stage: {stage} tokens={N}  batch={B}  dim={dim}  heads={heads}  adaln_rank={adaln_rank}")
    print(f"Candidate: torch.compile(mode={compile_mode!r})")

    x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
    cond = torch.randn(B, dim, device=device, dtype=dtype)

    mod_ref = ConvMixerBlock(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_opt = ConvMixerBlock(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_opt.load_state_dict(mod_ref.state_dict())

    mod_opt_compiled = torch.compile(mod_opt, mode=compile_mode)

    # Correctness check (compile should preserve numerics; allow bf16 drift).
    x_ref = x.detach().clone().requires_grad_(objective == "train")
    x_opt = x.detach().clone().requires_grad_(objective == "train")
    out_ref = mod_ref(x_ref, cond)
    out_opt = mod_opt_compiled(x_opt, cond)
    if objective == "train":
        out_ref.sum().backward()
        out_opt.sum().backward()
        assert torch.isfinite(out_opt).all()
        assert torch.isfinite(x_opt.grad).all()
        torch.testing.assert_close(out_opt, out_ref, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=8e-2, atol=8e-2)
        torch.testing.assert_close(mod_opt.dwconv.weight.grad, mod_ref.dwconv.weight.grad, rtol=5e-1, atol=1.0)
        torch.testing.assert_close(mod_opt.mlp[0].weight.grad, mod_ref.mlp[0].weight.grad, rtol=5e-1, atol=5.0)
    else:
        torch.testing.assert_close(out_opt, out_ref, rtol=5e-2, atol=5e-2)

    mod_ref.zero_grad(set_to_none=True)
    mod_opt.zero_grad(set_to_none=True)

    def fn_ref():
        x_iter = x.detach().requires_grad_(objective == "train")
        return mod_ref(x_iter, cond)

    def fn_opt():
        x_iter = x.detach().requires_grad_(objective == "train")
        return mod_opt_compiled(x_iter, cond)

    fwd_ref, bwd_ref, total_ref = time_fwd_bwd(mod_ref, fn_ref)
    print(f"baseline (eager)   fwd: {fwd_ref:.3f} ms  bwd: {bwd_ref:.3f} ms  total: {total_ref:.3f} ms")

    fwd_opt, bwd_opt, total_opt = time_fwd_bwd(mod_opt_compiled, fn_opt)
    print(f"candidate (compile) fwd: {fwd_opt:.3f} ms  bwd: {bwd_opt:.3f} ms  total: {total_opt:.3f} ms")

    speedup = total_ref / total_opt
    print(f"speedup: {speedup:.4f}x")
    return {
        "case": case,
        "stage": stage,
        "baseline_total_ms": total_ref,
        "candidate_total_ms": total_opt,
        "speedup": speedup,
    }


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
    objective: str = "train",
    compile_mode: str = "reduce-overhead",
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
        objective=objective,
        compile_mode=compile_mode,
    )
