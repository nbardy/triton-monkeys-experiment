#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass perceiver_q, with an A/B:
- baseline: fused RMSNorm (torch.nn.functional.rms_norm if available; else nn.RMSNorm) + linear (to_q)
- candidate: torch.compile(baseline)

Run (per brief's optional perceiver_q check):
  modal run bench_hourglass_perceiver_q_rmsnorm_compile_ab_modal.py --ctx-batch 1 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench-compile-rmsnorm-perceiver-q-ab-a3t6")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "numpy",
)


@app.function(image=image, gpu="H100", timeout=600)
def run(
    iters: int = 800,
    warmup: int = 120,
    # Perceiver q path knobs (mirror base harness defaults)
    ctx_batch: int = 1,
    ctx_dim: int = 1024,
    text_latents: int = 64,
    text_heads: int = 8,
    text_head_dim: int = 64,
    objective: str = "train",  # train | infer
    compile_mode: str = "max-autotune",  # default | reduce-overhead | max-autotune
):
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

    def time_total(mod: nn.Module, fn) -> tuple[float, float, float]:
        for _ in range(warmup):
            if objective == "train":
                mod.zero_grad(set_to_none=True)
            out = fn()
            if objective == "train":
                out.sum().backward()
        torch.cuda.synchronize()

        if objective == "infer":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start.record()
            for _ in range(iters):
                _ = fn()
            end.record()
            torch.cuda.synchronize()
            total_ms = start.elapsed_time(end) / iters
            return total_ms, 0.0, total_ms

        # NOTE: For compiled training paths, forward-only timing can be misleading due
        # to CUDAGraph bookkeeping ("pending, uninvoked backwards"). We only time the
        # fwd+bwd total since that's what the PixelDiT score uses.
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(iters):
            mod.zero_grad(set_to_none=True)
            out = fn()
            out.sum().backward()
        end.record()
        torch.cuda.synchronize()
        total_ms = start.elapsed_time(end) / iters
        return float("nan"), float("nan"), total_ms

    def _check_rel_l2(name: str, a: torch.Tensor, b: torch.Tensor, max_rel_l2: float) -> None:
        a32 = a.detach().float().flatten()
        b32 = b.detach().float().flatten()
        ref = b32.norm()
        diff = (a32 - b32).norm()
        rel_l2 = (diff / (ref + 1e-12)).item()
        print(f"[check] {name}: rel_l2={rel_l2:.3e} (max={max_rel_l2:.3e})")
        if rel_l2 > max_rel_l2:
            raise AssertionError(f"{name} rel_l2 {rel_l2:.3e} exceeded {max_rel_l2:.3e}")

    inner = int(text_heads * text_head_dim)  # default: 8*64=512
    Bc = int(ctx_batch)
    S = int(text_latents)
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"torch: {torch.__version__}")
    print(f"dtype: {dtype}")
    print(f"Objective: {objective}")
    print(f"Perceiver q: ctx_batch={Bc} latents={S} ctx_dim={ctx_dim} -> inner={inner}")
    print(f'A/B: fused RMSNorm eager vs torch.compile(mode="{compile_mode}") (fused RMSNorm)')

    eps = 1e-6

    class PerceiverQFused(nn.Module):
        def __init__(self):
            super().__init__()
            self.gamma = nn.Parameter(torch.randn(ctx_dim, device=device, dtype=dtype))
            self.w = nn.Parameter(torch.randn(inner, ctx_dim, device=device, dtype=dtype))

            self._has_f_rms_norm = hasattr(F, "rms_norm")
            self._has_nn_rms_norm = hasattr(nn, "RMSNorm")
            self._nn_rms = None
            if (not self._has_f_rms_norm) and self._has_nn_rms_norm:
                self._nn_rms = nn.RMSNorm(ctx_dim, eps=eps, elementwise_affine=False).to(
                    device=device, dtype=dtype
                )

        def forward(self, x_ntc: torch.Tensor) -> torch.Tensor:
            if self._has_f_rms_norm:
                try:
                    x_norm = F.rms_norm(x_ntc, (ctx_dim,), weight=self.gamma, eps=eps)
                except TypeError:
                    x_norm = F.rms_norm(x_ntc, (ctx_dim,), self.gamma, eps)
            elif self._nn_rms is not None:
                x_norm = self._nn_rms(x_ntc) * self.gamma
            else:
                raise RuntimeError("Neither torch.nn.functional.rms_norm nor nn.RMSNorm is available.")
            return F.linear(x_norm, self.w, None)

    base_mod = PerceiverQFused()
    cand_raw = PerceiverQFused()
    cand_raw.load_state_dict(base_mod.state_dict(), strict=True)
    cand_mod = torch.compile(cand_raw, mode=compile_mode)

    x = torch.randn(Bc, S, ctx_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

    # Correctness check (compile should preserve numerics; allow bf16 drift).
    x0 = x.detach().clone().requires_grad_(objective == "train")
    x1 = x.detach().clone().requires_grad_(objective == "train")
    y0 = base_mod(x0)
    y1 = cand_mod(x1)
    assert torch.isfinite(y1).all()
    _check_rel_l2("out", y1, y0, max_rel_l2=2e-2)

    if objective == "train":
        y0.sum().backward()
        y1.sum().backward()
        assert x0.grad is not None and x1.grad is not None
        assert torch.isfinite(x1.grad).all()
        _check_rel_l2("x.grad", x1.grad, x0.grad, max_rel_l2=3e-2)
        _check_rel_l2("gamma.grad", cand_raw.gamma.grad, base_mod.gamma.grad, max_rel_l2=8e-2)
        _check_rel_l2("w.grad", cand_raw.w.grad, base_mod.w.grad, max_rel_l2=8e-2)

    torch.cuda.synchronize()

    def _bench(mod: nn.Module, impl: str):
        x_local = torch.randn(Bc, S, ctx_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

        def fn():
            nonlocal x_local
            x_local = x_local.detach().requires_grad_(objective == "train")
            return mod(x_local)

        fwd, bwd, total = time_total(mod, fn)
        if objective == "train":
            print(f"[{impl}] total: {total:.6f} ms")
        else:
            print(f"[{impl}] fwd: {fwd:.6f} ms  bwd: {bwd:.6f} ms  total: {total:.6f} ms")
        return fwd, bwd, total

    _, _, total0 = _bench(base_mod, "fused_eager")
    _, _, total1 = _bench(cand_mod, f'compile(mode="{compile_mode}")')
    speedup = total0 / total1
    print(f"[ab] speedup: {speedup:.4f}x (fused_total={total0:.6f} ms, compile_total={total1:.6f} ms)")
    return {
        "case": "perceiver_q",
        "compile_mode": compile_mode,
        "baseline_total_ms": total0,
        "candidate_total_ms": total1,
        "speedup": speedup,
    }


@app.local_entrypoint()
def main(
    iters: int = 800,
    warmup: int = 120,
    ctx_batch: int = 1,
    ctx_dim: int = 1024,
    text_latents: int = 64,
    text_heads: int = 8,
    text_head_dim: int = 64,
    objective: str = "train",
    compile_mode: str = "max-autotune",
):
    run.remote(
        iters=iters,
        warmup=warmup,
        ctx_batch=ctx_batch,
        ctx_dim=ctx_dim,
        text_latents=text_latents,
        text_heads=text_heads,
        text_head_dim=text_head_dim,
        objective=objective,
        compile_mode=compile_mode,
    )
