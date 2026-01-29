#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass text_adapter, with an A/B:
- baseline: eager TextAdapterBaseline (manual RMSNorm + linear)
- candidate: torch.compile(TextAdapterBaseline)

Run (per brief's optional text_adapter check):
  modal run bench_hourglass_text_adapter_compile_ab_modal.py --ctx-batch 1 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench-compile-text-adapter-ab-a3t5")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "numpy",
)


@app.function(image=image, gpu="H100", timeout=600)
def run(
    iters: int = 300,
    warmup: int = 80,
    # Text path knobs (mirror base harness defaults)
    ctx_batch: int = 1,
    llm_dim: int = 2304,
    ctx_dim: int = 1024,
    text_seq_len: int = 256,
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

        # Forward-only (autograd graph build included).
        start_f = torch.cuda.Event(enable_timing=True)
        end_f = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_f.record()
        for _ in range(iters):
            _ = fn()
        end_f.record()
        torch.cuda.synchronize()
        fwd_ms = start_f.elapsed_time(end_f) / iters

        # Forward+backward total.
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
        bwd_ms = max(total_ms - fwd_ms, 0.0)
        return fwd_ms, bwd_ms, total_ms

    def _check_rel_l2(name: str, a: torch.Tensor, b: torch.Tensor, max_rel_l2: float) -> None:
        a32 = a.detach().float().flatten()
        b32 = b.detach().float().flatten()
        ref = b32.norm()
        diff = (a32 - b32).norm()
        rel_l2 = (diff / (ref + 1e-12)).item()
        print(f"[check] {name}: rel_l2={rel_l2:.3e} (max={max_rel_l2:.3e})")
        if rel_l2 > max_rel_l2:
            raise AssertionError(f"{name} rel_l2 {rel_l2:.3e} exceeded {max_rel_l2:.3e}")

    Bc = int(ctx_batch)
    S = int(text_seq_len)
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"torch: {torch.__version__}")
    print(f"dtype: {dtype}")
    print(f"Objective: {objective}")
    print(f"TextAdapter: ctx_batch={Bc} seq={S} llm_dim={llm_dim} -> ctx_dim={ctx_dim}")
    print(f'A/B: eager vs torch.compile(mode="{compile_mode}") (manual RMSNorm)')

    eps = 1e-6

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

    base_mod = TextAdapterBaseline()
    cand_raw = TextAdapterBaseline()
    cand_raw.load_state_dict(base_mod.state_dict(), strict=True)
    cand_mod = torch.compile(cand_raw, mode=compile_mode)

    x = torch.randn(Bc, S, llm_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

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
        _check_rel_l2("b.grad", cand_raw.b.grad, base_mod.b.grad, max_rel_l2=8e-2)

    torch.cuda.synchronize()

    def _bench(mod: nn.Module, impl: str):
        x_local = torch.randn(Bc, S, llm_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

        def fn():
            nonlocal x_local
            x_local = x_local.detach().requires_grad_(objective == "train")
            return mod(x_local)

        fwd, bwd, total = time_total(mod, fn)
        print(f"[{impl}] fwd: {fwd:.6f} ms  bwd: {bwd:.6f} ms  total: {total:.6f} ms")
        return fwd, bwd, total

    _, _, total0 = _bench(base_mod, "eager")
    _, _, total1 = _bench(cand_mod, f'compile(mode="{compile_mode}")')
    speedup = total0 / total1
    print(f"[ab] speedup: {speedup:.4f}x (eager_total={total0:.6f} ms, compile_total={total1:.6f} ms)")
    return {
        "case": "text_adapter",
        "compile_mode": compile_mode,
        "baseline_total_ms": total0,
        "candidate_total_ms": total1,
        "speedup": speedup,
    }


@app.local_entrypoint()
def main(
    iters: int = 300,
    warmup: int = 80,
    ctx_batch: int = 1,
    llm_dim: int = 2304,
    ctx_dim: int = 1024,
    text_seq_len: int = 256,
    objective: str = "train",
    compile_mode: str = "max-autotune",
):
    run.remote(
        iters=iters,
        warmup=warmup,
        ctx_batch=ctx_batch,
        llm_dim=llm_dim,
        ctx_dim=ctx_dim,
        text_seq_len=text_seq_len,
        objective=objective,
        compile_mode=compile_mode,
    )

