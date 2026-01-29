#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass TextAdapter, with an A/B:
- baseline: manual RMSNorm (float32 reduction) + linear
- candidate: fused RMSNorm (torch.nn.functional.rms_norm if available; else nn.RMSNorm) + linear

Primary run (per brief's optional text path check):
  modal run bench_hourglass_text_adapter_rmsnorm_ab_modal.py --ctx-batch 1 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench-rmsnorm-text-adapter-a4t4")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "numpy",
)


@app.function(image=image, gpu="H100", timeout=600)
def run(
    iters: int = 80,
    warmup: int = 20,
    # Text path knobs (these mirror our training behavior: ctx is usually broadcast)
    ctx_batch: int = 1,
    llm_dim: int = 2304,
    ctx_dim: int = 1024,
    text_seq_len: int = 256,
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

    def _check_close(
        name: str, a: torch.Tensor, b: torch.Tensor, rtol: float = 5e-2, atol: float = 5e-2
    ) -> None:
        a32 = a.detach().float()
        b32 = b.detach().float()
        abs_max = (a32 - b32).abs().max().item()
        denom = b32.abs().max().item()
        rel_max = abs_max / max(denom, 1e-8)
        print(f"[check] {name}: abs_max={abs_max:.3e} rel_max={rel_max:.3e} (rtol={rtol} atol={atol})")
        # Elementwise checks can be noisy for bf16, especially for normalization paths.
        # Prefer relative-L2 checks below to catch gross drift.

    def _check_rel_l2(name: str, a: torch.Tensor, b: torch.Tensor, max_rel_l2: float) -> None:
        a32 = a.detach().float().flatten()
        b32 = b.detach().float().flatten()
        ref = b32.norm()
        diff = (a32 - b32).norm()
        rel_l2 = (diff / (ref + 1e-12)).item()
        print(f"[check] {name}: rel_l2={rel_l2:.3e} (max={max_rel_l2:.3e})")
        if rel_l2 > max_rel_l2:
            raise AssertionError(f"{name} rel_l2 {rel_l2:.3e} exceeded {max_rel_l2:.3e}")

    eps = 1e-6

    class TextAdapterManual(nn.Module):
        def __init__(self):
            super().__init__()
            self.gamma = nn.Parameter(torch.randn(llm_dim, device=device, dtype=dtype))
            self.w = nn.Parameter(torch.randn(ctx_dim, llm_dim, device=device, dtype=dtype))
            self.b = nn.Parameter(torch.randn(ctx_dim, device=device, dtype=dtype))

        def forward(self, x_ntc: torch.Tensor) -> torch.Tensor:
            inv = (x_ntc.float().pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
            x_norm = (x_ntc.float() * inv).to(dtype=dtype) * self.gamma.to(dtype=dtype)
            return F.linear(x_norm, self.w, self.b)

    class TextAdapterFused(nn.Module):
        def __init__(self):
            super().__init__()
            self.gamma = nn.Parameter(torch.randn(llm_dim, device=device, dtype=dtype))
            self.w = nn.Parameter(torch.randn(ctx_dim, llm_dim, device=device, dtype=dtype))
            self.b = nn.Parameter(torch.randn(ctx_dim, device=device, dtype=dtype))

            self._has_f_rms_norm = hasattr(F, "rms_norm")
            self._has_nn_rms_norm = hasattr(nn, "RMSNorm")
            self._nn_rms = None
            if (not self._has_f_rms_norm) and self._has_nn_rms_norm:
                # Fallback path: use RMSNorm module without affine and apply gamma manually.
                self._nn_rms = nn.RMSNorm(llm_dim, eps=eps, elementwise_affine=False).to(
                    device=device, dtype=dtype
                )

        def forward(self, x_ntc: torch.Tensor) -> torch.Tensor:
            if self._has_f_rms_norm:
                try:
                    x_norm = F.rms_norm(x_ntc, (llm_dim,), weight=self.gamma, eps=eps)
                except TypeError:
                    # Older calling convention: positional weight, eps.
                    x_norm = F.rms_norm(x_ntc, (llm_dim,), self.gamma, eps)
            elif self._nn_rms is not None:
                x_norm = self._nn_rms(x_ntc) * self.gamma
            else:
                raise RuntimeError("Neither torch.nn.functional.rms_norm nor nn.RMSNorm is available.")
            return F.linear(x_norm, self.w, self.b)

    Bc = int(ctx_batch)
    S = int(text_seq_len)
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"dtype: {dtype}")
    print(f"Objective: {objective}")
    print(f"TextAdapter: ctx_batch={Bc} seq={S} llm_dim={llm_dim} -> ctx_dim={ctx_dim}")
    print("A/B: manual RMSNorm vs fused RMSNorm")

    x = torch.randn(Bc, S, llm_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

    base_mod = TextAdapterManual()
    cand_mod = TextAdapterFused()
    cand_mod.load_state_dict(base_mod.state_dict(), strict=True)

    # Correctness check (expect bf16 drift; compare float32 views + rel-L2 on grads).
    x0 = x.detach().clone().requires_grad_(objective == "train")
    x1 = x.detach().clone().requires_grad_(objective == "train")
    y0 = base_mod(x0)
    y1 = cand_mod(x1)
    _check_close("out", y1, y0, rtol=5e-2, atol=5e-2)
    _check_rel_l2("out", y1, y0, max_rel_l2=2e-2)

    if objective == "train":
        y0.sum().backward()
        y1.sum().backward()
        assert x0.grad is not None and x1.grad is not None
        assert torch.isfinite(y1).all()
        assert torch.isfinite(x1.grad).all()
        _check_close("x.grad", x1.grad, x0.grad, rtol=8e-2, atol=8e-2)
        _check_rel_l2("x.grad", x1.grad, x0.grad, max_rel_l2=3e-2)
        _check_rel_l2("gamma.grad", cand_mod.gamma.grad, base_mod.gamma.grad, max_rel_l2=8e-2)
        _check_rel_l2("w.grad", cand_mod.w.grad, base_mod.w.grad, max_rel_l2=8e-2)
        _check_rel_l2("b.grad", cand_mod.b.grad, base_mod.b.grad, max_rel_l2=8e-2)

    torch.cuda.synchronize()

    def _bench(mod: nn.Module, impl: str):
        x_local = torch.randn(Bc, S, llm_dim, device=device, dtype=dtype, requires_grad=(objective == "train"))

        def fn():
            nonlocal x_local
            x_local = x_local.detach().requires_grad_(objective == "train")
            return mod(x_local)

        fwd, bwd, total = time_fwd_bwd(mod, fn)
        print(f"[{impl}] fwd: {fwd:.3f} ms  bwd: {bwd:.3f} ms  total: {total:.3f} ms")
        return fwd, bwd, total

    _, _, total0 = _bench(base_mod, "manual")
    _, _, total1 = _bench(cand_mod, "fused_rms_norm")
    speedup = total0 / total1
    print(f"[ab] speedup: {speedup:.4f}x (manual_total={total0:.3f} ms, fused_total={total1:.3f} ms)")
    return {
        "case": "text_adapter",
        "baseline_total_ms": total0,
        "candidate_total_ms": total1,
        "speedup": speedup,
    }


@app.local_entrypoint()
def main(
    iters: int = 80,
    warmup: int = 20,
    ctx_batch: int = 1,
    llm_dim: int = 2304,
    ctx_dim: int = 1024,
    text_seq_len: int = 256,
    objective: str = "train",
):
    run.remote(
        iters=iters,
        warmup=warmup,
        ctx_batch=ctx_batch,
        llm_dim=llm_dim,
        ctx_dim=ctx_dim,
        text_seq_len=text_seq_len,
        objective=objective,
    )
