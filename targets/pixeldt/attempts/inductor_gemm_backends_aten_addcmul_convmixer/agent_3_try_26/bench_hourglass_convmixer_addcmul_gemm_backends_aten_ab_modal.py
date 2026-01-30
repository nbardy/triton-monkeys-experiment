#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass ConvMixer at sheet-mode shapes, with an A/B:

- baseline: ConvMixerBlockAddcmul + torch.compile(mode=mode) (default GEMM backends)
- candidate: same block + torch.compile(mode=mode) under
    torch._inductor.config.patch({"max_autotune_gemm_backends": "ATEN"})

Primary run (per brief):
  modal run bench_hourglass_convmixer_addcmul_gemm_backends_aten_ab_modal.py --stage k24 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench-gemm-backends-aten-addcmul-a3t26")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "numpy",
)


@app.function(image=image, gpu="H100", timeout=900)
def run(
    stage: str = "k24",
    iters: int = 80,
    warmup: int = 20,
    batch: int = 104,
    dim: int = 1024,
    adaln_rank: int = 64,
    objective: str = "train",  # train | infer
    mode: str = "max-autotune",  # default | reduce-overhead | max-autotune
    candidate_gemm_backends: str = "ATEN",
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
        # Warmup (also triggers compile/tuning).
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

    class ConvMixerBlockAddcmul(nn.Module):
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
            h = torch.addcmul(b1[:, None, :], h, (1.0 + g1)[:, None, :])
            h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
            x = torch.addcmul(x, h, torch.sigmoid(gate1)[:, None, :])

            h = self.norm2(x)
            h = torch.addcmul(b2[:, None, :], h, (1.0 + g2)[:, None, :])
            h = self.mlp(h)
            x = torch.addcmul(x, h, torch.sigmoid(gate2)[:, None, :])
            return x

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

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"torch: {torch.__version__}")
    print(f"dtype: {dtype}")
    print(f"Objective: {objective}")

    N = _stage_tokens(stage)
    B = int(batch)
    print(f"Stage: {stage} tokens={N}  batch={B}  dim={dim}  adaln_rank={adaln_rank}")
    print(f"Block: ConvMixerBlockAddcmul (compiled)")
    print(f"mode: {mode!r}")

    key = "max_autotune_gemm_backends"
    can_patch = False
    default_val = None
    try:
        import torch._inductor.config as cfg

        can_patch = hasattr(cfg, "patch")
        default_val = getattr(cfg, key, None)
        print(f"torch._inductor.config.{key} default={default_val!r}")
    except Exception as e:
        print(f"[warn] torch._inductor.config unavailable ({type(e).__name__}: {e}); skipping config patch")
        cfg = None

    print("Baseline: default GEMM backends")
    print(f"Candidate: {key}={candidate_gemm_backends!r}")

    x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
    cond = torch.randn(B, dim, device=device, dtype=dtype)

    mod_ref = ConvMixerBlockAddcmul(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)

    mod_base = ConvMixerBlockAddcmul(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_base.load_state_dict(mod_ref.state_dict())
    mod_base_compiled = torch.compile(mod_base, mode=mode)

    mod_cand = ConvMixerBlockAddcmul(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_cand.load_state_dict(mod_ref.state_dict())
    if can_patch and cfg is not None:
        with cfg.patch({key: candidate_gemm_backends}):
            mod_cand_compiled = torch.compile(mod_cand, mode=mode)
    else:
        mod_cand_compiled = torch.compile(mod_cand, mode=mode)

    # Correctness check (compile-time backend changes should preserve numerics; allow bf16 drift).
    x_ref = x.detach().clone().requires_grad_(objective == "train")
    x_base = x.detach().clone().requires_grad_(objective == "train")
    x_cand = x.detach().clone().requires_grad_(objective == "train")

    out_ref = mod_ref(x_ref, cond)
    out_base = mod_base_compiled(x_base, cond)
    out_cand = mod_cand_compiled(x_cand, cond)

    if objective == "train":
        out_ref.sum().backward()
        out_base.sum().backward()
        out_cand.sum().backward()

        assert torch.isfinite(out_base).all()
        assert torch.isfinite(out_cand).all()
        assert torch.isfinite(x_base.grad).all()
        assert torch.isfinite(x_cand.grad).all()

        _check_close("out_base vs ref", out_base, out_ref)
        _check_close("out_cand vs ref", out_cand, out_ref)
        _check_grad_rel_l2("x.grad base vs ref", x_base.grad, x_ref.grad, max_rel_l2=6e-2)
        _check_grad_rel_l2("x.grad cand vs ref", x_cand.grad, x_ref.grad, max_rel_l2=6e-2)
        _check_grad_rel_l2(
            "dwconv.weight.grad cand vs base",
            mod_cand.dwconv.weight.grad,
            mod_base.dwconv.weight.grad,
            max_rel_l2=8e-2,
        )
        _check_grad_rel_l2(
            "mlp[0].weight.grad cand vs base",
            mod_cand.mlp[0].weight.grad,
            mod_base.mlp[0].weight.grad,
            max_rel_l2=1e-1,
        )
    else:
        _check_close("out_base vs ref", out_base, out_ref)
        _check_close("out_cand vs ref", out_cand, out_ref)

    mod_base.zero_grad(set_to_none=True)
    mod_cand.zero_grad(set_to_none=True)

    def fn_base():
        x_iter = x.detach().requires_grad_(objective == "train")
        return mod_base_compiled(x_iter, cond)

    def fn_cand():
        x_iter = x.detach().requires_grad_(objective == "train")
        return mod_cand_compiled(x_iter, cond)

    fwd_base, bwd_base, total_base = time_fwd_bwd(mod_base_compiled, fn_base)
    print(f"baseline fwd: {fwd_base:.3f} ms  bwd: {bwd_base:.3f} ms  total: {total_base:.3f} ms")

    fwd_cand, bwd_cand, total_cand = time_fwd_bwd(mod_cand_compiled, fn_cand)
    print(f"candidate fwd: {fwd_cand:.3f} ms  bwd: {bwd_cand:.3f} ms  total: {total_cand:.3f} ms")

    speedup = total_base / total_cand
    print(f"speedup: {speedup:.4f}x")
    return {
        "stage": stage,
        "objective": objective,
        "mode": mode,
        "candidate_gemm_backends": candidate_gemm_backends,
        "baseline_total_ms": total_base,
        "candidate_total_ms": total_cand,
        "speedup": speedup,
        "default_max_autotune_gemm_backends": default_val,
    }


@app.local_entrypoint()
def main(
    stage: str = "k24",
    iters: int = 80,
    warmup: int = 20,
    batch: int = 104,
    dim: int = 1024,
    adaln_rank: int = 64,
    objective: str = "train",
    mode: str = "max-autotune",
    candidate_gemm_backends: str = "ATEN",
):
    run.remote(
        stage=stage,
        iters=iters,
        warmup=warmup,
        batch=batch,
        dim=dim,
        adaln_rank=adaln_rank,
        objective=objective,
        mode=mode,
        candidate_gemm_backends=candidate_gemm_backends,
    )

