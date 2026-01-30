#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass ConvMixer at sheet-mode shapes, with an A/B:

- baseline: ConvMixerBlockAddcmul + torch.compile(mode=mode) with default Inductor GEMM backends
- candidate: same block + torch.compile(mode=mode) with max_autotune_gemm_backends forced (default: ATEN)

Primary run (per brief):
  modal run bench_hourglass_convmixer_addcmul_gemm_backends_ab_modal.py --stage k24 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench-addcmul-gemm-backends-a4t27")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "numpy",
)


@app.function(image=image, gpu="H100", timeout=900)
def run(
    stage: str = "k24",
    iters: int = 50,
    warmup: int = 10,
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

    def compile_with_gemm_backends(mod: nn.Module, gemm_backends: str | None) -> nn.Module:
        try:
            import torch._inductor.config as cfg  # type: ignore
        except Exception as e:  # pragma: no cover
            print(f"[warn] torch._inductor.config unavailable ({e}); compiling without gemm-backend override")
            return torch.compile(mod, mode=mode)

        key = "max_autotune_gemm_backends"
        default_val = getattr(cfg, key, None)
        if gemm_backends is None:
            print(f"[inductor] {key} default={default_val!r} (baseline)")
            return torch.compile(mod, mode=mode)

        print(f"[inductor] {key} default={default_val!r} -> using {gemm_backends!r} for this compile")
        if not hasattr(cfg, "patch"):
            print("[warn] torch._inductor.config.patch unavailable; compiling without gemm-backend override")
            return torch.compile(mod, mode=mode)

        try:
            with cfg.patch({key: gemm_backends}):
                return torch.compile(mod, mode=mode)
        except Exception as e:
            print(f"[warn] failed to patch {key}={gemm_backends!r} ({e}); compiling without it")
            return torch.compile(mod, mode=mode)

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
    print(f"Baseline: addcmul ConvMixer + torch.compile(mode={mode!r}) (default GEMM backends)")
    print(
        f"Candidate: addcmul ConvMixer + torch.compile(mode={mode!r}) "
        f"(max_autotune_gemm_backends={candidate_gemm_backends!r})"
    )

    x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
    cond = torch.randn(B, dim, device=device, dtype=dtype)

    mod_ref = ConvMixerBlock(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)

    mod_base = ConvMixerBlockAddcmul(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_base.load_state_dict(mod_ref.state_dict(), strict=True)
    mod_base_compiled = compile_with_gemm_backends(mod_base, gemm_backends=None)

    mod_cand = ConvMixerBlockAddcmul(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_cand.load_state_dict(mod_ref.state_dict(), strict=True)
    mod_cand_compiled = compile_with_gemm_backends(mod_cand, gemm_backends=candidate_gemm_backends)

    x_ref = x.detach().clone().requires_grad_(objective == "train")
    x_base = x.detach().clone().requires_grad_(objective == "train")
    x_cand = x.detach().clone().requires_grad_(objective == "train")
    cond_chk = cond.detach().clone()

    y_ref = mod_ref(x_ref, cond_chk)
    y_base = mod_base_compiled(x_base, cond_chk)
    y_cand = mod_cand_compiled(x_cand, cond_chk)
    _check_close("out.base_vs_ref", y_base, y_ref, rtol=5e-2, atol=5e-2)
    _check_close("out.cand_vs_ref", y_cand, y_ref, rtol=5e-2, atol=5e-2)

    if objective == "train":
        y_ref.sum().backward()
        y_base.sum().backward()
        y_cand.sum().backward()
        assert x_base.grad is not None and x_cand.grad is not None and x_ref.grad is not None
        _check_close("x.grad.base_vs_ref", x_base.grad, x_ref.grad, rtol=8e-2, atol=8e-2)
        _check_close("x.grad.cand_vs_ref", x_cand.grad, x_ref.grad, rtol=8e-2, atol=8e-2)
        for (n_ref, p_ref), (n_base, p_base), (n_cand, p_cand) in zip(
            mod_ref.named_parameters(),
            mod_base.named_parameters(),
            mod_cand.named_parameters(),
            strict=True,
        ):
            assert n_ref == n_base == n_cand
            assert p_ref.grad is not None and p_base.grad is not None and p_cand.grad is not None
            _check_grad_rel_l2(f"param.grad.base_vs_ref.{n_ref}", p_base.grad, p_ref.grad, max_rel_l2=5e-2)
            _check_grad_rel_l2(f"param.grad.cand_vs_ref.{n_ref}", p_cand.grad, p_ref.grad, max_rel_l2=5e-2)

    mod_ref.zero_grad(set_to_none=True)
    mod_base.zero_grad(set_to_none=True)
    mod_cand.zero_grad(set_to_none=True)

    def _bench(mod: nn.Module, impl: str):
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

    torch.cuda.synchronize()
    _, _, total0 = _bench(mod_base_compiled, "baseline")
    torch.cuda.synchronize()
    _, _, total1 = _bench(mod_cand_compiled, "candidate")
    speedup = total0 / total1
    print(f"[ab] speedup: {speedup:.4f}x (baseline_total={total0:.3f} ms, candidate_total={total1:.3f} ms)")
    return {
        "stage": stage,
        "mode": mode,
        "candidate_gemm_backends": candidate_gemm_backends,
        "baseline_total_ms": total0,
        "candidate_total_ms": total1,
        "speedup": speedup,
    }


@app.local_entrypoint()
def main(
    stage: str = "k24",
    iters: int = 50,
    warmup: int = 10,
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

