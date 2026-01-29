#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass convmixer, with an A/B:
- baseline: torch.compile(module, mode="max-autotune")
- candidate: torch.compile(module, mode="max-autotune") with an Inductor Triton TMA flag enabled (if available)

Primary run (per brief):
  modal run bench_hourglass_compile_convmixer_tma_ab_modal.py --stage k24 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench-compile-convmixer-tma-ab-a3t7")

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

    class ConvMixerBlockBase(nn.Module):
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

    class ConvMixerBlockCand(nn.Module):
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

    def _pick_tma_patch_key() -> tuple[str | None, str | None]:
        """
        Returns (patch_key, debug_msg). patch_key is like "triton.use_experimental_tma".
        """
        try:
            import torch._inductor.config as cfg  # type: ignore
        except Exception as e:
            return None, f"torch._inductor.config unavailable: {type(e).__name__}: {e}"

        preferred = ["use_experimental_tma", "use_tma", "enable_tma", "tma"]
        for attr in preferred:
            if hasattr(cfg.triton, attr) and isinstance(getattr(cfg.triton, attr), bool):
                v = getattr(cfg.triton, attr)
                return f"triton.{attr}", f"picked {attr} (default={v})"

        # Fallback: pick the first bool attr that contains "tma".
        for attr in dir(cfg.triton):
            if "tma" not in attr.lower():
                continue
            try:
                v = getattr(cfg.triton, attr)
            except Exception:
                continue
            if isinstance(v, bool):
                return f"triton.{attr}", f"picked {attr} (default={v})"

        return None, "no bool cfg.triton.*tma* flag found"

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"torch: {torch.__version__}")
    print(f"dtype: {dtype}")
    print(f"Objective: {objective}")

    N = _stage_tokens(stage)
    B = int(batch)
    print(f"Stage: {stage} tokens={N}  batch={B}  dim={dim}  adaln_rank={adaln_rank}")
    print('Baseline: torch.compile(mode="max-autotune")')
    print('Candidate: torch.compile(mode="max-autotune") + enable Triton TMA (if supported)')

    x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
    cond = torch.randn(B, dim, device=device, dtype=dtype)

    mod_ref = ConvMixerBlockBase(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)

    mod_base = ConvMixerBlockBase(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_base.load_state_dict(mod_ref.state_dict(), strict=True)
    mod_base_compiled = torch.compile(mod_base, mode="max-autotune")

    mod_cand = ConvMixerBlockCand(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_cand.load_state_dict(mod_ref.state_dict(), strict=True)

    tma_patch_key, tma_dbg = _pick_tma_patch_key()
    print(f"[tma] {tma_dbg}")
    if tma_patch_key is None:
        mod_cand_compiled = torch.compile(mod_cand, mode="max-autotune")
    else:
        import torch._inductor.config as cfg  # type: ignore

        with cfg.patch({tma_patch_key: True}):
            mod_cand_compiled = torch.compile(mod_cand, mode="max-autotune")

    # Correctness check (compile should preserve numerics; allow bf16 drift).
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
    torch.testing.assert_close(out_base, out_ref, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(out_cand, out_ref, rtol=5e-2, atol=5e-2)
    if objective == "train":
        assert x_base.grad is not None and x_cand.grad is not None and x_ref.grad is not None
        assert torch.isfinite(x_base.grad).all()
        assert torch.isfinite(x_cand.grad).all()
        torch.testing.assert_close(x_base.grad, x_ref.grad, rtol=8e-2, atol=8e-2)
        torch.testing.assert_close(x_cand.grad, x_ref.grad, rtol=8e-2, atol=8e-2)
        torch.testing.assert_close(mod_base.dwconv.weight.grad, mod_ref.dwconv.weight.grad, rtol=5e-1, atol=1.0)
        torch.testing.assert_close(mod_cand.dwconv.weight.grad, mod_ref.dwconv.weight.grad, rtol=5e-1, atol=1.0)
        torch.testing.assert_close(mod_base.mlp[0].weight.grad, mod_ref.mlp[0].weight.grad, rtol=5e-1, atol=5.0)
        torch.testing.assert_close(mod_cand.mlp[0].weight.grad, mod_ref.mlp[0].weight.grad, rtol=5e-1, atol=5.0)

    mod_ref.zero_grad(set_to_none=True)
    mod_base.zero_grad(set_to_none=True)
    mod_cand.zero_grad(set_to_none=True)

    def fn_base():
        x_iter = x.detach().requires_grad_(objective == "train")
        return mod_base_compiled(x_iter, cond)

    def fn_cand():
        x_iter = x.detach().requires_grad_(objective == "train")
        return mod_cand_compiled(x_iter, cond)

    fwd_base, bwd_base, total_base = time_fwd_bwd(mod_base_compiled, fn_base)
    print(f"[baseline] fwd: {fwd_base:.3f} ms  bwd: {bwd_base:.3f} ms  total: {total_base:.3f} ms")

    fwd_cand, bwd_cand, total_cand = time_fwd_bwd(mod_cand_compiled, fn_cand)
    print(f"[candidate] fwd: {fwd_cand:.3f} ms  bwd: {bwd_cand:.3f} ms  total: {total_cand:.3f} ms")

    speedup = total_base / total_cand
    print(f"[ab] speedup: {speedup:.4f}x (baseline_total={total_base:.3f} ms, candidate_total={total_cand:.3f} ms)")
    return {
        "case": "convmixer",
        "stage": stage,
        "tma_patch_key": tma_patch_key,
        "baseline_total_ms": total_base,
        "candidate_total_ms": total_cand,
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
):
    run.remote(
        stage=stage,
        iters=iters,
        warmup=warmup,
        batch=batch,
        dim=dim,
        adaln_rank=adaln_rank,
        objective=objective,
    )

