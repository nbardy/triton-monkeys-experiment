#!/usr/bin/env python3
"""
Modal microbench harness for PixelDiT Hourglass ConvMixer at sheet-mode shapes, with an A/B:

- baseline: ConvMixerBlockFoldLnAffine + torch.compile(mode=mode) with default Inductor GEMM backends
- candidate: same block + torch.compile(mode=mode) with "CUTLASS" appended to max_autotune_gemm_backends

Primary run (per brief):
  modal run bench_hourglass_convmixer_gemm_cutlass_ab_modal.py --stage k24 --objective train
"""

from __future__ import annotations

import modal

app = modal.App("hourglass-kernel-microbench-gemm-cutlass-convmixer-a3t24")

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
    extra_backend: str = "CUTLASS",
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

    class ConvMixerBlockFoldLnAffine(nn.Module):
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

        @staticmethod
        def _adaln_layer_norm(
            x: torch.Tensor,
            ln: nn.LayerNorm,
            gamma: torch.Tensor,
            beta: torch.Tensor,
        ) -> torch.Tensor:
            # Baseline path is: (LN(x; w,b) * (1+gamma) + beta)
            # Fold LN affine into AdaLN: LN_no_affine(x) * (w*(1+gamma)) + (b*(1+gamma) + beta)
            x_norm = F.layer_norm(x, ln.normalized_shape, weight=None, bias=None, eps=ln.eps)
            scale = ln.weight * (1.0 + gamma)  # [B, D] via broadcast
            shift = ln.bias * (1.0 + gamma) + beta
            return x_norm * scale[:, None, :] + shift[:, None, :]

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            g1, b1, g2, b2, gate1, gate2 = self.adaln(cond)

            h = self._adaln_layer_norm(x, self.norm1, g1, b1)
            h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
            x = x + torch.sigmoid(gate1)[:, None, :] * h

            h = self._adaln_layer_norm(x, self.norm2, g2, b2)
            h = self.mlp(h)
            x = x + torch.sigmoid(gate2)[:, None, :] * h
            return x

    def _compute_candidate_gemm_backends(default_val: object, extra: str) -> str:
        extra = str(extra).strip()
        if not extra:
            raise ValueError("extra_backend must be a non-empty string")
        if isinstance(default_val, str) and default_val.strip():
            parts = [p.strip() for p in default_val.split(",") if p.strip()]
        else:
            parts = ["ATEN", "TRITON", "CPP"]
        if extra not in parts:
            parts.append(extra)
        return ",".join(parts)

    def compile_with_gemm_backends(mod: nn.Module, gemm_backends: str | None) -> nn.Module:
        try:
            import torch._inductor.config as cfg
        except Exception as e:  # pragma: no cover
            print(f"[warn] torch._inductor.config unavailable ({e}); compiling without GEMM backend override")
            return torch.compile(mod, mode=mode)

        if gemm_backends is None:
            return torch.compile(mod, mode=mode)

        key = "max_autotune_gemm_backends"
        default_val = getattr(cfg, key, None)
        print(f"[inductor] {key} default={default_val!r} -> using {gemm_backends!r} for this compile")
        if not hasattr(cfg, "patch"):
            print("[warn] torch._inductor.config.patch unavailable; compiling without GEMM backend override")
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
    print(f"Baseline: ConvMixerBlockFoldLnAffine + torch.compile(mode={mode!r}) (default GEMM backends)")

    # Determine candidate backend list (append CUTLASS to the default).
    default_gemm_backends = None
    try:
        import torch._inductor.config as cfg

        default_gemm_backends = getattr(cfg, "max_autotune_gemm_backends", None)
    except Exception as e:
        print(f"[warn] can't read torch._inductor.config.max_autotune_gemm_backends ({e})")
    candidate_gemm_backends = _compute_candidate_gemm_backends(default_gemm_backends, extra_backend)
    if isinstance(default_gemm_backends, str) and candidate_gemm_backends == default_gemm_backends:
        print(f"[warn] candidate_gemm_backends equals default ({candidate_gemm_backends!r}); A/B may be a no-op")
    print(
        f"Candidate: ConvMixerBlockFoldLnAffine + torch.compile(mode={mode!r}) "
        f"(max_autotune_gemm_backends={candidate_gemm_backends!r})"
    )

    x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
    cond = torch.randn(B, dim, device=device, dtype=dtype)

    mod_ref = ConvMixerBlockFoldLnAffine(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)

    mod_base = ConvMixerBlockFoldLnAffine(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_base.load_state_dict(mod_ref.state_dict(), strict=True)
    mod_base_compiled = compile_with_gemm_backends(mod_base, gemm_backends=None)

    mod_cand = ConvMixerBlockFoldLnAffine(dim, expansion=4, rank=adaln_rank).to(device=device, dtype=dtype)
    mod_cand.load_state_dict(mod_ref.state_dict(), strict=True)
    mod_cand_compiled = compile_with_gemm_backends(mod_cand, gemm_backends=candidate_gemm_backends)

    # Correctness check against eager reference (allow bf16 drift).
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
        "mode": mode,
        "baseline_total_ms": total_base,
        "candidate_total_ms": total_cand,
        "speedup": speedup,
        "candidate_gemm_backends": candidate_gemm_backends,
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
    extra_backend: str = "CUTLASS",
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
        extra_backend=extra_backend,
    )

