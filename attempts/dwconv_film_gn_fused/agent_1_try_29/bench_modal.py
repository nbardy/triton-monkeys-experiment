#!/usr/bin/env python3
"""
Modal microbench + correctness for dwconv_film_gn_fused (agent_1_try_29).

This attempt replaces the GroupNorm+FiLM backward atomics with a 2-stage reduction:
  - kernel writes partial sums (no tl.atomic_add)
  - small reduce kernels aggregate sum1/sum2 and dscale/dshift

Run (H100):
  modal run triton_attempts/dwconv_film_gn_fused/agent_1_try_29/bench_modal.py \\
    --iters 80 --warmup 20 --repeats 3 \\
    > triton_attempts/dwconv_film_gn_fused/agent_1_try_29/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-dwconv-film-gn-agent1-try29"
app = modal.App(APP_NAME)

ATTEMPT_DIR = Path(__file__).resolve().parent

# Stable image spec so Modal can cache it (attempt code is mounted, not baked).
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "triton>=2.1.0",
    "numpy",
)
image = image.add_local_dir(str(ATTEMPT_DIR), remote_path="/root/attempt")


@app.function(image=image, gpu="H100", timeout=600)
def run(
    b: int = 1,
    c: int = 384,
    h: int = 96,
    w: int = 96,
    groups: int = 32,
    iters: int = 80,
    warmup: int = 20,
    repeats: int = 3,
):
    import sys
    from statistics import median

    import torch
    import torch.nn.functional as F
    import triton

    sys.path.insert(0, "/root/attempt")
    from kernel import groupnorm_film, groupnorm_film_fwd, groupnorm_film_ref  # noqa: E402

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eps = 1e-6

    if c % groups != 0:
        raise ValueError(f"c must be divisible by groups: c={c} groups={groups}")

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Torch: {torch.__version__}  Triton: {triton.__version__}")
    print(f"[shape] B={b} C={c} H={h} W={w} groups={groups} dtype={dtype}")
    print(f"[timing] iters={iters} warmup={warmup} repeats={repeats}")

    torch.manual_seed(0)
    x0 = torch.randn(b, c, h, w, device=device, dtype=dtype)
    scale0 = torch.randn(b, c, device=device, dtype=dtype)
    shift0 = torch.randn(b, c, device=device, dtype=dtype)
    dy = torch.randn_like(x0)

    y_gn = F.group_norm(x0, groups, eps=eps)
    y_gamma = 1 + scale0[:, :, None, None]
    y_ref_dbg = y_gn * y_gamma + shift0[:, :, None, None]
    print(f"[debug] group_norm dtype={y_gn.dtype} gamma dtype={y_gamma.dtype} ref dtype={y_ref_dbg.dtype}")

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def time_ms(op_fn):
        for _ in range(warmup):
            op_fn()
        torch.cuda.synchronize()

        starts: list[torch.cuda.Event] = []
        ends: list[torch.cuda.Event] = []
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            op_fn()
            e1.record()
            starts.append(e0)
            ends.append(e1)
        torch.cuda.synchronize()
        return sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / iters

    def measure(label: str, op_fn):
        ms = [time_ms(op_fn) for _ in range(repeats)]
        out = float(median(ms))
        print(f"[bench] {label:>22s}  {out:.4f} ms")
        return out

    cfgs: list[dict[str, int]] = [
        dict(stats_block=256, apply_block_hw=256, apply_block_c=32, num_warps_apply=8, num_warps_bwd=8),
        dict(stats_block=512, apply_block_hw=256, apply_block_c=32, num_warps_apply=8, num_warps_bwd=8),
        dict(stats_block=1024, apply_block_hw=256, apply_block_c=32, num_warps_apply=8, num_warps_bwd=8),
        dict(stats_block=1024, apply_block_hw=512, apply_block_c=32, num_warps_apply=8, num_warps_bwd=8),
    ]

    def tri_fwd(cfg: dict[str, int], x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor):
        return groupnorm_film_fwd(
            x,
            scale,
            shift,
            num_groups=groups,
            eps=eps,
            stats_block=cfg["stats_block"],
            apply_block_hw=cfg["apply_block_hw"],
            apply_block_c=cfg["apply_block_c"],
            num_warps_stats=8,
            num_warps_apply=cfg["num_warps_apply"],
        )

    def tri_fwbw(cfg: dict[str, int], x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor):
        y = groupnorm_film(
            x,
            scale,
            shift,
            num_groups=groups,
            eps=eps,
            stats_block=cfg["stats_block"],
            apply_block_hw=cfg["apply_block_hw"],
            apply_block_c=cfg["apply_block_c"],
            num_warps_stats=8,
            num_warps_apply=cfg["num_warps_apply"],
            num_warps_bwd=cfg["num_warps_bwd"],
        )
        torch.autograd.backward(y, dy)

    print("\n[correctness] forward + backward (cfg0)")
    y_ref = groupnorm_film_ref(x0, scale0, shift0, num_groups=groups, eps=eps)
    y_tri = groupnorm_film(
        x0,
        scale0,
        shift0,
        num_groups=groups,
        eps=eps,
        stats_block=cfgs[0]["stats_block"],
        apply_block_hw=cfgs[0]["apply_block_hw"],
        apply_block_c=cfgs[0]["apply_block_c"],
        num_warps_stats=8,
        num_warps_apply=cfgs[0]["num_warps_apply"],
        num_warps_bwd=cfgs[0]["num_warps_bwd"],
    )
    out_max, out_mean = diffs(y_ref, y_tri)
    print(f"  out:   max={out_max:.3e} mean={out_mean:.3e}")

    x_ref = x0.clone().detach().requires_grad_(True)
    scale_ref = scale0.clone().detach().requires_grad_(True)
    shift_ref = shift0.clone().detach().requires_grad_(True)
    y_ref = groupnorm_film_ref(x_ref, scale_ref, shift_ref, num_groups=groups, eps=eps)
    torch.autograd.backward(y_ref, dy)

    x_tri = x0.clone().detach().requires_grad_(True)
    scale_tri = scale0.clone().detach().requires_grad_(True)
    shift_tri = shift0.clone().detach().requires_grad_(True)
    y_tri = groupnorm_film(
        x_tri,
        scale_tri,
        shift_tri,
        num_groups=groups,
        eps=eps,
        stats_block=cfgs[0]["stats_block"],
        apply_block_hw=cfgs[0]["apply_block_hw"],
        apply_block_c=cfgs[0]["apply_block_c"],
        num_warps_stats=8,
        num_warps_apply=cfgs[0]["num_warps_apply"],
        num_warps_bwd=cfgs[0]["num_warps_bwd"],
    )
    torch.autograd.backward(y_tri, dy)

    dx_max, dx_mean = diffs(x_ref.grad, x_tri.grad)  # type: ignore[arg-type]
    dscale_max, dscale_mean = diffs(scale_ref.grad, scale_tri.grad)  # type: ignore[arg-type]
    dshift_max, dshift_mean = diffs(shift_ref.grad, shift_tri.grad)  # type: ignore[arg-type]
    print(f"  dx:    max={dx_max:.3e} mean={dx_mean:.3e}")
    print(f"  dscale:max={dscale_max:.3e} mean={dscale_mean:.3e}")
    print(f"  dshift:max={dshift_max:.3e} mean={dshift_mean:.3e}")

    print("\n[bench] forward-only")
    torch_ref_fwd = measure("pytorch_fwd", lambda: groupnorm_film_ref(x0, scale0, shift0, num_groups=groups, eps=eps))

    tri_best_fwd = None
    tri_best_fwd_cfg = None
    for i, cfg in enumerate(cfgs):
        ms = measure(f"triton_fwd_cfg{i}", lambda cfg=cfg: tri_fwd(cfg, x0, scale0, shift0))
        print(f"  cfg{i}: {cfg}")
        if tri_best_fwd is None or ms < tri_best_fwd:
            tri_best_fwd = ms
            tri_best_fwd_cfg = cfg
    assert tri_best_fwd is not None and tri_best_fwd_cfg is not None
    print(f"[best_fwd_cfg] {tri_best_fwd_cfg}")
    print(f"[ratio_fwd] speedup={torch_ref_fwd / tri_best_fwd:.3f}x")

    print("\n[bench] forward+backward")
    x_ref_bw = x0.clone().detach().requires_grad_(True)
    scale_ref_bw = scale0.clone().detach().requires_grad_(True)
    shift_ref_bw = shift0.clone().detach().requires_grad_(True)

    def torch_fwbw():
        x_ref_bw.grad = None
        scale_ref_bw.grad = None
        shift_ref_bw.grad = None
        y = groupnorm_film_ref(x_ref_bw, scale_ref_bw, shift_ref_bw, num_groups=groups, eps=eps)
        torch.autograd.backward(y, dy)

    torch_ref_fwbw = measure("pytorch_fwd+bwd", torch_fwbw)

    tri_best_fwbw = None
    tri_best_fwbw_cfg = None
    for i, cfg in enumerate(cfgs):
        x_tri_bw = x0.clone().detach().requires_grad_(True)
        scale_tri_bw = scale0.clone().detach().requires_grad_(True)
        shift_tri_bw = shift0.clone().detach().requires_grad_(True)

        def tri_op(cfg=cfg, x=x_tri_bw, s=scale_tri_bw, sh=shift_tri_bw):
            x.grad = None
            s.grad = None
            sh.grad = None
            tri_fwbw(cfg, x, s, sh)

        ms = measure(f"triton_fwd+bwd_cfg{i}", tri_op)
        print(f"  cfg{i}: {cfg}")
        if tri_best_fwbw is None or ms < tri_best_fwbw:
            tri_best_fwbw = ms
            tri_best_fwbw_cfg = cfg
    assert tri_best_fwbw is not None and tri_best_fwbw_cfg is not None
    print(f"[best_fwbw_cfg] {tri_best_fwbw_cfg}")
    print(f"[ratio_fwbw] speedup={torch_ref_fwbw / tri_best_fwbw:.3f}x")

    return {
        "torch_fwd_ms": torch_ref_fwd,
        "triton_fwd_ms": tri_best_fwd,
        "torch_fwbw_ms": torch_ref_fwbw,
        "triton_fwbw_ms": tri_best_fwbw,
        "best_cfg": tri_best_fwbw_cfg,
        "diffs": {
            "out_max": out_max,
            "out_mean": out_mean,
            "dx_max": dx_max,
            "dx_mean": dx_mean,
            "dscale_max": dscale_max,
            "dscale_mean": dscale_mean,
            "dshift_max": dshift_max,
            "dshift_mean": dshift_mean,
        },
    }


@app.local_entrypoint()
def main(
    b: int = 1,
    c: int = 384,
    h: int = 96,
    w: int = 96,
    groups: int = 32,
    iters: int = 80,
    warmup: int = 20,
    repeats: int = 3,
):
    run.remote(b=b, c=c, h=h, w=w, groups=groups, iters=iters, warmup=warmup, repeats=repeats)
