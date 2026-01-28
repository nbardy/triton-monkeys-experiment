#!/usr/bin/env python3
"""
Modal microbench + correctness for dwconv_film_gn_fused (agent_1_try_41).

This attempt isolates the FiLM sub-problem and tests a single variable:
  dscale/dshift accumulation in backward: atomic_add vs non-atomic reduction.

We feed FiLM with the *PyTorch* GroupNorm output (xhat_ref) to decouple
GroupNorm stats mismatches from FiLM gradient numerics.

Run (H100):
  modal run triton_attempts/dwconv_film_gn_fused/agent_1_try_41/bench_modal.py \\
    --iters 200 --warmup 50 --repeats 3 \\
    > triton_attempts/dwconv_film_gn_fused/agent_1_try_41/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-dwconv-film-gn-agent1-try41"
app = modal.App(APP_NAME)

ATTEMPT_DIR = Path(__file__).resolve().parent

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "triton>=2.1.0",
    "numpy",
)
# NOTE: Prefer Mount.from_local_dir, but local Modal client in this repo rejects `mounts=`.
image = image.add_local_dir(str(ATTEMPT_DIR), remote_path="/root/attempt")


@app.function(image=image, gpu="H100", timeout=600)
def run(
    b: int = 1,
    c: int = 384,
    h: int = 96,
    w: int = 96,
    groups: int = 32,
    iters: int = 200,
    warmup: int = 50,
    repeats: int = 3,
):
    import sys
    from statistics import median

    import torch
    import torch.nn.functional as F
    import triton

    sys.path.insert(0, "/root/attempt")
    from kernel import film_only, film_only_ref  # noqa: E402

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eps = 1e-6

    if c % groups != 0:
        raise ValueError(f"c must be divisible by groups: c={c} groups={groups}")

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Torch: {torch.__version__}  Triton: {triton.__version__}")
    print(f"[shape] B={b} C={c} H={h} W={w} groups={groups} dtype={dtype} eps={eps}")
    print(f"[timing] iters={iters} warmup={warmup} repeats={repeats}")

    torch.manual_seed(0)
    x0 = torch.randn(b, c, h, w, device=device, dtype=dtype)
    scale0 = torch.randn(b, c, device=device, dtype=dtype)
    shift0 = torch.randn(b, c, device=device, dtype=dtype)

    # Reference xhat from PyTorch GroupNorm (bf16 output).
    with torch.no_grad():
        xhat0 = F.group_norm(x0, groups, eps=eps)
    dy0 = torch.randn_like(xhat0)

    def diffs(a: torch.Tensor, b_: torch.Tensor):
        d = (a.float() - b_.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def rel_max_diff(a: torch.Tensor, b_: torch.Tensor):
        a_f = a.float()
        b_f = b_.float()
        num = (a_f - b_f).abs().max()
        den = a_f.abs().max().clamp_min(1e-12)
        return float((num / den).item())

    def time_fwd_bwd(op_fn, leaves: list[torch.Tensor]):
        for _ in range(warmup):
            for t in leaves:
                t.grad = None
            out = op_fn()
            torch.autograd.backward(out, dy0)
        torch.cuda.synchronize()

        starts_f: list[torch.cuda.Event] = []
        ends_f: list[torch.cuda.Event] = []
        ends_b: list[torch.cuda.Event] = []
        for _ in range(iters):
            for t in leaves:
                t.grad = None
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = op_fn()
            e1.record()
            torch.autograd.backward(out, dy0)
            e2.record()
            starts_f.append(e0)
            ends_f.append(e1)
            ends_b.append(e2)
        torch.cuda.synchronize()

        f_ms = sum(s.elapsed_time(e) for s, e in zip(starts_f, ends_f)) / iters
        b_ms = sum(s.elapsed_time(e) for s, e in zip(ends_f, ends_b)) / iters
        return float(f_ms), float(b_ms), float(f_ms + b_ms)

    def measure_fwd_bwd(label: str, op_fn, leaves: list[torch.Tensor]):
        fwd_ms: list[float] = []
        bwd_ms: list[float] = []
        tot_ms: list[float] = []
        for _ in range(repeats):
            f, b_, t = time_fwd_bwd(op_fn, leaves)
            fwd_ms.append(f)
            bwd_ms.append(b_)
            tot_ms.append(t)
        out = (float(median(fwd_ms)), float(median(bwd_ms)), float(median(tot_ms)))
        print(f"[bench] {label:>14s}  fwd={out[0]:.4f}  bwd={out[1]:.4f}  total={out[2]:.4f} ms")
        return out

    def correctness(use_atomic: bool):
        print(f"\n[correctness] film_only use_atomic={use_atomic}")
        with torch.no_grad():
            y_ref = film_only_ref(xhat0, scale0, shift0)
            y_tri = film_only(xhat0, scale0, shift0, use_atomic=use_atomic)
            out_max, out_mean = diffs(y_ref, y_tri)
            print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")

        xhat_ref = xhat0.detach().clone().requires_grad_(True)
        scale_ref = scale0.detach().clone().requires_grad_(True)
        shift_ref = shift0.detach().clone().requires_grad_(True)
        y_ref = film_only_ref(xhat_ref, scale_ref, shift_ref)
        torch.autograd.backward(y_ref, dy0)

        xhat_tri = xhat0.detach().clone().requires_grad_(True)
        scale_tri = scale0.detach().clone().requires_grad_(True)
        shift_tri = shift0.detach().clone().requires_grad_(True)
        y_tri = film_only(xhat_tri, scale_tri, shift_tri, use_atomic=use_atomic)
        torch.autograd.backward(y_tri, dy0)

        dx_max, dx_mean = diffs(xhat_ref.grad, xhat_tri.grad)
        dscale_max, dscale_mean = diffs(scale_ref.grad, scale_tri.grad)
        dshift_max, dshift_mean = diffs(shift_ref.grad, shift_tri.grad)
        dscale_rel = rel_max_diff(scale_ref.grad, scale_tri.grad)
        print(f"  grad dtypes: dscale_ref={scale_ref.grad.dtype} dscale_tri={scale_tri.grad.dtype}")
        print(f"  dxhat:  max={dx_max:.3e} mean={dx_mean:.3e}")
        print(f"  dscale: max={dscale_max:.3e} mean={dscale_mean:.3e} rel_max={dscale_rel:.3e}")
        print(f"  dshift: max={dshift_max:.3e} mean={dshift_mean:.3e}")

    correctness(use_atomic=True)
    correctness(use_atomic=False)

    print("\n[bench] film_only (forward+backward)")
    xhat_ref_bw = xhat0.detach().clone().requires_grad_(True)
    scale_ref_bw = scale0.detach().clone().requires_grad_(True)
    shift_ref_bw = shift0.detach().clone().requires_grad_(True)
    measure_fwd_bwd(
        "torch",
        lambda: film_only_ref(xhat_ref_bw, scale_ref_bw, shift_ref_bw),
        [xhat_ref_bw, scale_ref_bw, shift_ref_bw],
    )

    for use_atomic in (True, False):
        xhat_tri_bw = xhat0.detach().clone().requires_grad_(True)
        scale_tri_bw = scale0.detach().clone().requires_grad_(True)
        shift_tri_bw = shift0.detach().clone().requires_grad_(True)
        measure_fwd_bwd(
            f"triton_{'atomic' if use_atomic else 'reduce'}",
            lambda use_atomic=use_atomic: film_only(xhat_tri_bw, scale_tri_bw, shift_tri_bw, use_atomic=use_atomic),
            [xhat_tri_bw, scale_tri_bw, shift_tri_bw],
        )


@app.local_entrypoint()
def main(
    b: int = 1,
    c: int = 384,
    h: int = 96,
    w: int = 96,
    groups: int = 32,
    iters: int = 200,
    warmup: int = 50,
    repeats: int = 3,
):
    run.remote(b=b, c=c, h=h, w=w, groups=groups, iters=iters, warmup=warmup, repeats=repeats)

