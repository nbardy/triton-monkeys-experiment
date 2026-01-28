#!/usr/bin/env python3
"""
Modal microbench + correctness for dwconv_film_gn_fused (agent_2_try_44).

Focus: isolate FiLM backward correctness independent of GroupNorm stats.

We construct x_hat from PyTorch group_norm(x) (bf16), then compare:
  y = x_hat * (1 + scale) + shift
between PyTorch and a Triton autograd.Function that implements FiLM fwd+bwd.

Hypothesis:
  If the huge `dscale` mismatch in GN+FiLM comes from GN output differences
  (x_hat), then with x_hat fixed to PyTorch group_norm output, Triton FiLM
  backward should match PyTorch closely.

Run (H100):
  modal run triton_attempts/dwconv_film_gn_fused/agent_2_try_44/bench_modal.py \
    --iters 200 --warmup 50 --repeats 3 \
    > triton_attempts/dwconv_film_gn_fused/agent_2_try_44/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-dwconv-film-gn-agent2-try44"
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
    from kernel import film_from_xhat, film_ref_from_xhat  # noqa: E402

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

    with torch.no_grad():
        x_hat0 = F.group_norm(x0, groups, eps=eps)

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def rel_max_err(a: torch.Tensor, b: torch.Tensor):
        diff = (a.float() - b.float()).abs().max()
        denom = a.float().abs().max().clamp(min=1e-12)
        return float((diff / denom).item()), float(diff.item()), float(denom.item())

    # ----- Correctness (random upstream dy) -----
    print("\n[correctness] film fwd+bwd (x_hat fixed to torch group_norm output)")
    xh_ref = x_hat0.detach().clone().requires_grad_(True)
    sc_ref = scale0.detach().clone().requires_grad_(True)
    sh_ref = shift0.detach().clone().requires_grad_(True)
    y_ref = film_ref_from_xhat(xh_ref, sc_ref, sh_ref)

    xh_tri = x_hat0.detach().clone().requires_grad_(True)
    sc_tri = scale0.detach().clone().requires_grad_(True)
    sh_tri = shift0.detach().clone().requires_grad_(True)
    y_tri = film_from_xhat(xh_tri, sc_tri, sh_tri)

    torch.manual_seed(1)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_tri.backward(dy)

    out_max, out_mean = diffs(y_ref, y_tri)
    dx_max, dx_mean = diffs(xh_ref.grad, xh_tri.grad)
    dscale_max, dscale_mean = diffs(sc_ref.grad, sc_tri.grad)
    dshift_max, dshift_mean = diffs(sh_ref.grad, sh_tri.grad)
    rel_dscale, abs_dscale, denom_dscale = rel_max_err(sc_ref.grad, sc_tri.grad)
    print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")
    print(f"  dx_hat: max={dx_max:.3e} mean={dx_mean:.3e}")
    print(f"  dscale: max={dscale_max:.3e} mean={dscale_mean:.3e}  rel_max={rel_dscale:.3e} (abs={abs_dscale:.3e} denom={denom_dscale:.3e})")
    print(f"  dshift: max={dshift_max:.3e} mean={dshift_mean:.3e}")

    # ----- Timing (sum() loss; dy=1) -----
    def time_fwd_bwd(op_fn, leaves: list[torch.Tensor]):
        for _ in range(warmup):
            for t in leaves:
                t.grad = None
            out = op_fn()
            out.sum().backward()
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
            out.sum().backward()
            e2.record()
            starts_f.append(e0)
            ends_f.append(e1)
            ends_b.append(e2)
        torch.cuda.synchronize()

        f_ms = sum(s.elapsed_time(e) for s, e in zip(starts_f, ends_f)) / iters
        b_ms = sum(s.elapsed_time(e) for s, e in zip(ends_f, ends_b)) / iters
        return float(f_ms), float(b_ms), float(f_ms + b_ms)

    def measure(label: str, op_fn, leaves: list[torch.Tensor]):
        fwd_ms: list[float] = []
        bwd_ms: list[float] = []
        tot_ms: list[float] = []
        for _ in range(repeats):
            f, b_, t = time_fwd_bwd(op_fn, leaves)
            fwd_ms.append(f)
            bwd_ms.append(b_)
            tot_ms.append(t)
        out = (float(median(fwd_ms)), float(median(bwd_ms)), float(median(tot_ms)))
        print(f"[bench] {label:>10s}  fwd={out[0]:.4f}  bwd={out[1]:.4f}  total={out[2]:.4f} ms")
        return out

    print("\n[bench] film only (x_hat fixed)")
    # Torch reference
    xh_ref_b = x_hat0.detach().clone().requires_grad_(True)
    sc_ref_b = scale0.detach().clone().requires_grad_(True)
    sh_ref_b = shift0.detach().clone().requires_grad_(True)
    ref = measure("pytorch", lambda: film_ref_from_xhat(xh_ref_b, sc_ref_b, sh_ref_b), [xh_ref_b, sc_ref_b, sh_ref_b])

    # Triton impl
    xh_tri_b = x_hat0.detach().clone().requires_grad_(True)
    sc_tri_b = scale0.detach().clone().requires_grad_(True)
    sh_tri_b = shift0.detach().clone().requires_grad_(True)
    tri = measure("triton", lambda: film_from_xhat(xh_tri_b, sc_tri_b, sh_tri_b), [xh_tri_b, sc_tri_b, sh_tri_b])

    print(f"[ratio] speedup_total={ref[2] / tri[2]:.3f}x")
    return {"ref_total_ms": ref[2], "tri_total_ms": tri[2]}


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

