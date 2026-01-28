#!/usr/bin/env python3
"""
Modal microbench + correctness for dwconv_film_gn_fused (agent_1_try_42).

This attempt is a diagnostic: attribute the GN+FiLM dscale mismatch to GN output (xhat) mismatch.

Hypothesis (falsifiable):
  If dscale mismatch is driven by xhat mismatch, then:
    dscale_triton - dscale_torch ≈ sum_HW( dy * (xhat_triton - xhat_torch) )

Run (H100):
  modal run triton_attempts/dwconv_film_gn_fused/agent_1_try_42/bench_modal.py \\
    --iters 100 --warmup 25 --repeats 3 \\
    > triton_attempts/dwconv_film_gn_fused/agent_1_try_42/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-dwconv-film-gn-agent1-try42"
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
    iters: int = 100,
    warmup: int = 25,
    repeats: int = 3,
):
    import sys
    from statistics import median

    import torch
    import torch.nn.functional as F
    import triton

    sys.path.insert(0, "/root/attempt")
    from kernel import groupnorm_film, groupnorm_film_ref, groupnorm_xhat  # noqa: E402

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
    dy0 = torch.randn(b, c, h, w, device=device, dtype=dtype)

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
        print(f"[bench] {label:>10s}  fwd={out[0]:.4f}  bwd={out[1]:.4f}  total={out[2]:.4f} ms")
        return out

    print("\n[diagnostic] xhat mismatch (GN output boundary)")
    with torch.no_grad():
        xhat_ref = F.group_norm(x0, groups, eps=eps)
        xhat_tri = groupnorm_xhat(x0, num_groups=groups, eps=eps)
        xhat_max, xhat_mean = diffs(xhat_ref, xhat_tri)
        print(f"  xhat: max={xhat_max:.3e} mean={xhat_mean:.3e}")

        # Compute dscale "pre-cast" sums (fp32 sum of bf16 products).
        # These are the values that get cast to bf16 grads in both torch and triton paths.
        dscale_ref_sum_f32 = (dy0 * xhat_ref).float().sum(dim=(2, 3))
        dscale_tri_sum_f32 = (dy0 * xhat_tri).float().sum(dim=(2, 3))

        # Two "attribution" forms:
        # 1) exact for the bf16-mul + fp32-sum path: diff of sums
        pred_dscale_diff_diff_of_sums = dscale_tri_sum_f32 - dscale_ref_sum_f32
        # 2) convenient but NOT equivalent due to bf16 rounding in (xhat_tri - xhat_ref)
        pred_dscale_diff_sum_of_diff = (dy0 * (xhat_tri - xhat_ref)).float().sum(dim=(2, 3))

    print("\n[correctness] GN+FiLM grads + dscale attribution")
    x_ref = x0.detach().clone().requires_grad_(True)
    scale_ref = scale0.detach().clone().requires_grad_(True)
    shift_ref = shift0.detach().clone().requires_grad_(True)
    y_ref = groupnorm_film_ref(x_ref, scale_ref, shift_ref, num_groups=groups, eps=eps)
    torch.autograd.backward(y_ref, dy0)

    x_tri = x0.detach().clone().requires_grad_(True)
    scale_tri = scale0.detach().clone().requires_grad_(True)
    shift_tri = shift0.detach().clone().requires_grad_(True)
    y_tri = groupnorm_film(x_tri, scale_tri, shift_tri, num_groups=groups, eps=eps)
    torch.autograd.backward(y_tri, dy0)

    out_max, out_mean = diffs(y_ref.detach(), y_tri.detach())
    dx_max, dx_mean = diffs(x_ref.grad, x_tri.grad)
    dscale_max, dscale_mean = diffs(scale_ref.grad, scale_tri.grad)
    dshift_max, dshift_mean = diffs(shift_ref.grad, shift_tri.grad)
    dscale_rel = rel_max_diff(scale_ref.grad, scale_tri.grad)
    print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")
    print(f"  dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
    print(f"  dscale: max={dscale_max:.3e} mean={dscale_mean:.3e} rel_max={dscale_rel:.3e}")
    print(f"  dshift: max={dshift_max:.3e} mean={dshift_mean:.3e}")

    dscale_diff_actual = (scale_tri.grad - scale_ref.grad).float()
    print("\n[attribution] compare dscale_diff to sum(dy * (xhat_tri - xhat_ref))")
    # "diff-of-sums" matches the fp32 pre-cast difference; but we compare grads after bf16 cast.
    pred_bf16_cast_diff = (dscale_tri_sum_f32.to(dtype) - dscale_ref_sum_f32.to(dtype)).float()
    dos_max, dos_mean = diffs(dscale_diff_actual, pred_bf16_cast_diff)
    sod_max, sod_mean = diffs(dscale_diff_actual, pred_dscale_diff_sum_of_diff)
    print(f"  diff-of-sums (cast-to-bf16): max={dos_max:.3e} mean={dos_mean:.3e}")
    print(f"  sum-of-diff (no cast):       max={sod_max:.3e} mean={sod_mean:.3e}")

    # Show the gap between the two "attribution" forms (bf16 rounding in (xhat_tri - xhat_ref) makes them differ).
    forms_max, forms_mean = diffs(pred_dscale_diff_diff_of_sums, pred_dscale_diff_sum_of_diff)
    print(f"  diff-of-sums vs sum-of-diff:   max={forms_max:.3e} mean={forms_mean:.3e}")

    # Sanity: does PyTorch dscale look like bf16-mul or fp32-mul?
    with torch.no_grad():
        dscale_ref_manual_bf16 = (dy0 * xhat_ref).float().sum(dim=(2, 3)).to(scale_ref.grad.dtype)
        dscale_ref_manual_f32 = (dy0.float() * xhat_ref.float()).sum(dim=(2, 3)).to(scale_ref.grad.dtype)
        m_bf16_max, m_bf16_mean = diffs(scale_ref.grad, dscale_ref_manual_bf16)
        m_f32_max, m_f32_mean = diffs(scale_ref.grad, dscale_ref_manual_f32)
        print("\n[sanity] torch dscale vs manual sum(dy * xhat)")
        print(f"  torch vs manual bf16-path: max={m_bf16_max:.3e} mean={m_bf16_mean:.3e}")
        print(f"  torch vs manual fp32-path: max={m_f32_max:.3e} mean={m_f32_mean:.3e}")

        dscale_tri_manual_bf16 = (dy0 * xhat_tri).float().sum(dim=(2, 3)).to(scale_tri.grad.dtype)
        tm_bf16_max, tm_bf16_mean = diffs(scale_tri.grad, dscale_tri_manual_bf16)
        print("\n[sanity] triton dscale vs manual bf16-path using groupnorm_xhat(x)")
        print(f"  triton vs manual bf16-path: max={tm_bf16_max:.3e} mean={tm_bf16_mean:.3e}")

    print("\n[bench] GN+FiLM forward+backward")
    x_ref_bw = x0.detach().clone().requires_grad_(True)
    scale_ref_bw = scale0.detach().clone().requires_grad_(True)
    shift_ref_bw = shift0.detach().clone().requires_grad_(True)
    measure_fwd_bwd(
        "torch",
        lambda: groupnorm_film_ref(x_ref_bw, scale_ref_bw, shift_ref_bw, num_groups=groups, eps=eps),
        [x_ref_bw, scale_ref_bw, shift_ref_bw],
    )

    x_tri_bw = x0.detach().clone().requires_grad_(True)
    scale_tri_bw = scale0.detach().clone().requires_grad_(True)
    shift_tri_bw = shift0.detach().clone().requires_grad_(True)
    measure_fwd_bwd(
        "triton",
        lambda: groupnorm_film(x_tri_bw, scale_tri_bw, shift_tri_bw, num_groups=groups, eps=eps),
        [x_tri_bw, scale_tri_bw, shift_tri_bw],
    )


@app.local_entrypoint()
def main(
    b: int = 1,
    c: int = 384,
    h: int = 96,
    w: int = 96,
    groups: int = 32,
    iters: int = 100,
    warmup: int = 25,
    repeats: int = 3,
):
    run.remote(b=b, c=c, h=h, w=w, groups=groups, iters=iters, warmup=warmup, repeats=repeats)
