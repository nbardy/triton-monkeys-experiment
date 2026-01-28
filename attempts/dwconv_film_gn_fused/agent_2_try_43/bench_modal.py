#!/usr/bin/env python3
"""
Modal microbench + correctness for dwconv_film_gn_fused (agent_2_try_43).

This attempt focuses on the backward path for the GN+FiLM sub-problem:
  y = group_norm(x) * (1 + scale) + shift

Single-variable hypothesis:
  The large FiLM `dscale` mismatch comes from GroupNorm stats reduction-order
  differences vs PyTorch. Switching to a 2-stage, tree-style reduction
  (partials -> reduce with `tl.sum`) should significantly reduce `dscale` error.

Run (H100):
  modal run triton_attempts/dwconv_film_gn_fused/agent_2_try_43/bench_modal.py \
    --iters 40 --warmup 10 --repeats 3 \
    > triton_attempts/dwconv_film_gn_fused/agent_2_try_43/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-dwconv-film-gn-agent2-try43"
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
    iters: int = 40,
    warmup: int = 10,
    repeats: int = 3,
):
    import sys
    from statistics import median

    import torch
    import torch.nn.functional as F
    import triton

    sys.path.insert(0, "/root/attempt")
    from kernel import groupnorm_film, groupnorm_film_ref  # noqa: E402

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
    dw_w0 = torch.randn(c, 1, 3, 3, device=device, dtype=dtype)

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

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
        print(f"[bench] {label:>18s}  fwd={out[0]:.4f}  bwd={out[1]:.4f}  total={out[2]:.4f} ms")
        return out

    # Fixed fwd config (from prior fwd-only attempt); only bwd tiling changes in this try.
    fwd_cfg = dict(
        stats_block=1024,
        apply_block_hw=256,
        apply_block_c=32,
        num_warps_stats=8,
        num_warps_apply=8,
    )
    bwd_cfgs = [
        dict(bwd_block_hw=256, bwd_block_c=32, num_warps_bwd=8),
        dict(bwd_block_hw=512, bwd_block_c=32, num_warps_bwd=8),
    ]

    # Sanity: isolate GroupNorm output match (FiLM identity).
    with torch.no_grad():
        y_gn_ref = F.group_norm(x0, groups, eps=eps)
        y_gn_tri = groupnorm_film(
            x0,
            torch.zeros_like(scale0),
            torch.zeros_like(shift0),
            num_groups=groups,
            eps=eps,
            stats_block=fwd_cfg["stats_block"],
            apply_block_hw=fwd_cfg["apply_block_hw"],
            apply_block_c=fwd_cfg["apply_block_c"],
            bwd_block_hw=bwd_cfgs[0]["bwd_block_hw"],
            bwd_block_c=bwd_cfgs[0]["bwd_block_c"],
            num_warps_stats=fwd_cfg["num_warps_stats"],
            num_warps_apply=fwd_cfg["num_warps_apply"],
            num_warps_bwd=bwd_cfgs[0]["num_warps_bwd"],
        )
        gn_max, gn_mean = diffs(y_gn_ref, y_gn_tri)
        print(f"[gn_only] out diff: max={gn_max:.3e} mean={gn_mean:.3e}")

    def gn_ref(x, scale, shift):
        return groupnorm_film_ref(x, scale, shift, num_groups=groups, eps=eps)

    def gn_tri(x, scale, shift, cfg):
        return groupnorm_film(
            x,
            scale,
            shift,
            num_groups=groups,
            eps=eps,
            stats_block=fwd_cfg["stats_block"],
            apply_block_hw=fwd_cfg["apply_block_hw"],
            apply_block_c=fwd_cfg["apply_block_c"],
            bwd_block_hw=cfg["bwd_block_hw"],
            bwd_block_c=cfg["bwd_block_c"],
            num_warps_stats=fwd_cfg["num_warps_stats"],
            num_warps_apply=fwd_cfg["num_warps_apply"],
            num_warps_bwd=cfg["num_warps_bwd"],
        )

    def chain_ref(x, scale, shift, dw_w):
        y = F.conv2d(x, dw_w, bias=None, stride=1, padding=1, groups=c)
        return groupnorm_film_ref(y, scale, shift, num_groups=groups, eps=eps)

    def chain_tri(x, scale, shift, dw_w, cfg):
        y = F.conv2d(x, dw_w, bias=None, stride=1, padding=1, groups=c)
        return gn_tri(y, scale, shift, cfg)

    def correctness_case(label: str, fn_ref, fn_tri, cfg):
        print(f"\n[correctness] {label} cfg={cfg}")
        x_ref = x0.detach().clone().requires_grad_(True)
        scale_ref = scale0.detach().clone().requires_grad_(True)
        shift_ref = shift0.detach().clone().requires_grad_(True)
        dw_w_ref = dw_w0.detach().clone().requires_grad_(True)

        y_ref = fn_ref(x_ref, scale_ref, shift_ref, dw_w_ref)
        y_ref.sum().backward()

        x_tri = x0.detach().clone().requires_grad_(True)
        scale_tri = scale0.detach().clone().requires_grad_(True)
        shift_tri = shift0.detach().clone().requires_grad_(True)
        dw_w_tri = dw_w0.detach().clone().requires_grad_(True)

        y_tri = fn_tri(x_tri, scale_tri, shift_tri, dw_w_tri, cfg)
        y_tri.sum().backward()

        out_max, out_mean = diffs(y_ref, y_tri)
        dx_max, dx_mean = diffs(x_ref.grad, x_tri.grad)
        dscale_max, dscale_mean = diffs(scale_ref.grad, scale_tri.grad)
        dshift_max, dshift_mean = diffs(shift_ref.grad, shift_tri.grad)
        print(f"  grad dtypes: scale_ref={scale_ref.grad.dtype} scale_tri={scale_tri.grad.dtype}")
        print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")
        print(f"  dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
        print(f"  dscale: max={dscale_max:.3e} mean={dscale_mean:.3e}")
        print(f"  dshift: max={dshift_max:.3e} mean={dshift_mean:.3e}")

    def bench_case(label: str, fn_ref, fn_tri):
        print(f"\n[case] {label}")
        # correctness on cfg0 and on best (if different) is enough for this sweep.
        correctness_case(label, fn_ref, fn_tri, bwd_cfgs[0])

        # Benchmark torch reference
        x_ref = x0.detach().clone().requires_grad_(True)
        scale_ref = scale0.detach().clone().requires_grad_(True)
        shift_ref = shift0.detach().clone().requires_grad_(True)
        dw_w_ref = dw_w0.detach().clone().requires_grad_(True)

        ref_f, ref_b, ref_t = measure_fwd_bwd(
            "pytorch",
            lambda: fn_ref(x_ref, scale_ref, shift_ref, dw_w_ref),
            [x_ref, scale_ref, shift_ref, dw_w_ref],
        )

        best = None
        best_cfg = None
        for i, cfg in enumerate(bwd_cfgs):
            x_tri = x0.detach().clone().requires_grad_(True)
            scale_tri = scale0.detach().clone().requires_grad_(True)
            shift_tri = shift0.detach().clone().requires_grad_(True)
            dw_w_tri = dw_w0.detach().clone().requires_grad_(True)
            tri_f, tri_b, tri_t = measure_fwd_bwd(
                f"triton_cfg{i}",
                lambda cfg=cfg: fn_tri(x_tri, scale_tri, shift_tri, dw_w_tri, cfg),
                [x_tri, scale_tri, shift_tri, dw_w_tri],
            )
            print(f"  cfg{i}: {cfg}")
            if best is None or tri_t < best:
                best = tri_t
                best_cfg = cfg

        assert best is not None and best_cfg is not None
        if best_cfg != bwd_cfgs[0]:
            correctness_case(label, fn_ref, fn_tri, best_cfg)

        print(f"[best_cfg] {best_cfg}")
        print(f"[ratio] speedup_total={ref_t / best:.3f}x")
        return {"ref_total_ms": ref_t, "best_total_ms": best, "best_cfg": best_cfg}

    res_gn = bench_case(
        "groupnorm+film",
        lambda x, scale, shift, _dw: gn_ref(x, scale, shift),
        lambda x, scale, shift, _dw, cfg: gn_tri(x, scale, shift, cfg),
    )
    res_chain = bench_case("dwconv + (gn+film)", chain_ref, chain_tri)
    return {"gn": res_gn, "chain": res_chain}


@app.local_entrypoint()
def main(
    b: int = 1,
    c: int = 384,
    h: int = 96,
    w: int = 96,
    groups: int = 32,
    iters: int = 40,
    warmup: int = 10,
    repeats: int = 3,
):
    run.remote(b=b, c=c, h=h, w=w, groups=groups, iters=iters, warmup=warmup, repeats=repeats)
