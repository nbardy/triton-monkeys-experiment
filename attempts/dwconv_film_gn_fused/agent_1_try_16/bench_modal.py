#!/usr/bin/env python3
"""
Modal microbench + correctness for dwconv_film_gn_fused (agent_1_try_16).

This attempt implements Triton fwd for AdaGroupNorm-style:
  y = group_norm(x) * (1 + scale) + shift
and benchmarks it in isolation + after a depthwise 3x3 conv.

Run (H100):
  modal run triton_attempts/dwconv_film_gn_fused/agent_1_try_16/bench_modal.py \
    --iters 100 --warmup 25 --repeats 3 \
    > triton_attempts/dwconv_film_gn_fused/agent_1_try_16/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-dwconv-film-gn-agent1-try16"
app = modal.App(APP_NAME)

ATTEMPT_DIR = Path(__file__).resolve().parent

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
    from kernel import groupnorm_film_fwd, groupnorm_film_ref  # noqa: E402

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
    x = torch.randn(b, c, h, w, device=device, dtype=dtype)
    scale = torch.randn(b, c, device=device, dtype=dtype)
    shift = torch.randn(b, c, device=device, dtype=dtype)

    # Depthwise conv weights (no bias, like common blocks).
    dw_w = torch.randn(c, 1, 3, 3, device=device, dtype=dtype)

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def time_ms(op_fn):
        for _ in range(warmup):
            _ = op_fn()
        torch.cuda.synchronize()

        starts: list[torch.cuda.Event] = []
        ends: list[torch.cuda.Event] = []
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = op_fn()
            e1.record()
            starts.append(e0)
            ends.append(e1)
        torch.cuda.synchronize()
        return sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / iters

    def measure(label: str, op_fn):
        ms = [time_ms(op_fn) for _ in range(repeats)]
        out = float(median(ms))
        print(f"[bench] {label:>18s}  {out:.4f} ms")
        return out

    cfgs: list[dict[str, int]] = [
        dict(stats_block=1024, apply_block_hw=256, apply_block_c=32, num_warps_stats=8, num_warps_apply=8),
        dict(stats_block=1024, apply_block_hw=512, apply_block_c=32, num_warps_stats=8, num_warps_apply=8),
        dict(stats_block=1024, apply_block_hw=256, apply_block_c=32, num_warps_stats=8, num_warps_apply=4),
        dict(stats_block=1024, apply_block_hw=512, apply_block_c=32, num_warps_stats=8, num_warps_apply=4),
    ]

    def run_case(label: str, op_ref, op_tri):
        print(f"\n[case] {label}")
        y_ref = op_ref()
        y_tri = op_tri(cfgs[0])
        out_max, out_mean = diffs(y_ref, y_tri)
        print(f"[correctness bf16] max={out_max:.3e} mean={out_mean:.3e} (cfg0)")

        ref_ms = measure("pytorch", op_ref)

        best_ms = None
        best_cfg = None
        for i, cfg in enumerate(cfgs):
            tri_ms = measure(f"triton_cfg{i}", lambda cfg=cfg: op_tri(cfg))
            print(f"  cfg{i}: {cfg}")
            if best_ms is None or tri_ms < best_ms:
                best_ms = tri_ms
                best_cfg = cfg

        assert best_ms is not None and best_cfg is not None
        if best_cfg != cfgs[0]:
            y_tri = op_tri(best_cfg)
            out_max, out_mean = diffs(y_ref, y_tri)
            print(f"[correctness bf16] max={out_max:.3e} mean={out_mean:.3e} (best_cfg)")

        print(f"[best_cfg] {best_cfg}")
        print(f"[ratio] speedup={ref_ms / best_ms:.3f}x")
        return {"ref_ms": ref_ms, "best_ms": best_ms, "best_cfg": best_cfg}

    def gn_ref():
        return groupnorm_film_ref(x, scale, shift, num_groups=groups, eps=eps)

    def gn_tri(cfg: dict[str, int]):
        return groupnorm_film_fwd(
            x,
            scale,
            shift,
            num_groups=groups,
            eps=eps,
            stats_block=cfg["stats_block"],
            apply_block_hw=cfg["apply_block_hw"],
            apply_block_c=cfg["apply_block_c"],
            num_warps_stats=cfg["num_warps_stats"],
            num_warps_apply=cfg["num_warps_apply"],
        )

    def chain_ref():
        y = F.conv2d(x, dw_w, bias=None, stride=1, padding=1, groups=c)
        return groupnorm_film_ref(y, scale, shift, num_groups=groups, eps=eps)

    def chain_tri(cfg: dict[str, int]):
        y = F.conv2d(x, dw_w, bias=None, stride=1, padding=1, groups=c)
        return groupnorm_film_fwd(
            y,
            scale,
            shift,
            num_groups=groups,
            eps=eps,
            stats_block=cfg["stats_block"],
            apply_block_hw=cfg["apply_block_hw"],
            apply_block_c=cfg["apply_block_c"],
            num_warps_stats=cfg["num_warps_stats"],
            num_warps_apply=cfg["num_warps_apply"],
        )

    res_gn = run_case("groupnorm+film", gn_ref, gn_tri)
    res_chain = run_case("dwconv + (gn+film)", chain_ref, chain_tri)
    return {"gn": res_gn, "chain": res_chain}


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

