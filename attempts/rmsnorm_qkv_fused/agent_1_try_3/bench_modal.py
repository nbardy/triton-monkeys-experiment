#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_qkv_fused (agent_1_try_3).

Fuses:
  RMSNorm(x; weight) + QKV projection (linear)

Run (H100):
  modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_3/bench_modal.py --shape both --iters 60 --warmup 15 \
    > triton_attempts/rmsnorm_qkv_fused/agent_1_try_3/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

ATTEMPT_DIR = Path(__file__).resolve().parent

app = modal.App("sana-rmsnorm-qkv-fused-agent1-try3")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "triton>=2.1.0",
    "numpy",
)
image = image.add_local_dir(str(ATTEMPT_DIR), remote_path="/root/attempt")


def _time_fwd_bwd(iters: int, warmup: int, fn):
    import time

    import torch

    # Compile + warmup
    out = fn()
    out.sum().backward()
    torch.cuda.synchronize()

    for _ in range(warmup):
        out = fn()
        out.sum().backward()
    torch.cuda.synchronize()

    fwd_ms = 0.0
    bwd_ms = 0.0
    for _ in range(iters):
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


@app.function(image=image, gpu="H100", timeout=600)
def run(shape: str = "tiled", iters: int = 60, warmup: int = 15):
    import sys

    import torch

    # Ensure CUDA is initialized before importing Triton (some Triton builds can
    # leave a sticky CUDA error if imported first).
    device_name = torch.cuda.get_device_name()
    torch_version = torch.__version__

    sys.path.insert(0, "/root/attempt")
    from kernel import (  # noqa: E402
        RMSNormQKVConfig,
        _diffs,
        rmsnorm_qkv_fused,
        rmsnorm_qkv_manual_backward,
        rmsnorm_qkv_reference,
    )
    import triton  # noqa: E402

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    dtype = torch.bfloat16
    eps = 1e-6

    print(f"Device: {device_name}")
    print(f"Torch: {torch_version}  Triton: {triton.__version__}")
    print(f"iters={iters} warmup={warmup} dtype={dtype} eps={eps}")

    # ----- Correctness: manual backward vs autograd (fp32, tiny) -----
    torch.manual_seed(0)
    Bc, Tc, Dc = 2, 5, 64
    Nc = 3 * Dc
    x = torch.randn(Bc, Tc, Dc, device=device, dtype=torch.float32, requires_grad=True)
    rw = torch.randn(Dc, device=device, dtype=torch.float32, requires_grad=True)
    w = torch.randn(Nc, Dc, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.randn(Nc, device=device, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(Bc, Tc, Nc, device=device, dtype=torch.float32)

    y_ref = rmsnorm_qkv_reference(x, rw, w, b, eps=eps)
    (dx_ref, drw_ref, dw_ref, db_ref) = torch.autograd.grad(y_ref, (x, rw, w, b), dy)

    dx_man, drw_man, dw_man, db_man = rmsnorm_qkv_manual_backward(dy, x, rw, w, b, eps=eps)

    print("\n[correctness fp32] manual backward vs autograd (B=2 T=5 D=64)")
    for name, a, b_ in (
        ("dx", dx_man, dx_ref),
        ("drw", drw_man, drw_ref),
        ("dw", dw_man, dw_ref),
        ("db", db_man, db_ref),
    ):
        mx, mean = _diffs(a, b_)
        print(f"  {name:>3s}: max={mx:.3e} mean={mean:.3e}")

    # ----- Correctness: fused op vs PyTorch reference (bf16, small) -----
    torch.manual_seed(0)
    Bc, Tc, Dc = 2, 9, 256
    Nc = 3 * Dc
    x = torch.randn(Bc, Tc, Dc, device=device, dtype=dtype, requires_grad=True)
    rw = torch.randn(Dc, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(Nc, Dc, device=device, dtype=dtype, requires_grad=True)
    b = torch.randn(Nc, device=device, dtype=dtype, requires_grad=True)
    dy = torch.randn(Bc, Tc, Nc, device=device, dtype=dtype)

    cfg = RMSNormQKVConfig(block_m=64, block_n=128, block_k=32, num_warps=8, num_stages=4)
    w_t = w.t().contiguous().detach()

    y_ref = rmsnorm_qkv_reference(x, rw, w, b, eps=eps)
    y_fused = rmsnorm_qkv_fused(x, rw, w, b, eps=eps, w_qkv_t=w_t, config=cfg)

    out_max, out_mean = _diffs(y_fused, y_ref)
    (dx_ref, drw_ref, dw_ref, db_ref) = torch.autograd.grad(y_ref, (x, rw, w, b), dy)
    (dx_f, drw_f, dw_f, db_f) = torch.autograd.grad(y_fused, (x, rw, w, b), dy)

    print("\n[correctness bf16] fused vs reference (B=2 T=9 D=256)")
    print(f"  out: max={out_max:.3e} mean={out_mean:.3e}")
    for name, a, b_ in (
        ("dx", dx_f, dx_ref),
        ("drw", drw_f, drw_ref),
        ("dw", dw_f, dw_ref),
        ("db", db_f, db_ref),
    ):
        mx, mean = _diffs(a, b_)
        print(f"  {name:>3s}: max={mx:.3e} mean={mean:.3e}")

    # ----- Benchmark (bf16, real dims) -----
    if shape == "full":
        B, seq = 1, 39 * 24
    elif shape == "tiled":
        B, seq = 104, 3 * 3
    elif shape == "both":
        pass
    else:
        raise ValueError("shape must be one of: tiled, full, both")

    def _bench_one(label: str, B: int, seq: int):
        dim = 2240
        out_dim = 3 * dim

        x = torch.randn(B, seq, dim, device=device, dtype=dtype, requires_grad=True)
        rw = torch.randn(dim, device=device, dtype=dtype, requires_grad=True)
        w = torch.randn(out_dim, dim, device=device, dtype=dtype, requires_grad=True)
        b = torch.randn(out_dim, device=device, dtype=dtype, requires_grad=True)

        w_t = w.t().contiguous().detach()

        def baseline():
            x.grad = None
            rw.grad = None
            w.grad = None
            b.grad = None
            return rmsnorm_qkv_reference(x, rw, w, b, eps=eps)

        base_fwd, base_bwd, base_total = _time_fwd_bwd(iters, warmup, baseline)

        cfgs = [
            RMSNormQKVConfig(block_m=64, block_n=128, block_k=32, num_warps=8, num_stages=4),
            RMSNormQKVConfig(block_m=32, block_n=128, block_k=32, num_warps=8, num_stages=4),
            RMSNormQKVConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3),
        ]

        rows = []
        for cfg in cfgs:
            def fused(cfg=cfg):
                x.grad = None
                rw.grad = None
                w.grad = None
                b.grad = None
                return rmsnorm_qkv_fused(x, rw, w, b, eps=eps, w_qkv_t=w_t, config=cfg)

            fwd, bwd, total = _time_fwd_bwd(iters, warmup, fused)
            rows.append(
                {
                    "cfg": cfg,
                    "fwd_ms": fwd,
                    "bwd_ms": bwd,
                    "total_ms": total,
                    "speedup_total_x": base_total / total,
                }
            )

        rows.sort(key=lambda r: r["total_ms"])
        best = rows[0]

        print(f"\n[bench] shape={label}  B={B} seq={seq} dim={dim} out={out_dim} tokens={B*seq} dtype={dtype}")
        print(f"[bench] baseline: fwd={base_fwd:.3f} ms  bwd={base_bwd:.3f} ms  total={base_total:.3f} ms")
        print("[bench] fused sweep:")
        for r in rows:
            c = r["cfg"]
            print(
                f"  BM={c.block_m:<3d} BN={c.block_n:<3d} BK={c.block_k:<3d} warps={c.num_warps:<2d} stages={c.num_stages:<2d}  "
                f"fwd={r['fwd_ms']:.3f}  bwd={r['bwd_ms']:.3f}  total={r['total_ms']:.3f}  "
                f"speedup={r['speedup_total_x']:.3f}x"
            )

        return {
            "shape": {"B": B, "seq": seq, "dim": dim, "out_dim": out_dim},
            "baseline": {"fwd_ms": base_fwd, "bwd_ms": base_bwd, "total_ms": base_total},
            "best": {
                "cfg": {
                    "block_m": best["cfg"].block_m,
                    "block_n": best["cfg"].block_n,
                    "block_k": best["cfg"].block_k,
                    "num_warps": best["cfg"].num_warps,
                    "num_stages": best["cfg"].num_stages,
                },
                "fwd_ms": best["fwd_ms"],
                "bwd_ms": best["bwd_ms"],
                "total_ms": best["total_ms"],
                "speedup_total_x": best["speedup_total_x"],
            },
        }

    results = {}
    if shape == "tiled":
        results["tiled"] = _bench_one("tiled", B=104, seq=9)
    elif shape == "full":
        results["full"] = _bench_one("full", B=1, seq=39 * 24)
    elif shape == "both":
        results["tiled"] = _bench_one("tiled", B=104, seq=9)
        results["full"] = _bench_one("full", B=1, seq=39 * 24)

    return results


@app.local_entrypoint()
def main(shape: str = "tiled", iters: int = 60, warmup: int = 15):
    run.remote(shape=shape, iters=iters, warmup=warmup)
