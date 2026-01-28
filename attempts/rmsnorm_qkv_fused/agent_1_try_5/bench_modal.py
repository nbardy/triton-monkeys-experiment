#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_qkv_fused (agent_1_try_5).

Run (H100):
  modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_5/bench_modal.py --shape tiled \
    --iters 80 --warmup 20 --repeats 3 \
    > triton_attempts/rmsnorm_qkv_fused/agent_1_try_5/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-rmsnorm-qkv-fused-agent1-try5"
app = modal.App(APP_NAME)

ATTEMPT_DIR = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1.0",
        "triton>=2.1.0",
        "numpy",
    )
    .add_local_dir(str(ATTEMPT_DIR), remote_path="/root/attempt")
)


@app.function(image=image, gpu="H100", timeout=600)
def run(shape: str = "tiled", iters: int = 80, warmup: int = 20, repeats: int = 3, bias: bool = False):
    import sys
    from statistics import median

    import torch
    import torch.nn.functional as F

    import triton

    sys.path.insert(0, "/root/attempt")
    from kernel import rmsnorm_qkv_fused  # noqa: E402

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eps = 1e-6

    # Round2 reference shapes.
    if shape == "full":
        B, S, D = 1, 936, 1152
    elif shape == "tiled":
        B, S, D = 104, 9, 1152
    else:
        raise ValueError("shape must be one of: full, tiled")

    q_dim = 1152
    kv_dim = 288
    out_dim = q_dim + 2 * kv_dim  # 1728

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Torch: {torch.__version__}  Triton: {triton.__version__}")
    print(f"[bench-shape] B={B} S={S} D={D} out={out_dim} dtype={dtype} iters={iters} warmup={warmup} repeats={repeats}")
    print(f"[flags] qkv_bias={bias}")

    torch.manual_seed(0)
    x = torch.randn(B, S, D, device=device, dtype=dtype, requires_grad=True)
    rms_w = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
    qkv_w = torch.randn(out_dim, D, device=device, dtype=dtype, requires_grad=True)
    qkv_b = torch.randn(out_dim, device=device, dtype=dtype, requires_grad=True) if bias else None

    def rmsnorm_ref(x_: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        var = x_.float().pow(2).mean(dim=-1, keepdim=True)
        y = (x_ * torch.rsqrt(var + eps)).to(dtype=x_.dtype)
        return y * gamma

    def baseline():
        y = rmsnorm_ref(x, rms_w)
        return F.linear(y, qkv_w, qkv_b)

    def fused_cfg(cfg: dict[str, int]):
        return rmsnorm_qkv_fused(
            x,
            qkv_w,
            rms_w,
            qkv_b,
            eps=eps,
            block_m=cfg["block_m"],
            block_n=cfg["block_n"],
            block_k=cfg["block_k"],
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def check_correctness_fp32_small():
        torch.manual_seed(0)
        B2, S2, D2, N2 = 2, 5, 64, 96
        x32 = torch.randn(B2, S2, D2, device=device, dtype=torch.float32, requires_grad=True)
        g32 = torch.randn(D2, device=device, dtype=torch.float32, requires_grad=True)
        w32 = torch.randn(N2, D2, device=device, dtype=torch.float32, requires_grad=True)
        b32 = torch.randn(N2, device=device, dtype=torch.float32, requires_grad=True)

        y_ref = F.linear(rmsnorm_ref(x32, g32), w32, b32)
        dy = torch.randn_like(y_ref)
        dx_ref, dw_ref, dg_ref, db_ref = torch.autograd.grad(y_ref, (x32, w32, g32, b32), dy, retain_graph=True)

        x2d = x32.reshape(-1, D2)
        dy2d = dy.reshape(-1, N2)
        var = x2d.pow(2).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(var + eps)
        x_norm = x2d * inv
        y_in = x_norm * g32

        dw = torch.matmul(dy2d.transpose(0, 1), y_in)
        dy_in = torch.matmul(dy2d, w32)
        dg = torch.sum(dy_in * x_norm, dim=0)
        du = dy_in * g32
        dot = (du * x2d).sum(dim=-1, keepdim=True)
        dx = du * inv - x2d * ((inv * inv * inv) * (dot * (1.0 / D2)))
        db = dy2d.sum(dim=0)

        dx_max, dx_mean = diffs(dx_ref, dx.reshape_as(dx_ref))
        dw_max, dw_mean = diffs(dw_ref, dw)
        dg_max, dg_mean = diffs(dg_ref, dg)
        db_max, db_mean = diffs(db_ref, db)
        print("[correctness fp32 small] manual backward vs autograd")
        print(f"  dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
        print(f"  dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
        print(f"  dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
        print(f"  dbias:  max={db_max:.3e} mean={db_mean:.3e}")

    def check_correctness_bf16(cfg: dict[str, int]):
        dy = torch.randn_like(baseline())

        y_ref = baseline()
        ref_inputs = (x, qkv_w, rms_w, qkv_b) if qkv_b is not None else (x, qkv_w, rms_w)
        ref_grads = torch.autograd.grad(y_ref, ref_inputs, dy, retain_graph=True)
        if qkv_b is not None:
            dx_ref, dw_ref, dg_ref, db_ref = ref_grads
        else:
            dx_ref, dw_ref, dg_ref = ref_grads
            db_ref = None

        x2 = x.detach().requires_grad_(True)
        rms_w2 = rms_w.detach().requires_grad_(True)
        qkv_w2 = qkv_w.detach().requires_grad_(True)
        qkv_b2 = qkv_b.detach().requires_grad_(True) if qkv_b is not None else None

        y_tri = rmsnorm_qkv_fused(
            x2,
            qkv_w2,
            rms_w2,
            qkv_b2,
            eps=eps,
            block_m=cfg["block_m"],
            block_n=cfg["block_n"],
            block_k=cfg["block_k"],
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
        tri_inputs = (x2, qkv_w2, rms_w2, qkv_b2) if qkv_b2 is not None else (x2, qkv_w2, rms_w2)
        tri_grads = torch.autograd.grad(y_tri, tri_inputs, dy)
        if qkv_b2 is not None:
            dx_tri, dw_tri, dg_tri, db_tri = tri_grads
        else:
            dx_tri, dw_tri, dg_tri = tri_grads
            db_tri = None

        out_max, out_mean = diffs(y_ref, y_tri)
        dx_max, dx_mean = diffs(dx_ref, dx_tri)
        dw_max, dw_mean = diffs(dw_ref, dw_tri)
        dg_max, dg_mean = diffs(dg_ref, dg_tri)
        print("[correctness bf16] diffs vs torch")
        print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")
        print(f"  dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
        print(f"  dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
        print(f"  dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
        if db_ref is not None and db_tri is not None:
            db_max, db_mean = diffs(db_ref, db_tri)
            print(f"  dbias:  max={db_max:.3e} mean={db_mean:.3e}")

    def time_fwd_bwd_events(op_fn):
        nonlocal x, rms_w, qkv_w, qkv_b
        for _ in range(warmup):
            x.grad = None
            rms_w.grad = None
            qkv_w.grad = None
            if qkv_b is not None:
                qkv_b.grad = None
            y = op_fn()
            y.sum().backward()
        torch.cuda.synchronize()

        fwd_starts: list[torch.cuda.Event] = []
        fwd_ends: list[torch.cuda.Event] = []
        bwd_ends: list[torch.cuda.Event] = []
        for _ in range(iters):
            x.grad = None
            rms_w.grad = None
            qkv_w.grad = None
            if qkv_b is not None:
                qkv_b.grad = None

            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)

            e0.record()
            y = op_fn()
            e1.record()
            y.sum().backward()
            e2.record()

            fwd_starts.append(e0)
            fwd_ends.append(e1)
            bwd_ends.append(e2)

        torch.cuda.synchronize()
        fwd_ms = sum(e0.elapsed_time(e1) for e0, e1 in zip(fwd_starts, fwd_ends)) / iters
        bwd_ms = sum(e1.elapsed_time(e2) for e1, e2 in zip(fwd_ends, bwd_ends)) / iters
        return {"fwd_ms": fwd_ms, "bwd_ms": bwd_ms, "total_ms": fwd_ms + bwd_ms}

    def measure(label: str, op_fn):
        fwds, bwds, tots = [], [], []
        for _ in range(repeats):
            m = time_fwd_bwd_events(op_fn)
            fwds.append(m["fwd_ms"])
            bwds.append(m["bwd_ms"])
            tots.append(m["total_ms"])
        out = {"fwd_ms": median(fwds), "bwd_ms": median(bwds), "total_ms": median(tots)}
        print(f"[bench] {label:>18s}  fwd={out['fwd_ms']:.4f} ms  bwd={out['bwd_ms']:.4f} ms  total={out['total_ms']:.4f} ms")
        return out

    cfgs: list[dict[str, int]] = [
        {"block_m": 64, "block_n": 64, "block_k": 64, "num_warps": 4, "num_stages": 2},
        {"block_m": 64, "block_n": 128, "block_k": 64, "num_warps": 4, "num_stages": 2},
        {"block_m": 64, "block_n": 128, "block_k": 64, "num_warps": 8, "num_stages": 3},
        {"block_m": 64, "block_n": 128, "block_k": 128, "num_warps": 8, "num_stages": 4},
    ]

    # Compile one config and run correctness checks.
    _ = fused_cfg(cfgs[0])
    check_correctness_fp32_small()
    check_correctness_bf16(cfgs[0])

    ref = measure("pytorch", baseline)

    best_cfg: dict[str, int] | None = None
    best: dict[str, float] | None = None
    for i, cfg in enumerate(cfgs):
        tri = measure(f"triton_cfg{i}", lambda cfg=cfg: fused_cfg(cfg))
        print(f"  cfg{i}: {cfg}")
        if best is None or tri["total_ms"] < best["total_ms"]:
            best = tri
            best_cfg = cfg

    assert best is not None and best_cfg is not None
    print(f"\n[best_cfg] {best_cfg}")
    print(f"[ratio] speedup_total={ref['total_ms'] / best['total_ms']:.3f}x")

    return {"shape": {"B": B, "S": S, "D": D, "out": out_dim}, "ref": ref, "triton": best, "best_cfg": best_cfg}


@app.local_entrypoint()
def main(shape: str = "tiled", iters: int = 80, warmup: int = 20, repeats: int = 3, bias: bool = False):
    run.remote(shape=shape, iters=iters, warmup=warmup, repeats=repeats, bias=bias)

