#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_qkv_fused hybrid (agent_2_try_45).

Run (H100):
  modal run triton_attempts/rmsnorm_qkv_fused/agent_2_try_45/bench_modal.py --shape tiled \
    --iters 80 --warmup 20 --repeats 3 --bias_mode both \
    > triton_attempts/rmsnorm_qkv_fused/agent_2_try_45/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-rmsnorm-qkv-fused-agent2-try45"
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
    shape: str = "tiled",
    iters: int = 80,
    warmup: int = 20,
    repeats: int = 3,
    bias_mode: str = "both",
):
    import sys
    from statistics import median

    import torch
    import torch.nn.functional as F

    import triton

    sys.path.insert(0, "/root/attempt")
    from fused_triton import rmsnorm_qkv_fused  # noqa: E402
    from kernel import rmsnorm_qkv_hybrid_cublas  # noqa: E402

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eps = 1e-6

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

    if bias_mode not in ("none", "bias", "both"):
        raise ValueError("bias_mode must be one of: none, bias, both")
    print(f"[flags] bias_mode={bias_mode}")

    fused_cfg = dict(
        block_m=64,
        block_n=128,
        block_k=64,
        num_warps=8,
        num_stages=3,
        bwd_block_m=16,
        bwd_block_k=256,
        bwd_num_warps=4,
        bwd_num_stages=2,
        use_atomic_dgamma=True,
    )

    hybrid_cfg = dict(
        fwd_block_m=64,
        fwd_block_k=256,
        fwd_num_warps=8,
        fwd_num_stages=2,
        bwd_block_m=16,
        bwd_block_k=256,
        bwd_num_warps=4,
        bwd_num_stages=2,
        use_atomic_dgamma=True,
    )

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def time_fwd_bwd_events(x: torch.Tensor, rms_w: torch.Tensor, qkv_w: torch.Tensor, qkv_b: torch.Tensor | None, op_fn):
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

    def measure(x: torch.Tensor, rms_w: torch.Tensor, qkv_w: torch.Tensor, qkv_b: torch.Tensor | None, label: str, op_fn):
        fwds, bwds, tots = [], [], []
        for _ in range(repeats):
            m = time_fwd_bwd_events(x, rms_w, qkv_w, qkv_b, op_fn)
            fwds.append(m["fwd_ms"])
            bwds.append(m["bwd_ms"])
            tots.append(m["total_ms"])
        out = {"fwd_ms": median(fwds), "bwd_ms": median(bwds), "total_ms": median(tots)}
        print(f"[bench] {label:>14s}  fwd={out['fwd_ms']:.4f} ms  bwd={out['bwd_ms']:.4f} ms  total={out['total_ms']:.4f} ms")
        return out

    def run_case(*, bias: bool):
        print(f"\n[case] qkv_bias={bias}")

        torch.manual_seed(0)
        x = torch.randn(B, S, D, device=device, dtype=dtype, requires_grad=True)
        rms_w = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
        qkv_w = torch.randn(out_dim, D, device=device, dtype=dtype, requires_grad=True)
        qkv_b = torch.randn(out_dim, device=device, dtype=dtype, requires_grad=True) if bias else None

        def rmsnorm_ref(x_: torch.Tensor) -> torch.Tensor:
            var = x_.float().pow(2).mean(dim=-1, keepdim=True)
            y = (x_ * torch.rsqrt(var + eps)).to(dtype=dtype)
            return y * rms_w

        def baseline():
            y = rmsnorm_ref(x)
            return F.linear(y, qkv_w, qkv_b)

        def fused():
            return rmsnorm_qkv_fused(x, qkv_w, rms_w, qkv_b, eps=eps, **fused_cfg)

        def hybrid():
            return rmsnorm_qkv_hybrid_cublas(x, qkv_w, rms_w, qkv_b, eps=eps, **hybrid_cfg)

        def check_correctness(op_name: str, op_fn, *, dy_seeds: tuple[int, ...] = (0, 1, 2)):
            torch.manual_seed(0)
            y_ref = baseline()

            dy_list = []
            for s in dy_seeds:
                torch.manual_seed(s)
                dy_list.append(torch.randn_like(y_ref))

            for dy_i, dy in enumerate(dy_list):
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

                y = op_fn(x2, qkv_w2, rms_w2, qkv_b2)
                tri_inputs = (x2, qkv_w2, rms_w2, qkv_b2) if qkv_b2 is not None else (x2, qkv_w2, rms_w2)
                tri_grads = torch.autograd.grad(y, tri_inputs, dy)
                if qkv_b2 is not None:
                    dx, dw, dg, db = tri_grads
                else:
                    dx, dw, dg = tri_grads
                    db = None

                out_max, out_mean = diffs(y_ref, y)
                dx_max, dx_mean = diffs(dx_ref, dx)
                dw_max, dw_mean = diffs(dw_ref, dw)
                dg_max, dg_mean = diffs(dg_ref, dg)

                print(f"[correctness bf16] op={op_name} dy_seed={dy_seeds[dy_i]}")
                print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")
                print(f"  dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
                print(f"  dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
                print(f"  dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
                if db_ref is not None and db is not None:
                    db_max, db_mean = diffs(db_ref, db)
                    print(f"  dbias:  max={db_max:.3e} mean={db_mean:.3e}")

        _ = fused()
        _ = hybrid()
        check_correctness("fused", lambda a, b, c, d: rmsnorm_qkv_fused(a, b, c, d, eps=eps, **fused_cfg))
        check_correctness("hybrid", lambda a, b, c, d: rmsnorm_qkv_hybrid_cublas(a, b, c, d, eps=eps, **hybrid_cfg))

        ref = measure(x, rms_w, qkv_w, qkv_b, "pytorch", baseline)
        tri_fused = measure(x, rms_w, qkv_w, qkv_b, "triton_fused", fused)
        tri_hybrid = measure(x, rms_w, qkv_w, qkv_b, "hybrid_cublas", hybrid)

        print(f"[ratio] fused_vs_torch={ref['total_ms'] / tri_fused['total_ms']:.3f}x")
        print(f"[ratio] hybrid_vs_torch={ref['total_ms'] / tri_hybrid['total_ms']:.3f}x")
        print(f"[ratio] hybrid_vs_fused={tri_fused['total_ms'] / tri_hybrid['total_ms']:.3f}x")
        return {"bias": bias, "ref": ref, "fused": tri_fused, "hybrid": tri_hybrid}

    results = []
    if bias_mode in ("none", "both"):
        results.append(run_case(bias=False))
    if bias_mode in ("bias", "both"):
        results.append(run_case(bias=True))
    return {"shape": {"B": B, "S": S, "D": D, "out": out_dim}, "results": results, "fused_cfg": fused_cfg, "hybrid_cfg": hybrid_cfg}


@app.local_entrypoint()
def main(
    shape: str = "tiled",
    iters: int = 80,
    warmup: int = 20,
    repeats: int = 3,
    bias_mode: str = "both",
):
    run.remote(shape=shape, iters=iters, warmup=warmup, repeats=repeats, bias_mode=bias_mode)
