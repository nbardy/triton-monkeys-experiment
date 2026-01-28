#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_qkv_fused (agent_1_try_9).

Run (H100):
  modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_9/bench_modal.py --shape both --bias both \
    --iters 60 --warmup 15 --repeats 3 \
    > triton_attempts/rmsnorm_qkv_fused/agent_1_try_9/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-rmsnorm-qkv-fused-agent1-try9"
app = modal.App(APP_NAME)

ATTEMPT_DIR = Path(__file__).resolve().parent

# Stable image spec so Modal can cache it.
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
def run(
    shape: str = "tiled",
    iters: int = 100,
    warmup: int = 25,
    repeats: int = 5,
    bias: str = "off",
):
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

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Torch: {torch.__version__}  Triton: {triton.__version__}")

    shapes = []
    if shape == "both":
        shapes = ["tiled", "full"]
    else:
        shapes = [shape]

    biases: list[bool]
    bias_l = bias.lower()
    if bias_l in ("0", "false", "off", "no"):
        biases = [False]
    elif bias_l in ("1", "true", "on", "yes"):
        biases = [True]
    elif bias_l == "both":
        biases = [False, True]
    else:
        raise ValueError("bias must be one of: off, on, both")

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def time_fwd_bwd_events(op_fn, x, rms_w, qkv_w, qkv_b):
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

    def measure(label: str, op_fn, x, rms_w, qkv_w, qkv_b):
        fwds, bwds, tots = [], [], []
        for _ in range(repeats):
            m = time_fwd_bwd_events(op_fn, x, rms_w, qkv_w, qkv_b)
            fwds.append(m["fwd_ms"])
            bwds.append(m["bwd_ms"])
            tots.append(m["total_ms"])
        out = {"fwd_ms": median(fwds), "bwd_ms": median(bwds), "total_ms": median(tots)}
        print(f"[bench] {label:>18s}  fwd={out['fwd_ms']:.4f} ms  bwd={out['bwd_ms']:.4f} ms  total={out['total_ms']:.4f} ms")
        return out

    results = []
    for shape_case in shapes:
        # Round2 reference shapes.
        if shape_case == "full":
            B, S, D = 1, 936, 1152
        elif shape_case == "tiled":
            B, S, D = 104, 9, 1152
        else:
            raise ValueError("shape must be one of: full, tiled, both")

        q_dim = 1152
        kv_dim = 288
        out_dim = q_dim + 2 * kv_dim  # 1728

        for bias_flag in biases:
            print(
                f"\n[case] shape={shape_case} B={B} S={S} D={D} out={out_dim} dtype={dtype} "
                f"iters={iters} warmup={warmup} repeats={repeats} qkv_bias={bias_flag}"
            )

            torch.manual_seed(0)
            x = torch.randn(B, S, D, device=device, dtype=dtype, requires_grad=True)
            rms_w = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
            qkv_w = torch.randn(out_dim, D, device=device, dtype=dtype, requires_grad=True)
            qkv_b = torch.randn(out_dim, device=device, dtype=dtype, requires_grad=True) if bias_flag else None

            def rmsnorm_ref(x_: torch.Tensor) -> torch.Tensor:
                var = x_.float().pow(2).mean(dim=-1, keepdim=True)
                y = (x_ * torch.rsqrt(var + eps)).to(dtype=dtype)
                return y * rms_w

            def baseline():
                y = rmsnorm_ref(x)
                return F.linear(y, qkv_w, qkv_b)

            def fused():
                return rmsnorm_qkv_fused(x, qkv_w, rms_w, qkv_b, eps=eps)

            # Correctness (bf16 diffs vs torch)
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

            y_tri = rmsnorm_qkv_fused(x2, qkv_w2, rms_w2, qkv_b2, eps=eps)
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

            ref = measure("pytorch", baseline, x, rms_w, qkv_w, qkv_b)
            tri = measure("triton_fwd", fused, x, rms_w, qkv_w, qkv_b)
            print(f"[ratio] speedup_total={ref['total_ms'] / tri['total_ms']:.3f}x")

            results.append(
                {
                    "shape": {"case": shape_case, "B": B, "S": S, "D": D, "out": out_dim},
                    "bias": bias_flag,
                    "ref": ref,
                    "triton": tri,
                }
            )

    return results


@app.local_entrypoint()
def main(
    shape: str = "tiled",
    iters: int = 100,
    warmup: int = 25,
    repeats: int = 5,
    bias: str = "off",
):
    run.remote(shape=shape, iters=iters, warmup=warmup, repeats=repeats, bias=bias)
