#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_mlp_fused (agent_2_try_46).

Hypothesis: on the MLP fc1 shape (M=936, K=1152, N=4608), swapping the fused
Triton GEMM for cuBLAS (`F.linear`) improves total train time (fwd+bwd) because
GEMM dominates and the extra `y_in` read is amortized.

Run (H100):
  modal run triton_attempts/rmsnorm_mlp_fused/agent_2_try_46/bench_modal.py --shape tiled \\
    --iters 60 --warmup 15 --repeats 3 \\
    > triton_attempts/rmsnorm_mlp_fused/agent_2_try_46/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-rmsnorm-mlp-fused-agent2-try46"
app = modal.App(APP_NAME)

ATTEMPT_DIR = Path(__file__).resolve().parent

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "triton>=2.1.0",
    "numpy",
)
image = image.add_local_dir(str(ATTEMPT_DIR), remote_path="/root/attempt")


@app.function(image=image, gpu="H100", timeout=600)
def run(shape: str = "tiled", iters: int = 60, warmup: int = 15, repeats: int = 3, mlp_ratio: float = 2.0):
    import sys
    from statistics import median

    import torch
    import torch.nn.functional as F

    import triton

    sys.path.insert(0, "/root/attempt")
    from kernel import rmsnorm_mlp_fused, rmsnorm_mlp_hybrid_cublas  # noqa: E402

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

    hidden = int(D * mlp_ratio)
    out_dim = hidden * 2

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Torch: {torch.__version__}  Triton: {triton.__version__}")
    print(
        f"[bench-shape] B={B} S={S} D={D} out={out_dim} dtype={dtype} "
        f"iters={iters} warmup={warmup} repeats={repeats} mlp_ratio={mlp_ratio}"
    )

    cfgs: list[dict[str, object]] = [
        # Forward baseline: try7 fwd cfg; bwd: reduce path (fused dx + dgamma partials).
        dict(
            block_m=64,
            block_n=128,
            block_k=64,
            num_warps=4,
            num_stages=2,
            bwd_block_m=32,
            bwd_block_k=256,
            bwd_num_warps=4,
            bwd_num_stages=2,
            use_atomic_dgamma=False,
        ),
        # Same bwd tiling, atomic dgamma (skip reduce kernel).
        dict(
            block_m=64,
            block_n=128,
            block_k=64,
            num_warps=4,
            num_stages=2,
            bwd_block_m=32,
            bwd_block_k=256,
            bwd_num_warps=4,
            bwd_num_stages=2,
            use_atomic_dgamma=True,
        ),
        # More M parallelism.
        dict(
            block_m=64,
            block_n=128,
            block_k=64,
            num_warps=4,
            num_stages=2,
            bwd_block_m=16,
            bwd_block_k=256,
            bwd_num_warps=4,
            bwd_num_stages=2,
            use_atomic_dgamma=True,
        ),
        # Smaller K tile (full-shape often prefers 128).
        dict(
            block_m=64,
            block_n=128,
            block_k=64,
            num_warps=4,
            num_stages=2,
            bwd_block_m=16,
            bwd_block_k=128,
            bwd_num_warps=4,
            bwd_num_stages=2,
            use_atomic_dgamma=True,
        ),
        # Higher warps (may help reduce).
        dict(
            block_m=64,
            block_n=128,
            block_k=64,
            num_warps=4,
            num_stages=2,
            bwd_block_m=16,
            bwd_block_k=256,
            bwd_num_warps=8,
            bwd_num_stages=2,
            use_atomic_dgamma=True,
        ),
    ]

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def time_fwd_bwd_events(
        x: torch.Tensor, rms_w: torch.Tensor, fc1_w: torch.Tensor, fc1_b: torch.Tensor | None, op_fn
    ):
        for _ in range(warmup):
            x.grad = None
            rms_w.grad = None
            fc1_w.grad = None
            if fc1_b is not None:
                fc1_b.grad = None
            y = op_fn()
            y.sum().backward()
        torch.cuda.synchronize()

        fwd_starts: list[torch.cuda.Event] = []
        fwd_ends: list[torch.cuda.Event] = []
        bwd_ends: list[torch.cuda.Event] = []
        for _ in range(iters):
            x.grad = None
            rms_w.grad = None
            fc1_w.grad = None
            if fc1_b is not None:
                fc1_b.grad = None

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

    def measure(
        x: torch.Tensor,
        rms_w: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_b: torch.Tensor | None,
        label: str,
        op_fn,
    ):
        fwds, bwds, tots = [], [], []
        for _ in range(repeats):
            m = time_fwd_bwd_events(x, rms_w, fc1_w, fc1_b, op_fn)
            fwds.append(m["fwd_ms"])
            bwds.append(m["bwd_ms"])
            tots.append(m["total_ms"])
        out = {"fwd_ms": median(fwds), "bwd_ms": median(bwds), "total_ms": median(tots)}
        print(
            f"[bench] {label:>18s}  fwd={out['fwd_ms']:.4f} ms  bwd={out['bwd_ms']:.4f} ms  total={out['total_ms']:.4f} ms"
        )
        return out

    def run_case(cfgs_to_sweep: list[dict[str, object]]):
        torch.manual_seed(0)
        x = torch.randn(B, S, D, device=device, dtype=dtype, requires_grad=True)
        rms_w = torch.randn(D, device=device, dtype=dtype, requires_grad=True)
        fc1_w = torch.randn(out_dim, D, device=device, dtype=dtype, requires_grad=True)
        fc1_b = torch.randn(out_dim, device=device, dtype=dtype, requires_grad=True)

        def rmsnorm_ref(x_: torch.Tensor) -> torch.Tensor:
            var = x_.float().pow(2).mean(dim=-1, keepdim=True)
            y = (x_ * torch.rsqrt(var + eps)).to(dtype=dtype)
            return y * rms_w

        def baseline():
            y = rmsnorm_ref(x)
            return F.linear(y, fc1_w, fc1_b)

        def fused_cfg(cfg: dict[str, object]):
            return rmsnorm_mlp_fused(
                x,
                fc1_w,
                rms_w,
                fc1_b,
                eps=eps,
                block_m=int(cfg["block_m"]),
                block_n=int(cfg["block_n"]),
                block_k=int(cfg["block_k"]),
                num_warps=int(cfg["num_warps"]),
                num_stages=int(cfg["num_stages"]),
                bwd_block_m=int(cfg["bwd_block_m"]),
                bwd_block_k=int(cfg["bwd_block_k"]),
                bwd_num_warps=int(cfg["bwd_num_warps"]),
                bwd_num_stages=int(cfg["bwd_num_stages"]),
                use_atomic_dgamma=bool(cfg["use_atomic_dgamma"]),
            )

        def hybrid_cfg(cfg: dict[str, object]):
            return rmsnorm_mlp_hybrid_cublas(
                x,
                fc1_w,
                rms_w,
                fc1_b,
                eps=eps,
                block_m=int(cfg["block_m"]),
                block_k=int(cfg["block_k"]),
                num_warps=int(cfg["num_warps"]),
                num_stages=int(cfg["num_stages"]),
                bwd_block_m=int(cfg["bwd_block_m"]),
                bwd_block_k=int(cfg["bwd_block_k"]),
                bwd_num_warps=int(cfg["bwd_num_warps"]),
                bwd_num_stages=int(cfg["bwd_num_stages"]),
                use_atomic_dgamma=bool(cfg["use_atomic_dgamma"]),
            )

        def check_correctness(cfg: dict[str, object], *, dy_seeds: tuple[int, ...] = (0, 1, 2)):
            torch.manual_seed(0)
            y_ref = baseline()

            for seed in dy_seeds:
                torch.manual_seed(seed)
                dy = torch.randn_like(y_ref)
                dx_ref, dw_ref, dg_ref, db_ref = torch.autograd.grad(
                    y_ref, (x, fc1_w, rms_w, fc1_b), dy, retain_graph=True
                )

                x2 = x.detach().requires_grad_(True)
                rms_w2 = rms_w.detach().requires_grad_(True)
                fc1_w2 = fc1_w.detach().requires_grad_(True)
                fc1_b2 = fc1_b.detach().requires_grad_(True)
                y_fused = rmsnorm_mlp_fused(
                    x2,
                    fc1_w2,
                    rms_w2,
                    fc1_b2,
                    eps=eps,
                    block_m=int(cfg["block_m"]),
                    block_n=int(cfg["block_n"]),
                    block_k=int(cfg["block_k"]),
                    num_warps=int(cfg["num_warps"]),
                    num_stages=int(cfg["num_stages"]),
                    bwd_block_m=int(cfg["bwd_block_m"]),
                    bwd_block_k=int(cfg["bwd_block_k"]),
                    bwd_num_warps=int(cfg["bwd_num_warps"]),
                    bwd_num_stages=int(cfg["bwd_num_stages"]),
                    use_atomic_dgamma=bool(cfg["use_atomic_dgamma"]),
                )
                dx_fused, dw_fused, dg_fused, db_fused = torch.autograd.grad(
                    y_fused, (x2, fc1_w2, rms_w2, fc1_b2), dy
                )

                x3 = x.detach().requires_grad_(True)
                rms_w3 = rms_w.detach().requires_grad_(True)
                fc1_w3 = fc1_w.detach().requires_grad_(True)
                fc1_b3 = fc1_b.detach().requires_grad_(True)
                y_hybrid = rmsnorm_mlp_hybrid_cublas(
                    x3,
                    fc1_w3,
                    rms_w3,
                    fc1_b3,
                    eps=eps,
                    block_m=int(cfg["block_m"]),
                    block_k=int(cfg["block_k"]),
                    num_warps=int(cfg["num_warps"]),
                    num_stages=int(cfg["num_stages"]),
                    bwd_block_m=int(cfg["bwd_block_m"]),
                    bwd_block_k=int(cfg["bwd_block_k"]),
                    bwd_num_warps=int(cfg["bwd_num_warps"]),
                    bwd_num_stages=int(cfg["bwd_num_stages"]),
                    use_atomic_dgamma=bool(cfg["use_atomic_dgamma"]),
                )
                dx_hybrid, dw_hybrid, dg_hybrid, db_hybrid = torch.autograd.grad(
                    y_hybrid, (x3, fc1_w3, rms_w3, fc1_b3), dy
                )

                print(f"[correctness bf16 seed={seed}] diffs vs torch (use_atomic={bool(cfg['use_atomic_dgamma'])})")

                out_max, out_mean = diffs(y_ref, y_fused)
                dx_max, dx_mean = diffs(dx_ref, dx_fused)
                dw_max, dw_mean = diffs(dw_ref, dw_fused)
                dg_max, dg_mean = diffs(dg_ref, dg_fused)
                db_max, db_mean = diffs(db_ref, db_fused)
                print("  fused(triton):")
                print(f"    out:    max={out_max:.3e} mean={out_mean:.3e}")
                print(f"    dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
                print(f"    dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
                print(f"    dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
                print(f"    dbias:  max={db_max:.3e} mean={db_mean:.3e}")

                out_max, out_mean = diffs(y_ref, y_hybrid)
                dx_max, dx_mean = diffs(dx_ref, dx_hybrid)
                dw_max, dw_mean = diffs(dw_ref, dw_hybrid)
                dg_max, dg_mean = diffs(dg_ref, dg_hybrid)
                db_max, db_mean = diffs(db_ref, db_hybrid)
                print("  hybrid(triton+rms, cublas gemm):")
                print(f"    out:    max={out_max:.3e} mean={out_mean:.3e}")
                print(f"    dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
                print(f"    dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
                print(f"    dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
                print(f"    dbias:  max={db_max:.3e} mean={db_mean:.3e}")

        # Sanity compile.
        _ = fused_cfg(cfgs_to_sweep[0])

        print("\n[correctness] cfg0")
        check_correctness(cfgs_to_sweep[0])

        ref = measure(x, rms_w, fc1_w, fc1_b, "pytorch", baseline)
        best_cfg: dict[str, object] | None = None
        best: dict[str, float] | None = None

        for i, cfg in enumerate(cfgs_to_sweep):
            tri = measure(x, rms_w, fc1_w, fc1_b, f"triton_cfg{i}", lambda cfg=cfg: fused_cfg(cfg))
            print(f"  cfg{i}: {cfg}")
            if best is None or tri["total_ms"] < best["total_ms"]:
                best = tri
                best_cfg = cfg

        assert best is not None and best_cfg is not None
        print(f"\n[best_cfg] {best_cfg}")
        print(f"[ratio] speedup_total={ref['total_ms'] / best['total_ms']:.3f}x")

        hybrid = measure(x, rms_w, fc1_w, fc1_b, "hybrid_cublas", lambda: hybrid_cfg(best_cfg))
        print(f"[ratio] hybrid_vs_fused_total={best['total_ms'] / hybrid['total_ms']:.3f}x")

        print("\n[correctness] best_cfg")
        check_correctness(best_cfg)

        return {
            "shape": {"B": B, "S": S, "D": D, "out": out_dim},
            "ref": ref,
            "triton": best,
            "hybrid": hybrid,
            "best_cfg": best_cfg,
        }

    return run_case(cfgs)


@app.local_entrypoint()
def main(shape: str = "tiled", iters: int = 60, warmup: int = 15, repeats: int = 3, mlp_ratio: float = 2.0):
    if shape == "both":
        run.remote(shape="tiled", iters=iters, warmup=warmup, repeats=repeats, mlp_ratio=mlp_ratio)
        run.remote(shape="full", iters=iters, warmup=warmup, repeats=repeats, mlp_ratio=mlp_ratio)
        return
    run.remote(shape=shape, iters=iters, warmup=warmup, repeats=repeats, mlp_ratio=mlp_ratio)
