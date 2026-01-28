#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_mlp_fused (agent_2_try_51).

Hypothesis: using `cache_modifier=".ca"` on the **forward** fc1 weight tile
loads improves total train time (fwd+bwd) vs cache-off / `.cg` by keeping weight
tiles hotter in cache (and potentially warming the subsequent backward GEMMs).

Run (H100):
  modal run triton_attempts/rmsnorm_mlp_fused/agent_2_try_51/bench_modal.py --shape tiled \\
    --iters 60 --warmup 15 --repeats 3 \\
    > triton_attempts/rmsnorm_mlp_fused/agent_2_try_51/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-rmsnorm-mlp-fused-agent2-try51"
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
    from kernel import rmsnorm_mlp_fused  # noqa: E402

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

    # Best known tiling on the tiled shape from prior sweeps (try40 era).
    cfg: dict[str, object] = dict(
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
    )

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

    def run_case():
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

        def fused_cfg(cfg: dict[str, object], *, use_w_cache_cg: bool, use_w_cache_ca: bool):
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
                use_w_cache_cg=bool(use_w_cache_cg),
                use_w_cache_ca=bool(use_w_cache_ca),
            )

        def check_correctness(
            cfg: dict[str, object],
            *,
            use_w_cache_cg: bool,
            use_w_cache_ca: bool,
            dy_seeds: tuple[int, ...] = (0, 1, 2),
        ):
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
                    use_w_cache_cg=bool(use_w_cache_cg),
                    use_w_cache_ca=bool(use_w_cache_ca),
                )
                dx_fused, dw_fused, dg_fused, db_fused = torch.autograd.grad(
                    y_fused, (x2, fc1_w2, rms_w2, fc1_b2), dy
                )
                print(
                    f"[correctness bf16 seed={seed}] diffs vs torch (use_atomic={bool(cfg['use_atomic_dgamma'])} "
                    f"use_w_cache_cg={use_w_cache_cg} use_w_cache_ca={use_w_cache_ca})"
                )

                out_max, out_mean = diffs(y_ref, y_fused)
                dx_max, dx_mean = diffs(dx_ref, dx_fused)
                dw_max, dw_mean = diffs(dw_ref, dw_fused)
                dg_max, dg_mean = diffs(dg_ref, dg_fused)
                db_max, db_mean = diffs(db_ref, db_fused)
                print("  triton:")
                print(f"    out:    max={out_max:.3e} mean={out_mean:.3e}")
                print(f"    dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
                print(f"    dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
                print(f"    dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
                print(f"    dbias:  max={db_max:.3e} mean={db_mean:.3e}")

        # Sanity compile.
        _ = fused_cfg(cfg, use_w_cache_cg=False, use_w_cache_ca=False)
        _ = fused_cfg(cfg, use_w_cache_cg=True, use_w_cache_ca=False)
        _ = fused_cfg(cfg, use_w_cache_cg=False, use_w_cache_ca=True)

        print("\n[correctness] cache_off")
        check_correctness(cfg, use_w_cache_cg=False, use_w_cache_ca=False)
        print("\n[correctness] w_cache_cg")
        check_correctness(cfg, use_w_cache_cg=True, use_w_cache_ca=False)
        print("\n[correctness] w_cache_ca")
        check_correctness(cfg, use_w_cache_cg=False, use_w_cache_ca=True)

        ref = measure(x, rms_w, fc1_w, fc1_b, "pytorch", baseline)
        tri_off = measure(
            x,
            rms_w,
            fc1_w,
            fc1_b,
            "triton_cache_off",
            lambda: fused_cfg(cfg, use_w_cache_cg=False, use_w_cache_ca=False),
        )
        tri_wcg = measure(
            x,
            rms_w,
            fc1_w,
            fc1_b,
            "triton_w_cache_cg",
            lambda: fused_cfg(cfg, use_w_cache_cg=True, use_w_cache_ca=False),
        )
        tri_wca = measure(
            x,
            rms_w,
            fc1_w,
            fc1_b,
            "triton_w_cache_ca",
            lambda: fused_cfg(cfg, use_w_cache_cg=False, use_w_cache_ca=True),
        )

        best_label, best = min(
            [
                ("cache_off", tri_off),
                ("w_cache_cg", tri_wcg),
                ("w_cache_ca", tri_wca),
            ],
            key=lambda kv: kv[1]["total_ms"],
        )

        print(f"\n[cfg] {cfg}")
        print(f"[best] {best_label}: fwd={best['fwd_ms']:.4f} bwd={best['bwd_ms']:.4f} total={best['total_ms']:.4f} ms")
        print(f"[ratio] speedup_best_total={ref['total_ms'] / best['total_ms']:.3f}x")
        print(f"[ratio] off_vs_ca_total={tri_off['total_ms'] / tri_wca['total_ms']:.3f}x")
        print(f"[ratio] cg_vs_ca_total={tri_wcg['total_ms'] / tri_wca['total_ms']:.3f}x")

        return {
            "shape": {"B": B, "S": S, "D": D, "out": out_dim},
            "ref": ref,
            "triton_off": tri_off,
            "triton_wcg": tri_wcg,
            "triton_wca": tri_wca,
            "cfg": cfg,
            "best": {"label": best_label, **best},
        }

    return run_case()


@app.local_entrypoint()
def main(shape: str = "tiled", iters: int = 60, warmup: int = 15, repeats: int = 3, mlp_ratio: float = 2.0):
    if shape == "both":
        run.remote(shape="tiled", iters=iters, warmup=warmup, repeats=repeats, mlp_ratio=mlp_ratio)
        run.remote(shape="full", iters=iters, warmup=warmup, repeats=repeats, mlp_ratio=mlp_ratio)
        return
    run.remote(shape=shape, iters=iters, warmup=warmup, repeats=repeats, mlp_ratio=mlp_ratio)
