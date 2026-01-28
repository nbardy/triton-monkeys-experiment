#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_qkv_fused (agent_1_try_47).

Run (H100):
  modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_47/bench_modal.py --shape tiled \
    --iters 60 --warmup 15 --repeats 3 --bias-mode both \
    > triton_attempts/rmsnorm_qkv_fused/agent_1_try_47/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-rmsnorm-qkv-fused-agent1-try47"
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
    iters: int = 60,
    warmup: int = 15,
    repeats: int = 3,
    bias_mode: str = "both",  # none | bias | both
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
    print(
        f"[bench-shape] B={B} S={S} D={D} out={out_dim} dtype={dtype} iters={iters} warmup={warmup} repeats={repeats}"
    )
    if bias_mode not in ("none", "bias", "both"):
        raise ValueError("bias_mode must be one of: none, bias, both")
    print(f"[flags] bias_mode={bias_mode}")

    # Baseline config from agent_2_try_12 best tiled run.
    cfg = dict(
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
    print(f"[cfg] {cfg}")

    def diffs(a: torch.Tensor, b: torch.Tensor):
        d = (a.float() - b.float()).abs()
        return float(d.max().item()), float(d.mean().item())

    def time_fwd_bwd_events(
        x: torch.Tensor, rms_w: torch.Tensor, qkv_w: torch.Tensor, qkv_b: torch.Tensor | None, op_fn
    ):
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

    def measure(
        x: torch.Tensor,
        rms_w: torch.Tensor,
        qkv_w: torch.Tensor,
        qkv_b: torch.Tensor | None,
        label: str,
        op_fn,
    ):
        fwds, bwds, tots = [], [], []
        for _ in range(repeats):
            m = time_fwd_bwd_events(x, rms_w, qkv_w, qkv_b, op_fn)
            fwds.append(m["fwd_ms"])
            bwds.append(m["bwd_ms"])
            tots.append(m["total_ms"])
        out = {"fwd_ms": median(fwds), "bwd_ms": median(bwds), "total_ms": median(tots)}
        print(
            f"[bench] {label:>18s}  fwd={out['fwd_ms']:.4f} ms  bwd={out['bwd_ms']:.4f} ms  total={out['total_ms']:.4f} ms"
        )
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

        def fused(*, use_cache_cg: bool, use_w_cache_cg: bool):
            return rmsnorm_qkv_fused(
                x,
                qkv_w,
                rms_w,
                qkv_b,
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
                bwd_dx_accum_f32=False,
                use_cache_cg=bool(use_cache_cg),
                use_w_cache_cg=bool(use_w_cache_cg),
            )

        def check_correctness(
            *, use_cache_cg: bool, use_w_cache_cg: bool, dy_seeds: tuple[int, ...] = (0, 1, 2)
        ):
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

                y_tri = rmsnorm_qkv_fused(
                    x2,
                    qkv_w2,
                    rms_w2,
                    qkv_b2,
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
                    bwd_dx_accum_f32=False,
                    use_cache_cg=bool(use_cache_cg),
                    use_w_cache_cg=bool(use_w_cache_cg),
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

                if use_cache_cg:
                    label = "cache_all_cg"
                elif use_w_cache_cg:
                    label = "w_cache_cg"
                else:
                    label = "cache_off"
                print(f"[correctness bf16 {label}] dy_seed={dy_seeds[dy_i]}")
                print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")
                print(f"  dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
                print(f"  dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
                print(f"  dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
                if db_ref is not None and db_tri is not None:
                    db_max, db_mean = diffs(db_ref, db_tri)
                    print(f"  dbias:  max={db_max:.3e} mean={db_mean:.3e}")

        _ = fused(use_cache_cg=False, use_w_cache_cg=False)
        _ = fused(use_cache_cg=True, use_w_cache_cg=True)
        _ = fused(use_cache_cg=False, use_w_cache_cg=True)
        check_correctness(use_cache_cg=False, use_w_cache_cg=False)
        check_correctness(use_cache_cg=True, use_w_cache_cg=True)
        check_correctness(use_cache_cg=False, use_w_cache_cg=True)

        ref = measure(x, rms_w, qkv_w, qkv_b, "pytorch", baseline)
        tri_off = measure(
            x,
            rms_w,
            qkv_w,
            qkv_b,
            "triton_cache_off",
            lambda: fused(use_cache_cg=False, use_w_cache_cg=False),
        )
        tri_all_cg = measure(
            x,
            rms_w,
            qkv_w,
            qkv_b,
            "triton_all_cg",
            lambda: fused(use_cache_cg=True, use_w_cache_cg=True),
        )
        tri_w_cg = measure(
            x,
            rms_w,
            qkv_w,
            qkv_b,
            "triton_w_cg",
            lambda: fused(use_cache_cg=False, use_w_cache_cg=True),
        )

        print(f"[ratio] cache_off_speedup_total={ref['total_ms'] / tri_off['total_ms']:.3f}x")
        print(f"[ratio] all_cg_speedup_total={ref['total_ms'] / tri_all_cg['total_ms']:.3f}x")
        print(f"[ratio] w_cg_speedup_total={ref['total_ms'] / tri_w_cg['total_ms']:.3f}x")
        print(f"[ratio] all_cg_vs_off_total={tri_off['total_ms'] / tri_all_cg['total_ms']:.3f}x")
        print(f"[ratio] w_cg_vs_off_total={tri_off['total_ms'] / tri_w_cg['total_ms']:.3f}x")
        return {
            "bias": bias,
            "ref": ref,
            "triton_cache_off": tri_off,
            "triton_all_cg": tri_all_cg,
            "triton_w_cg": tri_w_cg,
            "cfg": cfg,
        }

    results: list[dict[str, object]] = []

    if bias_mode in ("none", "both"):
        results.append(run_case(bias=False))

    if bias_mode in ("bias", "both"):
        results.append(run_case(bias=True))

    return {"shape": {"B": B, "S": S, "D": D, "out": out_dim}, "results": results}


@app.local_entrypoint()
def main(
    shape: str = "tiled",
    iters: int = 60,
    warmup: int = 15,
    repeats: int = 3,
    bias_mode: str = "both",
):
    if shape == "both":
        run.remote(shape="tiled", iters=iters, warmup=warmup, repeats=repeats, bias_mode=bias_mode)
        run.remote(shape="full", iters=iters, warmup=warmup, repeats=repeats, bias_mode=bias_mode)
    else:
        run.remote(shape=shape, iters=iters, warmup=warmup, repeats=repeats, bias_mode=bias_mode)
