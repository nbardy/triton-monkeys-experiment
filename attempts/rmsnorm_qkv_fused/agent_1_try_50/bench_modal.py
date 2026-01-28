#!/usr/bin/env python3
"""
Modal microbench + correctness for rmsnorm_qkv_fused (agent_1_try_50).

Run (H100):
  modal run triton_attempts/rmsnorm_qkv_fused/agent_1_try_50/bench_modal.py --shape tiled \
    --iters 60 --warmup 15 --repeats 3 --bias-mode none \
    > triton_attempts/rmsnorm_qkv_fused/agent_1_try_50/results.txt 2>&1
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "sana-rmsnorm-qkv-fused-agent1-try50"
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
    bias_mode: str = "none",  # none | bias | both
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
    cfg_base = dict(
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
    cfg_bwd_m32 = dict(cfg_base)
    cfg_bwd_m32["bwd_block_m"] = 32

    print(f"[cfg_base] {cfg_base}")
    print(f"[cfg_bwd_m32] {cfg_bwd_m32}")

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
                block_m=int(cfg_base["block_m"]),
                block_n=int(cfg_base["block_n"]),
                block_k=int(cfg_base["block_k"]),
                num_warps=int(cfg_base["num_warps"]),
                num_stages=int(cfg_base["num_stages"]),
                bwd_block_m=int(cfg_base["bwd_block_m"]),
                bwd_block_k=int(cfg_base["bwd_block_k"]),
                bwd_num_warps=int(cfg_base["bwd_num_warps"]),
                bwd_num_stages=int(cfg_base["bwd_num_stages"]),
                use_atomic_dgamma=bool(cfg_base["use_atomic_dgamma"]),
                bwd_dx_accum_f32=False,
                use_cache_cg=bool(use_cache_cg),
                use_w_cache_cg=bool(use_w_cache_cg),
            )

        def fused_bwd_m32():
            return rmsnorm_qkv_fused(
                x,
                qkv_w,
                rms_w,
                qkv_b,
                eps=eps,
                block_m=int(cfg_bwd_m32["block_m"]),
                block_n=int(cfg_bwd_m32["block_n"]),
                block_k=int(cfg_bwd_m32["block_k"]),
                num_warps=int(cfg_bwd_m32["num_warps"]),
                num_stages=int(cfg_bwd_m32["num_stages"]),
                bwd_block_m=int(cfg_bwd_m32["bwd_block_m"]),
                bwd_block_k=int(cfg_bwd_m32["bwd_block_k"]),
                bwd_num_warps=int(cfg_bwd_m32["bwd_num_warps"]),
                bwd_num_stages=int(cfg_bwd_m32["bwd_num_stages"]),
                use_atomic_dgamma=bool(cfg_bwd_m32["use_atomic_dgamma"]),
                bwd_dx_accum_f32=False,
                use_cache_cg=False,
                use_w_cache_cg=False,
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
                    block_m=int(cfg_base["block_m"]),
                    block_n=int(cfg_base["block_n"]),
                    block_k=int(cfg_base["block_k"]),
                    num_warps=int(cfg_base["num_warps"]),
                    num_stages=int(cfg_base["num_stages"]),
                    bwd_block_m=int(cfg_base["bwd_block_m"]),
                    bwd_block_k=int(cfg_base["bwd_block_k"]),
                    bwd_num_warps=int(cfg_base["bwd_num_warps"]),
                    bwd_num_stages=int(cfg_base["bwd_num_stages"]),
                    use_atomic_dgamma=bool(cfg_base["use_atomic_dgamma"]),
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
        _ = fused_bwd_m32()
        check_correctness(use_cache_cg=False, use_w_cache_cg=False)

        # Correctness for the variant under test (bwd_block_m=32).
        print("[correctness bf16 bwd_m32] dy_seed=0")
        torch.manual_seed(0)
        y_ref = baseline()
        dy = torch.randn_like(y_ref)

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
        y_m32 = rmsnorm_qkv_fused(
            x2,
            qkv_w2,
            rms_w2,
            qkv_b2,
            eps=eps,
            block_m=int(cfg_bwd_m32["block_m"]),
            block_n=int(cfg_bwd_m32["block_n"]),
            block_k=int(cfg_bwd_m32["block_k"]),
            num_warps=int(cfg_bwd_m32["num_warps"]),
            num_stages=int(cfg_bwd_m32["num_stages"]),
            bwd_block_m=int(cfg_bwd_m32["bwd_block_m"]),
            bwd_block_k=int(cfg_bwd_m32["bwd_block_k"]),
            bwd_num_warps=int(cfg_bwd_m32["bwd_num_warps"]),
            bwd_num_stages=int(cfg_bwd_m32["bwd_num_stages"]),
            use_atomic_dgamma=bool(cfg_bwd_m32["use_atomic_dgamma"]),
            bwd_dx_accum_f32=False,
            use_cache_cg=False,
            use_w_cache_cg=False,
        )
        m32_inputs = (x2, qkv_w2, rms_w2, qkv_b2) if qkv_b2 is not None else (x2, qkv_w2, rms_w2)
        m32_grads = torch.autograd.grad(y_m32, m32_inputs, dy)
        if qkv_b2 is not None:
            dx_m32, dw_m32, dg_m32, db_m32 = m32_grads
        else:
            dx_m32, dw_m32, dg_m32 = m32_grads
            db_m32 = None

        out_max, out_mean = diffs(y_ref, y_m32)
        dx_max, dx_mean = diffs(dx_ref, dx_m32)
        dw_max, dw_mean = diffs(dw_ref, dw_m32)
        dg_max, dg_mean = diffs(dg_ref, dg_m32)
        print(f"  out:    max={out_max:.3e} mean={out_mean:.3e}")
        print(f"  dx:     max={dx_max:.3e} mean={dx_mean:.3e}")
        print(f"  dW:     max={dw_max:.3e} mean={dw_mean:.3e}")
        print(f"  dgamma: max={dg_max:.3e} mean={dg_mean:.3e}")
        if db_ref is not None and db_m32 is not None:
            db_max, db_mean = diffs(db_ref, db_m32)
            print(f"  dbias:  max={db_max:.3e} mean={db_mean:.3e}")

        ref = measure(x, rms_w, qkv_w, qkv_b, "pytorch", baseline)
        tri_bwd_m16 = measure(x, rms_w, qkv_w, qkv_b, "triton_bwd_m16", lambda: fused(use_cache_cg=False, use_w_cache_cg=False))
        tri_bwd_m32 = measure(x, rms_w, qkv_w, qkv_b, "triton_bwd_m32", fused_bwd_m32)

        print(f"[ratio] bwd_m16_speedup_total={ref['total_ms'] / tri_bwd_m16['total_ms']:.3f}x")
        print(f"[ratio] bwd_m32_speedup_total={ref['total_ms'] / tri_bwd_m32['total_ms']:.3f}x")
        print(f"[ratio] m32_vs_m16_total={tri_bwd_m16['total_ms'] / tri_bwd_m32['total_ms']:.3f}x")
        return {
            "bias": bias,
            "ref": ref,
            "triton_bwd_m16": tri_bwd_m16,
            "triton_bwd_m32": tri_bwd_m32,
            "cfg_base": cfg_base,
            "cfg_bwd_m32": cfg_bwd_m32,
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
    bias_mode: str = "none",
):
    if shape == "both":
        run.remote(shape="tiled", iters=iters, warmup=warmup, repeats=repeats, bias_mode=bias_mode)
        run.remote(shape="full", iters=iters, warmup=warmup, repeats=repeats, bias_mode=bias_mode)
    else:
        run.remote(shape=shape, iters=iters, warmup=warmup, repeats=repeats, bias_mode=bias_mode)
