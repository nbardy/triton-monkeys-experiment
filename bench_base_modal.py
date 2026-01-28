#!/usr/bin/env python3
"""
Cheap Modal microbench harness for SANA-shaped kernels.

Goals:
- Use *real* SANA tiled/full shapes (tokens match the 1248x768 sheet path).
- Keep runs cheap (few iters, no full training).
- Easy to fork per-attempt (copy into attempt dir and modify).

Run:
  modal run triton_attempts/bench_base_modal.py --case glumbconv --shape tiled
  modal run triton_attempts/bench_base_modal.py --case glumbconv --shape full
  modal run triton_attempts/bench_base_modal.py --case glumbconv_block_io --shape full --memfmt channels_last
  modal run triton_attempts/bench_base_modal.py --case glumbconv_block_io --shape full --memfmt channels_last --pwimpl linear
  modal run triton_attempts/bench_base_modal.py --case layernorm_modulate --shape tiled

Notes:
- This does NOT download the full SANA model (too expensive for rapid iteration).
- It benchmarks the hotspots at correct tensor shapes/dtypes.

Harness upgrades:
- Explicit objective: train (fwd+bwd) vs infer (fwd only).
- Baseline candidates can include layout/graph transforms (e.g. stacked 1x1 conv trick).
"""

import modal

app = modal.App("sana-kernel-microbench")

# Stable image spec so Modal can cache it (script changes won't rebuild).
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1.0",
        "triton>=2.1.0",
        "numpy",
        "pillow",
    )
)


@app.function(image=image, gpu="H100", timeout=600)
def run(
    case: str = "glumbconv",
    shape: str = "tiled",
    iters: int = 50,
    warmup: int = 10,
    memfmt: str = "none",
    pwimpl: str = "conv",
    objective: str = "train",  # train | infer
    baseline_sweep: bool = False,
):
    import random
    import torch
    import torch.nn as nn

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Token geometry matches:
    # - Full sheet: 1248x768 -> latents 156x96 -> patch=4 => 39x24 tokens
    # - Tiled: 104 tiles of 96x96 -> latents 12x12 -> patch=4 => 3x3 tokens, B=104
    if shape == "full":
        B, H, W = 1, 39, 24
    elif shape == "tiled":
        B, H, W = 104, 3, 3
    else:
        raise ValueError("shape must be one of: full, tiled")

    # SANA dims (from profiling)
    C = 2240
    expand_ratio = 2.5
    hidden = int(C * expand_ratio)  # 5600

    def time_total(mod: nn.Module, fn):
        # Warmup includes a full fwd (+ bwd if training) so cuBLAS/cuDNN contexts are initialized.
        for _ in range(warmup):
            mod.zero_grad(set_to_none=True)
            out = fn()
            if objective == "train":
                out.sum().backward()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            mod.zero_grad(set_to_none=True)
            out = fn()
            if objective == "train":
                out.sum().backward()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Case: {case}")
    print(f"Shape: B={B}, H={H}, W={W} (tokens={B*H*W}) dtype={dtype}")
    print(f"Memory format: {memfmt}")
    print(f"Pointwise 1x1 impl: {pwimpl}")
    print(f"Objective: {objective}")
    print(f"Baseline sweep: {baseline_sweep}")

    if memfmt not in ("none", "channels_last", "contiguous"):
        raise ValueError("memfmt must be one of: none, channels_last, contiguous")
    if pwimpl not in ("conv", "linear", "stacked_conv"):
        raise ValueError("pwimpl must be one of: conv, linear, stacked_conv")
    if objective not in ("train", "infer"):
        raise ValueError("objective must be one of: train, infer")

    if case == "glumbconv":
        def stack_batch_into_height_nchw(x: torch.Tensor) -> torch.Tensor:
            # (B, C, H, W) -> (1, C, B*H, W)
            b, c, h, w = x.shape
            return x.permute(1, 0, 2, 3).reshape(1, c, b * h, w)

        def unstack_height_to_batch_nchw(y: torch.Tensor, *, b: int, h: int) -> torch.Tensor:
            # (1, C, B*H, W) -> (B, C, H, W)
            _, c, _, w = y.shape
            return y.squeeze(0).reshape(c, b, h, w).permute(1, 0, 2, 3)

        class GLUMBConv(nn.Module):
            def __init__(self):
                super().__init__()
                self.nonlinearity = nn.SiLU()
                self.conv_inverted = nn.Conv2d(C, hidden * 2, 1, 1, 0, bias=True)
                self.conv_depth = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=True)
                self.conv_point = nn.Conv2d(hidden, C, 1, 1, 0, bias=False)

            def forward(self, x):
                if pwimpl == "linear":
                    b, c, h, w = x.shape
                    x2 = x.permute(0, 2, 3, 1).reshape(b * h * w, c)
                    w_inv = self.conv_inverted.weight.squeeze(-1).squeeze(-1)
                    x2 = torch.nn.functional.linear(x2, w_inv, self.conv_inverted.bias)
                    x = x2.reshape(b, h, w, -1).permute(0, 3, 1, 2)
                elif pwimpl == "stacked_conv":
                    b, c, h, w = x.shape
                    x_s = stack_batch_into_height_nchw(x)
                    x_s = self.conv_inverted(x_s)
                    x = unstack_height_to_batch_nchw(x_s, b=b, h=h)
                else:
                    x = self.conv_inverted(x)
                x = self.nonlinearity(x)
                x = self.conv_depth(x)
                x, gate = torch.chunk(x, 2, dim=1)
                x = x * self.nonlinearity(gate)
                if pwimpl == "linear":
                    b, c, h, w = x.shape
                    x2 = x.permute(0, 2, 3, 1).reshape(b * h * w, c)
                    w_pt = self.conv_point.weight.squeeze(-1).squeeze(-1)
                    x2 = torch.nn.functional.linear(x2, w_pt, None)
                    x = x2.reshape(b, h, w, -1).permute(0, 3, 1, 2)
                elif pwimpl == "stacked_conv":
                    b, c, h, w = x.shape
                    x_s = stack_batch_into_height_nchw(x)
                    x_s = self.conv_point(x_s)
                    x = unstack_height_to_batch_nchw(x_s, b=b, h=h)
                else:
                    x = self.conv_point(x)
                return x

        def eval_variant(*, memfmt_v: str, pwimpl_v: str) -> dict:
            nonlocal pwimpl
            pwimpl = pwimpl_v
            mod = GLUMBConv().to(device=device, dtype=dtype)
            x = torch.randn(B, C, H, W, device=device, dtype=dtype, requires_grad=(objective == "train"))
            if memfmt_v == "channels_last":
                x = x.contiguous(memory_format=torch.channels_last)
            elif memfmt_v == "contiguous":
                x = x.contiguous()

            def fn():
                nonlocal x
                x = x.detach().requires_grad_(objective == "train")
                return mod(x)

            total = time_total(mod, fn)
            return {"memfmt": memfmt_v, "pwimpl": pwimpl_v, "total_ms": total}

        if baseline_sweep:
            candidates = [(m, p) for m in ("none", "channels_last") for p in ("conv", "linear", "stacked_conv")]
            random.shuffle(candidates)
            results = [eval_variant(memfmt_v=m, pwimpl_v=p) for (m, p) in candidates]
            results.sort(key=lambda r: r["total_ms"])
            best = results[0]
            print("Baseline sweep (lower is better):")
            for r in results:
                star = "*" if r is best else " "
                print(f" {star} memfmt={r['memfmt']:<13} pwimpl={r['pwimpl']:<12} total={r['total_ms']:.3f} ms")
            return {"case": case, "shape": shape, "baseline_best": best, "all": results}

        out = eval_variant(memfmt_v=memfmt, pwimpl_v=pwimpl)
        print(f"total: {out['total_ms']:.3f} ms ({objective})")
        return {"case": case, "shape": shape, **out}

    if case == "glumbconv_block_io":
        # Mirror the transformer-block feed-forward I/O:
        # NTC -> (B,H,W,C) -> (B,C,H,W) -> GLUMBConv -> (B,HW,C)
        def stack_batch_into_height_nchw(x: torch.Tensor) -> torch.Tensor:
            b, c, h, w = x.shape
            return x.permute(1, 0, 2, 3).reshape(1, c, b * h, w)

        def unstack_height_to_batch_nchw(y: torch.Tensor, *, b: int, h: int) -> torch.Tensor:
            _, c, _, w = y.shape
            return y.squeeze(0).reshape(c, b, h, w).permute(1, 0, 2, 3)

        class GLUMBConv(nn.Module):
            def __init__(self):
                super().__init__()
                self.nonlinearity = nn.SiLU()
                self.conv_inverted = nn.Conv2d(C, hidden * 2, 1, 1, 0, bias=True)
                self.conv_depth = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=True)
                self.conv_point = nn.Conv2d(hidden, C, 1, 1, 0, bias=False)

            def forward(self, x):
                if pwimpl == "linear":
                    b, c, h, w = x.shape
                    x2 = x.permute(0, 2, 3, 1).reshape(b * h * w, c)
                    w_inv = self.conv_inverted.weight.squeeze(-1).squeeze(-1)
                    x2 = torch.nn.functional.linear(x2, w_inv, self.conv_inverted.bias)
                    x = x2.reshape(b, h, w, -1).permute(0, 3, 1, 2)
                elif pwimpl == "stacked_conv":
                    b, c, h, w = x.shape
                    x_s = stack_batch_into_height_nchw(x)
                    x_s = self.conv_inverted(x_s)
                    x = unstack_height_to_batch_nchw(x_s, b=b, h=h)
                else:
                    x = self.conv_inverted(x)
                x = self.nonlinearity(x)
                x = self.conv_depth(x)
                x, gate = torch.chunk(x, 2, dim=1)
                x = x * self.nonlinearity(gate)
                if pwimpl == "linear":
                    b, c, h, w = x.shape
                    x2 = x.permute(0, 2, 3, 1).reshape(b * h * w, c)
                    w_pt = self.conv_point.weight.squeeze(-1).squeeze(-1)
                    x2 = torch.nn.functional.linear(x2, w_pt, None)
                    x = x2.reshape(b, h, w, -1).permute(0, 3, 1, 2)
                elif pwimpl == "stacked_conv":
                    b, c, h, w = x.shape
                    x_s = stack_batch_into_height_nchw(x)
                    x_s = self.conv_point(x_s)
                    x = unstack_height_to_batch_nchw(x_s, b=b, h=h)
                else:
                    x = self.conv_point(x)
                return x

        mod = GLUMBConv().to(device=device, dtype=dtype)

        seq = H * W
        x_ntc = torch.randn(B, seq, C, device=device, dtype=dtype, requires_grad=(objective == "train"))

        def fn():
            nonlocal x_ntc
            x_ntc = x_ntc.detach().requires_grad_(objective == "train")
            x_2d = x_ntc.unflatten(1, (H, W)).permute(0, 3, 1, 2)
            if memfmt == "channels_last":
                x_2d = x_2d.contiguous(memory_format=torch.channels_last)
            elif memfmt == "contiguous":
                x_2d = x_2d.contiguous()

            y_2d = mod(x_2d)
            y_ntc = y_2d.flatten(2, 3).permute(0, 2, 1)
            return y_ntc

        total = time_total(mod, fn)
        print(f"total: {total:.3f} ms ({objective})")
        return {"case": case, "shape": shape, "total_ms": total}

    if case == "layernorm_modulate":
        # Pattern: LayerNorm(x) then x*(1+scale)+shift; common in SanaModulatedNorm.
        # Use NTC layout for norm (matches transformer blocks).
        dim = C
        seq = H * W
        ln = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6).to(device=device, dtype=dtype)
        x = torch.randn(B, seq, dim, device=device, dtype=dtype, requires_grad=(objective == "train"))
        temb = torch.randn(B, dim, device=device, dtype=dtype)
        scale_shift_table = torch.randn(2, dim, device=device, dtype=dtype)  # [2, dim] -> shift/scale

        def fn():
            nonlocal x
            x = x.detach().requires_grad_(objective == "train")
            y = ln(x)
            shift, scale = (scale_shift_table[None] + temb[:, None]).chunk(2, dim=1)
            y = y * (1 + scale) + shift
            return y

        total = time_total(ln, fn)
        print(f"total: {total:.3f} ms ({objective})")
        return {"case": case, "shape": shape, "total_ms": total}

    raise ValueError(f"unknown case: {case}")


@app.local_entrypoint()
def main(
    case: str = "glumbconv",
    shape: str = "tiled",
    iters: int = 50,
    warmup: int = 10,
    memfmt: str = "none",
    pwimpl: str = "conv",
    objective: str = "train",
    baseline_sweep: bool = False,
):
    run.remote(
        case=case,
        shape=shape,
        iters=iters,
        warmup=warmup,
        memfmt=memfmt,
        pwimpl=pwimpl,
        objective=objective,
        baseline_sweep=baseline_sweep,
    )
