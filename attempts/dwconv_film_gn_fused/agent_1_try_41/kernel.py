from __future__ import annotations

import torch

import triton
import triton.language as tl


@triton.jit
def _film_fwd_kernel(
    xhat_ptr,
    scale_ptr,
    shift_ptr,
    y_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_b = tl.program_id(axis=0)  # [B]
    pid_p = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(C / block_c)]

    offs_hw = pid_p * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < C

    idx = (pid_b * C + offs_c)[:, None] * HW + offs_hw[None, :]
    xhat = tl.load(xhat_ptr + idx, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)
    scale = tl.load(scale_ptr + pid_b * C + offs_c, mask=mask_c, other=0.0).to(tl.bfloat16)
    shift = tl.load(shift_ptr + pid_b * C + offs_c, mask=mask_c, other=0.0).to(tl.bfloat16)

    one = tl.full((block_c,), 1.0, tl.bfloat16)
    gamma = one + scale
    y = xhat * gamma[:, None] + shift[:, None]
    tl.store(y_ptr + idx, y, mask=mask_c[:, None] & mask_hw[None, :])


@triton.jit
def _film_bwd_dx_kernel(
    dy_ptr,
    scale_ptr,
    dxhat_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_b = tl.program_id(axis=0)  # [B]
    pid_p = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(C / block_c)]

    offs_hw = pid_p * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < C

    idx = (pid_b * C + offs_c)[:, None] * HW + offs_hw[None, :]
    dy = tl.load(dy_ptr + idx, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)
    scale = tl.load(scale_ptr + pid_b * C + offs_c, mask=mask_c, other=0.0).to(tl.bfloat16)
    one = tl.full((block_c,), 1.0, tl.bfloat16)
    gamma = one + scale
    dxhat = dy * gamma[:, None]
    tl.store(dxhat_ptr + idx, dxhat, mask=mask_c[:, None] & mask_hw[None, :])


@triton.jit
def _film_bwd_dscale_atomic_kernel(
    xhat_ptr,
    dy_ptr,
    dscale_ptr,
    dshift_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_b = tl.program_id(axis=0)  # [B]
    pid_p = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(C / block_c)]

    offs_hw = pid_p * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < C

    idx = (pid_b * C + offs_c)[:, None] * HW + offs_hw[None, :]
    xhat = tl.load(xhat_ptr + idx, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)
    dy = tl.load(dy_ptr + idx, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)

    # Match PyTorch-ish dtype boundaries: bf16 multiply, fp32 sum, then cast to bf16 grads.
    dshift_c = tl.sum(dy.to(tl.float32), axis=1)
    dscale_c = tl.sum((dy * xhat).to(tl.float32), axis=1)

    tl.atomic_add(dshift_ptr + pid_b * C + offs_c, dshift_c, mask=mask_c)
    tl.atomic_add(dscale_ptr + pid_b * C + offs_c, dscale_c, mask=mask_c)


@triton.jit
def _film_bwd_dscale_reduce_kernel(
    xhat_ptr,
    dy_ptr,
    dscale_ptr,
    dshift_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    block_hw: tl.constexpr,
):
    pid_bc = tl.program_id(axis=0)  # [B*C]

    offs_hw = tl.arange(0, block_hw)
    acc_dscale = tl.zeros((), dtype=tl.float32)
    acc_dshift = tl.zeros((), dtype=tl.float32)

    base = pid_bc * HW
    for off in tl.static_range(0, HW, block_hw):
        idx = base + off + offs_hw
        mask = (off + offs_hw) < HW
        xhat = tl.load(xhat_ptr + idx, mask=mask, other=0.0).to(tl.bfloat16)
        dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.bfloat16)
        acc_dshift += tl.sum(dy.to(tl.float32), axis=0)
        acc_dscale += tl.sum((dy * xhat).to(tl.float32), axis=0)

    dshift = acc_dshift
    dscale = acc_dscale
    tl.store(dshift_ptr + pid_bc, dshift)
    tl.store(dscale_ptr + pid_bc, dscale)


def _validate_inputs(xhat: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor):
    if xhat.ndim != 4:
        raise ValueError(f"xhat must be NCHW, got shape={tuple(xhat.shape)}")
    if xhat.device.type != "cuda":
        raise ValueError("xhat must be on CUDA")
    if xhat.dtype != torch.bfloat16:
        raise ValueError(f"xhat must be bf16 for this microbench, got dtype={xhat.dtype}")
    B, C, _, _ = xhat.shape
    if scale.shape != (B, C) or shift.shape != (B, C):
        raise ValueError(f"scale/shift must be (B, C)={(B, C)}, got scale={tuple(scale.shape)} shift={tuple(shift.shape)}")


class _FiLMOnly(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        xhat: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        block_hw: int,
        block_c: int,
        num_warps: int,
        use_atomic: bool,
    ) -> torch.Tensor:
        _validate_inputs(xhat, scale, shift)
        xhat = xhat.contiguous()
        scale = scale.contiguous()
        shift = shift.contiguous()

        B, C, H, W = xhat.shape
        HW = H * W
        xhat_flat = xhat.reshape(-1)
        y_flat = torch.empty_like(xhat_flat)

        grid = (B, triton.cdiv(HW, block_hw), triton.cdiv(C, block_c))
        _film_fwd_kernel[grid](
            xhat_ptr=xhat_flat,
            scale_ptr=scale.reshape(-1),
            shift_ptr=shift.reshape(-1),
            y_ptr=y_flat,
            C=int(C),
            HW=int(HW),
            block_hw=int(block_hw),
            block_c=int(block_c),
            num_warps=int(num_warps),
            num_stages=2,
        )

        ctx.save_for_backward(xhat, scale)
        ctx.block_hw = int(block_hw)
        ctx.block_c = int(block_c)
        ctx.num_warps = int(num_warps)
        ctx.use_atomic = bool(use_atomic)
        return y_flat.reshape(B, C, H, W)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        (xhat, scale) = ctx.saved_tensors
        if dy.device != xhat.device:
            raise ValueError("dy device mismatch")
        if dy.ndim != 4:
            raise ValueError(f"dy must be NCHW, got shape={tuple(dy.shape)}")
        dy = dy.contiguous()
        if dy.dtype != torch.bfloat16:
            dy = dy.to(torch.bfloat16)

        B, C, H, W = xhat.shape
        HW = H * W

        xhat_flat = xhat.reshape(-1)
        dy_flat = dy.reshape(-1)
        dxhat_flat = torch.empty_like(xhat_flat)

        grid_elem = (B, triton.cdiv(HW, ctx.block_hw), triton.cdiv(C, ctx.block_c))
        _film_bwd_dx_kernel[grid_elem](
            dy_ptr=dy_flat,
            scale_ptr=scale.reshape(-1),
            dxhat_ptr=dxhat_flat,
            C=int(C),
            HW=int(HW),
            block_hw=int(ctx.block_hw),
            block_c=int(ctx.block_c),
            num_warps=int(ctx.num_warps),
            num_stages=2,
        )

        if ctx.use_atomic:
            dscale_f32 = torch.zeros((B * C,), device=xhat.device, dtype=torch.float32)
            dshift_f32 = torch.zeros((B * C,), device=xhat.device, dtype=torch.float32)
            _film_bwd_dscale_atomic_kernel[grid_elem](
                xhat_ptr=xhat_flat,
                dy_ptr=dy_flat,
                dscale_ptr=dscale_f32,
                dshift_ptr=dshift_f32,
                C=int(C),
                HW=int(HW),
                block_hw=int(ctx.block_hw),
                block_c=int(ctx.block_c),
                num_warps=int(ctx.num_warps),
                num_stages=2,
            )
        else:
            # One program per (B,C) does a deterministic-ish loop over HW.
            dscale_f32 = torch.empty((B * C,), device=xhat.device, dtype=torch.float32)
            dshift_f32 = torch.empty((B * C,), device=xhat.device, dtype=torch.float32)
            _film_bwd_dscale_reduce_kernel[(B * C,)](
                xhat_ptr=xhat_flat,
                dy_ptr=dy_flat,
                dscale_ptr=dscale_f32,
                dshift_ptr=dshift_f32,
                C=int(C),
                HW=int(HW),
                block_hw=1024,
                num_warps=8,
                num_stages=1,
            )

        dxhat = dxhat_flat.reshape(B, C, H, W)
        dscale = dscale_f32.to(dtype=scale.dtype).reshape(B, C)
        dshift = dshift_f32.to(dtype=scale.dtype).reshape(B, C)
        return (dxhat, dscale, dshift, None, None, None, None)


def film_only(
    xhat: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    block_hw: int = 256,
    block_c: int = 32,
    num_warps: int = 4,
    use_atomic: bool = True,
) -> torch.Tensor:
    """
    FiLM-only operator for debugging GN+FiLM:
      y = xhat * (1 + scale) + shift

    `xhat` is expected to be the output of PyTorch group_norm (bf16).
    """
    return _FiLMOnly.apply(xhat, scale, shift, int(block_hw), int(block_c), int(num_warps), bool(use_atomic))


def film_only_ref(xhat: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    y = xhat * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
    return y
