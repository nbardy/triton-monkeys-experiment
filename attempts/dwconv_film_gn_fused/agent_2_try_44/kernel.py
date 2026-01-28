from __future__ import annotations

import torch

import triton
import triton.language as tl


@triton.jit
def _film_apply_kernel(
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
    pid_hw = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(C / block_c)]

    offs_hw = pid_hw * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < C
    c = offs_c

    scale = tl.load(scale_ptr + pid_b * C + c, mask=mask_c, other=0.0).to(tl.float32)
    # Match PyTorch dtype boundary: (1 + scale) is bf16 when scale is bf16.
    gamma = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    shift = tl.load(shift_ptr + pid_b * C + c, mask=mask_c, other=0.0).to(tl.float32)

    x_base = pid_b * C * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x_hat = tl.load(xhat_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    y = x_hat * gamma[:, None] + shift[:, None]
    tl.store(y_ptr + x_base, y.to(tl.bfloat16), mask=mask_c[:, None] & mask_hw[None, :])


@triton.jit
def _film_bwd_kernel(
    xhat_ptr,
    dy_ptr,
    scale_ptr,
    dxhat_ptr,
    dscale_ptr,
    dshift_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_b = tl.program_id(axis=0)  # [B]
    pid_hw = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(C / block_c)]

    offs_hw = pid_hw * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < C
    c = offs_c

    scale = tl.load(scale_ptr + pid_b * C + c, mask=mask_c, other=0.0).to(tl.float32)
    # Match PyTorch dtype boundary: (1 + scale) is bf16 when scale is bf16.
    gamma = (1.0 + scale).to(tl.bfloat16).to(tl.float32)

    x_base = pid_b * C * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x_hat = tl.load(xhat_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    dx_hat = dy * gamma[:, None]
    tl.store(dxhat_ptr + x_base, dx_hat.to(tl.bfloat16), mask=mask_c[:, None] & mask_hw[None, :])

    dshift_c = tl.sum(dy, axis=1)
    # Match the fused kernel convention: FiLM sees bf16 GN output, so dscale uses bf16 x_hat.
    x_hat_film = x_hat.to(tl.bfloat16).to(tl.float32)
    dscale_c = tl.sum(dy * x_hat_film, axis=1)

    tl.atomic_add(dshift_ptr + pid_b * C + c, dshift_c, mask=mask_c)
    tl.atomic_add(dscale_ptr + pid_b * C + c, dscale_c, mask=mask_c)


def _validate_inputs_xhat(x_hat: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor):
    if x_hat.ndim != 4:
        raise ValueError(f"x_hat must be NCHW, got shape={tuple(x_hat.shape)}")
    if x_hat.device.type != "cuda":
        raise ValueError("x_hat must be on CUDA")
    if x_hat.dtype != torch.bfloat16:
        raise ValueError(f"x_hat must be bf16, got dtype={x_hat.dtype}")

    B, C, _, _ = x_hat.shape
    if scale.shape != (B, C) or shift.shape != (B, C):
        raise ValueError(f"scale/shift must be (B, C)={(B, C)}, got scale={tuple(scale.shape)} shift={tuple(shift.shape)}")
    if scale.device != x_hat.device or shift.device != x_hat.device:
        raise ValueError("scale/shift device mismatch")
    if scale.dtype != x_hat.dtype or shift.dtype != x_hat.dtype:
        raise ValueError("scale/shift dtype mismatch (expected bf16)")


class _FiLMFromXHat(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x_hat: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        block_hw: int,
        block_c: int,
        num_warps: int,
    ) -> torch.Tensor:
        _validate_inputs_xhat(x_hat, scale, shift)

        x_hat = x_hat.contiguous()
        scale = scale.contiguous()
        shift = shift.contiguous()

        B, C, H, W = x_hat.shape
        HW = H * W

        xhat_flat = x_hat.reshape(-1)
        y_flat = torch.empty_like(xhat_flat)
        grid = (B, triton.cdiv(HW, block_hw), triton.cdiv(C, block_c))
        _film_apply_kernel[grid](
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

        ctx.save_for_backward(x_hat, scale)
        ctx.block_hw = int(block_hw)
        ctx.block_c = int(block_c)
        ctx.num_warps = int(num_warps)
        return y_flat.reshape(B, C, H, W)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        (x_hat, scale) = ctx.saved_tensors

        if dy.ndim != 4:
            raise ValueError(f"dy must be NCHW, got shape={tuple(dy.shape)}")
        if dy.device != x_hat.device:
            raise ValueError("dy device mismatch")
        dy = dy.contiguous()
        if dy.dtype != torch.bfloat16:
            dy = dy.to(torch.bfloat16)

        B, C, H, W = x_hat.shape
        HW = H * W

        xhat_flat = x_hat.reshape(-1)
        dy_flat = dy.reshape(-1)

        dxhat_flat = torch.empty_like(xhat_flat)
        dscale_f32 = torch.zeros((B * C,), device=x_hat.device, dtype=torch.float32)
        dshift_f32 = torch.zeros((B * C,), device=x_hat.device, dtype=torch.float32)

        grid = (B, triton.cdiv(HW, ctx.block_hw), triton.cdiv(C, ctx.block_c))
        _film_bwd_kernel[grid](
            xhat_ptr=xhat_flat,
            dy_ptr=dy_flat,
            scale_ptr=scale.reshape(-1),
            dxhat_ptr=dxhat_flat,
            dscale_ptr=dscale_f32,
            dshift_ptr=dshift_f32,
            C=int(C),
            HW=int(HW),
            block_hw=int(ctx.block_hw),
            block_c=int(ctx.block_c),
            num_warps=int(ctx.num_warps),
            num_stages=2,
        )

        dx_hat = dxhat_flat.reshape(B, C, H, W)
        dscale = dscale_f32.to(dtype=scale.dtype).reshape(B, C)
        dshift = dshift_f32.to(dtype=scale.dtype).reshape(B, C)

        return dx_hat, dscale, dshift, None, None, None


def film_from_xhat(
    x_hat: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    block_hw: int = 256,
    block_c: int = 32,
    num_warps: int = 8,
) -> torch.Tensor:
    return _FiLMFromXHat.apply(x_hat, scale, shift, int(block_hw), int(block_c), int(num_warps))


def film_ref_from_xhat(x_hat: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return x_hat * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
