from __future__ import annotations

import torch

import triton
import triton.language as tl


@triton.jit
def _groupnorm_stats_kernel(
    x_ptr,
    mean_ptr,
    rstd_ptr,
    group_len: tl.constexpr,
    eps: tl.constexpr,
    block: tl.constexpr,
):
    pid = tl.program_id(axis=0)  # [B*G]
    base = pid * group_len

    acc = tl.zeros((block,), dtype=tl.float32)
    acc2 = tl.zeros((block,), dtype=tl.float32)

    for off in tl.static_range(0, group_len, block):
        idx = base + off + tl.arange(0, block)
        mask = (off + tl.arange(0, block)) < group_len
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += x
        acc2 += x * x

    s = tl.sum(acc, axis=0)
    s2 = tl.sum(acc2, axis=0)
    mean = s / group_len
    var = s2 / group_len - mean * mean
    rstd = tl.rsqrt(var + eps)

    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _groupnorm_apply_xhat_kernel(
    x_ptr,
    mean_ptr,
    rstd_ptr,
    xhat_ptr,
    HW: tl.constexpr,
    group_channels: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]
    pid_p = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(group_channels / block_c)]

    offs_hw = pid_p * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < group_channels

    mean = tl.load(mean_ptr + pid_bg).to(tl.float32)
    rstd = tl.load(rstd_ptr + pid_bg).to(tl.float32)

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    xhat = ((x - mean) * rstd).to(tl.bfloat16)
    tl.store(xhat_ptr + x_base, xhat, mask=mask_c[:, None] & mask_hw[None, :])


@triton.jit
def _groupnorm_film_apply_kernel(
    x_ptr,
    mean_ptr,
    rstd_ptr,
    scale_ptr,
    shift_ptr,
    y_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    G: tl.constexpr,
    group_channels: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]
    pid_p = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(group_channels / block_c)]

    b = pid_bg // G
    g = pid_bg - b * G
    c0 = g * group_channels

    offs_hw = pid_p * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < group_channels
    c = c0 + offs_c

    mean = tl.load(mean_ptr + pid_bg).to(tl.float32)
    rstd = tl.load(rstd_ptr + pid_bg).to(tl.float32)

    scale_bf16 = tl.load(scale_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.bfloat16)
    shift_bf16 = tl.load(shift_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.bfloat16)
    one = tl.full((block_c,), 1.0, tl.bfloat16)
    gamma_bf16 = one + scale_bf16

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    xhat_bf16 = ((x - mean) * rstd).to(tl.bfloat16)
    y = xhat_bf16 * gamma_bf16[:, None] + shift_bf16[:, None]

    tl.store(y_ptr + x_base, y, mask=mask_c[:, None] & mask_hw[None, :])


@triton.jit
def _groupnorm_film_bwd_reduce_kernel(
    x_ptr,
    dy_ptr,
    mean_ptr,
    rstd_ptr,
    scale_ptr,
    sum1_ptr,
    sum2_ptr,
    dscale_ptr,
    dshift_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    G: tl.constexpr,
    group_channels: tl.constexpr,
    group_len: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]
    pid_p = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(group_channels / block_c)]

    b = pid_bg // G
    g = pid_bg - b * G
    c0 = g * group_channels

    offs_hw = pid_p * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < group_channels
    c = c0 + offs_c

    mean = tl.load(mean_ptr + pid_bg).to(tl.float32)
    rstd = tl.load(rstd_ptr + pid_bg).to(tl.float32)

    scale_bf16 = tl.load(scale_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.bfloat16)
    one = tl.full((block_c,), 1.0, tl.bfloat16)
    gamma_bf16 = one + scale_bf16

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)
    dy_bf16 = tl.load(dy_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)
    dy_f32 = dy_bf16.to(tl.float32)

    xhat_f32 = (x - mean) * rstd
    xhat_bf16 = xhat_f32.to(tl.bfloat16)
    dxhat_f32 = (dy_bf16 * gamma_bf16[:, None]).to(tl.float32)

    # Per-channel partials over HW
    dshift_c = tl.sum(dy_f32, axis=1)
    dscale_c = tl.sum((dy_bf16 * xhat_bf16).to(tl.float32), axis=1)
    s1_c = tl.sum(dxhat_f32, axis=1)
    s2_c = tl.sum(dxhat_f32 * xhat_f32, axis=1)

    # Per-group partials over channels
    s1 = tl.sum(s1_c, axis=0)
    s2 = tl.sum(s2_c, axis=0)

    tl.atomic_add(sum1_ptr + pid_bg, s1)
    tl.atomic_add(sum2_ptr + pid_bg, s2)
    tl.atomic_add(dshift_ptr + b * C + c, dshift_c, mask=mask_c)
    tl.atomic_add(dscale_ptr + b * C + c, dscale_c, mask=mask_c)


@triton.jit
def _groupnorm_film_bwd_dx_kernel(
    x_ptr,
    dy_ptr,
    mean_ptr,
    rstd_ptr,
    scale_ptr,
    sum1_ptr,
    sum2_ptr,
    dx_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    G: tl.constexpr,
    group_channels: tl.constexpr,
    group_len: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]
    pid_p = tl.program_id(axis=1)  # [ceil(HW / block_hw)]
    pid_cb = tl.program_id(axis=2)  # [ceil(group_channels / block_c)]

    b = pid_bg // G
    g = pid_bg - b * G
    c0 = g * group_channels

    offs_hw = pid_p * block_hw + tl.arange(0, block_hw)
    mask_hw = offs_hw < HW

    offs_c = pid_cb * block_c + tl.arange(0, block_c)
    mask_c = offs_c < group_channels
    c = c0 + offs_c

    mean = tl.load(mean_ptr + pid_bg).to(tl.float32)
    rstd = tl.load(rstd_ptr + pid_bg).to(tl.float32)

    scale_bf16 = tl.load(scale_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.bfloat16)
    one = tl.full((block_c,), 1.0, tl.bfloat16)
    gamma_bf16 = one + scale_bf16

    sum1 = tl.load(sum1_ptr + pid_bg).to(tl.float32)
    sum2 = tl.load(sum2_ptr + pid_bg).to(tl.float32)
    inv_group_len = 1.0 / group_len

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)
    dy_bf16 = tl.load(dy_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)

    xhat_f32 = (x - mean) * rstd
    dxhat_f32 = (dy_bf16 * gamma_bf16[:, None]).to(tl.float32)
    dx = (dxhat_f32 - sum1 * inv_group_len - xhat_f32 * (sum2 * inv_group_len)) * rstd

    tl.store(dx_ptr + x_base, dx.to(tl.bfloat16), mask=mask_c[:, None] & mask_hw[None, :])


def _validate_inputs(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, *, num_groups: int):
    if x.ndim != 4:
        raise ValueError(f"x must be NCHW, got shape={tuple(x.shape)}")
    if x.device.type != "cuda":
        raise ValueError("x must be on CUDA")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must be bf16 for this microbench, got dtype={x.dtype}")

    B, C, _, _ = x.shape
    if scale.shape != (B, C) or shift.shape != (B, C):
        raise ValueError(f"scale/shift must be (B, C)={(B, C)}, got scale={tuple(scale.shape)} shift={tuple(shift.shape)}")
    if scale.device != x.device or shift.device != x.device:
        raise ValueError("scale/shift device mismatch")
    if C % num_groups != 0:
        raise ValueError(f"C must be divisible by num_groups, got C={C} num_groups={num_groups}")


def _validate_x(x: torch.Tensor, *, num_groups: int):
    if x.ndim != 4:
        raise ValueError(f"x must be NCHW, got shape={tuple(x.shape)}")
    if x.device.type != "cuda":
        raise ValueError("x must be on CUDA")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must be bf16 for this microbench, got dtype={x.dtype}")
    _, C, _, _ = x.shape
    if C % num_groups != 0:
        raise ValueError(f"C must be divisible by num_groups, got C={C} num_groups={num_groups}")


def groupnorm_xhat(
    x: torch.Tensor,
    *,
    num_groups: int = 32,
    eps: float = 1e-6,
    stats_block: int = 1024,
    apply_block_hw: int = 256,
    apply_block_c: int = 32,
    num_warps_stats: int = 8,
    num_warps_apply: int = 8,
) -> torch.Tensor:
    """
    Compute the *bf16* xhat that the fused GN+FiLM kernel uses at the GN→FiLM boundary.

    This is a diagnostic helper for attributing dscale mismatch:
      dscale = sum(dy * xhat)  (bf16 mul, fp32 sum)
    """
    _validate_x(x, num_groups=num_groups)

    B, C, H, W = x.shape
    HW = H * W
    group_channels = C // num_groups
    group_len = group_channels * HW

    x = x.contiguous()
    x_flat = x.reshape(-1)

    mean = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)
    rstd = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)

    _groupnorm_stats_kernel[(B * num_groups,)](
        x_ptr=x_flat,
        mean_ptr=mean,
        rstd_ptr=rstd,
        group_len=int(group_len),
        eps=float(eps),
        block=int(stats_block),
        num_warps=int(num_warps_stats),
        num_stages=1,
    )

    # Compute xhat per (B,G,group_channels,HW) and then reshape to (B,C,H,W).
    xhat_flat = torch.empty_like(x_flat)
    grid_apply = (B * num_groups, triton.cdiv(HW, apply_block_hw), triton.cdiv(group_channels, apply_block_c))
    _groupnorm_apply_xhat_kernel[grid_apply](
        x_ptr=x_flat,
        mean_ptr=mean,
        rstd_ptr=rstd,
        xhat_ptr=xhat_flat,
        HW=int(HW),
        group_channels=int(group_channels),
        block_hw=int(apply_block_hw),
        block_c=int(apply_block_c),
        num_warps=int(num_warps_apply),
        num_stages=2,
    )

    return xhat_flat.reshape(B, C, H, W)


class _GroupNormFiLM(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        num_groups: int,
        eps: float,
        stats_block: int,
        apply_block_hw: int,
        apply_block_c: int,
        num_warps_stats: int,
        num_warps_apply: int,
        num_warps_bwd: int,
    ) -> torch.Tensor:
        _validate_inputs(x, scale, shift, num_groups=num_groups)

        B, C, H, W = x.shape
        x = x.contiguous()
        scale = scale.contiguous()
        shift = shift.contiguous()

        HW = H * W
        group_channels = C // num_groups
        group_len = group_channels * HW

        x_flat = x.reshape(-1)
        y_flat = torch.empty_like(x_flat)

        mean = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)

        _groupnorm_stats_kernel[(B * num_groups,)](
            x_ptr=x_flat,
            mean_ptr=mean,
            rstd_ptr=rstd,
            group_len=int(group_len),
            eps=float(eps),
            block=int(stats_block),
            num_warps=int(num_warps_stats),
            num_stages=1,
        )

        grid_apply = (
            B * num_groups,
            triton.cdiv(HW, apply_block_hw),
            triton.cdiv(group_channels, apply_block_c),
        )
        _groupnorm_film_apply_kernel[grid_apply](
            x_ptr=x_flat,
            mean_ptr=mean,
            rstd_ptr=rstd,
            scale_ptr=scale.reshape(-1),
            shift_ptr=shift.reshape(-1),
            y_ptr=y_flat,
            C=int(C),
            HW=int(HW),
            G=int(num_groups),
            group_channels=int(group_channels),
            block_hw=int(apply_block_hw),
            block_c=int(apply_block_c),
            num_warps=int(num_warps_apply),
            num_stages=2,
        )

        ctx.save_for_backward(x, scale, mean, rstd)
        ctx.num_groups = int(num_groups)
        ctx.apply_block_hw = int(apply_block_hw)
        ctx.apply_block_c = int(apply_block_c)
        ctx.num_warps_bwd = int(num_warps_bwd)
        ctx.shift_dtype = shift.dtype
        return y_flat.reshape(B, C, H, W)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x, scale, mean, rstd = ctx.saved_tensors

        if dy.dtype != torch.bfloat16:
            raise ValueError(f"dy must be bf16, got dtype={dy.dtype}")
        if dy.device != x.device:
            raise ValueError("dy device mismatch")

        num_groups = int(ctx.num_groups)
        B, C, H, W = x.shape
        HW = H * W
        group_channels = C // num_groups
        group_len = group_channels * HW

        x_flat = x.reshape(-1)
        dy_flat = dy.contiguous().reshape(-1)

        dx_flat = torch.empty_like(x_flat)
        sum1 = torch.zeros((B * num_groups,), device=x.device, dtype=torch.float32)
        sum2 = torch.zeros((B * num_groups,), device=x.device, dtype=torch.float32)
        dscale_f32 = torch.zeros((B * C,), device=x.device, dtype=torch.float32)
        dshift_f32 = torch.zeros((B * C,), device=x.device, dtype=torch.float32)

        grid = (
            B * num_groups,
            triton.cdiv(HW, ctx.apply_block_hw),
            triton.cdiv(group_channels, ctx.apply_block_c),
        )
        _groupnorm_film_bwd_reduce_kernel[grid](
            x_ptr=x_flat,
            dy_ptr=dy_flat,
            mean_ptr=mean,
            rstd_ptr=rstd,
            scale_ptr=scale.reshape(-1),
            sum1_ptr=sum1,
            sum2_ptr=sum2,
            dscale_ptr=dscale_f32,
            dshift_ptr=dshift_f32,
            C=int(C),
            HW=int(HW),
            G=int(num_groups),
            group_channels=int(group_channels),
            group_len=int(group_len),
            block_hw=int(ctx.apply_block_hw),
            block_c=int(ctx.apply_block_c),
            num_warps=int(ctx.num_warps_bwd),
            num_stages=2,
        )

        _groupnorm_film_bwd_dx_kernel[grid](
            x_ptr=x_flat,
            dy_ptr=dy_flat,
            mean_ptr=mean,
            rstd_ptr=rstd,
            scale_ptr=scale.reshape(-1),
            sum1_ptr=sum1,
            sum2_ptr=sum2,
            dx_ptr=dx_flat,
            C=int(C),
            HW=int(HW),
            G=int(num_groups),
            group_channels=int(group_channels),
            group_len=int(group_len),
            block_hw=int(ctx.apply_block_hw),
            block_c=int(ctx.apply_block_c),
            num_warps=int(ctx.num_warps_bwd),
            num_stages=2,
        )

        dx = dx_flat.reshape(B, C, H, W)
        dscale = dscale_f32.to(dtype=scale.dtype).reshape(B, C)
        dshift = dshift_f32.to(dtype=ctx.shift_dtype).reshape(B, C)

        return (
            dx,
            dscale,
            dshift,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def groupnorm_film(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    num_groups: int = 32,
    eps: float = 1e-6,
    stats_block: int = 1024,
    apply_block_hw: int = 256,
    apply_block_c: int = 32,
    num_warps_stats: int = 8,
    num_warps_apply: int = 8,
    num_warps_bwd: int = 8,
) -> torch.Tensor:
    return _GroupNormFiLM.apply(
        x,
        scale,
        shift,
        int(num_groups),
        float(eps),
        int(stats_block),
        int(apply_block_hw),
        int(apply_block_c),
        int(num_warps_stats),
        int(num_warps_apply),
        int(num_warps_bwd),
    )


def groupnorm_film_ref(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    import torch.nn.functional as F

    y = F.group_norm(x, num_groups, eps=eps)
    return y * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
