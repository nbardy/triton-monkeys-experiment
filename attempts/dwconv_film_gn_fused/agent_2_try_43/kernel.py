from __future__ import annotations

import torch

import triton
import triton.language as tl


@triton.jit
def _groupnorm_stats_partials_kernel(
    x_ptr,
    partial_sum_ptr,
    partial_sumsq_ptr,
    group_len: tl.constexpr,
    P: tl.constexpr,
    block: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]
    pid_p = tl.program_id(axis=1)  # [P]

    off = pid_p * block
    offs = off + tl.arange(0, block)
    mask = offs < group_len

    x = tl.load(x_ptr + pid_bg * group_len + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sum(x, axis=0)
    ss = tl.sum(x * x, axis=0)

    tl.store(partial_sum_ptr + pid_bg * P + pid_p, s)
    tl.store(partial_sumsq_ptr + pid_bg * P + pid_p, ss)


@triton.jit
def _groupnorm_stats_reduce_kernel(
    partial_sum_ptr,
    partial_sumsq_ptr,
    mean_ptr,
    rstd_ptr,
    group_len: tl.constexpr,
    P: tl.constexpr,
    eps: tl.constexpr,
    block_p: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]

    offs_p = tl.arange(0, block_p)
    mask_p = offs_p < P

    ps = tl.load(partial_sum_ptr + pid_bg * P + offs_p, mask=mask_p, other=0.0).to(tl.float32)
    pss = tl.load(partial_sumsq_ptr + pid_bg * P + offs_p, mask=mask_p, other=0.0).to(tl.float32)
    s = tl.sum(ps, axis=0)
    ss = tl.sum(pss, axis=0)

    mean = s / group_len
    var = ss / group_len - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)

    tl.store(mean_ptr + pid_bg, mean)
    tl.store(rstd_ptr + pid_bg, rstd)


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

    scale = tl.load(scale_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.float32)

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    # Match PyTorch dtype boundaries: group_norm returns bf16, then FiLM applies bf16 ops.
    x_hat = (x - mean) * rstd
    x_hat = x_hat.to(tl.bfloat16).to(tl.float32)
    y = x_hat * (1.0 + scale[:, None]) + shift[:, None]
    y = y.to(tl.bfloat16)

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

    scale = tl.load(scale_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.float32)
    gamma = 1.0 + scale

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    x_hat = (x - mean) * rstd
    dx_hat = dy * gamma[:, None]

    # Per-channel partials over HW
    dshift_c = tl.sum(dy, axis=1)
    # Match PyTorch: FiLM dscale sees bf16-quantized group_norm output.
    x_hat_film = x_hat.to(tl.bfloat16).to(tl.float32)
    dscale_c = tl.sum(dy * x_hat_film, axis=1)
    s1_c = tl.sum(dx_hat, axis=1)
    s2_c = tl.sum(dx_hat * x_hat, axis=1)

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

    scale = tl.load(scale_ptr + b * C + c, mask=mask_c, other=0.0).to(tl.float32)
    gamma = 1.0 + scale

    sum1 = tl.load(sum1_ptr + pid_bg).to(tl.float32)
    sum2 = tl.load(sum2_ptr + pid_bg).to(tl.float32)
    inv_group_len = 1.0 / group_len

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    x_hat = (x - mean) * rstd
    dx_hat = dy * gamma[:, None]
    dx = (dx_hat - sum1 * inv_group_len - x_hat * (sum2 * inv_group_len)) * rstd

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
    if C % num_groups != 0:
        raise ValueError(f"C must be divisible by num_groups, got C={C} num_groups={num_groups}")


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
        bwd_block_hw: int,
        bwd_block_c: int,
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
        if group_channels <= 0:
            raise ValueError("invalid group_channels")

        x_flat = x.reshape(-1)
        y_flat = torch.empty_like(x_flat)

        mean = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)

        num_partials = triton.cdiv(group_len, stats_block)
        block_p = triton.next_power_of_2(num_partials)
        if block_p > 1024:
            raise ValueError(f"stats reduction too wide: num_partials={num_partials} block_p={block_p} (increase stats_block)")

        partial_sum = torch.empty((B * num_groups, num_partials), device=x.device, dtype=torch.float32)
        partial_sumsq = torch.empty((B * num_groups, num_partials), device=x.device, dtype=torch.float32)

        _groupnorm_stats_partials_kernel[(B * num_groups, num_partials)](
            x_ptr=x_flat,
            partial_sum_ptr=partial_sum,
            partial_sumsq_ptr=partial_sumsq,
            group_len=int(group_len),
            P=int(num_partials),
            block=int(stats_block),
            num_warps=int(num_warps_stats),
            num_stages=1,
        )
        _groupnorm_stats_reduce_kernel[(B * num_groups,)](
            partial_sum_ptr=partial_sum,
            partial_sumsq_ptr=partial_sumsq,
            mean_ptr=mean,
            rstd_ptr=rstd,
            group_len=int(group_len),
            P=int(num_partials),
            eps=float(eps),
            block_p=int(block_p),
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
        ctx.bwd_block_hw = int(bwd_block_hw)
        ctx.bwd_block_c = int(bwd_block_c)
        ctx.num_warps_bwd = int(num_warps_bwd)
        return y_flat.reshape(B, C, H, W)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x, scale, mean, rstd = ctx.saved_tensors

        if dy.device != x.device:
            raise ValueError("dy device mismatch")
        if dy.ndim != 4:
            raise ValueError(f"dy must be NCHW, got shape={tuple(dy.shape)}")
        dy = dy.contiguous()
        if dy.dtype != torch.bfloat16:
            dy = dy.to(torch.bfloat16)

        num_groups = int(ctx.num_groups)
        B, C, H, W = x.shape
        HW = H * W
        group_channels = C // num_groups
        group_len = group_channels * HW

        x_flat = x.reshape(-1)
        dy_flat = dy.reshape(-1)

        dx_flat = torch.empty_like(x_flat)
        sum1 = torch.zeros((B * num_groups,), device=x.device, dtype=torch.float32)
        sum2 = torch.zeros((B * num_groups,), device=x.device, dtype=torch.float32)
        dscale_f32 = torch.zeros((B * C,), device=x.device, dtype=torch.float32)
        dshift_f32 = torch.zeros((B * C,), device=x.device, dtype=torch.float32)

        grid_bwd = (
            B * num_groups,
            triton.cdiv(HW, ctx.bwd_block_hw),
            triton.cdiv(group_channels, ctx.bwd_block_c),
        )
        _groupnorm_film_bwd_reduce_kernel[grid_bwd](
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
            block_hw=int(ctx.bwd_block_hw),
            block_c=int(ctx.bwd_block_c),
            num_warps=int(ctx.num_warps_bwd),
            num_stages=2,
        )

        _groupnorm_film_bwd_dx_kernel[grid_bwd](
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
            block_hw=int(ctx.bwd_block_hw),
            block_c=int(ctx.bwd_block_c),
            num_warps=int(ctx.num_warps_bwd),
            num_stages=2,
        )

        dx = dx_flat.reshape(B, C, H, W)
        dscale = dscale_f32.to(dtype=scale.dtype).reshape(B, C)
        dshift = dshift_f32.to(dtype=scale.dtype).reshape(B, C)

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
    bwd_block_hw: int = 256,
    bwd_block_c: int = 32,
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
        int(bwd_block_hw),
        int(bwd_block_c),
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
    y = y * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
    return y
