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
    var = (s2 - s * mean) / group_len
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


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
    one = tl.full((block_c,), 1, tl.bfloat16)
    gamma_bf16 = one + scale_bf16

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)

    y_gn_bf16 = ((x - mean) * rstd).to(tl.bfloat16)
    y = y_gn_bf16 * gamma_bf16[:, None] + shift_bf16[:, None]

    tl.store(y_ptr + x_base, y, mask=mask_c[:, None] & mask_hw[None, :])


@triton.jit
def _groupnorm_film_bwd_partials_kernel(
    x_ptr,
    dy_ptr,
    mean_ptr,
    rstd_ptr,
    scale_ptr,
    sum1_partial_ptr,
    sum2_partial_ptr,
    dscale_partial_ptr,
    dshift_partial_ptr,
    C: tl.constexpr,
    HW: tl.constexpr,
    G: tl.constexpr,
    group_channels: tl.constexpr,
    group_len: tl.constexpr,
    P: tl.constexpr,
    CB: tl.constexpr,
    block_hw: tl.constexpr,
    block_c: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]
    pid_p = tl.program_id(axis=1)  # [P]
    pid_cb = tl.program_id(axis=2)  # [CB]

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
    one = tl.full((block_c,), 1, tl.bfloat16)
    gamma_bf16 = one + scale_bf16

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)
    dy_bf16 = tl.load(dy_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)
    dy_f32 = dy_bf16.to(tl.float32)

    x_hat = (x - mean) * rstd
    x_hat_bf16 = x_hat.to(tl.bfloat16)
    dx_hat_f32 = (dy_bf16 * gamma_bf16[:, None]).to(tl.float32)

    dshift_c = tl.sum(dy_f32, axis=1)
    dscale_c = tl.sum((dy_bf16 * x_hat_bf16).to(tl.float32), axis=1)

    s1_c = tl.sum(dx_hat_f32, axis=1)
    s2_c = tl.sum(dx_hat_f32 * x_hat, axis=1)
    s1 = tl.sum(s1_c, axis=0)
    s2 = tl.sum(s2_c, axis=0)

    pid_partial = (pid_bg * P + pid_p) * CB + pid_cb
    tl.store(sum1_partial_ptr + pid_partial, s1)
    tl.store(sum2_partial_ptr + pid_partial, s2)

    bc = b * C + c
    out_offs = bc * P + pid_p
    tl.store(dshift_partial_ptr + out_offs, dshift_c, mask=mask_c)
    tl.store(dscale_partial_ptr + out_offs, dscale_c, mask=mask_c)


@triton.jit
def _groupnorm_film_bwd_reduce_group_sums_kernel(
    sum1_partial_ptr,
    sum2_partial_ptr,
    sum1_ptr,
    sum2_ptr,
    P: tl.constexpr,
    CB: tl.constexpr,
    block: tl.constexpr,
):
    pid_bg = tl.program_id(axis=0)  # [B*G]
    base = pid_bg * P * CB
    offs = tl.arange(0, block)

    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    for off in tl.static_range(0, P * CB, block):
        idx = base + off + offs
        mask = (off + offs) < (P * CB)
        v1 = tl.load(sum1_partial_ptr + idx, mask=mask, other=0.0)
        v2 = tl.load(sum2_partial_ptr + idx, mask=mask, other=0.0)
        s1 += tl.sum(v1, axis=0)
        s2 += tl.sum(v2, axis=0)

    tl.store(sum1_ptr + pid_bg, s1)
    tl.store(sum2_ptr + pid_bg, s2)


@triton.jit
def _groupnorm_film_bwd_reduce_dscale_dshift_kernel(
    dscale_partial_ptr,
    dshift_partial_ptr,
    dscale_ptr,
    dshift_ptr,
    P: tl.constexpr,
    block_p: tl.constexpr,
):
    pid_bc = tl.program_id(axis=0)  # [B*C]
    base = pid_bc * P
    offs = tl.arange(0, block_p)

    dscale = tl.zeros((), dtype=tl.float32)
    dshift = tl.zeros((), dtype=tl.float32)
    for off in tl.static_range(0, P, block_p):
        idx = base + off + offs
        mask = (off + offs) < P
        v_scale = tl.load(dscale_partial_ptr + idx, mask=mask, other=0.0)
        v_shift = tl.load(dshift_partial_ptr + idx, mask=mask, other=0.0)
        dscale += tl.sum(v_scale, axis=0)
        dshift += tl.sum(v_shift, axis=0)

    tl.store(dscale_ptr + pid_bc, dscale)
    tl.store(dshift_ptr + pid_bc, dshift)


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
    one = tl.full((block_c,), 1, tl.bfloat16)
    gamma_bf16 = one + scale_bf16

    sum1 = tl.load(sum1_ptr + pid_bg).to(tl.float32)
    sum2 = tl.load(sum2_ptr + pid_bg).to(tl.float32)
    inv_group_len = 1.0 / group_len

    x_base = pid_bg * group_channels * HW + offs_c[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.float32)
    dy_bf16 = tl.load(dy_ptr + x_base, mask=mask_c[:, None] & mask_hw[None, :], other=0.0).to(tl.bfloat16)

    x_hat = (x - mean) * rstd
    dx_hat_f32 = (dy_bf16 * gamma_bf16[:, None]).to(tl.float32)
    dx = (dx_hat_f32 - sum1 * inv_group_len - x_hat * (sum2 * inv_group_len)) * rstd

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


def groupnorm_film_fwd(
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

    return y_flat.reshape(B, C, H, W)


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
        if group_channels <= 0:
            raise ValueError("invalid group_channels")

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
        ctx.eps = float(eps)
        ctx.stats_block = int(stats_block)
        ctx.apply_block_hw = int(apply_block_hw)
        ctx.apply_block_c = int(apply_block_c)
        ctx.num_warps_stats = int(num_warps_stats)
        ctx.num_warps_apply = int(num_warps_apply)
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

        block_hw = int(ctx.apply_block_hw)
        block_c = int(ctx.apply_block_c)
        P = triton.cdiv(HW, block_hw)
        CB = triton.cdiv(group_channels, block_c)

        x_flat = x.reshape(-1)
        dy_flat = dy.contiguous().reshape(-1)

        dx_flat = torch.empty_like(x_flat)
        sum1_partial = torch.empty((B * num_groups * P * CB,), device=x.device, dtype=torch.float32)
        sum2_partial = torch.empty((B * num_groups * P * CB,), device=x.device, dtype=torch.float32)
        dscale_partial = torch.empty((B * C * P,), device=x.device, dtype=torch.float32)
        dshift_partial = torch.empty((B * C * P,), device=x.device, dtype=torch.float32)

        grid = (B * num_groups, P, CB)
        _groupnorm_film_bwd_partials_kernel[grid](
            x_ptr=x_flat,
            dy_ptr=dy_flat,
            mean_ptr=mean,
            rstd_ptr=rstd,
            scale_ptr=scale.reshape(-1),
            sum1_partial_ptr=sum1_partial,
            sum2_partial_ptr=sum2_partial,
            dscale_partial_ptr=dscale_partial,
            dshift_partial_ptr=dshift_partial,
            C=int(C),
            HW=int(HW),
            G=int(num_groups),
            group_channels=int(group_channels),
            group_len=int(group_len),
            P=int(P),
            CB=int(CB),
            block_hw=block_hw,
            block_c=block_c,
            num_warps=int(ctx.num_warps_bwd),
            num_stages=2,
        )

        sum1 = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)
        sum2 = torch.empty((B * num_groups,), device=x.device, dtype=torch.float32)
        _groupnorm_film_bwd_reduce_group_sums_kernel[(B * num_groups,)](
            sum1_partial_ptr=sum1_partial,
            sum2_partial_ptr=sum2_partial,
            sum1_ptr=sum1,
            sum2_ptr=sum2,
            P=int(P),
            CB=int(CB),
            block=128,
            num_warps=4,
            num_stages=1,
        )

        dscale_f32 = torch.empty((B * C,), device=x.device, dtype=torch.float32)
        dshift_f32 = torch.empty((B * C,), device=x.device, dtype=torch.float32)
        _groupnorm_film_bwd_reduce_dscale_dshift_kernel[(B * C,)](
            dscale_partial_ptr=dscale_partial,
            dshift_partial_ptr=dshift_partial,
            dscale_ptr=dscale_f32,
            dshift_ptr=dshift_f32,
            P=int(P),
            block_p=64,
            num_warps=4,
            num_stages=1,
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
            block_hw=block_hw,
            block_c=block_c,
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
    y = y * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
    return y
