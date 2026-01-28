from __future__ import annotations

from typing import Tuple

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

    y = (x - mean) * rstd
    y = y * (1.0 + scale[:, None]) + shift[:, None]
    y = y.to(tl.bfloat16)

    tl.store(y_ptr + x_base, y, mask=mask_c[:, None] & mask_hw[None, :])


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
    if x.ndim != 4:
        raise ValueError(f"x must be NCHW, got shape={tuple(x.shape)}")
    if x.device.type != "cuda":
        raise ValueError("x must be on CUDA")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must be bf16 for this microbench, got dtype={x.dtype}")

    B, C, H, W = x.shape
    if scale.shape != (B, C) or shift.shape != (B, C):
        raise ValueError(f"scale/shift must be (B, C)={(B, C)}, got scale={tuple(scale.shape)} shift={tuple(shift.shape)}")
    if C % num_groups != 0:
        raise ValueError(f"C must be divisible by num_groups, got C={C} num_groups={num_groups}")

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

    grid_stats = (B * num_groups,)
    _groupnorm_stats_kernel[grid_stats](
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
