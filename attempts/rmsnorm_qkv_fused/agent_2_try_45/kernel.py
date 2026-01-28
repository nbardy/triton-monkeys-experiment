from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_yin_fwd_kernel(
    x_ptr,
    g_ptr,
    y_in_ptr,
    inv_rms_ptr,
    m: tl.constexpr,
    k: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_yin_m: tl.constexpr,
    stride_yin_k: tl.constexpr,
    eps: tl.constexpr,
    save_inv_rms: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    sumsq = tl.zeros((block_m,), dtype=tl.float32)

    x_row = x_ptr + offs_m[:, None] * stride_xm
    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)
        x = tl.load(
            x_row + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        )
        x_f = x.to(tl.float32)
        sumsq += tl.sum(x_f * x_f, axis=1)

    inv_rms = tl.rsqrt(sumsq * (1.0 / k) + eps)
    if save_inv_rms:
        tl.store(inv_rms_ptr + offs_m, inv_rms, mask=offs_m < m)

    y_in_row = y_in_ptr + offs_m[:, None] * stride_yin_m
    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)
        x = tl.load(
            x_row + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)

        x_norm = (x.to(tl.float32) * inv_rms[:, None]).to(tl.bfloat16)
        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)
        y_in = x_norm * g[None, :]

        tl.store(
            y_in_row + offs_k[None, :] * stride_yin_k,
            y_in,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
        )


def _rmsnorm_yin_fwd(
    x_2d: torch.Tensor,
    gamma: torch.Tensor,
    *,
    eps: float,
    block_m: int = 64,
    block_k: int = 256,
    num_warps: int = 8,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x_2d.ndim != 2:
        raise ValueError(f"x_2d must be 2D, got shape={tuple(x_2d.shape)}")
    if gamma.ndim != 1:
        raise ValueError(f"gamma must be 1D, got shape={tuple(gamma.shape)}")
    if x_2d.device.type != "cuda":
        raise ValueError("This Triton kernel requires a CUDA device")
    if x_2d.dtype is not torch.bfloat16:
        raise ValueError(f"expected x_2d dtype=bf16, got {x_2d.dtype}")
    if gamma.dtype is not torch.bfloat16:
        raise ValueError(f"expected gamma dtype=bf16, got {gamma.dtype}")

    m, k = x_2d.shape
    if gamma.numel() != k:
        raise ValueError(f"gamma size mismatch: x K={k} vs gamma={gamma.numel()}")

    y_in = torch.empty((m, k), device=x_2d.device, dtype=x_2d.dtype)
    inv_rms = torch.empty((m,), device=x_2d.device, dtype=torch.float32)

    grid = (triton.cdiv(m, block_m),)
    _rmsnorm_yin_fwd_kernel[grid](
        x_ptr=x_2d,
        g_ptr=gamma,
        y_in_ptr=y_in,
        inv_rms_ptr=inv_rms,
        m=m,
        k=k,
        stride_xm=x_2d.stride(0),
        stride_xk=x_2d.stride(1),
        stride_yin_m=y_in.stride(0),
        stride_yin_k=y_in.stride(1),
        eps=float(eps),
        save_inv_rms=True,
        block_m=block_m,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y_in, inv_rms


@triton.jit
def _rmsnorm_dgamma_reduce_kernel(
    partial_ptr,
    dgamma_ptr,
    k: tl.constexpr,
    m_blocks: tl.constexpr,
    stride_pm: tl.constexpr,
    stride_pk: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_k = tl.program_id(axis=0)
    offs_k = pid_k * block_k + tl.arange(0, block_k)

    acc = tl.zeros((block_k,), dtype=tl.float32)
    for mb in tl.static_range(0, m_blocks):
        acc += tl.load(
            partial_ptr + mb * stride_pm + offs_k * stride_pk,
            mask=offs_k < k,
            other=0.0,
        ).to(tl.float32)

    tl.store(dgamma_ptr + offs_k, acc, mask=offs_k < k)


@triton.jit
def _rmsnorm_dx_dgamma_part_kernel(
    x_ptr,
    dy_ptr,
    g_ptr,
    inv_rms_ptr,
    dx_ptr,
    partial_ptr,
    m: tl.constexpr,
    k: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_dym: tl.constexpr,
    stride_dyk: tl.constexpr,
    stride_dxm: tl.constexpr,
    stride_dxk: tl.constexpr,
    stride_pm: tl.constexpr,
    stride_pk: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    offs_m = pid_m * block_m + tl.arange(0, block_m)

    inv = tl.load(inv_rms_ptr + offs_m, mask=offs_m < m, other=0.0).to(tl.float32)
    dinv = tl.zeros((block_m,), dtype=tl.float32)

    x_row = x_ptr + offs_m[:, None] * stride_xm
    dy_row = dy_ptr + offs_m[:, None] * stride_dym

    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)

        x = tl.load(
            x_row + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        dy = tl.load(
            dy_row + offs_k[None, :] * stride_dyk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)

        du = (dy * g[None, :]).to(tl.float32)
        dinv += tl.sum(du * x.to(tl.float32), axis=1)

        x_norm = (x.to(tl.float32) * inv[:, None]).to(tl.bfloat16)
        prod = (dy * x_norm).to(tl.float32)
        acc = tl.sum(prod, axis=0)
        tl.store(
            partial_ptr + pid_m * stride_pm + offs_k * stride_pk,
            acc,
            mask=offs_k < k,
        )

    inv3 = inv * inv * inv
    scale = dinv * inv3 * (1.0 / k)

    dx_row = dx_ptr + offs_m[:, None] * stride_dxm
    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)

        x = tl.load(
            x_row + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        dy = tl.load(
            dy_row + offs_k[None, :] * stride_dyk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)

        du = (dy * g[None, :]).to(tl.float32)
        # Match PyTorch bf16 grad accumulation: cast each path before summation.
        dx1 = (du * inv[:, None]).to(tl.bfloat16)
        dx2 = (-x.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        dx = dx1 + dx2

        tl.store(
            dx_row + offs_k[None, :] * stride_dxk,
            dx,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
        )


@triton.jit
def _rmsnorm_dx_dgamma_atomic_kernel(
    x_ptr,
    dy_ptr,
    g_ptr,
    inv_rms_ptr,
    dx_ptr,
    dgamma_ptr,
    m: tl.constexpr,
    k: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_dym: tl.constexpr,
    stride_dyk: tl.constexpr,
    stride_dxm: tl.constexpr,
    stride_dxk: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    offs_m = pid_m * block_m + tl.arange(0, block_m)

    inv = tl.load(inv_rms_ptr + offs_m, mask=offs_m < m, other=0.0).to(tl.float32)
    dinv = tl.zeros((block_m,), dtype=tl.float32)

    x_row = x_ptr + offs_m[:, None] * stride_xm
    dy_row = dy_ptr + offs_m[:, None] * stride_dym

    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)

        x = tl.load(
            x_row + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        dy = tl.load(
            dy_row + offs_k[None, :] * stride_dyk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)

        du = (dy * g[None, :]).to(tl.float32)
        dinv += tl.sum(du * x.to(tl.float32), axis=1)

        x_norm = (x.to(tl.float32) * inv[:, None]).to(tl.bfloat16)
        prod = (dy * x_norm).to(tl.float32)
        acc = tl.sum(prod, axis=0)
        tl.atomic_add(dgamma_ptr + offs_k, acc, mask=offs_k < k)

    inv3 = inv * inv * inv
    scale = dinv * inv3 * (1.0 / k)

    dx_row = dx_ptr + offs_m[:, None] * stride_dxm
    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)

        x = tl.load(
            x_row + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        dy = tl.load(
            dy_row + offs_k[None, :] * stride_dyk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        ).to(tl.bfloat16)
        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)

        du = (dy * g[None, :]).to(tl.float32)
        dx1 = (du * inv[:, None]).to(tl.bfloat16)
        dx2 = (-x.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        dx = dx1 + dx2

        tl.store(
            dx_row + offs_k[None, :] * stride_dxk,
            dx,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
        )


def _rmsnorm_dx_dgamma_reduce(
    x_2d: torch.Tensor,
    dy_2d: torch.Tensor,
    gamma: torch.Tensor,
    inv_rms: torch.Tensor,
    *,
    block_m: int = 16,
    block_k: int = 256,
    num_warps: int = 4,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x_2d.ndim != 2 or dy_2d.ndim != 2:
        raise ValueError("x_2d and dy_2d must be 2D")
    if x_2d.shape != dy_2d.shape:
        raise ValueError(f"shape mismatch: x_2d={tuple(x_2d.shape)} dy_2d={tuple(dy_2d.shape)}")
    if gamma.ndim != 1 or gamma.numel() != x_2d.shape[1]:
        raise ValueError("gamma must be 1D and match K")

    m, k = x_2d.shape
    m_blocks = triton.cdiv(m, block_m)

    partial = torch.empty((m_blocks, k), device=x_2d.device, dtype=torch.float32)
    dx = torch.empty_like(x_2d)

    grid = (m_blocks,)
    _rmsnorm_dx_dgamma_part_kernel[grid](
        x_ptr=x_2d,
        dy_ptr=dy_2d,
        g_ptr=gamma,
        inv_rms_ptr=inv_rms,
        dx_ptr=dx,
        partial_ptr=partial,
        m=m,
        k=k,
        stride_xm=x_2d.stride(0),
        stride_xk=x_2d.stride(1),
        stride_dym=dy_2d.stride(0),
        stride_dyk=dy_2d.stride(1),
        stride_dxm=dx.stride(0),
        stride_dxk=dx.stride(1),
        stride_pm=partial.stride(0),
        stride_pk=partial.stride(1),
        block_m=block_m,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    dgamma = torch.empty((k,), device=x_2d.device, dtype=torch.float32)
    grid2 = (triton.cdiv(k, block_k),)
    _rmsnorm_dgamma_reduce_kernel[grid2](
        partial_ptr=partial,
        dgamma_ptr=dgamma,
        k=k,
        m_blocks=m_blocks,
        stride_pm=partial.stride(0),
        stride_pk=partial.stride(1),
        block_k=block_k,
        num_warps=1,
        num_stages=1,
    )
    return dx, dgamma


def _rmsnorm_dx_dgamma_atomic(
    x_2d: torch.Tensor,
    dy_2d: torch.Tensor,
    gamma: torch.Tensor,
    inv_rms: torch.Tensor,
    *,
    block_m: int = 16,
    block_k: int = 256,
    num_warps: int = 4,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x_2d.ndim != 2 or dy_2d.ndim != 2:
        raise ValueError("x_2d and dy_2d must be 2D")
    if x_2d.shape != dy_2d.shape:
        raise ValueError(f"shape mismatch: x_2d={tuple(x_2d.shape)} dy_2d={tuple(dy_2d.shape)}")
    if gamma.ndim != 1 or gamma.numel() != x_2d.shape[1]:
        raise ValueError("gamma must be 1D and match K")

    m, k = x_2d.shape
    m_blocks = triton.cdiv(m, block_m)

    dx = torch.empty_like(x_2d)
    dgamma = torch.zeros((k,), device=x_2d.device, dtype=torch.float32)
    grid = (m_blocks,)
    _rmsnorm_dx_dgamma_atomic_kernel[grid](
        x_ptr=x_2d,
        dy_ptr=dy_2d,
        g_ptr=gamma,
        inv_rms_ptr=inv_rms,
        dx_ptr=dx,
        dgamma_ptr=dgamma,
        m=m,
        k=k,
        stride_xm=x_2d.stride(0),
        stride_xk=x_2d.stride(1),
        stride_dym=dy_2d.stride(0),
        stride_dyk=dy_2d.stride(1),
        stride_dxm=dx.stride(0),
        stride_dxk=dx.stride(1),
        block_m=block_m,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dx, dgamma


class _RMSNormQKVHybridFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        qkv_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        qkv_bias: Optional[torch.Tensor],
        eps: float,
        fwd_block_m: int,
        fwd_block_k: int,
        fwd_num_warps: int,
        fwd_num_stages: int,
        bwd_block_m: int,
        bwd_block_k: int,
        bwd_num_warps: int,
        bwd_num_stages: int,
        use_atomic_dgamma: bool,
    ) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(f"x must be at least 2D (.., K), got shape={tuple(x.shape)}")
        if qkv_weight.ndim != 2:
            raise ValueError(f"qkv_weight must be 2D, got shape={tuple(qkv_weight.shape)}")
        if rms_weight.ndim != 1:
            raise ValueError(f"rms_weight must be 1D, got shape={tuple(rms_weight.shape)}")
        if x.device.type != "cuda":
            raise ValueError("This kernel requires a CUDA device")
        if x.dtype is not torch.bfloat16:
            raise ValueError(f"expected x dtype=bf16 (training path), got {x.dtype}")
        if qkv_weight.dtype is not torch.bfloat16 or rms_weight.dtype is not torch.bfloat16:
            raise ValueError("expected qkv_weight/rms_weight dtype=bf16")
        if qkv_bias is not None and qkv_bias.dtype is not torch.bfloat16:
            raise ValueError("expected qkv_bias dtype=bf16")

        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        qkv_weight = qkv_weight.contiguous()
        rms_weight = rms_weight.contiguous()
        qkv_bias_c = qkv_bias.contiguous() if qkv_bias is not None else None

        y_in, inv_rms = _rmsnorm_yin_fwd(
            x_2d,
            rms_weight,
            eps=float(eps),
            block_m=int(fwd_block_m),
            block_k=int(fwd_block_k),
            num_warps=int(fwd_num_warps),
            num_stages=int(fwd_num_stages),
        )

        import torch.nn.functional as F

        y = F.linear(y_in, qkv_weight, qkv_bias_c)

        ctx.save_for_backward(
            x_2d,
            qkv_weight,
            rms_weight,
            qkv_bias_c if qkv_bias_c is not None else torch.empty(0, device=x.device),
            y_in,
            inv_rms,
        )
        ctx.x_shape = x.shape
        ctx.bwd_block_m = int(bwd_block_m)
        ctx.bwd_block_k = int(bwd_block_k)
        ctx.bwd_num_warps = int(bwd_num_warps)
        ctx.bwd_num_stages = int(bwd_num_stages)
        ctx.use_atomic_dgamma = bool(use_atomic_dgamma)

        return y.to(dtype=x.dtype).reshape(*x.shape[:-1], qkv_weight.shape[0])

    @staticmethod
    def backward(ctx, dout: torch.Tensor):  # type: ignore[override]
        x_2d, qkv_weight, rms_weight, bias_or_empty, y_in, inv_rms = ctx.saved_tensors
        qkv_bias = bias_or_empty if bias_or_empty.numel() != 0 else None

        dout_2d = dout.reshape(-1, dout.shape[-1]).contiguous()

        dweight = torch.matmul(dout_2d.transpose(0, 1), y_in)
        dy_in = torch.matmul(dout_2d, qkv_weight)  # [M, K]

        bwd_kwargs = dict(
            block_m=int(ctx.bwd_block_m),
            block_k=int(ctx.bwd_block_k),
            num_warps=int(ctx.bwd_num_warps),
            num_stages=int(ctx.bwd_num_stages),
        )
        if ctx.use_atomic_dgamma:
            dx, dgamma = _rmsnorm_dx_dgamma_atomic(x_2d, dy_in, rms_weight, inv_rms, **bwd_kwargs)
        else:
            dx, dgamma = _rmsnorm_dx_dgamma_reduce(x_2d, dy_in, rms_weight, inv_rms, **bwd_kwargs)

        dbias = dout_2d.sum(dim=0) if qkv_bias is not None else None

        dx = dx.reshape(ctx.x_shape)
        dweight = dweight.to(dtype=qkv_weight.dtype)
        dgamma = dgamma.to(dtype=rms_weight.dtype)
        if dbias is not None:
            dbias = dbias.to(dtype=qkv_bias.dtype)

        return (
            dx,
            dweight,
            dgamma,
            dbias,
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
            None,
        )


def rmsnorm_qkv_hybrid_cublas(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    qkv_bias: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    fwd_block_m: int = 64,
    fwd_block_k: int = 256,
    fwd_num_warps: int = 8,
    fwd_num_stages: int = 2,
    bwd_block_m: int = 16,
    bwd_block_k: int = 256,
    bwd_num_warps: int = 4,
    bwd_num_stages: int = 2,
    use_atomic_dgamma: bool = True,
) -> torch.Tensor:
    return _RMSNormQKVHybridFn.apply(
        x,
        qkv_weight,
        rms_weight,
        qkv_bias,
        float(eps),
        int(fwd_block_m),
        int(fwd_block_k),
        int(fwd_num_warps),
        int(fwd_num_stages),
        int(bwd_block_m),
        int(bwd_block_k),
        int(bwd_num_warps),
        int(bwd_num_stages),
        bool(use_atomic_dgamma),
    )

