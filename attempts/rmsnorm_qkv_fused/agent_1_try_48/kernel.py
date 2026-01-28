from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_linear_fwd_kernel(
    x_ptr,
    w_ptr,
    g_ptr,
    b_ptr,
    y_ptr,
    y_in_ptr,
    inv_rms_ptr,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_wk: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_ym: tl.constexpr,
    stride_yn: tl.constexpr,
    stride_yin_m: tl.constexpr,
    stride_yin_k: tl.constexpr,
    eps: tl.constexpr,
    has_bias: tl.constexpr,
    save_y_in: tl.constexpr,
    save_inv_rms: tl.constexpr,
    use_cache_cg: tl.constexpr,
    use_w_cache_cg: tl.constexpr,
    evict_x: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    sumsq = tl.zeros((block_m,), dtype=tl.float32)

    x_row = x_ptr + offs_m[:, None] * stride_xm

    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)
        x_ptrs = x_row + offs_k[None, :] * stride_xk
        if use_cache_cg:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                )
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                )
        else:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                )
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                )
        x_f = x.to(tl.float32)
        sumsq += tl.sum(x_f * x_f, axis=1)

    inv_rms = tl.rsqrt(sumsq * (1.0 / k) + eps)

    if save_inv_rms and pid_n == 0:
        tl.store(inv_rms_ptr + offs_m, inv_rms, mask=offs_m < m)

    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)
        x_ptrs = x_row + offs_k[None, :] * stride_xk
        if use_cache_cg:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                )
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                )
        else:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                )
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                )
        x_norm = (x.to(tl.float32) * inv_rms[:, None]).to(tl.bfloat16)

        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)
        a = x_norm * g[None, :]

        if save_y_in and pid_n == 0:
            y_in = y_in_ptr + offs_m[:, None] * stride_yin_m + offs_k[None, :] * stride_yin_k
            tl.store(y_in, a, mask=(offs_m[:, None] < m) & (offs_k[None, :] < k))

        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        if use_w_cache_cg:
            w = tl.load(
                w_ptrs,
                mask=(offs_k[:, None] < k) & (offs_n[None, :] < n),
                other=0.0,
                cache_modifier=".cg",
            )
        else:
            w = tl.load(
                w_ptrs,
                mask=(offs_k[:, None] < k) & (offs_n[None, :] < n),
                other=0.0,
            )
        w = w.to(tl.bfloat16)
        acc += tl.dot(a, w)

    if has_bias:
        b = tl.load(b_ptr + offs_n, mask=offs_n < n, other=0.0).to(tl.float32)
        acc += b[None, :]

    y = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y, acc, mask=(offs_m[:, None] < m) & (offs_n[None, :] < n))


def _rmsnorm_linear_fwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    gamma: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    eps: float,
    save_y_in: bool = True,
    use_cache_cg: bool = False,
    use_w_cache_cg: Optional[bool] = None,
    evict_x: bool = False,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_2d.ndim != 2:
        raise ValueError(f"x_2d must be 2D, got shape={tuple(x_2d.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got shape={tuple(weight.shape)}")
    if gamma.ndim != 1:
        raise ValueError(f"gamma must be 1D, got shape={tuple(gamma.shape)}")

    m, k = x_2d.shape
    n, k2 = weight.shape
    if k2 != k:
        raise ValueError(f"weight in_features mismatch: x K={k} vs weight K={k2}")
    if gamma.numel() != k:
        raise ValueError(f"gamma size mismatch: x K={k} vs gamma={gamma.numel()}")
    if bias is not None and bias.numel() != n:
        raise ValueError(f"bias size mismatch: weight N={n} vs bias={bias.numel()}")

    if use_w_cache_cg is None:
        use_w_cache_cg = bool(use_cache_cg)

    w_ptr = weight
    stride_wk = w_ptr.stride(1)
    stride_wn = w_ptr.stride(0)

    y = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    inv_rms = torch.empty((m,), device=x_2d.device, dtype=torch.float32)
    y_in = torch.empty((m, k), device=x_2d.device, dtype=x_2d.dtype)

    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _rmsnorm_linear_fwd_kernel[grid](
        x_ptr=x_2d,
        w_ptr=w_ptr,
        g_ptr=gamma,
        b_ptr=bias if bias is not None else x_2d,
        y_ptr=y,
        y_in_ptr=y_in,
        inv_rms_ptr=inv_rms,
        m=m,
        n=n,
        k=k,
        stride_xm=x_2d.stride(0),
        stride_xk=x_2d.stride(1),
        stride_wk=stride_wk,
        stride_wn=stride_wn,
        stride_ym=y.stride(0),
        stride_yn=y.stride(1),
        stride_yin_m=y_in.stride(0),
        stride_yin_k=y_in.stride(1),
        eps=float(eps),
        has_bias=bias is not None,
        save_y_in=save_y_in,
        save_inv_rms=True,
        use_cache_cg=bool(use_cache_cg),
        use_w_cache_cg=bool(use_w_cache_cg),
        evict_x=bool(evict_x),
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y, inv_rms, y_in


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
    dx_accum_f32: tl.constexpr,
    use_cache_cg: tl.constexpr,
    evict_x: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    offs_m = pid_m * block_m + tl.arange(0, block_m)

    inv = tl.load(inv_rms_ptr + offs_m, mask=offs_m < m, other=0.0).to(tl.float32)
    dinv = tl.zeros((block_m,), dtype=tl.float32)

    x_row = x_ptr + offs_m[:, None] * stride_xm
    dy_row = dy_ptr + offs_m[:, None] * stride_dym

    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)

        x_ptrs = x_row + offs_k[None, :] * stride_xk
        dy_ptrs = dy_row + offs_k[None, :] * stride_dyk
        if use_cache_cg:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
        else:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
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

        x_ptrs = x_row + offs_k[None, :] * stride_xk
        dy_ptrs = dy_row + offs_k[None, :] * stride_dyk
        if use_cache_cg:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
        else:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                ).to(tl.bfloat16)
        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)

        du = (dy * g[None, :]).to(tl.float32)
        if dx_accum_f32:
            dx = (du * inv[:, None] - x.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        else:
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
    dx_accum_f32: tl.constexpr,
    use_cache_cg: tl.constexpr,
    evict_x: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    offs_m = pid_m * block_m + tl.arange(0, block_m)

    inv = tl.load(inv_rms_ptr + offs_m, mask=offs_m < m, other=0.0).to(tl.float32)
    dinv = tl.zeros((block_m,), dtype=tl.float32)

    x_row = x_ptr + offs_m[:, None] * stride_xm
    dy_row = dy_ptr + offs_m[:, None] * stride_dym

    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)

        x_ptrs = x_row + offs_k[None, :] * stride_xk
        dy_ptrs = dy_row + offs_k[None, :] * stride_dyk
        if use_cache_cg:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
        else:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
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

        x_ptrs = x_row + offs_k[None, :] * stride_xk
        dy_ptrs = dy_row + offs_k[None, :] * stride_dyk
        if use_cache_cg:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    cache_modifier=".cg",
                ).to(tl.bfloat16)
        else:
            if evict_x:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
            else:
                x = tl.load(
                    x_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                ).to(tl.bfloat16)
                dy = tl.load(
                    dy_ptrs,
                    mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
                    other=0.0,
                ).to(tl.bfloat16)
        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)

        du = (dy * g[None, :]).to(tl.float32)
        if dx_accum_f32:
            dx = (du * inv[:, None] - x.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        else:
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
    block_m: int = 32,
    block_k: int = 256,
    num_warps: int = 8,
    num_stages: int = 2,
    dx_accum_f32: bool = False,
    use_cache_cg: bool = False,
    evict_x: bool = False,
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
        dx_accum_f32=bool(dx_accum_f32),
        use_cache_cg=bool(use_cache_cg),
        evict_x=bool(evict_x),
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
    block_m: int = 32,
    block_k: int = 256,
    num_warps: int = 8,
    num_stages: int = 2,
    dx_accum_f32: bool = False,
    use_cache_cg: bool = False,
    evict_x: bool = False,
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
        dx_accum_f32=bool(dx_accum_f32),
        use_cache_cg=bool(use_cache_cg),
        evict_x=bool(evict_x),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dx, dgamma


class _RMSNormLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        gamma: torch.Tensor,
        bias: Optional[torch.Tensor],
        eps: float,
        block_m: int,
        block_n: int,
        block_k: int,
        num_warps: int,
        num_stages: int,
        bwd_block_m: int,
        bwd_block_k: int,
        bwd_num_warps: int,
        bwd_num_stages: int,
        use_atomic_dgamma: bool,
        bwd_dx_accum_f32: bool,
        use_cache_cg: bool,
        use_w_cache_cg: bool,
        evict_x: bool,
    ) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(f"x must be at least 2D (.., K), got shape={tuple(x.shape)}")
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D, got shape={tuple(weight.shape)}")
        if gamma.ndim != 1:
            raise ValueError(f"gamma must be 1D, got shape={tuple(gamma.shape)}")
        if x.device.type != "cuda":
            raise ValueError("This Triton kernel requires a CUDA device")

        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        weight = weight.contiguous()
        gamma = gamma.contiguous()
        bias_c = bias.contiguous() if bias is not None else None

        y, inv_rms, y_in = _rmsnorm_linear_fwd(
            x_2d,
            weight,
            gamma,
            bias_c,
            eps=float(eps),
            use_cache_cg=bool(use_cache_cg),
            use_w_cache_cg=bool(use_w_cache_cg),
            evict_x=bool(evict_x),
            block_m=int(block_m),
            block_n=int(block_n),
            block_k=int(block_k),
            num_warps=int(num_warps),
            num_stages=int(num_stages),
        )
        ctx.save_for_backward(
            x_2d,
            weight,
            gamma,
            bias_c if bias_c is not None else torch.empty(0, device=x.device),
            y_in,
            inv_rms,
        )
        ctx.x_shape = x.shape
        ctx.bwd_block_m = int(bwd_block_m)
        ctx.bwd_block_k = int(bwd_block_k)
        ctx.bwd_num_warps = int(bwd_num_warps)
        ctx.bwd_num_stages = int(bwd_num_stages)
        ctx.use_atomic_dgamma = bool(use_atomic_dgamma)
        ctx.bwd_dx_accum_f32 = bool(bwd_dx_accum_f32)
        ctx.use_cache_cg = bool(use_cache_cg)
        ctx.use_w_cache_cg = bool(use_w_cache_cg)
        ctx.evict_x = bool(evict_x)
        return y.to(dtype=x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, dout: torch.Tensor):  # type: ignore[override]
        x_2d, weight, gamma, bias_or_empty, y_in, inv_rms = ctx.saved_tensors
        bias = bias_or_empty if bias_or_empty.numel() != 0 else None

        dout_2d = dout.reshape(-1, dout.shape[-1]).contiguous()

        dweight = torch.matmul(dout_2d.transpose(0, 1), y_in)
        dy_in = torch.matmul(dout_2d, weight)  # [M, K]

        bwd_kwargs = dict(
            block_m=int(ctx.bwd_block_m),
            block_k=int(ctx.bwd_block_k),
            num_warps=int(ctx.bwd_num_warps),
            num_stages=int(ctx.bwd_num_stages),
            dx_accum_f32=bool(ctx.bwd_dx_accum_f32),
            use_cache_cg=bool(ctx.use_cache_cg),
            evict_x=bool(ctx.evict_x),
        )
        if ctx.use_atomic_dgamma:
            dx, dgamma = _rmsnorm_dx_dgamma_atomic(x_2d, dy_in, gamma, inv_rms, **bwd_kwargs)
        else:
            dx, dgamma = _rmsnorm_dx_dgamma_reduce(x_2d, dy_in, gamma, inv_rms, **bwd_kwargs)

        dbias = dout_2d.sum(dim=0) if bias is not None else None

        dx = dx.reshape(ctx.x_shape)
        dweight = dweight.to(dtype=weight.dtype)
        dgamma = dgamma.to(dtype=gamma.dtype)
        if dbias is not None:
            dbias = dbias.to(dtype=bias.dtype)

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
            None,
            None,
            None,
            None,
        )


def rmsnorm_qkv_fused(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    qkv_bias: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
    bwd_block_m: int = 32,
    bwd_block_k: int = 256,
    bwd_num_warps: int = 8,
    bwd_num_stages: int = 2,
    use_atomic_dgamma: bool = False,
    bwd_dx_accum_f32: bool = False,
    use_cache_cg: bool = False,
    use_w_cache_cg: Optional[bool] = None,
    evict_x: bool = False,
) -> torch.Tensor:
    if use_w_cache_cg is None:
        use_w_cache_cg = bool(use_cache_cg)
    return _RMSNormLinearFn.apply(
        x,
        qkv_weight,
        rms_weight,
        qkv_bias,
        float(eps),
        int(block_m),
        int(block_n),
        int(block_k),
        int(num_warps),
        int(num_stages),
        int(bwd_block_m),
        int(bwd_block_k),
        int(bwd_num_warps),
        int(bwd_num_stages),
        bool(use_atomic_dgamma),
        bool(bwd_dx_accum_f32),
        bool(use_cache_cg),
        bool(use_w_cache_cg),
        bool(evict_x),
    )


def split_qkv(
    qkv: torch.Tensor, *, q_dim: int, kv_dim: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = qkv[..., :q_dim]
    k = qkv[..., q_dim : q_dim + kv_dim]
    v = qkv[..., q_dim + kv_dim : q_dim + 2 * kv_dim]
    return q, k, v
