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
    eps: tl.constexpr,
    has_bias: tl.constexpr,
    save_inv_rms: tl.constexpr,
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

    # Pass 1: RMS statistics (match torch RMSNorm: fp32 variance, then cast to output dtype).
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

    if save_inv_rms and pid_n == 0:
        tl.store(inv_rms_ptr + offs_m, inv_rms, mask=offs_m < m)

    # Pass 2: matmul with normalized activations (cast-to-bf16 matches baseline numerics better).
    for kk in tl.static_range(0, k, block_k):
        offs_k = kk + tl.arange(0, block_k)
        x = tl.load(
            x_row + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < m) & (offs_k[None, :] < k),
            other=0.0,
        )
        x_norm = (x.to(tl.float32) * inv_rms[:, None]).to(tl.bfloat16)

        g = tl.load(g_ptr + offs_k, mask=offs_k < k, other=0.0).to(tl.bfloat16)
        a = x_norm * g[None, :]

        w = tl.load(
            w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=(offs_k[:, None] < k) & (offs_n[None, :] < n),
            other=0.0,
        ).to(tl.bfloat16)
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
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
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

    # Interpret torch Linear weight [N, K] as a [K, N] matrix with strides (1, K).
    w_ptr = weight
    stride_wk = w_ptr.stride(1)
    stride_wn = w_ptr.stride(0)

    y = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    inv_rms = torch.empty((m,), device=x_2d.device, dtype=torch.float32)

    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _rmsnorm_linear_fwd_kernel[grid](
        x_ptr=x_2d,
        w_ptr=w_ptr,
        g_ptr=gamma,
        b_ptr=bias if bias is not None else x_2d,
        y_ptr=y,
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
        eps=eps,
        has_bias=bias is not None,
        save_inv_rms=True,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y, inv_rms


class _RMSNormLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        gamma: torch.Tensor,
        bias: Optional[torch.Tensor],
        eps: float,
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

        y, inv_rms = _rmsnorm_linear_fwd(
            x_2d,
            weight,
            gamma,
            bias_c,
            eps=float(eps),
        )
        ctx.save_for_backward(
            x_2d,
            weight,
            gamma,
            bias_c if bias_c is not None else torch.empty(0, device=x.device),
            inv_rms,
        )
        ctx.eps = float(eps)
        ctx.x_shape = x.shape
        return y.to(dtype=x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, dout: torch.Tensor):  # type: ignore[override]
        x_2d, weight, gamma, bias_or_empty, inv_rms = ctx.saved_tensors
        bias = bias_or_empty if bias_or_empty.numel() != 0 else None

        dout_2d = dout.reshape(-1, dout.shape[-1]).contiguous()

        # RMSNorm forward intermediates (compute in fp32 for stability)
        x_f = x_2d.float()
        inv = inv_rms.to(dtype=torch.float32).unsqueeze(1)  # [M, 1]
        n = x_f * inv  # [M, K] fp32
        x_norm = n.to(dtype=weight.dtype)  # match torch path: cast before applying rms_weight

        # Match torch path: (x * r).to(bf16) * gamma(bf16)
        gamma_bf = gamma.to(dtype=weight.dtype)
        y_in = x_norm * gamma_bf

        # Linear grads
        dweight = torch.matmul(dout_2d.transpose(0, 1), y_in)
        dy_in = torch.matmul(dout_2d, weight)  # [M, K] (bf16)

        # RMSNorm grads
        dgamma = torch.sum(dy_in * x_norm, dim=0)

        du = (dy_in * gamma_bf).float()
        dinv = (du * x_f).sum(dim=-1, keepdim=True)  # [M, 1]
        k = x_2d.shape[-1]
        inv3 = inv * inv * inv
        # Match torch autograd's mixed-dtype gradient casting:
        # - grad through (x * inv) -> cast to x.dtype
        # - grad through x.float() path -> cast to x.dtype
        dx1 = (du * inv).to(dtype=x_2d.dtype)
        dx2 = (-x_f * (dinv * inv3 * (1.0 / k))).to(dtype=x_2d.dtype)
        dx = dx1 + dx2

        dbias = dout_2d.sum(dim=0) if bias is not None else None

        dx = dx.reshape(ctx.x_shape)
        dweight = dweight.to(dtype=weight.dtype)
        dgamma = dgamma.to(dtype=gamma.dtype)
        if dbias is not None:
            dbias = dbias.to(dtype=bias.dtype)

        return dx, dweight, dgamma, dbias, None


def rmsnorm_qkv_fused(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    qkv_bias: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Fused RMSNorm(x) + Linear(x) for QKV projection.

    Args:
        x: [..., K]
        qkv_weight: [N, K] (torch.nn.Linear weight layout)
        rms_weight: [K]
        qkv_bias: [N] or None
    Returns:
        [..., N]
    """
    return _RMSNormLinearFn.apply(x, qkv_weight, rms_weight, qkv_bias, float(eps))


def split_qkv(
    qkv: torch.Tensor, *, q_dim: int, kv_dim: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = qkv[..., :q_dim]
    k = qkv[..., q_dim : q_dim + kv_dim]
    v = qkv[..., q_dim + kv_dim : q_dim + 2 * kv_dim]
    return q, k, v
