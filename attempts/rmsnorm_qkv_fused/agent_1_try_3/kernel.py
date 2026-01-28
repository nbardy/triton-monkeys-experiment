from __future__ import annotations

from dataclasses import dataclass

import torch

TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - only for local (non-CUDA) imports
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


@dataclass(frozen=True)
class RMSNormQKVConfig:
    block_m: int = 64
    block_n: int = 128
    block_k: int = 32
    num_warps: int = 8
    num_stages: int = 4


def _diffs(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    d = (a - b).abs()
    return float(d.max().item()), float(d.mean().item())


def rmsnorm_qkv_reference(
    x: torch.Tensor,
    rms_weight: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    # RMSNorm: x / sqrt(mean(x^2)+eps) * rms_weight
    x_fp32 = x.float()
    rstd = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = (x_fp32 * rstd).to(dtype=x.dtype) * rms_weight
    return torch.nn.functional.linear(x_norm, w_qkv, b_qkv)


def rmsnorm_qkv_manual_backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    rms_weight: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Backward for:
      y = linear(rmsnorm(x; rms_weight, eps), w_qkv, b_qkv)

    Returns (dx, drms_weight, dw_qkv, db_qkv).
    """
    # Shapes:
    #   x:  [B, T, K]
    #   dy: [B, T, N]
    #   rms_weight: [K]
    #   w_qkv: [N, K]
    B, T, K = x.shape
    N = w_qkv.shape[0]
    assert w_qkv.shape == (N, K)
    assert dy.shape == (B, T, N)

    x2d = x.reshape(-1, K)
    dy2d = dy.reshape(-1, N)

    x_fp32 = x2d.float()
    dy_fp32 = dy2d.float()
    w_fp32 = w_qkv.float()
    rw_fp32 = rms_weight.float()

    rstd = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)  # [M, 1]
    x_norm = x_fp32 * rstd * rw_fp32  # [M, K]

    # Linear grads
    dw = dy_fp32.T @ x_norm  # [N, K]
    db = dy_fp32.sum(dim=0) if b_qkv is not None else None  # [N]
    dx_norm = dy_fp32 @ w_fp32  # [M, K]

    # RMSNorm grads (no mean subtraction)
    # y = x * rstd * rw; where rstd = rsqrt(mean(x^2)+eps)
    # dx = dx_norm * rw * rstd - x * (rstd^3 / K) * sum_k(dx_norm_k * x_k * rw_k)
    u = x_fp32 * rw_fp32  # [M, K]
    dot = (dx_norm * u).sum(dim=-1, keepdim=True)  # [M, 1]
    dx = dx_norm * rw_fp32 * rstd - x_fp32 * (rstd.pow(3) * (1.0 / K)) * dot  # [M, K]

    # drw = sum_m dx_norm * (x * rstd)
    drw = (dx_norm * (x_fp32 * rstd)).sum(dim=0)  # [K]

    dx = dx.reshape(B, T, K).to(dtype=x.dtype)
    drw = drw.to(dtype=rms_weight.dtype)
    dw = dw.to(dtype=w_qkv.dtype)
    db_out = None if db is None else db.to(dtype=w_qkv.dtype)
    return dx, drw, dw, db_out


if TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_qkv_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        rms_w_ptr,
        y_ptr,
        M,
        stride_xm,
        stride_xk,
        stride_wk,
        stride_wn,
        stride_ym,
        stride_yn,
        N: tl.constexpr,
        K: tl.constexpr,
        EPS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        sumsq = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for k0 in tl.static_range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                other=0.0,
            )
            x_fp32 = x.to(tl.float32)
            sumsq += tl.sum(x_fp32 * x_fp32, axis=1)

            gamma = tl.load(rms_w_ptr + offs_k, mask=offs_k < K, other=0.0).to(x.dtype)
            w = tl.load(
                w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )
            acc += tl.dot(x * gamma[None, :], w)

        rstd = tl.rsqrt(sumsq * (1.0 / K) + EPS)  # [BLOCK_M]
        acc = acc * rstd[:, None]

        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc += bias[None, :]

        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        tl.store(y_ptrs, acc.to(x.dtype), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _check_inputs(x: torch.Tensor, rms_weight: torch.Tensor, w_qkv: torch.Tensor, b_qkv: torch.Tensor | None) -> None:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available (did you run this on CUDA via Modal?)")
    if not (x.is_cuda and rms_weight.is_cuda and w_qkv.is_cuda and (b_qkv is None or b_qkv.is_cuda)):
        raise ValueError("All tensors must be CUDA tensors")
    if x.ndim != 3:
        raise ValueError(f"x must be [B, T, K], got shape={tuple(x.shape)}")
    if rms_weight.ndim != 1:
        raise ValueError("rms_weight must be [K]")
    if w_qkv.ndim != 2:
        raise ValueError("w_qkv must be [N, K]")
    if b_qkv is not None and b_qkv.ndim != 1:
        raise ValueError("b_qkv must be [N] or None")

    B, T, K = x.shape
    N, K2 = w_qkv.shape
    if K2 != K:
        raise ValueError(f"w_qkv shape mismatch: expected K={K}, got {K2}")
    if rms_weight.shape != (K,):
        raise ValueError(f"rms_weight shape mismatch: expected {(K,)}, got {tuple(rms_weight.shape)}")
    if b_qkv is not None and b_qkv.shape != (N,):
        raise ValueError(f"b_qkv shape mismatch: expected {(N,)}, got {tuple(b_qkv.shape)}")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"x dtype must be fp16/bf16 for this kernel, got {x.dtype}")
    if rms_weight.dtype != x.dtype or w_qkv.dtype != x.dtype or (b_qkv is not None and b_qkv.dtype != x.dtype):
        raise ValueError("x, rms_weight, w_qkv, b_qkv must share dtype (fp16/bf16)")


class _RMSNormQKVFusedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        rms_weight: torch.Tensor,
        w_qkv: torch.Tensor,
        b_qkv: torch.Tensor | None,
        w_qkv_t: torch.Tensor,
        eps: float,
        block_m: int,
        block_n: int,
        block_k: int,
        num_warps: int,
        num_stages: int,
    ) -> torch.Tensor:
        _check_inputs(x, rms_weight, w_qkv, b_qkv)

        B, T, K = x.shape
        N = w_qkv.shape[0]

        x2d = x.reshape(-1, K)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        if w_qkv_t.shape != (K, N):
            raise ValueError(f"w_qkv_t must be [K, N]={K, N}, got {tuple(w_qkv_t.shape)}")
        if not w_qkv_t.is_contiguous():
            w_qkv_t = w_qkv_t.contiguous()
        w_qkv_t = w_qkv_t.detach()

        y2d = torch.empty((x2d.shape[0], N), device=x.device, dtype=x.dtype)
        M = x2d.shape[0]

        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
        _rmsnorm_qkv_fwd_kernel[grid](
            x2d,
            w_qkv_t,
            b_qkv if b_qkv is not None else x2d,  # unused when HAS_BIAS=0
            rms_weight,
            y2d,
            M,
            x2d.stride(0),
            x2d.stride(1),
            w_qkv_t.stride(0),
            w_qkv_t.stride(1),
            y2d.stride(0),
            y2d.stride(1),
            N=N,
            K=K,
            EPS=eps,
            HAS_BIAS=b_qkv is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        ctx.save_for_backward(x, rms_weight, w_qkv, b_qkv if b_qkv is not None else torch.empty(0, device=x.device))
        ctx.has_bias = b_qkv is not None
        ctx.eps = float(eps)
        return y2d.reshape(B, T, N)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, rms_weight, w_qkv, b_saved = ctx.saved_tensors
        b_qkv = b_saved if ctx.has_bias else None

        dx, drw, dw, db = rmsnorm_qkv_manual_backward(dy, x, rms_weight, w_qkv, b_qkv, eps=ctx.eps)

        return (
            dx,
            drw,
            dw,
            db if ctx.has_bias else None,
            None,  # w_qkv_t
            None,  # eps
            None,  # block_m
            None,  # block_n
            None,  # block_k
            None,  # num_warps
            None,  # num_stages
        )


def rmsnorm_qkv_fused(
    x: torch.Tensor,
    rms_weight: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    w_qkv_t: torch.Tensor | None = None,
    config: RMSNormQKVConfig = RMSNormQKVConfig(),
) -> torch.Tensor:
    """
    RMSNorm + QKV projection.

    Input:
      x: [B, T, K]
      rms_weight: [K]
      w_qkv: [3K, K]
      b_qkv: [3K] or None

    Output:
      y: [B, T, 3K]

    Note: For performance, pass `w_qkv_t=w_qkv.t().contiguous()` from the caller to
    avoid a transpose+contiguous in the forward.
    """
    if w_qkv_t is None:
        w_qkv_t = w_qkv.t().contiguous()
    if not w_qkv_t.is_contiguous():
        w_qkv_t = w_qkv_t.contiguous()
    return _RMSNormQKVFusedFn.apply(
        x,
        rms_weight,
        w_qkv,
        b_qkv,
        w_qkv_t,
        float(eps),
        int(config.block_m),
        int(config.block_n),
        int(config.block_k),
        int(config.num_warps),
        int(config.num_stages),
    )


__all__ = [
    "RMSNormQKVConfig",
    "TRITON_AVAILABLE",
    "_diffs",
    "rmsnorm_qkv_reference",
    "rmsnorm_qkv_manual_backward",
    "rmsnorm_qkv_fused",
]
