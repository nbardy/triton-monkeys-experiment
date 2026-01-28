#!/usr/bin/env python3
"""
Cheap Modal microbench for full-sheet SANA attention hotspots.

Focus:
- Self-attention uses SanaLinearAttnProcessor2_0 math (ReLU feature map linear attention).
- Cross-attention uses torch SDPA (what SanaAttnProcessor2_0 calls).

Run:
  modal run triton_attempts/bench_sana_attn_modal.py --case self_linear --shape full
  modal run triton_attempts/bench_sana_attn_modal.py --case self_linear_fusedqkv --shape full
  modal run triton_attempts/bench_sana_attn_modal.py --case cross_sdpa --shape full
  modal run triton_attempts/bench_sana_attn_modal.py --case cross_sdpa_fusedkv --shape full
"""

import modal

app = modal.App("sana-attn-microbench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1.0",
        "triton>=2.1.0",
        "numpy",
    )
)


@app.function(image=image, gpu="H100", timeout=600)
def run(
    case: str = "self_linear",
    shape: str = "full",
    iters: int = 50,
    warmup: int = 10,
    objective: str = "train",  # train | infer
):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dtype = torch.bfloat16

    if objective not in ("train", "infer"):
        raise ValueError("objective must be one of: train, infer")

    if shape == "full":
        B, H, W = 1, 39, 24
    elif shape == "tiled":
        B, H, W = 104, 3, 3
    else:
        raise ValueError("shape must be one of: full, tiled")
    N = H * W

    dim = 2240

    def time_total(fn):
        # Warmup includes a full fwd (+ bwd if training) so cuBLAS/SDPA contexts are initialized.
        for _ in range(warmup):
            out = fn()
            if objective == "train":
                out.sum().backward()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            out = fn()
            if objective == "train":
                out.sum().backward()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Case: {case}")
    print(f"Shape: B={B}, N={N} (H={H}, W={W}) dim={dim} dtype={dtype}")
    print(f"Objective: {objective}")

    if case in ("self_linear", "self_linear_fusedqkv"):
        heads = 70
        head_dim = 32
        inner_dim = heads * head_dim
        assert inner_dim == dim

        if case == "self_linear_fusedqkv":
            to_qkv = nn.Linear(dim, 3 * inner_dim, bias=False).to(device=device, dtype=dtype)
            to_q = to_k = to_v = None
        else:
            to_q = nn.Linear(dim, inner_dim, bias=False).to(device=device, dtype=dtype)
            to_k = nn.Linear(dim, inner_dim, bias=False).to(device=device, dtype=dtype)
            to_v = nn.Linear(dim, inner_dim, bias=False).to(device=device, dtype=dtype)
            to_qkv = None
        to_out = nn.Linear(inner_dim, dim, bias=True).to(device=device, dtype=dtype)

        x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=True)

        def fn():
            nonlocal x
            x = x.detach().requires_grad_(True)
            if to_qkv is not None:
                qkv = to_qkv(x)
                q, k, v = qkv.chunk(3, dim=-1)
            else:
                q = to_q(x)
                k = to_k(x)
                v = to_v(x)

            # Match SanaLinearAttnProcessor2_0 layout:
            # q: [B, heads, head_dim, N]
            q = q.transpose(1, 2).unflatten(1, (heads, -1)).contiguous()
            # k: [B, heads, N, head_dim]
            k = k.transpose(1, 2).unflatten(1, (heads, -1)).transpose(2, 3).contiguous()
            # v: [B, heads, head_dim, N]
            v = v.transpose(1, 2).unflatten(1, (heads, -1)).contiguous()

            q = F.relu(q)
            k = F.relu(k)

            q, k, v = q.float(), k.float(), v.float()

            v = F.pad(v, (0, 0, 0, 1), mode="constant", value=1.0)
            scores = torch.matmul(v, k)
            y = torch.matmul(scores, q)
            y = y[:, :, :-1] / (y[:, :, -1:] + 1e-15)
            y = y.flatten(1, 2).transpose(1, 2).to(dtype)
            return to_out(y)

        total = time_total(fn)
        print(f"total: {total:.3f} ms ({objective})")
        return {"case": case, "shape": shape, "total_ms": total, "objective": objective}

    if case in ("cross_sdpa", "cross_sdpa_fusedkv"):
        # Cross attention dims from SanaTransformerBlock defaults
        # (num_cross_attention_heads=20, cross_attention_head_dim=112 => 2240)
        heads = 20
        head_dim = 112
        inner_dim = heads * head_dim
        assert inner_dim == dim

        # Typical text length in diffusion training
        S = 77

        to_q = nn.Linear(dim, inner_dim, bias=False).to(device=device, dtype=dtype)
        if case == "cross_sdpa_fusedkv":
            to_kv = nn.Linear(dim, 2 * inner_dim, bias=False).to(device=device, dtype=dtype)
            to_k = to_v = None
        else:
            to_k = nn.Linear(dim, inner_dim, bias=False).to(device=device, dtype=dtype)
            to_v = nn.Linear(dim, inner_dim, bias=False).to(device=device, dtype=dtype)
            to_kv = None
        to_out = nn.Linear(inner_dim, dim, bias=True).to(device=device, dtype=dtype)

        x = torch.randn(B, N, dim, device=device, dtype=dtype, requires_grad=True)
        enc = torch.randn(B, S, dim, device=device, dtype=dtype)

        def fn():
            nonlocal x
            x = x.detach().requires_grad_(True)

            q = to_q(x)  # [B, N, inner]
            if to_kv is not None:
                kv = to_kv(enc)
                k, v = kv.chunk(2, dim=-1)
            else:
                k = to_k(enc)  # [B, S, inner]
                v = to_v(enc)  # [B, S, inner]

            q = q.view(B, N, heads, head_dim).transpose(1, 2).contiguous()
            k = k.view(B, S, heads, head_dim).transpose(1, 2).contiguous()
            v = v.view(B, S, heads, head_dim).transpose(1, 2).contiguous()

            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
            y = y.transpose(1, 2).reshape(B, N, inner_dim).to(dtype)
            return to_out(y)

        total = time_total(fn)
        print(f"total: {total:.3f} ms ({objective})")
        return {"case": case, "shape": shape, "total_ms": total, "objective": objective}

    raise ValueError(f"unknown case: {case}")


@app.local_entrypoint()
def main(
    case: str = "self_linear",
    shape: str = "full",
    iters: int = 50,
    warmup: int = 10,
    objective: str = "train",
):
    run.remote(case=case, shape=shape, iters=iters, warmup=warmup, objective=objective)
