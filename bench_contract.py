"""
Benchmark helpers for a simple "prepare/run" contract.

Use this to prevent "cheating" when a candidate has cacheable setup (packing, quantization,
layout prepacking, autotune, etc.).

Contract:
  - prepare(): builds any derived representation that is legitimately cacheable
  - run(): performs the measured work and MUST include any per-iteration overhead required
           in real usage (casts, quant/dequant, layout conversions, etc.)

Report:
  - hot: run() time after one-time prepare()
  - amortized: (prepare + K*run)/K under a fixed K

For training-style "dynamic weights", call prepare each step (prepare_each_iter=True) and make
your run() mutate weights (optimizer step) if you need to measure refresh cost honestly.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any


def time_cuda_events(fn: Callable[[], Any], *, warmup: int = 10, iters: int = 50) -> float:
    """Average per-iter milliseconds using CUDA events (GPU time only)."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def time_wall_ms(fn: Callable[[], Any], *, warmup: int = 10, iters: int = 50) -> float:
    """Average per-iter wall-clock milliseconds (includes CPU overhead)."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    t0 = perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    t1 = perf_counter()
    return (t1 - t0) * 1000.0 / iters


def cycle_callables(fns: list[Callable[[], Any]]) -> Callable[[], Any]:
    """
    Returns a callable that cycles through `fns` on each invocation.

    Handy to prevent accidental caching across iterations without including input generation
    inside the timed region (pre-build a small pool of closures with different inputs).
    """
    if not fns:
        raise ValueError("cycle_callables requires a non-empty list of callables")
    i = 0
    n = len(fns)

    def run():
        nonlocal i
        out = fns[i]()
        i = (i + 1) % n
        return out

    return run


def bench_prepare_run(
    *,
    prepare: Callable[[], Any] | None,
    run: Callable[[], Any],
    warmup: int = 10,
    iters: int = 50,
    amortize_iters: int = 50,
    prepare_each_iter: bool = False,
) -> dict[str, float]:
    """
    Benchmark the prepare/run contract.

    Returns a dict with:
      - hot_cuda_ms, hot_wall_ms: steady-state run() after one-time prepare()
      - amortized_wall_ms: (prepare + K*run)/K, wall-clock (K=amortize_iters)

    If prepare_each_iter=True, we time (prepare + run) per iteration as full_step_{cuda,wall}_ms.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("bench_prepare_run requires CUDA (run inside Modal / on a GPU host).")

    if prepare_each_iter:
        if prepare is None:
            raise ValueError("prepare_each_iter=True requires a non-None prepare().")

        def step():
            prepare()
            return run()

        return {
            "full_step_cuda_ms": time_cuda_events(step, warmup=warmup, iters=iters),
            "full_step_wall_ms": time_wall_ms(step, warmup=warmup, iters=iters),
        }

    # One-time prepare (cacheable) path.
    if prepare is not None:
        prepare()

    hot_cuda = time_cuda_events(run, warmup=warmup, iters=iters)
    hot_wall = time_wall_ms(run, warmup=warmup, iters=iters)

    if prepare is None:
        amort_wall = hot_wall
    else:
        # Warm up both prepare and run so any kernels/caches are initialized.
        prepare()
        for _ in range(warmup):
            run()
        torch.cuda.synchronize()

        # Measure wall time of (prepare + K*run)/K.
        t0 = perf_counter()
        prepare()
        for _ in range(amortize_iters):
            run()
        torch.cuda.synchronize()
        t1 = perf_counter()
        amort_wall = (t1 - t0) * 1000.0 / amortize_iters

    return {
        "hot_cuda_ms": hot_cuda,
        "hot_wall_ms": hot_wall,
        "amortized_wall_ms": amort_wall,
    }
