"""Benchmark utilities: input generation, timing, memory stats, CSV logging, environment info."""

from __future__ import annotations

import csv
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def make_qkv(B, H, N, D, dtype=torch.float16, device="cuda", seed=0):
    """Random Q/K/V, generated in fp32 on CPU so inputs match across devices and dtypes."""
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(B, H, N, D, generator=g) for _ in range(3))
    return tuple(t.to(device=device, dtype=dtype) for t in (q, k, v))


def attention_flops(B, H, N, D, density: float = 1.0) -> float:
    """FLOPs of the QK^T and PV GEMMs. density = 1 - sparsity."""
    return 4.0 * B * H * N * N * D * density


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(sorted_vals, p: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _raise_gpu_clocks(device: torch.device, seconds: float = 0.5) -> None:
    """Keep the GPU busy so it leaves its idle clocks.

    It idles at ~210 MHz (RTX 4060), e.g. during JIT compilation, and sub-millisecond
    kernels are too short to bring the clocks back up: they then measure ~10x too slow.
    """
    x = torch.randn(2048, 2048, device=device)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        x @ x
        _sync(device)


@torch.inference_mode()
def benchmark(fn, *args, device, warmup: int = 5, iters: int = 20, slow_threshold_s: float = 2.0, **kwargs):
    """Time fn and return latency stats and peak memory.

    Synchronizes around every iteration, reduces iterations if one run exceeds
    slow_threshold_s, and returns status="oom" instead of raising on OOM.
    """
    is_cuda = device.type == "cuda"
    result = {"status": "ok"}
    try:
        if is_cuda:
            torch.cuda.empty_cache()

        # First call includes JIT compilation and, for autotuned kernels, config search
        fn(*args, **kwargs)
        _sync(device)
        if is_cuda:
            _raise_gpu_clocks(device)
            torch.cuda.empty_cache()
            # Start counting here, so the peak excludes one-off allocations: the autotuner's
            # 256 MB L2-flush buffer and the cuBLAS workspace used by _raise_gpu_clocks
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)

        t0 = time.perf_counter()
        fn(*args, **kwargs)
        _sync(device)
        first = time.perf_counter() - t0

        if first > slow_threshold_s:
            warmup, iters = 0, min(iters, 3)

        for _ in range(warmup):
            fn(*args, **kwargs)
        _sync(device)

        times = []
        for _ in range(iters):
            _sync(device)
            t0 = time.perf_counter()
            fn(*args, **kwargs)
            _sync(device)
            times.append((time.perf_counter() - t0) * 1e3)

        times.sort()
        result.update(
            mean_ms=statistics.fmean(times),
            median_ms=_percentile(times, 0.5),
            p95_ms=_percentile(times, 0.95),
            min_ms=times[0],
            std_ms=statistics.pstdev(times),
            iters=iters,
        )
        if is_cuda:
            peak = torch.cuda.max_memory_allocated(device)
            result["peak_mem_mb"] = peak / 2**20
            result["extra_mem_mb"] = (peak - base_mem) / 2**20  # excludes inputs
    except torch.cuda.OutOfMemoryError:
        result = {"status": "oom"}
        if is_cuda:
            torch.cuda.empty_cache()
    return result


def free_vram_bytes(device: torch.device):
    """Free GPU memory in bytes, or None on non-CUDA devices."""
    if device.type != "cuda":
        return None
    free, _total = torch.cuda.mem_get_info(device)
    return free


def append_csv(path, row: dict, fieldnames) -> None:
    """Append a row, writing the header for a new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT, timeout=20).stdout.strip()
    except Exception:
        return ""


def env_info() -> dict:
    """Software/hardware info stored with every benchmark row."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda or "",
        "git_commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_run(["git", "status", "--porcelain"])),
    }
    try:
        import triton

        info["triton"] = triton.__version__
    except Exception:
        info["triton"] = ""
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**20)
        info["driver"] = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    else:
        info["gpu"] = ""
    return info
