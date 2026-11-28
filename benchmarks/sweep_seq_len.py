"""Sequence-length sweep over naive / SDPA / triton_dense / triton_flash.

Usage (from the repo root):
    python -m benchmarks.sweep_seq_len
    python -m benchmarks.sweep_seq_len --seq-lens 512 1024 2048 --heads 8 --head-dims 64
    python -m benchmarks.sweep_seq_len --kernels triton_dense triton_flash sdpa

Results are appended to results/csv/dense_attention.csv.
"""

from __future__ import annotations

import argparse
import datetime as dt
import faulthandler
import sys

import torch

from benchmarks.benchmark_utils import (
    DTYPES,
    REPO_ROOT,
    append_csv,
    attention_flops,
    benchmark,
    env_info,
    free_vram_bytes,
    get_device,
    make_qkv,
)
from kernels.dense.torch_reference import naive_attention, reference_attention, sdpa_attention

KERNELS = {"naive": naive_attention, "sdpa": sdpa_attention}
try:
    from kernels.dense.triton_dense import triton_dense_attention

    KERNELS["triton_dense"] = triton_dense_attention
except ImportError:
    pass
try:
    from kernels.flash.triton_flash import triton_flash_attention

    KERNELS["triton_flash"] = triton_flash_attention
except ImportError:
    pass

# Kernels that materialize N x N matrices; check memory before running
QUADRATIC_MEM_KERNELS = {"naive", "triton_dense"}

FIELDS = [
    "timestamp", "kernel", "B", "H", "N", "D", "dtype", "status",
    "mean_ms", "median_ms", "p95_ms", "min_ms", "std_ms", "iters",
    "peak_mem_mb", "extra_mem_mb", "tflops", "max_abs_err",
    "gpu", "gpu_mem_mb", "driver", "torch", "torch_cuda", "triton", "python", "platform",
    "git_commit", "git_dirty",
]

# The reference is O(N^2) in memory; only check error up to this N
ERR_CHECK_MAX_N = 2048


def naive_mem_estimate(B, H, N, dtype) -> int:
    """Estimated extra memory for naive / triton_dense: S and P, each [B, H, N, N]."""
    return 2 * B * H * N * N * torch.empty((), dtype=dtype).element_size()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384, 32768])
    p.add_argument("--heads", type=int, nargs="+", default=[8, 16])
    p.add_argument("--head-dims", type=int, nargs="+", default=[64, 128])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dtype", choices=list(DTYPES), default="fp16")
    p.add_argument("--kernels", nargs="+", choices=list(KERNELS), default=list(KERNELS))
    p.add_argument("--device", default="auto")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--timeout", type=int, default=180,
                   help="per-config timeout in seconds; dumps stack traces and exits (0 = no limit)")
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "csv" / "dense_attention.csv"))
    args = p.parse_args()

    device = get_device(args.device)
    dtype = DTYPES[args.dtype]
    if device.type == "cpu" and dtype != torch.float32:
        print("Using fp32 on CPU (functional check only, not for reporting)")
        args.dtype, dtype = "fp32", torch.float32

    env = env_info()
    print(f"device={device}  gpu={env.get('gpu')}  torch={env['torch']}  dtype={args.dtype}")
    B = args.batch

    for H in args.heads:
        for D in args.head_dims:
            for N in args.seq_lens:
                q, k, v = make_qkv(B, H, N, D, dtype=dtype, device=device)
                ref = None
                if N <= ERR_CHECK_MAX_N:
                    with torch.inference_mode():
                        ref = reference_attention(q, k, v)

                for name in args.kernels:
                    fn = KERNELS[name]
                    row = {
                        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                        "kernel": name, "B": B, "H": H, "N": N, "D": D, "dtype": args.dtype,
                        **env,
                    }

                    # On WSL, running out of VRAM may spill to shared memory instead of OOM; skip
                    free = free_vram_bytes(device)
                    if name in QUADRATIC_MEM_KERNELS and free is not None and naive_mem_estimate(B, H, N, dtype) > 0.9 * free:
                        res = {"status": "skipped_mem"}
                    else:
                        print(f"{name:>6} H={H:<3} D={D:<4} N={N:<6} running...", end="\r", flush=True)
                        if args.timeout > 0:
                            faulthandler.dump_traceback_later(args.timeout, exit=True, file=sys.stderr)
                        res = benchmark(fn, q, k, v, device=device, warmup=args.warmup, iters=args.iters)
                        faulthandler.cancel_dump_traceback_later()

                    row.update(res)
                    if res["status"] == "ok":
                        row["tflops"] = attention_flops(B, H, N, D) / (res["median_ms"] * 1e-3) / 1e12
                        if ref is not None:
                            with torch.inference_mode():
                                row["max_abs_err"] = (fn(q, k, v).double() - ref).abs().max().item()
                        print(
                            f"{name:>6} H={H:<3} D={D:<4} N={N:<6} "
                            f"median={res['median_ms']:9.3f} ms  p95={res['p95_ms']:9.3f} ms  "
                            f"extra_mem={res.get('extra_mem_mb', float('nan')):9.1f} MB"
                        )
                    else:
                        print(f"{name:>6} H={H:<3} D={D:<4} N={N:<6} {res['status']}")
                    append_csv(args.out, row, FIELDS)

                del q, k, v, ref
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
