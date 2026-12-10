"""Plot latency and extra memory vs. N from dense_attention.csv.

Usage: python -m benchmarks.plot_seq_len [--H 8] [--D 64]

H=8, D=64 writes latency_vs_seq_len.png / memory_vs_seq_len.png;
other (H, D) pairs get a _H{H}_D{D} suffix so they do not overwrite it.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Plotting needs no torch, so do not import benchmark_utils
REPO_ROOT = Path(__file__).resolve().parents[1]

# Fixed colours so a kernel looks the same in every figure
COLORS = {
    "naive": "tab:gray",
    "sdpa": "tab:blue",
    "triton_dense": "tab:orange",
    "triton_flash": "tab:green",
    "flash_attention_v1": "tab:red",
}

# Autotuned kernels: the first call per config includes the autotuner's
# ~256 MB L2-flush buffer, so their peak-memory numbers are not the kernel's own.
# flash_attention_v1 runs the same kernel as triton_flash (same memory use).
MEM_SKIP = {"flash_attention_v1"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(REPO_ROOT / "results" / "csv" / "dense_attention.csv"))
    p.add_argument("--H", type=int, default=8)
    p.add_argument("--D", type=int, default=64)
    # flash_attention_v1 is left out for now; pass --exclude with no names to include it
    p.add_argument("--exclude", nargs="*", default=["flash_attention_v1"],
                   help="kernels to leave out of the figures")
    args = p.parse_args()

    # Keep the latest run per configuration
    latest = {}
    with open(args.csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok" and int(r["H"]) == args.H and int(r["D"]) == args.D:
                latest[(r["kernel"], int(r["N"]))] = r
    if not latest:
        raise SystemExit("No matching rows in the CSV; run python -m benchmarks.sweep_seq_len first")

    kernels = sorted({k for k, _ in latest} - set(args.exclude))
    gpu = next(iter(latest.values())).get("gpu", "")
    dtype = next(iter(latest.values())).get("dtype", "")
    out_dir = REPO_ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if (args.H, args.D) == (8, 64) else f"_H{args.H}_D{args.D}"

    for col, ylabel, fname in [
        ("median_ms", "Median latency (ms)", "latency_vs_seq_len.png"),
        ("extra_mem_mb", "Peak extra memory (MB)", "memory_vs_seq_len.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for kern in kernels:
            if col == "extra_mem_mb" and kern in MEM_SKIP:
                continue
            pts = sorted((n, float(r[col])) for (kk, n), r in latest.items() if kk == kern and r.get(col))
            if pts:
                # naive and triton_dense store the same N x N matrices, so their memory
                # curves coincide; dash naive so both stay visible
                ax.plot(*zip(*pts), marker="o", label=kern, color=COLORS.get(kern),
                        linestyle="--" if kern == "naive" else "-",
                        zorder=3 if kern == "naive" else 2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Sequence length N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"H={args.H}, D={args.D}, {dtype}, {gpu}", fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = out_dir / fname.replace(".png", f"{suffix}.png")
        fig.savefig(out, dpi=160)
        print("saved", out)


if __name__ == "__main__":
    main()
