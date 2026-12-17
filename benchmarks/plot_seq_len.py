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

# Legend order (baselines, then the FlashAttention versions in order), short labels, and fixed
# styles so a kernel looks the same in every figure. A fast mode shares its version's colour
# with a dashed line. Unknown kernels go last with matplotlib's default colours.
STYLES = {
    # kernel: (label, colour, linestyle)
    "naive": ("naive (PyTorch)", "tab:gray", ":"),
    "triton_dense": ("Triton dense", "tab:orange", "-"),
    "sdpa": ("SDPA", "tab:blue", "-"),
    "triton_flash": ("triton_flash", "tab:green", "-"),
    "flash_attention_v1": ("v1", "tab:olive", "-"),
    "flash_attention_v2": ("v2", "tab:purple", "-"),
    "flash_attention_v3": ("v3", "tab:brown", "-"),
    "flash_attention_v3_fast": ("v3 fast", "tab:brown", "--"),
    "flash_attention_v4": ("v4 (CUDA)", "tab:red", "-"),
    "flash_attention_v4_fast": ("v4 fast (CUDA)", "tab:red", "--"),
}
# Curves that lie on top of others (memory: the flash versions all match) are drawn above them
FRONT = {"naive", "flash_attention_v3_fast", "flash_attention_v4", "flash_attention_v4_fast"}
LEGEND_COLS = 5


def legend_row_major(ax, ncol):
    """matplotlib fills legend columns first; reorder so the entries read left to right."""
    handles, labels = ax.get_legend_handles_labels()
    rows = -(-len(handles) // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=ncol, fontsize=7, handlelength=2.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(REPO_ROOT / "results" / "csv" / "dense_attention.csv"))
    p.add_argument("--H", type=int, default=8)
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--exclude", nargs="*", default=[],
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

    found = {k for k, _ in latest} - set(args.exclude)
    kernels = [k for k in STYLES if k in found] + sorted(found - set(STYLES))
    gpu = next(iter(latest.values())).get("gpu", "")
    dtype = next(iter(latest.values())).get("dtype", "")
    out_dir = REPO_ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if (args.H, args.D) == (8, 64) else f"_H{args.H}_D{args.D}"

    for col, ylabel, fname in [
        ("median_ms", "Median latency (ms)", "latency_vs_seq_len.png"),
        ("extra_mem_mb", "Peak extra memory (MB)", "memory_vs_seq_len.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4.4))
        for kern in kernels:
            pts = sorted((n, float(r[col])) for (kk, n), r in latest.items() if kk == kern and r.get(col))
            if pts:
                label, color, ls = STYLES.get(kern, (kern, None, "-"))
                ax.plot(*zip(*pts), marker="o", markersize=3.5, linewidth=1.4, label=label,
                        color=color, linestyle=ls, zorder=3 if kern in FRONT else 2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Sequence length N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"H={args.H}, D={args.D}, {dtype}, {gpu}", fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        if col == "extra_mem_mb":
            ax.text(0.02, 0.98, "Overlapping curves: naive = Triton dense (N x N matrices);\n"
                    "SDPA = triton_flash = v1-v4 (output only)", transform=ax.transAxes,
                    va="top", fontsize=7, color="0.3")
        legend_row_major(ax, LEGEND_COLS)
        fig.tight_layout()
        out = out_dir / fname.replace(".png", f"{suffix}.png")
        fig.savefig(out, dpi=160)
        print("saved", out)


if __name__ == "__main__":
    main()
