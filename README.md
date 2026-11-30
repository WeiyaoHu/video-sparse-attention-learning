# Video Sparse Attention Learning

[中文](README_CN.md)

This is my personal learning repository for studying **how attention runs on GPUs and how it is optimized**, with the long-term goal of understanding sparse attention in video generation models.

The code here is for learning and practice. 

## Learning Goals

- Implement attention from scratch and understand the compute and memory traffic of each step (QKᵀ → softmax → PV)
- Understand why FlashAttention's tiling and online softmax save memory and time
- Learn block-sparse attention: how algorithmic sparsity turns into real GPU speedup
- Study sparse attention methods for video generation (e.g. Sparse VideoGen)
- Practice writing kernels in **Triton / CUDA** and profiling them with **Nsight**

## Roadmap

| Phase | Content | Status |
|---|---|---|
| Phase 0 | Environment, benchmark scripts, correctness tests | ✅ Done |
| Phase 1 | Dense attention: PyTorch naive, SDPA, Triton Dense (three-kernel version) | ✅ Done |
| Phase 2 | FlashAttention-style fused kernel (Triton, forward) | 🔄 In progress |
| Phase 3 | Block-sparse attention | Planned |
| Phase 4 | Nsight Systems / Compute profiling | Planned |
| Later | Study and try to reproduce video sparse attention methods | Long-term |

## Repository Contents

```text
kernels/dense/     Dense attention: PyTorch reference, three-kernel Triton version
kernels/flash/     FlashAttention-style fused kernel (Triton)
docs/notes/        Study notes, e.g. a line-by-line NumPy version of the flash kernel
benchmarks/        Benchmark scripts (sequence-length sweep)
tests/             Correctness tests (compared against a float64 reference)
results/           Benchmark data and figures
```

## Running

```bash
pytest tests/test_correctness.py
python -m benchmarks.sweep_seq_len
python -m benchmarks.plot_seq_len
python docs/notes/flash_numpy_walkthrough.py   # no GPU needed
```

Environment: NVIDIA RTX 4060 (8 GB) · WSL2 · PyTorch · Triton
