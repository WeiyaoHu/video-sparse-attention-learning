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
| Phase 2 | FlashAttention-style fused kernel (Triton, forward) | ✅ Done |
| Phase 3 | Block-sparse attention | Planned |
| Phase 4 | Nsight Systems / Compute profiling | Planned |
| Later | Study and try to reproduce video sparse attention methods | Long-term |

## Results

### Phase 1: Dense attention

![Attention: PyTorch ops vs. my Triton kernels](docs/images/attention_3versions.png)

The PyTorch naive version and my two Triton versions (dense v0 with safe softmax, dense v1 with online softmax) compute the same attention; they differ in how many kernels they launch and how many times the N × N score matrix goes through GPU memory.

My Triton dense attention is 1.3–1.9× faster than naive PyTorch, but it still stores the N × N matrices, so its extra memory grows as O(N²) and beyond N = 8K it no longer fits in the 8 GB of GPU memory. PyTorch SDPA uses a fused kernel and keeps scaling, which is what motivates the FlashAttention-style kernel in Phase 2.

### Phase 2: FlashAttention-style fused kernel

`triton_flash` fuses QKᵀ, softmax and PV into a single kernel. It walks over K/V in tiles and keeps a running max and sum (online softmax), so the N × N score matrix is never written to GPU memory. It passes the same correctness tests as the other kernels (FP32 / FP16 / BF16, D = 64 and 128, sequence lengths that are not a multiple of the block size, and block masks).

<p align="center">
  <img src="results/figures/latency_vs_seq_len.png" width="49%">
  <img src="results/figures/memory_vs_seq_len.png" width="49%">
</p>

Measured on an RTX 4060 (H = 8, D = 64, FP16):

- **Memory:** extra memory grows only as O(N), the same as SDPA (32 MB at N = 32K, versus 2 GB for Triton dense at N = 8K), so it runs all the way to N = 32K.
- **Speed:** about 3.5× faster than Triton dense at N = 8K, and only 1–12% slower than PyTorch SDPA for N ≥ 2048.
- **Open issue:** at D = 128 it is still about 1.5× slower than SDPA; the block sizes are hard-coded and not yet tuned for that case.

## Repository Contents

```text
kernels/dense/     Dense attention: PyTorch reference, three-kernel Triton version
kernels/flash/     FlashAttention-style fused kernel (Triton, forward)
benchmarks/        Benchmark scripts (sequence-length sweep)
tests/             Correctness tests (compared against a float64 reference)
results/           Benchmark data and figures
```

Environment: NVIDIA RTX 4060 (8 GB) · WSL2 · PyTorch · Triton
