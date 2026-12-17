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
| Phase 2 | FlashAttention-style fused kernel (forward, five versions) | ✅ Done |
| Phase 3 | Block-sparse attention | Planned |
| Phase 4 | Nsight Systems / Compute profiling | Partly done (Nsight Compute, Nsight Systems) |
| Later | Study and try to reproduce video sparse attention methods | Long-term |

## Results

### Phase 1: Dense attention

![Attention: PyTorch ops vs. my Triton kernels](docs/images/attention_3versions.png)

The PyTorch naive version and my two Triton versions (dense v0 with safe softmax, dense v1 with online softmax) compute the same attention; they differ in how many kernels they launch and how many times the N × N score matrix goes through GPU memory.

My Triton dense attention is 1.3–1.9× faster than naive PyTorch, but it still stores the N × N matrices, so its extra memory grows as O(N²) and beyond N = 8K it no longer fits in the 8 GB of GPU memory. PyTorch SDPA uses a fused kernel and keeps scaling, which is what motivates the FlashAttention-style kernel in Phase 2.

### Phase 2: FlashAttention-style fused kernel

`triton_flash` fuses QKᵀ, softmax and PV into a single kernel. It walks over K/V in tiles and keeps a running max and sum (online softmax), so the N × N score matrix is never written to GPU memory. It passes the same correctness tests as the other kernels (FP32 / FP16 / BF16, D = 64 and 128, sequence lengths that are not a multiple of the block size, and block masks). With the help of AI, I later wrote and tested further versions of this kernel, v1–v4: Triton autotuning, a cheaper inner loop, FP16 accumulation within a tile, and finally a kernel written directly in CUDA (instead of Triton) and tuned with Nsight Compute. The code of these versions and the step-by-step optimization log are not public for now.

<p align="center">
  <img src="results/figures/latency_vs_seq_len.png" width="49%">
  <img src="results/figures/memory_vs_seq_len.png" width="49%">
</p>

Results of `triton_flash` on an RTX 4060 (FP16, H = 8):

- **Memory:** extra memory grows only as O(N), the same as SDPA (32 MB at N = 32K, versus 2 GB for Triton dense at N = 8K), so it runs all the way to N = 32K.
- **Speed (D = 64):** about 3.5× faster than Triton dense at N = 8K, and only 4–10% slower than PyTorch SDPA for N ≥ 2048.
- **Slower at D = 128:** about 1.5× slower than SDPA, because its block sizes are hard-coded and were not tuned for D = 128. The later versions fixed this, starting with autotuning; from v3 on they are faster than SDPA (with FP16 accumulation, see below).

**Diminishing returns.** At the same precision, the gains kept shrinking: v3's large step came from switching to FP16 accumulation, which costs a little accuracy (RMS error 0.04–0.05%, versus 0.03% for SDPA), and v4, the CUDA version, saves only another 1–8% over v3 for N ≥ 8K. Overall v4 takes 16–30% less time than SDPA for N ≥ 2048. That lead comes from FP16 accumulation, not from a better kernel: I also added a strict mode that accumulates in FP32 like SDPA, and at equal precision v4 only ties with SDPA, both at about the hardware limit (FP16-accumulate tensor-core multiplies run at twice the FP32-accumulate rate on this card). FP16 accumulation also limits the value range: in the worst case, |V| above about 1000–2000 overflows. At D = 64 it already reaches about 96–98% of what this GPU's tensor cores can deliver at that precision, so further kernel tuning has little left to gain (a few percent at D = 64 and about 10% at D = 128). Going much faster means doing less work, which is why the next step is algorithm-level optimization, starting with block-sparse attention (Phase 3).

## Repository Contents

```text
kernels/dense/     Dense attention: PyTorch reference, three-kernel Triton version
kernels/flash/     FlashAttention-style fused kernel (Triton, forward)
benchmarks/        Benchmark scripts (sequence-length sweep)
tests/             Correctness tests (compared against a float64 reference)
results/           Benchmark data and figures
```

Environment: NVIDIA RTX 4060 (8 GB) · WSL2 · PyTorch · Triton · CUDA 12.4 · Nsight Compute / Systems
