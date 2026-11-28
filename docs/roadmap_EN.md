# Research Roadmap (Detailed)

[Back to README](../README.md)

Current status of each phase is in the README sections "Research Roadmap (Summary)" and "Current Status".

---

## Phase 0 — Infrastructure

**Goal:** Build a reproducible research environment.

Tasks:

- Create project repository
- Freeze software versions
- Build benchmark harness
- Build correctness test framework
- Add CSV logging
- Record GPU / CUDA / PyTorch / Triton versions

Deliverables:

- `benchmark_utils.py`
- `test_correctness.py`
- environment documentation
- first benchmark CSV

---

## Phase 1 — Dense Attention

**Goal:** Understand the baseline computation.

Implement:

- Naive PyTorch attention
- PyTorch SDPA baseline
- Simple Triton attention

Study:

```text
QK^T
Softmax
PV
```

Questions:

- Where does the O(N²) cost come from?
- Where does memory usage explode?
- How much of the runtime is GEMM vs softmax vs memory traffic?

Deliverables:

- Latency vs sequence length
- Peak memory vs sequence length
- Correctness tests

---

## Phase 2 — FlashAttention-Style Tiling

**Goal:** Understand IO-aware attention.

Implement:

- Tiled Q/K/V processing
- Online softmax
- On-chip accumulation

Study:

- Tile size
- Register pressure
- Shared memory
- Occupancy
- Memory traffic

Example sweep:

```text
BLOCK_M = 32 / 64 / 128
BLOCK_N = 32 / 64 / 128
```

Deliverables:

- Tile size vs latency
- Profiling report
- Short note explaining online softmax

---

## Phase 3 — Generic Block-Sparse Attention

**Goal:** Compute only active blocks.

Sparse patterns:

- Local window
- Strided
- Random block
- Spatial-like
- Temporal-like

Important requirement:

> Inactive blocks must be skipped during computation, not masked after dense attention.

Study:

- Sparsity ratio vs actual speedup
- Metadata overhead
- Load balance
- Memory locality
- Block granularity

Deliverables:

- Sparse kernel
- Sparsity vs speedup plot
- Block size vs speedup plot

---

## Phase 4 — GPU Profiling

**Goal:** Explain performance instead of only measuring it.

Use:

- Nsight Systems
- Nsight Compute

Analyze:

- SM utilization
- DRAM throughput
- L2 cache behavior
- Occupancy
- Warp efficiency
- Tensor Core utilization
- Register pressure
- Kernel launch overhead
- Synchronization overhead

Deliverable:

> **Performance Characterization of Block-Sparse Attention on GPUs**

Expected key question:

> Why does 90% sparsity not necessarily produce 10× speedup?

---

## Phase 5 — Video Sparse Attention Study

**Goal:** Move from generic sparse attention to real video workloads.

Initial main reference:

- **Sparse VideoGen (SVG)**

Study:

- Video token organization
- Spatial sparse patterns
- Temporal sparse patterns
- Head-wise behavior
- Online profiling
- Layout transformation
- GPU-friendly sparse execution

Deliverables:

- Algorithm flow diagram
- Kernel execution diagram
- Notes mapping algorithm design to GPU behavior

---

## Phase 6 — Reimplement the Core Sparse Kernel

**Goal:** Independently reproduce the core computation.

Implement:

1. PyTorch reference
2. Custom Triton implementation
3. Optional CUDA implementation

Compare:

```text
Reference
vs
Official implementation
vs
Custom implementation
```

Metrics:

- Correctness
- Latency
- Peak memory
- GPU utilization

Important rule:

> Read the official implementation for understanding, but independently implement the core kernel.

---

## Phase 7 — Real Model Integration

**Goal:** Replace synthetic Q/K/V with real video generation workloads.

Candidate models:

- Wan
- HunyuanVideo

Keep inference settings fixed:

- Prompt
- Random seed
- Resolution
- Number of frames
- Sampling steps
- Precision

Compare:

```text
Dense/default attention
Official sparse implementation
Custom sparse implementation
```

Record:

- Attention latency
- End-to-end generation time
- Peak VRAM
- Output quality / similarity

---

## Phase 8 — Bottleneck Analysis

**Goal:** Identify the real limiting factor.

Break down:

```text
mask generation
block metadata
layout transformation
QK
softmax
PV
scatter/gather
kernel launch
```

Possible bottlenecks:

- Irregular block layout
- Poor memory coalescing
- Sparse metadata overhead
- Low Tensor Core utilization
- Register pressure
- Load imbalance
- Excessive kernel launch overhead

Deliverable:

- Bottleneck breakdown chart
- Profiling-based optimization hypothesis

---

## Phase 9 — Hardware-Aware Optimization

At least one original optimization must be attempted.

Candidate directions:

### A. Hardware-Aware Block Reordering

Reorder sparse blocks to improve:

- Memory locality
- Coalescing
- Warp utilization
- Load balance

### B. Adaptive Tile Selection

Select tile size based on:

- Sequence length
- Head dimension
- Sparsity
- Sparse pattern
- GPU architecture

### C. Sparse Metadata Optimization

Reduce:

- Indexing overhead
- Metadata bandwidth
- Scheduling cost

Possible methods:

- Compressed block metadata
- Precomputed schedules
- Compact block index structures

### D. Kernel Fusion

Explore fusing stages such as:

```text
layout transform
+
sparse attention
```

or

```text
mask processing
+
attention dispatch
```

Optimization must be justified by profiling evidence.

---

## Phase 10 — Formal Benchmark

Formal experiments should be run on a consistent hardware platform.

Recommended matrix:

```text
Sequence length:
2K / 4K / 8K / 16K / 32K

Head dimension:
64 / 128

Sparsity:
50% / 75% / 87.5% / 93.75%

Block size:
32 / 64 / 128

dtype:
FP16 / BF16
```

Core figures:

1. Sequence Length vs Latency
2. Sparsity vs Speedup
3. Block Size vs Speedup
4. Sequence Length vs Peak Memory
5. GPU Utilization
6. Effective Bandwidth
7. End-to-End Video Generation Latency
8. Original vs Optimized Kernel

---

## Expected Milestones

### Milestone A — Attention Kernel Foundation

Expected capabilities:

- Dense attention
- FlashAttention-style tiling
- Block-sparse attention
- Triton programming
- Nsight profiling

---

### Milestone B — Research Reproduction

Expected capabilities:

- Understand video sparse attention
- Reimplement the main kernel
- Compare against official implementation
- Integrate into a real video model

---

### Milestone C — Research Contribution

Expected capabilities:

- Identify a real performance bottleneck
- Propose a hardware-aware optimization
- Implement the optimization
- Show reproducible benchmark improvements
- Validate on real video generation workloads

---

---

## Planned Results Directory

Example:

```text
results/
├── csv/
│   ├── dense_attention.csv
│   ├── block_sparse.csv
│   ├── svg_reproduction.csv
│   └── optimized_kernel.csv
│
├── figures/
│   ├── latency_vs_seq_len.png
│   ├── memory_vs_seq_len.png
│   ├── sparsity_vs_speedup.png
│   ├── block_size_vs_latency.png
│   └── end_to_end_latency.png
│
└── profiler/
    ├── ncu/
    └── nsys/
```

---

## Technical Report Plan

A final technical report will be written with the following structure:

```text
1. Introduction
2. Background
3. Video Sparse Attention
4. GPU Kernel Design
5. Reproduction Methodology
6. Performance Characterization
7. Hardware-Aware Optimization
8. Experiments
9. Limitations
10. Conclusion
```

Target length:

- 6–10 pages
- Reproducible figures and tables
- Clear distinction between reproduced work and original optimization

---
