# 研究路线（详细版）

[返回 README](../README_CN.md)

各阶段当前状态见 README 的“研究路线（概要）”和“当前进度”。

---

## Phase 0 — Research Infrastructure

### 目标

建立可复现的研究环境。

### 任务

- 建立独立 GitHub Repository
- 固定软件版本
- 建立 Benchmark Harness
- 建立 Correctness Test
- 自动保存 CSV
- 记录 GPU / CUDA / PyTorch / Triton Version

### 产出

```text
benchmark_utils.py
test_correctness.py
environment.md
benchmark CSV
```

---

## Phase 1 — Dense Attention

### 目标

真正理解 Attention Baseline。

实现：

- Naive PyTorch Attention
- PyTorch SDPA
- Simple Triton Attention

重点分析：

```text
QK^T
Softmax
PV
```

必须回答：

- O(N²) 来自哪里？
- 显存在哪一步快速增长？
- GEMM、Softmax 和 Memory Traffic 分别占多大成本？

### 输出

- Sequence Length vs Latency
- Sequence Length vs Peak Memory
- Correctness Results

---

## Phase 2 — FlashAttention-style Tiling

### 目标

理解 IO-aware Attention。

实现：

- Tiled Q/K/V
- Online Softmax
- On-Chip Accumulator

重点分析：

- Tile Size
- Register Pressure
- Shared Memory
- Occupancy
- Memory Traffic

建议：

```text
BLOCK_M =
32
64
128

BLOCK_N =
32
64
128
```

### 输出

- Tile Size vs Latency
- Profiling Report
- Online Softmax 推导笔记

---

## Phase 3 — Generic Block-Sparse Attention

### 目标

真正做到：

> 只计算 Active Blocks。

Sparse Pattern：

- Local Window
- Strided
- Random Block
- Spatial-like
- Temporal-like

特别注意：

错误方式：

```text
Dense Attention
↓
Mask
```

正确方式：

```text
直接跳过 Inactive Blocks
```

研究：

- Sparsity vs Actual Speedup
- Sparse Metadata Overhead
- Load Balance
- Memory Locality
- Block Granularity

### 输出

- Sparse Attention Kernel
- Sparsity vs Speedup
- Block Size vs Speedup

---

## Phase 4 — GPU Profiling

### 目标

不仅知道“快不快”，还要知道“为什么”。

工具：

- Nsight Systems
- Nsight Compute

分析指标：

```text
SM Utilization
DRAM Throughput
L2 Hit Rate
Occupancy
Warp Efficiency
Tensor Core Utilization
Register Pressure
Kernel Launch Overhead
Synchronization Overhead
```

需要回答：

> 为什么 90% sparsity 不一定带来 10× speedup？

### 输出

一份内部技术报告：

> **Performance Characterization of Block-Sparse Attention on GPUs**

---

## Phase 5 — Video Sparse Attention

### 目标

从 Generic Sparse Attention 进入真实 Video Workload。

第一阶段主要研究：

> **Sparse VideoGen（SVG）**

需要理解：

- Video Token Organization
- Spatial Sparse Pattern
- Temporal Sparse Pattern
- Head-wise Sparse Behavior
- Online Profiling
- Layout Transformation
- GPU-Friendly Sparse Execution

### 输出

一张完整数据流：

```text
Video
 ↓
Tokenization
 ↓
Q / K / V
 ↓
Sparsity Detection
 ↓
Sparse Pattern
 ↓
Layout
 ↓
GPU Kernel
```

以及：

> Algorithm Design → Tensor Layout → GPU Execution

的对应关系。

---

## Phase 6 — 独立复现核心 Sparse Kernel

### 目标

不依赖官方实现，自己重写核心计算。

实现：

```text
1. PyTorch Reference
2. Triton Kernel
3. Optional CUDA Kernel
```

比较：

```text
Reference
vs
Official Implementation
vs
Custom Implementation
```

指标：

- Correctness
- Latency
- Peak Memory
- GPU Utilization

原则：

> 可以阅读官方实现理解思路，但核心 Kernel 必须自己重新实现。

---

## Phase 7 — 真实 Video Model Integration

### 目标

从 Synthetic Q/K/V 进入真实视频生成模型。

候选：

- Wan
- HunyuanVideo

固定：

- Prompt
- Random Seed
- Resolution
- Number of Frames
- Sampling Steps
- Precision

比较：

```text
Dense / Default Attention

Official Sparse Attention

Custom Sparse Attention
```

记录：

- Attention Latency
- End-to-End Generation Time
- Peak VRAM
- Output Quality / Similarity

---

## Phase 8 — Bottleneck Analysis

### 目标

找到真实瓶颈。

拆分：

```text
Mask Generation
Block Metadata
Layout Transformation
QK
Softmax
PV
Scatter / Gather
Kernel Launch
```

可能出现的问题：

- Sparse Block 过于分散
- Memory Coalescing 差
- Metadata Overhead
- Tensor Core 利用率低
- Register Pressure
- Load Imbalance
- Kernel Launch 过多

### 输出

- Bottleneck Breakdown
- Profiling Evidence
- Optimization Hypothesis

---

## Phase 9 — Hardware-Aware Optimization

项目必须至少尝试一个自己的优化。

### A. Hardware-Aware Block Reordering

通过重排 sparse blocks 改善：

- Memory Locality
- Coalescing
- Warp Utilization
- Load Balance

---

### B. Adaptive Tile Selection

根据以下 workload 特征选择 Tile Size：

```text
Sequence Length
Head Dimension
Sparsity
Sparse Pattern
GPU Architecture
```

可能使用：

```text
32
64
128
```

或自动调优。

---

### C. Sparse Metadata Optimization

降低：

- Indexing Overhead
- Metadata Bandwidth
- Scheduling Cost

可能方向：

- Compressed Sparse Block Metadata
- Precomputed Schedule
- Compact Block Index

---

### D. Kernel Fusion

探索融合：

```text
Layout Transformation
+
Sparse Attention
```

或者：

```text
Mask Processing
+
Attention Dispatch
```

所有 Optimization 都必须来源于 Profiling Evidence，而不是拍脑袋。

---

## Phase 10 — 正式 Benchmark

正式实验应尽量在同一 GPU 平台完成。

建议实验矩阵：

```text
Sequence Length:
2K / 4K / 8K / 16K / 32K

Head Dimension:
64 / 128

Sparsity:
50% / 75% / 87.5% / 93.75%

Block Size:
32 / 64 / 128

dtype:
FP16 / BF16
```

核心结果图：

1. Sequence Length vs Latency
2. Sparsity vs Speedup
3. Block Size vs Speedup
4. Sequence Length vs Peak Memory
5. GPU Utilization
6. Effective Bandwidth
7. End-to-End Generation Latency
8. Original vs Optimized Kernel

---

## 项目里程碑

### Milestone A — Attention Kernel Foundation

能力：

```text
Dense Attention
FlashAttention-style Tiling
Block-Sparse Attention
Triton
Nsight
```

---

### Milestone B — Research Reproduction

能力：

```text
理解 Video Sparse Attention
重写核心 Kernel
与 Official Implementation 对比
接入真实 Video Model
```

---

### Milestone C — Research Contribution

能力：

```text
发现真实性能瓶颈
↓
提出 Hardware-Aware Optimization
↓
实现
↓
Benchmark
↓
真实 Video Workload 验证
```

---

---

## Results 目录规划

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

## Technical Report 计划

最终整理一份完整 Technical Report。

建议结构：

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

建议长度：

- 6–10 页
- 图表可复现
- 清楚区分 Reproduction 和 Original Optimization
