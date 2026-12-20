# Video Sparse Attention Learning

[English](README.md)

这是我的个人学习仓库，用来系统地学习 **Attention 在 GPU 上是怎么执行和优化的**，最终目标是理解视频生成模型中的稀疏注意力（Sparse Attention）。

这里的代码以学习和练习为主。

## 学习目标

- 从零实现 Attention，搞清楚 QKᵀ → softmax → PV 每一步的计算和访存
- 理解 FlashAttention 的分块（tiling）和 online softmax 为什么能省显存、提速度
- 学习 Block-Sparse Attention：怎样让"算法上的稀疏"真正变成 GPU 上的加速
- 了解视频生成中的稀疏注意力方法（如 Sparse VideoGen）
- 练习用 **Triton / CUDA** 写 kernel，用 **Nsight** 做 profiling

## 学习路线

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 0 | 环境、benchmark 脚本、正确性测试 | ✅ 完成 |
| Phase 1 | Dense Attention：PyTorch naive、SDPA、Triton Dense（三 kernel 版本） | ✅ 完成 |
| Phase 2 | FlashAttention 式融合 kernel（前向，五个版本） | ✅ 完成 |
| Phase 3 | Block-Sparse Attention | 计划中 |
| Phase 4 | Nsight Systems / Compute profiling | 部分完成（Nsight Compute、Nsight Systems） |
| 之后 | 学习并尝试复现视频稀疏注意力方法 | 计划中 |

## 结果

### Phase 1：Dense Attention

![Attention：PyTorch 算子与我的 Triton kernel](docs/images/attention_3versions.png)

PyTorch naive 版本和我写的两个 Triton 版本（dense v0 用 safe softmax，dense v1 用 online softmax）计算的是同一个 attention，区别在于启动几个 kernel、N × N 的分数矩阵要在显存里来回读写几次。

我的 Triton dense attention 比 naive PyTorch 快 1.3–1.9 倍，但它仍要存下 N × N 的矩阵，额外显存按 O(N²) 增长，N 超过 8K 后 8 GB 显存就放不下了。PyTorch SDPA 用的是融合 kernel，可以继续扩展到更长的序列，这也是 Phase 2 要做 FlashAttention 式融合 kernel 的原因。

### Phase 2：FlashAttention 式融合 kernel

`triton_flash` 把 QKᵀ、softmax 和 PV 融合进一个 kernel：按块遍历 K/V，边算边维护每行的最大值和累加和（online softmax），N × N 的分数矩阵从头到尾不写回显存。它和其他 kernel 通过同一套正确性测试（FP32 / FP16 / BF16，D = 64 和 128，序列长度不是 block 整数倍的情况，以及 block mask）。之后我在 AI 的帮助下，又写了这个 kernel 的后续版本 v1–v4 并做了测试：Triton 自动调参、更省的内层循环、tile 内用 FP16 累加，以及最后直接用 CUDA（而不是 Triton）编写、用 Nsight Compute 调优的 kernel。这些版本的代码和逐步的优化记录暂不公开。

<p align="center">
  <img src="results/figures/latency_vs_seq_len.png" width="49%">
  <img src="results/figures/memory_vs_seq_len.png" width="49%">
</p>

`triton_flash` 在 RTX 4060 上的测试结果（FP16，H = 8）：

- **显存：** 额外显存只按 O(N) 增长，和 SDPA 一样（N = 32K 时 32 MB，而 Triton dense 在 N = 8K 时就要 2 GB），因此能一直跑到 N = 32K。
- **速度（D = 64）：** N = 8K 时比 Triton dense 快约 3.5 倍；N ≥ 2048 时只比 PyTorch SDPA 慢 4–10%。
- **D = 128 时较慢：** 比 SDPA 慢约 1.5 倍，因为 block 大小是写死的，没有针对 D = 128 调优。后续版本先用自动调参改善了这个问题，到 v3 已快过 SDPA（靠的是 FP16 累加，见下文）。

**收益递减：** 
在同一精度下，优化的收益越来越小：v3 那一大步来自改用 FP16 累加，代价是精度略有下降（RMS 误差 0.04–0.05%，SDPA 为 0.03%）；而 CUDA 版的 v4 在 N ≥ 8K 时只比 v3 再少用 1–8% 的时间。总体上，v4 在 N ≥ 2048 时比 SDPA 少用 16–30% 的时间。这个优势来自 FP16 累加，而不是 kernel 写得更好：我另外加了一个和 SDPA 一样全程 FP32 累加的 strict 模式，同精度下 v4 和 SDPA 只是打平，两者都基本到了硬件上限（这块卡上 FP16 累加的张量核心速度是 FP32 累加的两倍）。FP16 累加还限制了数值范围：最坏情况下 |V| 超过约 1000–2000 就会溢出。D = 64 时，它已经达到这块 GPU 的张量核心在该精度下所能提供的约 96–98%，继续调 kernel 的空间很小（D = 64 只剩几个百分点，D = 128 约 10%）。要想再大幅提速，只能减少计算量，因此下一步转向算法层的优化，先从块稀疏 attention（Phase 3）开始。

## 仓库内容

```text
kernels/dense/     Dense attention：PyTorch 参考实现、Triton 三 kernel 版本
kernels/flash/     FlashAttention 式融合 kernel（Triton，前向）
benchmarks/        测速脚本（不同 sequence length）
tests/             正确性测试（与 float64 参考结果对比）
results/           测速数据和图表
```

开发环境：NVIDIA RTX 4060（8 GB）· WSL2 · PyTorch · Triton · CUDA 12.4 · Nsight Compute / Systems
