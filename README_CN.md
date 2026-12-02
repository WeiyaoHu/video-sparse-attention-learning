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
| Phase 2 | FlashAttention 式融合 kernel（Triton，前向） | 🔄 进行中 |
| Phase 3 | Block-Sparse Attention | 计划中 |
| Phase 4 | Nsight Systems / Compute profiling | 计划中 |
| 之后 | 学习并尝试复现视频稀疏注意力方法 | 长期 |

## Phase 1 结果

![Attention：PyTorch 算子与我的 Triton kernel](docs/images/attention_3versions.png)

PyTorch naive 版本和我写的两个 Triton 版本（dense v0 用 safe softmax，dense v1 用 online softmax）计算的是同一个 attention，区别在于启动几个 kernel、N × N 的分数矩阵要在显存里来回读写几次。

<p align="center">
  <img src="results/figures/latency_vs_seq_len.png" width="49%">
  <img src="results/figures/memory_vs_seq_len.png" width="49%">
</p>

测试环境为 RTX 4060（H = 8，D = 64，FP16）。我的 Triton dense attention 比 naive PyTorch 快 1.3–1.9 倍，但它仍要存下 N × N 的矩阵，额外显存按 O(N²) 增长，N 超过 8K 后 8 GB 显存就放不下了。PyTorch SDPA 用的是融合 kernel，可以继续扩展到更长的序列，这也是 Phase 2 要做 FlashAttention 式融合 kernel 的原因。

## 仓库内容

```text
kernels/dense/     Dense attention：PyTorch 参考实现、Triton 三 kernel 版本
kernels/flash/     FlashAttention 式融合 kernel（进行中）
benchmarks/        测速脚本（不同 sequence length）
tests/             正确性测试（与 float64 参考结果对比）
results/           测速数据和图表
```

开发环境：NVIDIA RTX 4060（8 GB）· WSL2 · PyTorch · Triton
