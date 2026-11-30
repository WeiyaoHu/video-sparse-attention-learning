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

## 仓库内容

```text
kernels/dense/     Dense attention：PyTorch 参考实现、Triton 三 kernel 版本
kernels/flash/     FlashAttention 式融合 kernel（Triton）
docs/notes/        学习笔记，例如 flash kernel 的 NumPy 逐行对照版
benchmarks/        测速脚本（不同 sequence length）
tests/             正确性测试（与 float64 参考结果对比）
results/           测速数据和图表
```

## 运行

```bash
pytest tests/test_correctness.py
python -m benchmarks.sweep_seq_len
python -m benchmarks.plot_seq_len
python docs/notes/flash_numpy_walkthrough.py   # 不需要 GPU
```

开发环境：NVIDIA RTX 4060（8 GB）· WSL2 · PyTorch · Triton
