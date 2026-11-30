# Loop Transformer · Qwen3-0.6B

**中文** · [English](README.en.md) · [实验与失败分析](docs/experiments.md) · [复现指南](docs/reproduce.md)

把 Qwen3-0.6B 的中间 14 层再执行一轮，能多答对多少题？我们冻结主干，用 1,000 条样本只训练首轮 Gate 的 **1,025 个参数**。在 1,869 道数学题上，官方模型答对 **992** 道，改造后答对 **1,050** 道；固定改造后的权重，仅开启第二轮，净增 **18** 道。

![Qwen3-0.6B 的原始架构、共享层与逐 token 残差门](assets/architecture.png)

### 架构改了哪里

- **共享中间层。** 前后各 7 层执行一次，中间 14 层共享权重、执行两次。28 层权重支撑 42 层计算，两轮分别保存 KV 缓存。
- **控制每轮写回。** 首门为逐 token 标量残差门。它读取当前 token 的 1,024 维隐藏状态，计算 `g = sigmoid(w · LayerNorm(h) + b)`，按 `h + g × (F(h) − h)` 写回。主模型只训练首门，第二轮固定写回约 4.74%。

### 成绩与取舍

| 模型 | GSM8K /1,319 | MATH500 /500 | 应用题 /50 | 数学合计 /1,869 |
|---|---:|---:|---:|---:|
| 官方 Qwen3-0.6B | 723 | 242 | 27 | 992 |
| 已训练首门，一轮 | 763 | 242 | 27 | 1,032 |
| **同一权重，两轮** | **776** | **244** | **30** | **1,050** |

固定权重多跑一轮，121 道由错变对，103 道由对变错。V100 单卡固定生成 128 token，中位耗时从 891 ms 增至 1,228 ms。单 Gate 简化版独立训练后答对 1,042 道，同轮重训对照为 1,044 道。[代码与指令成绩、Gate 消融和失败分析](docs/experiments.md)

### 快速开始

只用 Python 标准库，就能从逐题对错复算主表和两轮的净收益。

```bash
python scripts/verify_results.py --study main --compare main-k1 main-k2
```

从官方基座恢复模型、运行公开 GSM8K、导入私有样本重训的命令见[复现指南](docs/reproduce.md)。[模型实现](models/main/modeling_loop_qwen3.py) · [训练入口](training/train_gate.py) · [数学评测入口](evaluation/run.py) · [许可证](NOTICE.md)
