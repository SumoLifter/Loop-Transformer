<picture>
  <source media="(max-width: 560px)" srcset="assets/loop12-mobile.svg">
  <img src="assets/loop12.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer。冻结全部 28 层，只训练 1,025 个参数。">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/gate12.md">实验记录</a> · <a href="results/gate12.csv">逐题结果</a> · <a href="evaluation/loop_backend/model.py">vLLM 后端</a> · <a href="assets/demo-gate12.zip">12 层演示包</a>
</p>

**冻结 Qwen3-0.6B 全部 28 层权重，让中间 12 层共享权重算两遍，仅训练一道 1,025 参数（4,308 字节）的逐位置门控。**

- **GSM8K +11.60 pp（54.81% → 66.41%）**，MATH-500 +3.60 pp（48.40% → 52.00%），1,819 题贪心单答合计多对 **171 题**。
- **自定义 vLLM 推理后端**：单份物理权重别名 + 分遍独立逻辑 KV Cache 槽位，支持批量解码与 **CUDA Graph**。

## 评测结果

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-scores-mobile.svg">
  <img src="assets/gate12-scores.svg" width="100%" alt="GSM8K 从 54.81% 提升至 66.41%，MATH-500 从 48.40% 提升至 52.00%，合计多对 171 题">
</picture>

## 循环路径与推理架构

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-path-mobile.svg">
  <img src="assets/gate12-path.svg" width="100%" alt="第 1–8 层算一次，第 9–20 层共享权重算两遍（首门逐位置缩放，第二遍固定 95.26%），第 21–28 层算一次">
</picture>

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-gate-mobile.svg">
  <img src="assets/gate12-gate.svg" width="100%" alt="首门读取进入第 9 层前的状态，逐位置决定第一遍保留多少残差变化">
</picture>

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-deploy-mobile.svg">
  <img src="assets/gate12-deploy.svg" width="100%" alt="仅加载一份主干与 4,308 字节首门，两遍共享权重并各自维护独立 KV 缓存">
</picture>

首门仅含 1,024 维权重 + 1 个偏置（验证均值 3.71%，未使用 LoRA）；在 [自定义 vLLM 后端](evaluation/loop_backend/prior_model.py) 中，共享层别名指向同一物理权重、两遍使用独立逻辑 KV 槽位，直接兼容 CUDA Graph。

## 关键消融

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-ablations-mobile.svg">
  <img src="assets/gate12-ablations.svg" width="100%" alt="三组控制变量消融：写入顺序先小后大 +96，逐位置动态门控 +91，单门 1,025 参续训优于双门（1,131 vs 1,124）">
</picture>

[完整实验记录与限长复测](docs/gate12.md) · [逐题结果](results/gate12.csv)

## 本地运行与复算

```bash
python scripts/verify_gate12.py
```

<details>
<summary><strong>查看门控公式、12 层单题演示与 vLLM 批量复现</strong></summary>

```text
g  = sigmoid(w · LayerNorm(h) + b)      # 权重零初始化，偏置 −3
h₁ = h  + g       × (F₁(h)  − h)        # 第一遍按位置动态缩放
h₂ = h₁ + 0.95264 × (F₂(h₁) − h₁)       # 第二遍固定 sigmoid(3)
```

12 层 Transformers 单题演示（将官方 Qwen3-0.6B 放于 `models-local/base`，加 `--cpu` 可在 CPU 运行）：

```bash
python -m zipfile -e assets/demo-gate12.zip runs
python -B runs/gate12/rebuild.py models-local/base runs/loop12
python -B runs/gate12/ask_single.py runs/loop12 "What is the sum of 25 and 17?"
```

[vLLM 批量复现](docs/reproduce.md) · [14 层实验记录](docs/experiments.md) · [后端实现](evaluation/loop_backend/model.py) · [模型定义](models/main/modeling_loop_qwen3.py) · [训练入口](training/train_gate.py) · [许可说明](NOTICE.md)

</details>
