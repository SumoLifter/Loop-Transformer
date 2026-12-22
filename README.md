<picture>
  <source media="(max-width: 560px)" srcset="assets/loop-mobile.svg">
  <img src="assets/loop.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer。中间 14 层执行两轮，28 层权重共调用 42 次。">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/experiments.md">实验详情</a> · <a href="docs/reproduce.md">复现指南</a> · <a href="models/main/modeling_loop_qwen3.py">模型实现</a>
</p>

**仅训练 1,025 个门控参数，将 Qwen3-0.6B 从 28 层扩展至 42 层深度，显著提升数学推理效果。**

冻结官方 Qwen3-0.6B 全部主干权重，让中间 14 层共享权重连续执行两轮，通过逐 token 残差门控动态调节每轮写回：

- **极低训练代价**：仅 1,000 条样本、单张 V100 不到 2 分钟，新增权重仅 **6.34 KiB**（`< 0.0002%` 参数量）。
- **显著数学提升**：1,869 道数学题净增 **+58 题**（`53.1% → 56.2%`），其中 **GSM8K 提升 +4.0 pp**（`54.8% → 58.8%`）。
- **通用无损可落地**：HumanEval 代码能力完全持平（`64/164`），并提供兼容 CUDA Graph 的自定义 vLLM 推理后端。

## 效果表现

<picture>
  <source media="(max-width: 640px)" srcset="assets/results-mobile.svg">
  <img src="assets/results.svg" width="100%" alt="1,869 道数学题，官方模型答对 992 道，Loop 一轮答对 1,032 道，两轮答对 1,050 道。">
</picture>

| 评测集 | 官方 Qwen3-0.6B | Loop 一轮 (`K=1`) | **Loop 两轮 (`K=2`)** | **相对官方** |
| :--- | :---: | :---: | :---: | :---: |
| GSM8K (1,319) | 54.8% (723) | 57.8% (763) | **58.8% (776)** | **+4.0% (+53)** |
| MATH500 (500) | 48.4% (242) | 48.4% (242) | **48.8% (244)** | **+0.4% (+2)** |
| 应用题 (50) | 54.0% (27) | 54.0% (27) | **60.0% (30)** | **+6.0% (+3)** |
| **数学合计 (1,869)** | **53.1% (992)** | **55.2% (1,032)** | **56.2% (1,050)** | **+3.1% (+58)** |

- **全线正收益**：相比官方模型净增 **+58 题**（95% 配对区间 `[+1.28, +4.87] pp`）；固定同一份权重仅开启第二轮（`K=1 → K=2`），三个数学子集全部上涨，净增 **+18 题**。
- **极简设计胜过重度微调**：仅训 1,025 个参数（`1,050` 题）显著高于全局常数门（`1,019`）、全参 SFT（`845`）和联合 LoRA 微调（`352`），充分保留了原主干的预训练能力。
- **通用能力无损**：HumanEval 代码通过数与官方完全持平（`64/164`），IFEval 指令遵循基本持平（`312` vs `317/541`）。

评测统一关闭 thinking、贪心 `pass@1`、最大输出 2,048 token。完整消融、失败分析与逐题数据见[实验详情](docs/experiments.md) · [逐题对错](results/main.jsonl) · [评测配置](configs/benchmark.json)。

## 核心技术

<picture>
  <source media="(max-width: 640px)" srcset="assets/depth-mobile.svg">
  <img src="assets/depth.svg" width="100%" alt="前 7 层执行一次，中间 14 层每轮经过一次残差门。第二轮复用相同的 14 层权重，最后执行后 7 层。">
</picture>

1. **共享层循环加深**：前后各 7 层执行一次，中间 14 层（第 8–21 层）共享权重执行两轮，不增加主干参数即实现 **42 层计算深度**。
2. **极轻量逐 token 残差门**：冻结全部主干，仅训练首轮门的 **1,025 个参数**，按每个 token 动态控制写回比例（留出集均值 **88.46%**）；第二轮固定以 **4.74%** 小步幅精修表示，训练极其稳定。
3. **原生 vLLM 推理后端**：物理显存仅保存 28 层权重，为两轮循环维护独立 KV 缓存，兼容 **CUDA Graph**；有效深度增加 50%，单张 V100 推理延迟仅增加 37.9%（`891 ms → 1,228 ms`）。

<details>
<summary><strong>查看门控公式与参数细节</strong></summary>

设 `h` 是 token 进入共享层前的状态，`F(h)` 是通过 14 层后的状态：

```text
g = sigmoid(w · LayerNorm(h) + b)
h_out = h + g × (F(h) − h)
```

首门包含 1,024 个线性权重和 1 个偏置（初始化 `w = 0, b = +3`）；第二轮固定 `w = 0, b = −3`（写回 `sigmoid(−3) ≈ 4.74%`），折叠为常数后的单门版（`4.18 KiB`）独立训练同样可达 `1,042` 题。[单门实现](models/single/modeling_loop_qwen3.py) · [实验详情](docs/experiments.md)

</details>

[完整架构图](assets/architecture.png) · [Transformers 实现](models/main/modeling_loop_qwen3.py) · [vLLM 适配](evaluation/loop_backend/model.py) · [训练配置](configs/train.json)

## 快速开始

**一键复算全部成绩**（仅需 Python 3.11 标准库）：

```bash
python scripts/verify_results.py --study main --compare official main-k2
python scripts/verify_results.py --study main --compare main-k1 main-k2
```

<details>
<summary><strong>用 6.34 KiB 门控权重还原模型并对比一轮 / 两轮生成</strong></summary>

仓库附带 [6,494 字节门控权重](weights/main.safetensors)，导出脚本会校验官方基座 SHA-256 并精确还原完整 Transformers 模型（与实验归档 SHA-256 一致）：

```bash
python scripts/export_model.py --base models-local/base --variant main --output runs/main
python scripts/generate.py --model runs/main --loops 1 --prompt "What is 7 times 8?"
python scripts/generate.py --model runs/main --loops 2 --prompt "What is 7 times 8?"
```

[模型导出](scripts/export_model.py) · [单题生成](scripts/generate.py) · [权重校验值](weights/manifest.json)

</details>

运行公开 GSM8K 全量评测或单卡复现 63 步训练见[复现指南](docs/reproduce.md)。

[训练入口](training/train_gate.py) · [数学评测](evaluation/run.py) · [逐题核验](scripts/verify_results.py) · [许可说明](NOTICE.md)
