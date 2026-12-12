<picture>
  <source media="(max-width: 560px)" srcset="assets/loop-mobile.svg">
  <img src="assets/loop.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer。中间 14 层执行两轮，28 层权重共调用 42 次。">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/reproduce.md">复现指南</a> · <a href="models/main/modeling_loop_qwen3.py">模型实现</a>
</p>

**把 Qwen3-0.6B 的中间 14 层再跑一遍，能多答对几道数学题？** 我们让中间层共享权重、连续执行两轮。训练时冻结主干，用 1,000 条样本完成 63 步更新，只训练首轮门控的 **1,025 个参数**。

## 数学评测

<picture>
  <source media="(max-width: 640px)" srcset="assets/results-mobile.svg">
  <img src="assets/results.svg" width="100%" alt="1,869 道数学题，官方模型答对 992 道，Loop 一轮答对 1,032 道，两轮答对 1,050 道。">
</picture>

在 1,869 道数学题上，两轮 Loop 比官方 Qwen3-0.6B **多答对 58 道**，准确率从 53.08% 提至 56.18%。固定训练后的权重，再跑一轮中间层，GSM8K、MATH500 和应用题分别多答对 13、2、3 道，合计 **净增 18 道**。

<details>
<summary><strong>查看三个数学题集的成绩与评测设置</strong></summary>

| 题集 | 官方 | 一轮 | 两轮 |
| :-- | --: | --: | --: |
| GSM8K / 1,319 | 723 | 763 | **776** |
| MATH500 / 500 | 242 | 242 | **244** |
| 应用题 / 50 | 27 | 27 | **30** |
| **数学合计 / 1,869** | **992** | **1,032** | **1,050** |

数学评测关闭 thinking，每题贪心生成一次，最多输出 2,048 个 token。官方模型的归档回答按同一规则重新评分。Loop 的两组结果来自同一份模型权重，推理时分别设置 `--loops 1` 和 `--loops 2`。

[逐题对错](results/main.jsonl) · [评测配置](configs/benchmark.json) · [配对分析](docs/experiments.md)

</details>

## 同一组层怎样跑两轮？

<picture>
  <source media="(max-width: 640px)" srcset="assets/depth-mobile.svg">
  <img src="assets/depth.svg" width="100%" alt="前 7 层执行一次，中间 14 层每轮经过一次残差门。第二轮复用相同的 14 层权重，最后执行后 7 层。">
</picture>

1. **共享权重**　前后各 7 层只跑一次。第 8–21 层先处理当前输入，再把首轮更新后的状态作为第二轮输入。这样，28 层权重就能支撑 **42 层计算**。
2. **控制写回比例**　首轮门控读取每个 token 的 1,024 维输入，算出一个标量，决定保留多少更新量。在 200 道留出题上，首轮平均写回 **88.46%**，第二轮固定写回 **4.74%**。
3. **分开保存 KV 缓存**　两轮复用同一组注意力权重。生成下一个 token 时，每一轮都从自己的缓存中读取此前计算的键和值。

<details>
<summary><strong>查看门控公式和参数量</strong></summary>

设 `h` 是某个 token 进入共享层前的状态，`F(h)` 是它通过 14 层后的状态。门控对两者的差值进行缩放。

```text
g = sigmoid(w · LayerNorm(h) + b)
h_out = h + g × (F(h) − h)
```

首轮只更新 1,024 个线性权重和 1 个偏置。第二轮的权重固定为零，偏置固定为 −3，所以每个 token 都得到相同的 `sigmoid(−3)`。

我们固定首轮权重，把第二道门替换为常数，并用 3 条提示和 2 种精度做了 6 次对比。每次预测下一个 token 时，替换前后的全词表 logits 都完全一致。[单门实现](models/single/modeling_loop_qwen3.py) · [实验记录](docs/experiments.md)

</details>

[完整架构图](assets/architecture.png) · [Transformers 实现](models/main/modeling_loop_qwen3.py) · [vLLM 适配](evaluation/loop_backend/model.py) · [训练配置](configs/train.json)

## 如何用 6.34 KiB 的门控权重恢复模型？

主干保持冻结，仓库只需额外保存 [6,494 字节的门控权重](weights/main.safetensors)。导出脚本校验官方基座、门控和分词器文件，再把它们组装成可直接加载的 Transformers 模型。我们用发布的门控权重恢复了主模型，权重文件的 **SHA-256 与实验归档完全一致**。

<details>
<summary><strong>用同一道题对比一轮和两轮生成</strong></summary>

按[复现指南](docs/reproduce.md)安装依赖，将指定版本的官方权重放在 `models-local/base/`，然后在仓库根目录运行下列命令。

```bash
python scripts/export_model.py --base models-local/base --variant main --output runs/main
python scripts/generate.py --model runs/main --loops 1 --prompt "What is 7 times 8?"
python scripts/generate.py --model runs/main --loops 2 --prompt "What is 7 times 8?"
```

[模型导出](scripts/export_model.py) · [单题生成](scripts/generate.py) · [权重校验值](weights/manifest.json)

</details>

## 本地核验

在仓库根目录运行以下命令，只用 Python 标准库就能从逐题记录复算数学成绩和第二轮的净增题数。

```bash
python scripts/verify_results.py --study main --compare main-k1 main-k2
```

要从模型生成开始复现，可以直接使用公开的 GSM8K 测试集。[复现指南](docs/reproduce.md)提供了 12 题试跑和 1,319 题全量评测的命令，以及使用本地数据重训门控的步骤。

[训练入口](training/train_gate.py) · [数学评测](evaluation/run.py) · [逐题核验](scripts/verify_results.py) · [许可说明](NOTICE.md)
