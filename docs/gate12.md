# 只训练 Gate 的数学实验

[中文首页](../README.md) · [English](../README.en.md) · [逐题正误](../results/gate12.csv) · [复算脚本](../scripts/verify_gate12.py)

## 多答对的 171 道题来自哪里？

在 GSM8K 上，首门版本把 236 道错题改对，同时把 83 道对题改错。净增 153 道。在 MATH-500 上改对 57 道、改错 39 道，净增 18 道。

| 对照 | GSM8K / 1,319 | MATH-500 / 500 | 总计 / 1,819 |
|---|---:|---:|---:|
| 官方 Qwen3-0.6B | 723 | 242 | 965 |
| 已发布的 14 层循环 | 776 | 244 | 1,020 |
| 首页的 12 层循环 | 876 | 260 | 1,136 |

本页只使用两个公开测试集。早期报告的 1,869 道还包含 50 道项目应用题。官方输出沿用发布版重判结果，运行引擎和分批方式可能有差异。上述分差衡量整套方案的表现。要区分某个设计的贡献，下面分别比较写入顺序和第二道门。

## 第一遍写入的幅度

第 8 至 21 层执行两遍，两组都冻结 28 层主干。第一道门按位置给出比例，第二道门固定。两组使用相同的 1,000 条训练样本，以及相同的训练顺序、更新次数和输出上限。

| 记录编号 | 首门初值 | 第二遍固定值 | 单题上限 | 实际总输出词元 | GSM8K | MATH-500 |
|---|---:|---:|---:|---:|---:|---:|
| large_first | 95.26% | 4.74% | 2,048 | 604,939 | 772 | 240 |
| small_first | 4.74% | 95.26% | 2,048 | 752,304 | 847 | 261 |
| small_first_650 | 4.74% | 95.26% | 650 | 603,790 | 844 | 211 |

两遍的初始安排一起交换，模型在两套题中多答对 75 和 21 道。实际输出也增加了约 24%。第三行沿用第二行的权重，缩短上限再生成。与第一行相比，总输出相差不到 0.2%，GSM8K 多对 72 道，MATH-500 少对 29 道。两套题对输出长度的反应不同。真实生成时间和总运算量仍取决于每道题的长度。

## 第一次更新为什么要按位置决定？

把 small_first 的第一道门替换成统一的验证均值 3.74%，得到 mean_first。这个设置在 GSM8K 答对 781 道，在 MATH-500 答对 236 道。恢复逐位置门，改对 234 道、改错 143 道，净增 91 道。总输出从 611,786 增加到 752,304 个词元。这个比较固定了权重和单题上限。上一节的 650 限长重跑单独检验了写入顺序。

## 第二遍要不要自己学？

固定重复区间为第 9 至 20 层。两种设置从相同主干、相同首门初值和相同的 95.26% 第二遍初值出发，每次训练用同样的 1,000 条样本、相同的微批次顺序和 63 步更新。随机种子为 20261126。两组都使用 146,806 个监督词元，门的峰值学习率为 0.0003。

| 记录编号 | 第一遍验证均值 | 第二遍 | 训练参数 | 总输出词元 | GSM8K | MATH-500 |
|---|---:|---:|---:|---:|---:|---:|
| fixed12 | 3.47% | 固定 95.26% | 1,025 | 745,471 | 867 | 257 |
| dual12 | 3.48% | 验证均值 86.79% | 2,050 | 734,349 | 872 | 256 |

两道门都学习时，在 GSM8K 上改对 78 道、改错 73 道，在 MATH-500 上改对 36 道、改错 37 道。合计多对 4 道。

### 让两组都继续学习同样的 304 份解法

两组分别从上表的 `fixed12` 和 `dual12` 继续，各更新 19 步。两组读取同一份训练文件，19 步中的样本顺序、学习率、输入长度和监督位置均一致。每组共 102,692 个监督词元，峰值学习率为 0.00015。28 层权重始终冻结。

| 续训记录 | 第一遍均值 | 第二遍 | 输出词元 | 达到长度上限的题数 | GSM8K | MATH-500 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed304 | 3.71% | 固定 95.26% | 741,504 | 54 | 871 | 260 | 1,131 |
| dual304 | 3.74% | 平均 88.76% | 746,943 | 67 | 863 | 261 | 1,124 |

双门从 1,128 道降到 1,124 道。它在 GSM8K 少答对 9 道，MATH-500 多答对 5 道。同期单门从 1,124 道升到 1,131 道。

只看续训后的两组，换成双门改对了 94 道，也改错了 101 道，合计少答对 7 道。差值为 −0.38 个百分点。按题集分层、保持题号配对做 20,000 次重抽样，95% 区间为 −1.87 至 +1.10 个百分点。这个区间包含零，现有结果还无法确认任何一方稳定领先。

首页模型 `gate12` 的起点是 `center12`。它的 1,136 道用于选型，第二道门的收益用同轮的 `fixed304` 和 `dual304` 来算。

## 首页 1,025 个参数的训练过程

1. 从 Qwen3-0.6B 开始，冻结全部主干。将第 9 至 20 层重复执行两次，首门权重置零，偏置从 −3 开始训练。第二遍固定采用 95.26% 的新变化。
2. 使用 1,000 条多领域样本训练 63 步，得到 `center12`。它在两套题上分别答对 871 和 259 道。它和上表的 `fixed12` 出自不同训练程序，第二道门的比较使用同轮的 `fixed12`。
3. 让此前的 14 层循环模型在 1,800 道训练题上每题作答两次。从一对答案中选出一份正确、一份明确错误且长度可比的 304 对，只取其中的正确解法。用这些解法继续监督训练首门 19 步，峰值学习率为 0.00015。最终配置为 `gate12`，即研究归档中的 `preferred_gate12`。

首门按位置计算。3.71% 是在 200 条验证样本的 45,947 个预测位置上计算的平均值。相同的中间层权重被调用两次，每遍使用独立的历史缓存。主干、注意力和前馈网络都没有更新，未使用 LoRA。

## 评测范围与复算

1,819 题每题贪心生成一次，关闭思考模式。除标明的 650 条件外，每题最多生成 2,048 个词元。两套公开测试集在研究过程中多次用于筛选。另留 1,200 题做过复查的配置还调整了注意力，其复查成绩属于另一项实验。

逐题表仅包含原始题号和正误。1 表示答对，0 表示答错。复算脚本检查两套题的题号、列值和答对数，逐题对照本仓库原有的 [main.jsonl](../results/main.jsonl)，然后统计成对变化。

```bash
python scripts/verify_gate12.py
```

[12 层单题演示](../assets/demo-gate12.zip)包含首门、模型配置和本地加载代码。演示程序用 Transformers 逐题生成，批量基准使用 vLLM。上面的复算只读取判分记录。[原有的训练、导出与评测](reproduce.md)对应 14 层循环。

### English summary

The featured 12-layer loop freezes Qwen3-0.6B, trains a 1,025-parameter gate for 63 steps on 1,000 examples, then continues for 19 steps on 304 correct self-generated solutions. It uses a fixed second update of 95.26%. The 3.71% first-pass mean was measured over 45,947 validation positions. Both benchmarks use one greedy answer per problem, with thinking disabled and a 2,048-token cap unless marked otherwise.

In matched runs, training both gates led by four correct answers after 63 steps. After 19 more steps on the same 304 examples, the dual model scored 1,124 versus 1,131 for the single learned gate. It gained 94 answers and lost 101. The paired 95% interval for the accuracy difference spans −1.87 to +1.10 percentage points. The featured checkpoint comes from a separate continuation run. Both public benchmarks informed model selection. The earlier release includes inference weights for a 14-layer loop. This update adds 12-layer evaluation records and a single-question Transformers demo. The demo requires the matching official weights and tokenizer.
