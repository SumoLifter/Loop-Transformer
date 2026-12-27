<picture>
  <source media="(max-width: 560px)" srcset="assets/loop12-mobile.svg">
  <img src="assets/loop12.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer。冻结全部 28 层，只训练 1,025 个参数。">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/gate12.md">实验记录</a> · <a href="results/gate12.csv">逐题结果</a> · <a href="assets/demo-gate12.zip">12 层演示包</a>
</p>

## 只训练 1,025 个参数，GSM8K 提升 11.60 个百分点

冻结 Qwen3-0.6B 全部 28 层，让中间 12 层算两遍。**只训练一道门，决定第一遍保留多少改动。**

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-scores-mobile.svg">
  <img src="assets/gate12-scores.svg" width="100%" alt="GSM8K 从 54.81% 提升至 66.41%，提高 11.60 个百分点。MATH-500 从 48.40% 提升至 52.00%，提高 3.60 个百分点。">
</picture>

GSM8K 和 MATH-500 共 1,819 道题，每题只答一次。相比官方模型，**合计多答对 171 道**，其中 GSM8K 多对 153 道，MATH-500 多对 18 道。

## 28 层的模型，怎么做 40 层的计算？

模型每次只预测下一小段文字。为了做这一次预测，它会把**第 9 至 20 层算两遍**。图里相同的蓝色层片代表同一组权重。

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-path-mobile.svg">
  <img src="assets/gate12-path.svg" width="100%" alt="第 1–8 层只算一次。第 9–20 层共用权重，第一遍由首门决定保留多少，第二遍固定保留 95.26%。第 21–28 层只算一次。">
</picture>

每次算完这 12 层，出口处的门都会决定保留多少变化。第一遍的比例因位置而异，平均为 **3.71%**。第二遍从更新后的状态出发，固定保留新变化的 **95.26%**。

## 第一道门怎样决定保留多少？

假设中间层把一个数从 10 算到 20。门决定采用这次变化的 4%，于是只加上 0.4。**第二遍就从 10.4 开始。**

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-gate-mobile.svg">
  <img src="assets/gate12-gate.svg" width="100%" alt="输入同时送给中间层和门。中间层把 10 算成 20，门给出 4%，下一遍就从 10 加上 10 的 4%，即 10.4 开始。">
</picture>

同一份输入分两路。**中间层算出改多少，门（Gate）决定采用其中的多少。** 门读取的是进入第 9 层之前的输入。

每个位置由 1,024 个数表示。门给每个数一个权重，再加一个偏置，合计 **1,025 个可训练参数**。这 1,024 个数的变化共用一个比例。到了下一个位置，门会重新算一个比例。

例子中的 4% 方便心算。图中的 3.71% 是在 200 条验证样本上测得的平均值。

<details>
<summary>查看公式和门的输入</summary>

第一道门读取进入第 9 层之前的状态 h。先把数值调整到统一尺度，再加权求和，最后把结果压到 0 和 1 之间。这三步分别对应 LayerNorm、线性层和 sigmoid。

```text
g  = sigmoid(w · LayerNorm(h) + b)
h₁ = h  + g       × (F₁(h)  − h)
h₂ = h₁ + 0.95264 × (F₂(h₁) − h₁)
```

F₁ 和 F₂ 代表同一组第 9 至 20 层在两遍中的计算。第一遍从 h 出发，第二遍从更新后的 h₁ 出发。第一道门的权重从零开始训练，初始偏置为 −3。第二遍采用的常数来自 sigmoid(3)，无需额外训练。

</details>

## 模型只加载一份，两遍怎样记住上文？

启动时，程序加载一份 Qwen3-0.6B 主干和一个 **4,308 字节**的首门权重文件。配置指定循环范围，推理代码在第二遍使用固定比例。

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-deploy-mobile.svg">
  <img src="assets/gate12-deploy.svg" width="100%" alt="加载一次官方模型和 4,308 字节的首门权重。每个位置依次经过 8、12、12、8 层。两遍共用中间层权重，分别读写自己的历史。">
</picture>

例如，模型读过题目后，接着生成答案的下一个小片段，称为词元。为了避免每生成一个词元都重算题目，模型会保存前文的记录，这叫 **KV 缓存**。

以第 9 层为例。两遍都用同一套权重，但**第一遍只查第一遍的记录，第二遍只查第二遍的记录**。两遍之间传递的是第一道门更新后的状态。

### 在本地运行首页的 12 层循环

准备 [Python 依赖](requirements.txt)，将[官方 Qwen3-0.6B 的权重与分词器](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)放到 `models-local/base`，从仓库根目录运行。前两行只需执行一次，最后一行可以换成自己的问题。

```bash
python -m zipfile -e assets/demo-gate12.zip runs
python -B runs/gate12/rebuild.py models-local/base runs/loop12
python -B runs/gate12/ask_single.py runs/loop12 "What is the sum of 25 and 17?"
```

[单题演示包](assets/demo-gate12.zip)使用 Transformers。最后一行加上 `--cpu` 可在 CPU 上运行。首页两套测试集使用 vLLM 批量评测。[查看训练与评测条件](docs/gate12.md)

## 为什么让第一遍少改一点？

最初我们把大部分变化留在第一遍，想让第二遍做小幅修正。后来把这个安排调了过来。中间仍然重复 14 层，两组都只训练第一道门。

| 两遍的写入顺序 | GSM8K 答对 / 1,319 | MATH-500 答对 / 500 |
|---|---:|---:|
| 第一遍多，第二遍少 | 772 | 240 |
| 第一遍少，第二遍多 | **847** | **261** |

交换顺序后，两套题合计多答对 **96 道**。

## 既然只留下约 4%，直接固定成 4% 行吗？

我们取上表第二行的同一份权重，把所有位置的第一道门都固定在这组模型的验证均值 3.74%。答对数从 **1,108 道降到 1,017 道**。

让门逐个位置做决定，多答对了 **91 道**。两组都允许每题最多写 2,048 个词元，逐位置版本实际写得更长。[查看限长重跑结果](docs/gate12.md)

这两次实验让我们保留了第一遍小幅更新、按位置决定的设计。接着，我们把共享范围缩到 12 层，重新训练第一道门。

## 第二遍也需要学习吗？

第一遍按位置决定保留多少，第二遍也这样做，会多答对多少题？用同样的 1,000 条样本训练 63 步后，两道门都学的版本领先 4 道。我们让两组继续学习同样的 304 份正确解法，再比较一次。

| 训练方式 | 续训前答对 | 续训后答对 | 续训后 GSM8K | 续训后 MATH-500 |
|---|---:|---:|---:|---:|
| 只训练第一道门 | 1,124 | **1,131** | **66.03%** | 52.00% |
| 两道门都训练 | **1,128** | 1,124 | 65.43% | **52.20%** |

续训后，双门在 GSM8K 少答对 8 道，在 MATH-500 多答对 1 道。**两次比较的领先方向发生了变化。** 我们保留了只需训练 1,025 个参数的单门设计。

页首模型来自另一轮单门训练，答对 1,136 道。两种设计的比较使用上表中同一轮训练的权重。[查看逐题变化和训练条件](docs/gate12.md)

## 复算成绩

使用 Python 3.11 标准库即可从[逐题记录](results/gate12.csv)复算两套题的分数和每组改对、改错的题数。

```bash
python scripts/verify_gate12.py
```

<details>
<summary>早期 14 层循环的运行方式</summary>

早期模型重复第 8 至 21 层。用仓库原有的 [6.34 KiB 门控权重](weights/main.safetensors)可以切换一遍和两遍。

```bash
python scripts/export_model.py --base models-local/base --variant main --output runs/main
python scripts/generate.py --model runs/main --loops 1 --prompt "What is 7 times 8?"
python scripts/generate.py --model runs/main --loops 2 --prompt "What is 7 times 8?"
```

[14 层实验与消融](docs/experiments.md) · [模型实现](models/main/modeling_loop_qwen3.py) · [vLLM 后端](evaluation/loop_backend/model.py) · [训练入口](training/train_gate.py) · [复现指南](docs/reproduce.md) · [许可说明](NOTICE.md)

</details>
