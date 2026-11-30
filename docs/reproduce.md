# 复现指南 / Reproduction guide

从仓库根目录运行命令。核对历史成绩只需 Python 3.11 标准库。模型恢复与单条生成使用 PyTorch 和 Transformers，原始训练与基准生成在 Linux、NVIDIA V100、Python 3.11、PyTorch 2.6 的环境中验证。新建的运行目录可放在已被 Git 忽略的 `runs/`，样本与生成全文放入 `private/` 或 `runs/`。

## 1. 从逐题结果复算分数

```bash
python scripts/verify_results.py
python scripts/verify_results.py --study main --compare main-k1 main-k2
python scripts/verify_results.py --study single-gate --compare dual-fresh token-fixed
python scripts/verify_results.py --study transplant --compare donor both
```

每行由题目 ID、题集、各条件的对错组成。主表和第二轮适配实验同时保留 HumanEval 与 IFEval 的归档判分；新生成入口覆盖三个数学子集。数学合计按题计数，GSM8K 1,319 题、MATH500 500 题、项目应用题 50 题。完整分析见[实验与失败分析](experiments.md)。

## 2. 从官方权重恢复

```bash
python -m pip install -r requirements.txt
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Qwen/Qwen3-0.6B','model.safetensors',revision='c1899de289a04d12100db370d81485cdf75e47ca',local_dir='models-local/base')"
python scripts/export_model.py --base models-local/base --variant main --output runs/main
python scripts/export_model.py --base models-local/base --variant single --output runs/single
python scripts/generate.py --model runs/main --loops 2 --prompt "What is 7 times 8?"
```

`main` 使用归档首门与冻结的第二门；`single` 使用独立训练的首门和固定第二轮系数；`initial` 恢复训练起点。导出器核对官方文件的 SHA-256、共享的词嵌入和输出头、310 个主干张量以及 Gate 和 tokenizer 文件。已安装指定版本的官方模型时可直接把所在目录传给 `--base`。[固定官方版本](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [输入文件指纹](../weights/manifest.json)

| 文件 | 期望的 SHA-256 |
|---|---|
| 官方基座 model.safetensors | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| 发布 Gate 还原的主模型 model.safetensors | `c73af13fe3e312613f44df75dabcf8f774b20d2a3baf366cfd7b8246cfefc265` |
| 训练起点 model.safetensors | `9f72bfc812f62f6c658fadb5ab4e025bbce6553181b1c0c2168cc226e43a9dbb` |

## 3. 无需私有数据，运行公开 GSM8K

```bash
python -m pip install -r requirements-vllm.txt
mkdir -p private
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl -o private/gsm8k-test.jsonl
python -m evaluation.run --model runs/main --gsm8k private/gsm8k-test.jsonl --output runs/gsm8k --loops 2 --gpu-memory 0.7
```

入口校验上游测试文件的 SHA-256，再用模型自带的聊天模板渲染提示。1,319 道公开题生成的提示 token 已与归档输入逐题核对。用 `--limit 12` 可先试跑；用 `--loops 1` 和另一个输出目录做同权重对照。单 Gate 的 vLLM 入口使用两轮。生成协议为关闭 thinking、贪心 pass@1、最多 2,048 个输出 token、最大上下文 4,096，每批提交 192 个请求。结果目录含模型与输入指纹、逐题生成、评分和汇总。[上游 GSM8K](https://github.com/openai/grade-school-math) · [评测配置](../configs/benchmark.json)

## 4. 持有原始输入时重训和运行三组数学题

```bash
python scripts/import_inputs.py /path/to/repro-inputs.tar.gz --output private/inputs
python scripts/export_model.py --base models-local/base --variant initial --output runs/initial
CUDA_VISIBLE_DEVICES=0 python training/train_gate.py --initial runs/initial --data private/inputs --output runs/retrained
python -m evaluation.run --model runs/main --private-inputs private/inputs/questions.json --output runs/main-math --loops 2 --gpu-memory 0.7
```

将最后一条命令的模型改为 `runs/retrained/model` 并指定新的输出目录，即可测本次训练所得权重。导入器也接受直接包含原始文件的本地目录，用 `--subset train` 或 `--subset benchmark` 可仅导入所需部分。文件包括 1,000 条训练记录、200 条验证记录、固定微批次计划和归档评测输入。每个文件都要通过校验才写入目标目录。[输入 SHA-256](../configs/private-inputs.json)

训练固定种子 20261126、一轮数据、63 次 AdamW 更新、峰值学习率 0.0003。共处理 296,483 个输入 token、146,806 个监督 token。训练记录包含逐步学习率和损失、Gate 开度、留出集指标、最终模型指纹及逐张量冻结检查。[训练配置](../configs/train.json) · [训练入口](../training/train_gate.py)

发布验证在 V100 上用上述私有输入和公开训练入口跑完 63 步，确认仅首门的权重与偏置改变，其余 312 个张量逐位保持原值。两轮主模型和单 Gate 各完成 12 道应用题的生成与判分，均答对 8 道；一轮主模型完成 3 道。公开 GSM8K 入口另跑通 3 道，答对 2 道。归档主模型可按上表 SHA-256 精确还原；本次重训首门线性权重相对归档的最大绝对差约为 0.000171。首页全量成绩来自归档的逐题评测，本次发布验证使用小样本验证推理路径。[原始实验文件的校验值](../results/provenance.json)
