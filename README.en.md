<picture>
  <source media="(max-width: 560px)" srcset="assets/loop12-mobile.svg">
  <img src="assets/loop12.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer. All 28 layers frozen, 1,025 trainable parameters.">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/gate12.md">Study</a> · <a href="results/gate12.csv">Per-item results</a> · <a href="assets/demo-gate12.zip">12-layer demo</a>
</p>

## 1,025 trainable parameters. An 11.60-point gain on GSM8K.

We froze all 28 layers of Qwen3-0.6B and ran its middle 12 layers twice with the same weights. One small gate learns **how much of the first pass to carry into the second, at every token.**

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-scores-mobile.svg">
  <img src="assets/gate12-scores.svg" width="100%" alt="GSM8K rises from 54.81% to 66.41%, up 11.60 percentage points. MATH-500 rises from 48.40% to 52.00%, up 3.60 points.">
</picture>

With one answer per question across **1,819 public test problems**, the model solved 153 more on GSM8K and 18 more on MATH-500. That brings the total from 965 to 1,136, **a gain of 171 correct answers**. All attention and feed-forward weights stay frozen.

## How do 28 layers do 40 layers of work?

After layer 20, the model carries the first update back to layer 9. **The same 12 layers run again.** Layers 21–28 then process the result before the model predicts the next token.

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-path-en-mobile.svg">
  <img src="assets/gate12-path-en.svg" width="100%" alt="Run layers 1–8 once, 9–20 twice and 21–28 once. Apply one gate after each complete pass through the shared layers.">
</picture>

A gate controls how much of the change to keep after each complete trip through the middle block. Pass one chooses a fraction at each position. Pass two keeps a fixed **95.26%**. Every position goes through both passes.

## How does the first gate work?

Follow one value through the block. It starts at 10 and becomes 20. If the gate chooses 4%, the model keeps 4% of the change, so **pass two starts at 10.4**.

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-gate-en-mobile.svg">
  <img src="assets/gate12-gate-en.svg" width="100%" alt="The same input feeds the block and the gate. When 10 becomes 20 and the gate returns 4%, pass two starts at 10.4.">
</picture>

The same input goes down two paths. The 12 shared layers propose a new state. A **gate** decides the fraction to keep.

Each position has 1,024 values. One weight per value and one bias give **1,025 trainable parameters**. The resulting scalar scales the change across all 1,024 values at that position.

The 4% above is an example. The first gate averaged **3.71%** on 200 validation examples.

<details>
<summary>Gate inputs and equations</summary>

The first gate reads h just before layer 9. LayerNorm normalizes the vector, a linear projection produces one number and sigmoid maps it to a fraction.

```text
g  = sigmoid(w · LayerNorm(h) + b)
h₁ = h  + g       × (F₁(h)  − h)
h₂ = h₁ + 0.95264 × (F₂(h₁) − h₁)
```

F₁ and F₂ denote two calls to layers 9–20. They share weights. The first call starts from h and the second starts from h₁. The first gate starts with zero weights and a bias of −3. The second uses a fixed value from sigmoid(3).

</details>

## What gets loaded and what runs per token?

At startup the program loads one copy of Qwen3-0.6B and **4,308 bytes** of first-gate weights. The configuration selects the shared layers. The inference code applies the fixed second fraction.

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-deploy-en-mobile.svg">
  <img src="assets/gate12-deploy-en.svg" width="100%" alt="Load the Qwen backbone and 4,308 bytes of gate weights. Use the same middle layers twice with a separate cache for each pass.">
</picture>

Consider layer 9. Both calls use the same weights. The first call reads previous positions from pass one, and the second reads previous positions from pass two. These per-pass records are the **KV caches**.

### Run the featured 12-layer loop locally

Install the [Python dependencies](requirements.txt) and place the [official Qwen3-0.6B weights and tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) in `models-local/base`. Run the first two commands once from the repository root, then replace the sample question in the last command.

```bash
python -m zipfile -e assets/demo-gate12.zip runs
python -B runs/gate12/rebuild.py models-local/base runs/loop12
python -B runs/gate12/ask_single.py runs/loop12 "What is the sum of 25 and 17?"
```

The [single-question demo](assets/demo-gate12.zip) uses Transformers. Append `--cpu` to the last command for CPU inference. We used vLLM for the two batch benchmarks. [Training and evaluation settings](docs/gate12.md)

## Why keep the first update small?

We initially kept most of the first update and used pass two for a small adjustment. Then we reversed the order. Both experiments repeated the same 14 layers and trained only the first gate.

| Update order | GSM8K / 1,319 | MATH-500 / 500 |
|---|---:|---:|
| Large first, small second | 772 | 240 |
| Small first, large second | **847** | **261** |

Reversing the order yielded **96 additional correct answers** across the two benchmarks.

## Could we just fix the first gate at 4%?

We took the second row above and replaced the first gate at every position with its validation mean of 3.74%. The score fell from **1,108 to 1,017**.

The token-specific gate solved **91 more problems**. Both runs allowed up to 2,048 tokens per answer, and the token-specific gate generated more text. [See the length-controlled rerun](docs/gate12.md).

We kept the small, token-specific first update, narrowed the loop to 12 layers and retrained the gate.

## Should the second gate learn too?

Should the second pass also choose an update fraction for each token? After 63 steps on the same 1,000 examples, learning both gates solved four more problems. We continued each run for another 19 steps on the same 304 correct solutions.

| Training | Before | After | GSM8K after | MATH-500 after |
|---|---:|---:|---:|---:|
| First gate only | 1,124 | **1,131** | **66.03%** | 52.00% |
| Both gates | **1,128** | 1,124 | 65.43% | **52.20%** |

After continuation, the two-gate model solved eight fewer GSM8K problems and one more MATH-500 problem. The lead changed hands. We kept the single learned gate with 1,025 trainable parameters.

The featured model solved 1,136 problems in a separate single-gate run. We use the matched runs above to compare the designs. [Training details and paired results](docs/gate12.md)

## Verify the scores

Recount the [per-item results](results/gate12.csv) and paired gains and losses with the Python 3.11 standard library.

```bash
python scripts/verify_gate12.py
```

<details>
<summary>Run the earlier 14-layer loop</summary>

The earlier checkpoint repeats layers 8–21. Its [6.34 KiB gate file](weights/main.safetensors) supports one or two passes.

```bash
python scripts/export_model.py --base models-local/base --variant main --output runs/main
python scripts/generate.py --model runs/main --loops 1 --prompt "What is 7 times 8?"
python scripts/generate.py --model runs/main --loops 2 --prompt "What is 7 times 8?"
```

[14-layer ablations](docs/experiments.md) · [Implementation](models/main/modeling_loop_qwen3.py) · [vLLM backend](evaluation/loop_backend/model.py) · [Training](training/train_gate.py) · [Reproduction](docs/reproduce.md) · [Licenses](NOTICE.md)

</details>
