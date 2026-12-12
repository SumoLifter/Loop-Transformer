<picture>
  <source media="(max-width: 560px)" srcset="assets/loop-mobile.svg">
  <img src="assets/loop.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer. Two passes through the middle 14 layers give 42 layer calls using 28 sets of layer weights.">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/reproduce.md">Reproduction</a> · <a href="models/main/modeling_loop_qwen3.py">Model code</a>
</p>

**Can Qwen3-0.6B solve more math problems by running its middle 14 layers twice?** We reused the same weights across both passes and froze the backbone. Over 63 updates on 1,000 examples, we trained just **1,025 parameters** in the first gate.

## Math results

<picture>
  <source media="(max-width: 640px)" srcset="assets/results-mobile.svg">
  <img src="assets/results.svg" width="100%" alt="Out of 1,869 math problems, official Qwen3-0.6B solved 992. Loop solved 1,032 with one pass and 1,050 with two.">
</picture>

Across 1,869 math problems, two-pass Loop solved **58 more** than official Qwen3-0.6B, raising accuracy from 53.08% to 56.18%. With the trained weights held fixed, adding the second pass yielded 13 more solves on GSM8K, two on MATH500 and three on the application set, a **net gain of 18**.

<details>
<summary><strong>Scores on the three math sets and evaluation settings</strong></summary>

| Benchmark | Official | 1 pass | 2 passes |
| :-- | --: | --: | --: |
| GSM8K / 1,319 | 723 | 763 | **776** |
| MATH500 / 500 | 242 | 242 | **244** |
| Application / 50 | 27 | 27 | **30** |
| **Math / 1,869** | **992** | **1,032** | **1,050** |

We disabled thinking and decoded greedily once per problem with a 2,048-token output limit. We rescored archived answers from the official model with the same grader. Both Loop runs used the same checkpoint with `--loops 1` or `--loops 2` at inference.

[Item-level scores](results/main.jsonl) · [Evaluation settings](configs/benchmark.json) · [Paired analysis](docs/experiments.md)

</details>

## How do the same layers run twice?

<picture>
  <source media="(max-width: 640px)" srcset="assets/depth-mobile.svg">
  <img src="assets/depth.svg" width="100%" alt="Seven layers run once. Layers 8 through 21 run twice with a residual gate after each pass. The final seven layers run once.">
</picture>

1. **Share the weights.** The first and last seven layers run once. Layers 8–21 process the input, then process the updated state again. This gives **42 layer calls** from 28 physical layers.
2. **Scale the update.** The first gate reads each token’s 1,024 input features and selects a fraction of the update to keep. That fraction averaged **88.46%** on 200 held-out problems. The second gate keeps a fixed **4.74%**.
3. **Keep separate KV caches.** Both passes share the attention weights. When generating the next token, each pass reads the keys and values it computed for earlier tokens.

<details>
<summary><strong>Gate equation and parameter count</strong></summary>

For one token, let `h` be the state entering the shared block and `F(h)` the state after 14 layers. The gate scales the difference between them.

```text
g = sigmoid(w · LayerNorm(h) + b)
h_out = h + g × (F(h) − h)
```

We updated 1,024 linear weights and one bias in the first gate. The second gate has fixed zero weights and a bias of −3, so every token receives the same coefficient, `sigmoid(−3)`.

We kept the first gate fixed and replaced the second with a constant. Across three prompts and two precision settings, all six comparisons produced identical next-token logits over the entire vocabulary. [Single-gate model](models/single/modeling_loop_qwen3.py) · [Experiment notes](docs/experiments.md)

</details>

[Full diagram (Chinese)](assets/architecture.png) · [Transformers model](models/main/modeling_loop_qwen3.py) · [vLLM adapter](evaluation/loop_backend/model.py) · [Training settings](configs/train.json)

## How do you restore the model with 6.34 KiB of gate weights?

Freezing the backbone lets us distribute the main model’s gates in a [6,494-byte file](weights/main.safetensors). The export script verifies the official checkpoint, gates and tokenizer before assembling a Transformers model. We restored the main model from the released gates and **matched the SHA-256 hash of the archived weights**.

<details>
<summary><strong>Compare one and two passes on the same prompt</strong></summary>

Follow the [reproduction guide](docs/reproduce.md) to install the dependencies and place the pinned Qwen3 weights in `models-local/base/`. From the repository root, run the following commands.

```bash
python scripts/export_model.py --base models-local/base --variant main --output runs/main
python scripts/generate.py --model runs/main --loops 1 --prompt "What is 7 times 8?"
python scripts/generate.py --model runs/main --loops 2 --prompt "What is 7 times 8?"
```

[Export](scripts/export_model.py) · [Generation](scripts/generate.py) · [Checksums](weights/manifest.json)

</details>

## Verify locally

From the repository root, use the Python standard library to recompute the scores and the net gain from the second pass.

```bash
python scripts/verify_results.py --study main --compare main-k1 main-k2
```

To run a fresh evaluation, start with the public GSM8K test set. The [reproduction guide](docs/reproduce.md) covers a 12-problem trial, the full 1,319-problem run and gate training with local inputs.

[Training](training/train_gate.py) · [Math evaluation](evaluation/run.py) · [Score verification](scripts/verify_results.py) · [Licenses](NOTICE.md)
