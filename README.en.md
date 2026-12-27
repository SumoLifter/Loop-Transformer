<picture>
  <source media="(max-width: 560px)" srcset="assets/loop12-mobile.svg">
  <img src="assets/loop12.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer. All 28 layers frozen, 1,025 trainable parameters.">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/gate12.md">Study</a> · <a href="results/gate12.csv">Per-item results</a> · <a href="evaluation/loop_backend/model.py">vLLM backend</a> · <a href="assets/demo-gate12.zip">12-layer demo</a>
</p>

**Freeze all 28 layers of Qwen3-0.6B, run its middle 12 layers twice with shared weights, and train a single 1,025-parameter (4,308-byte) token-wise gate.**

- **+11.60 pp on GSM8K (54.81% → 66.41%)** and +3.60 pp on MATH-500 (48.40% → 52.00%)—**+171** additional greedy solves across 1,819 problems.
- **Custom vLLM backend**: aliases shared-layer weights to one backbone with separate per-pass logical KV slots and **CUDA Graph** support.

## Results

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-scores-mobile.svg">
  <img src="assets/gate12-scores.svg" width="100%" alt="GSM8K rises 54.81% to 66.41%, MATH-500 48.40% to 52.00%, +171 solved.">
</picture>

## Recurrence and Inference Architecture

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-path-en-mobile.svg">
  <img src="assets/gate12-path-en.svg" width="100%" alt="Layers 1–8 once, 9–20 twice with shared weights, 21–28 once.">
</picture>

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-gate-en-mobile.svg">
  <img src="assets/gate12-gate-en.svg" width="100%" alt="The gate reads pre-loop hidden states and scales pass one per token.">
</picture>

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-deploy-en-mobile.svg">
  <img src="assets/gate12-deploy-en.svg" width="100%" alt="Loads one Qwen backbone plus 4,308 bytes of gate weights with separate per-pass KV caches.">
</picture>

The learned gate uses 1,024 weights + 1 bias (3.71% validation mean, no LoRA). Our [custom vLLM adapter](evaluation/loop_backend/prior_model.py) aliases shared weights across logical KV slots so batched decoding runs natively with CUDA Graphs.

## Key Ablations

<picture>
  <source media="(max-width: 620px)" srcset="assets/gate12-ablations-en-mobile.svg">
  <img src="assets/gate12-ablations-en.svg" width="100%" alt="Controlled ablations: small-first order +96, per-token gate +91, single 1,025-param gate beats dual after continuation (1,131 vs 1,124).">
</picture>

[Full study & length-controlled reruns](docs/gate12.md) · [Per-item results](results/gate12.csv)

## Run Locally and Verify

```bash
python scripts/verify_gate12.py
```

<details>
<summary><strong>Gate equations, 12-layer local demo, and batched vLLM reproduction</strong></summary>

```text
g  = sigmoid(w · LayerNorm(h) + b)      # zero-init weights, bias −3
h₁ = h  + g       × (F₁(h)  − h)        # token-wise pass-one scale
h₂ = h₁ + 0.95264 × (F₂(h₁) − h₁)       # fixed sigmoid(3) pass-two scale
```

12-layer Transformers demo (place official Qwen3-0.6B in `models-local/base`; add `--cpu` for CPU):

```bash
python -m zipfile -e assets/demo-gate12.zip runs
python -B runs/gate12/rebuild.py models-local/base runs/loop12
python -B runs/gate12/ask_single.py runs/loop12 "What is the sum of 25 and 17?"
```

[Batched vLLM reproduction](docs/reproduce.md) · [14-layer study](docs/experiments.md) · [vLLM entry](evaluation/loop_backend/model.py) · [Transformers model](models/main/modeling_loop_qwen3.py) · [Training](training/train_gate.py) · [Licenses](NOTICE.md)

</details>
