# Loop Transformer · Qwen3-0.6B

[中文](README.md) · **English** · [Experiments](docs/experiments.md) · [Reproduction](docs/reproduce.md)

How much does a second pass through Qwen3-0.6B’s middle 14 layers help? We freeze the backbone and train **1,025 first-pass gate parameters** on 1,000 examples. The resulting model answers **1,050 of 1,869** math questions correctly, compared with **992** for the official model. Holding the trained weights fixed, the second pass adds **18** correct answers.

![The original decoder, shared 14-layer block and token-wise residual gate](assets/architecture.png)

### Architecture

Seven layers run before the shared block and seven after it. Reusing the middle fourteen gives 42 logical layer calls from 28 physical layers, with separate KV histories for the two passes. For each token the first gate reads all 1,024 hidden features, computes `g = sigmoid(w · LayerNorm(h) + b)`, and writes back `h + g × (F(h) − h)`. The second pass retains a fixed 4.74% of its candidate update.

| Model | GSM8K /1,319 | MATH500 /500 | Application /50 | Total /1,869 |
|---|---:|---:|---:|---:|
| Official Qwen3-0.6B | 723 | 242 | 27 | 992 |
| Trained gate, one pass | 763 | 242 | 27 | 1,032 |
| **Same weights, two passes** | **776** | **244** | **30** | **1,050** |

With fixed weights the second pass corrects 121 answers and loses 103. On a V100, median latency for a fixed 128-token output at batch size one rises from 891 to 1,228 ms. An independently trained single-gate version scores 1,042. Its matched dual-gate control scores 1,044. [Code and instruction results, gate ablations and failure analysis](docs/experiments.md)

### Quick start

Recompute the main results from the bundled item-level correctness flags using the Python standard library.

```bash
python scripts/verify_results.py --study main --compare main-k1 main-k2
```

Restore from the official base, run public GSM8K or retrain with separately held inputs using the commands in the [reproduction guide](docs/reproduce.md). [Model](models/main/modeling_loop_qwen3.py) · [Training](training/train_gate.py) · [Math evaluation](evaluation/run.py) · [Licensing](NOTICE.md)
