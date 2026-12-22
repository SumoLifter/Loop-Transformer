<picture>
  <source media="(max-width: 560px)" srcset="assets/loop-mobile.svg">
  <img src="assets/loop.svg" width="100%" alt="Qwen3-0.6B · Loop Transformer. Two passes through the middle 14 layers give 42 layer calls using 28 sets of layer weights.">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/experiments.md">Experiments</a> · <a href="docs/reproduce.md">Reproduction</a> · <a href="models/main/modeling_loop_qwen3.py">Model code</a>
</p>

**Train just 1,025 gate parameters to expand Qwen3-0.6B from 28 to 42 layers of computation and significantly boost math reasoning.**

We freeze the entire official Qwen3-0.6B backbone, run its middle 14 layers twice with shared weights, and control each pass with a token-wise residual gate:

- **Minimal training cost**: 1,000 examples, under 2 minutes on a single V100, and only **6.34 KiB** of added gate weights (`< 0.0002%` of total parameters).
- **Strong math gains**: **+58** more solves across 1,869 math problems (`53.1% → 56.2%`), including **+4.0 pp on GSM8K** (`54.8% → 58.8%`).
- **No regression, vLLM-ready**: HumanEval stays flat (`64/164`), with a custom **vLLM** backend supporting CUDA Graph and independent KV caches.

## Results

<picture>
  <source media="(max-width: 640px)" srcset="assets/results-mobile.svg">
  <img src="assets/results.svg" width="100%" alt="Out of 1,869 math problems, official Qwen3-0.6B solved 992. Loop solved 1,032 with one pass and 1,050 with two.">
</picture>

| Benchmark | Official Qwen3-0.6B | Loop 1 pass (`K=1`) | **Loop 2 passes (`K=2`)** | **vs. Official** |
| :--- | :---: | :---: | :---: | :---: |
| GSM8K (1,319) | 54.8% (723) | 57.8% (763) | **58.8% (776)** | **+4.0% (+53)** |
| MATH500 (500) | 48.4% (242) | 48.4% (242) | **48.8% (244)** | **+0.4% (+2)** |
| Application (50) | 54.0% (27) | 54.0% (27) | **60.0% (30)** | **+6.0% (+3)** |
| **Math Total (1,869)** | **53.1% (992)** | **55.2% (1,032)** | **56.2% (1,050)** | **+3.1% (+58)** |

- **Consistent gains across every math subset**: **+58** overall vs. official Qwen3-0.6B (95% paired bootstrap CI `[+1.28, +4.87] pp`). Holding the trained weights fixed, enabling the second pass (`K=1 → K=2`) improves all three subsets for a net gain of **+18** solves.
- **Minimal gating beats heavier tuning**: Training only 1,025 parameters (`1,050` solves) clearly outperforms a global scalar gate (`1,019`), full-parameter SFT (`845`), and joint second-pass Attention LoRA + gate tuning (`352`), preserving the pretrained backbone representations.
- **General capabilities preserved**: HumanEval matches the official model (`64/164`), and IFEval remains nearly unchanged (`312` vs. `317/541`).

All math evaluations disable thinking and use greedy `pass@1` decoding with a 2,048-token limit. Full ablations, failure analysis, and item-level records are in [Experiments](docs/experiments.md) · [Item-level scores](results/main.jsonl) · [Evaluation settings](configs/benchmark.json).

## Method

<picture>
  <source media="(max-width: 640px)" srcset="assets/depth-mobile.svg">
  <img src="assets/depth.svg" width="100%" alt="Seven layers run once. Layers 8 through 21 run twice with a residual gate after each pass. The final seven layers run once.">
</picture>

1. **Shared-weight depth expansion**: The first 7 and last 7 layers run once, while layers 8–21 share weights across two consecutive passes—reaching **42 layers of computation** without adding backbone layer weights.
2. **Lightweight token-wise residual gate**: With the backbone frozen, only **1,025 parameters** in the first gate are trained to dynamically scale per-token updates (averaging **88.46%** on the held-out set), while the second pass applies a fixed **4.74%** refinement step for stable optimization.
3. **Custom vLLM inference backend**: Stores only 28 physical layers in GPU memory while exposing separate KV caches for both passes and supporting **CUDA Graph**—adding 50% compute depth with only a 37.9% latency increase on a single V100 (`891 ms → 1,228 ms`).

<details>
<summary><strong>Gate equation and parameter details</strong></summary>

For each token, let `h` be the hidden state entering the shared block and `F(h)` the state after the 14 layers:

```text
g = sigmoid(w · LayerNorm(h) + b)
h_out = h + g × (F(h) − h)
```

The first gate has 1,024 linear weights and 1 bias (initialized at `w = 0, b = +3`). The second gate is fixed at `w = 0, b = −3` (`sigmoid(−3) ≈ 4.74%`). Folding the second gate into a constant (`4.18 KiB`) and retraining independently still reaches `1,042` solves. [Single-gate model](models/single/modeling_loop_qwen3.py) · [Experiments](docs/experiments.md)

</details>

[Full diagram (Chinese)](assets/architecture.png) · [Transformers model](models/main/modeling_loop_qwen3.py) · [vLLM adapter](evaluation/loop_backend/model.py) · [Training settings](configs/train.json)

## Quick start

**Recompute all benchmark scores locally** (Python 3.11 standard library only):

```bash
python scripts/verify_results.py --study main --compare official main-k2
python scripts/verify_results.py --study main --compare main-k1 main-k2
```

<details>
<summary><strong>Restore the model from 6.34 KiB gate weights and compare 1 vs. 2 passes</strong></summary>

The repository ships the [6,494-byte gate file](weights/main.safetensors). The export script verifies the official Qwen3-0.6B checkpoint SHA-256 and reconstructs a ready-to-load Transformers model matching the archived weights bit-for-bit:

```bash
python scripts/export_model.py --base models-local/base --variant main --output runs/main
python scripts/generate.py --model runs/main --loops 1 --prompt "What is 7 times 8?"
python scripts/generate.py --model runs/main --loops 2 --prompt "What is 7 times 8?"
```

[Export script](scripts/export_model.py) · [Single-prompt generation](scripts/generate.py) · [Checksums](weights/manifest.json)

</details>

See the [reproduction guide](docs/reproduce.md) to run the public GSM8K benchmark (12-problem trial or full 1,319-problem eval) or retrain the gate in 63 steps on a single GPU.

[Training](training/train_gate.py) · [Math evaluation](evaluation/run.py) · [Score verification](scripts/verify_results.py) · [Licenses](NOTICE.md)
