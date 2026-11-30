# Authors and upstream components

Original project code is released under the [MIT License](LICENSE), copyright 2026 Loop Transformer contributors.

The base model is [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) from the Qwen team. The tokenizer assets and base model configuration originate from that release. The upstream [Apache License 2.0](licenses/Qwen-Apache-2.0.txt) is included both here and inside the tokenizer archive. Restored checkpoints carry that upstream license. The model implementations in this project adapt the Qwen3 decoder for shared-depth execution and depend on [Hugging Face Transformers](https://github.com/huggingface/transformers/tree/v4.51.3) and optionally [vLLM](https://github.com/vllm-project/vllm/tree/v0.8.5).

The public benchmark option uses the original [GSM8K test split](https://github.com/openai/grade-school-math). Other evaluation sources include MATH500, project application questions, HumanEval and IFEval. The released result tables contain question identifiers, benchmark labels and correctness flags. Training and benchmark records are supplied separately by their holders.
