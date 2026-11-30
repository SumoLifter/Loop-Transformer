"""Greedy inference with a locally restored Loop Transformer."""
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--prompt", required=True)
    cli.add_argument("--loops", type=int, choices=(1,2), default=2)
    cli.add_argument("--max-new-tokens", type=int, default=128)
    args = cli.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()
    text = tokenizer.apply_chat_template([{"role":"user","content":args.prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.inference_mode():
        result = model.generate(**inputs, do_sample=False, use_cache=True, num_loops=args.loops,
                                max_new_tokens=args.max_new_tokens)
    print(tokenizer.decode(result[0,inputs.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
