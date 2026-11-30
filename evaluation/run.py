"""Generate and grade math answers with the archived vLLM protocol."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

from .grader import grade

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = r"Solve the problem and end with the final answer in \boxed{...}."


def normalize(response):
    lines = response.strip().splitlines()
    while lines and (not lines[-1].strip() or lines[-1].strip() in ("$$", r"\]", r"\)")):
        lines.pop()
    if lines:
        lines[-1] = re.sub(r"^#+\s*[✅✔️]*\s*(?=(?:the\s+)?(?:final\s+answer|answer)\b)", "", lines[-1], flags=re.I)
    return "\n".join(lines)


def read_questions(args):
    path = args.private_inputs or args.gsm8k
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.private_inputs:
        expected = json.loads((ROOT/"configs/private-inputs.json").read_text())["questions.json"]["sha256"]
        if digest != expected:
            raise ValueError("The original question archive checksum does not match.")
        rows = json.loads(raw)["math"]
    else:
        if digest != "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14":
            raise ValueError("Expected the original GSM8K test.jsonl. See the reproduction guide.")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        rows = []
        for i,line in enumerate(raw.splitlines()):
            item = json.loads(line)
            question = item["question"]
            messages = [{"role":"system","content":SYSTEM},{"role":"user","content":question}]
            ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            rows.append(dict(id=f"gsm8k:{i}", dataset="gsm8k", question=question,
                             target=item["answer"].rsplit("####",1)[-1].strip(), prompt_ids=ids))
    return (rows if args.limit is None else rows[:args.limit]), digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--loops", type=int, choices=(1,2), default=2)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--private-inputs", type=Path, help="Hash-locked original questions.json")
    group.add_argument("--gsm8k", type=Path, help="Public GSM8K test.jsonl from openai/grade-school-math")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--limit", type=int, help="First N questions for a smoke test")
    cli.add_argument("--gpu-memory", type=float, default=.18, help="Fraction of GPU memory reserved by vLLM")
    args = cli.parse_args()
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    if not 0 < args.gpu_memory <= 1:
        cli.error("--gpu-memory must be in (0,1]")
    os.environ.setdefault("VLLM_USE_V1","0")
    os.environ["VLLM_PLUGINS"] = ""
    from vllm import LLM, ModelRegistry, SamplingParams

    cfg = json.loads((args.model / "config.json").read_text())
    if cfg.get("model_type") != "looped_qwen3":
        cli.error("Expected a locally restored Loop Transformer")
    single = cfg.get("second_policy") == "fixed"
    if single and args.loops != 2:
        cli.error("The single-gate benchmark backend supports K=2")
    arch = "PublicSingleLoopForCausalLM" if single else "PublicDualLoopForCausalLM"
    impl = "evaluation.loop_backend.single:SingleGateVllm" if single else "evaluation.loop_backend.model:VllmLoopQwen3"
    ModelRegistry.register_model(arch, impl)
    conf = json.loads((ROOT/"configs/benchmark.json").read_text())
    override = dict(architectures=[arch], num_hidden_layers=28 + 14*(args.loops-1),
                    num_physical_layers=28, num_loops=args.loops)
    engine = dict(conf["engine"], gpu_memory_utilization=args.gpu_memory, hf_overrides=override)
    rows, input_hash = read_questions(args)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.model/"model.safetensors").open("rb") as f:
        model_hash = hashlib.file_digest(f,"sha256").hexdigest()
    manifest = dict(model_sha256=model_hash, questions_sha256=input_hash, n=len(rows), loops=args.loops,
                    decode=conf["decode"], engine=engine, window=conf["window_sizes"]["math"])
    (args.output/"config.json").write_text(json.dumps(manifest,indent=2)+"\n")
    llm = LLM(model=str(args.model),tokenizer=str(args.model),trust_remote_code=True,**engine)
    params = SamplingParams(**conf["decode"])
    totals, correct = Counter(), Counter()
    window = manifest["window"]
    with (args.output/"predictions.jsonl").open("x",encoding="utf8") as target:
        for start in range(0,len(rows),window):
            batch = rows[start:start+window]
            generated = llm.generate([dict(prompt_token_ids=r["prompt_ids"]) for r in batch], params, use_tqdm=False)
            for r,pred in zip(batch,generated,strict=True):
                if list(pred.prompt_token_ids) != r["prompt_ids"]:
                    raise RuntimeError(f"Unexpected prompt tokens for {r['id']}")
                out, = pred.outputs
                result = grade(r["target"],normalize(out.text),r["question"],capped=out.finish_reason=="length")
                totals[r["dataset"]] += 1
                correct[r["dataset"]] += int(result.correct)
                target.write(json.dumps(dict(id=r["id"],dataset=r["dataset"],correct=result.correct,
                       generated_tokens=len(out.token_ids),finish_reason=out.finish_reason,response=out.text),
                       ensure_ascii=False)+"\n")
            target.flush()
            print(f"{start+len(batch)}/{len(rows)}", flush=True)
    summary = {d:dict(correct=correct[d],total=n) for d,n in totals.items()}
    print(json.dumps(summary))
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
