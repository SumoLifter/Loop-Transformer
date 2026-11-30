"""Single-GPU training of a reproducible subset of the two token-level gates."""
import argparse
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch

HERE = Path(__file__).resolve().parent
from core import Corpus, Objective, groups, steps
from gate_metrics import empty_gate_stats, summarize_gates
from metrics_io import append, digest_plan, dump, sha, source_counts, summarize_predictions, utc

SOURCES = ("math", "code", "instructions", "science_logic")
GATE_PREFIXES = ("model.first_loop_gate.", "model.loop_gate.")


def new_stats(device, bounds):
    return (torch.zeros(len(SOURCES) + len(bounds), 8, dtype=torch.float64, device=device),
            empty_gate_stats(device, len(SOURCES)))


def diagnostics(predictions, gates, bounds):
    return dict(loop_predictions=summarize_predictions(predictions.cpu(), SOURCES, bounds),
                gate=summarize_gates(gates.cpu(), SOURCES))


def gate_parameters(net):
    return {name: parameter for name, parameter in net.named_parameters() if name.startswith(GATE_PREFIXES)}


def gate_state(params):
    return {name: parameter.detach().cpu().clone() for name, parameter in params.items()}


def parameter_metrics(current, initial, prior, grads, active):
    report = {}
    for i, prefix in enumerate(GATE_PREFIXES, 1):
        weight, bias = prefix + "weight", prefix + "bias"
        delta = (current[weight] - initial[weight]).norm().item()
        ref = initial[weight].norm().item()
        report[f"pass_{i}"] = dict(
            trainable=weight in active, bias=current[bias].item(),
            bias_delta=(current[bias]-initial[bias]).item(), weight_norm=current[weight].norm().item(),
            initial_weight_norm=ref, weight_delta_norm=delta, relative_weight_delta=delta/ref if ref else None,
            step_weight_delta_norm=(current[weight]-prior[weight]).norm().item(),
            step_bias_delta=(current[bias]-prior[bias]).item(),
            gradient_weight_norm=grads[weight].norm().item() if weight in grads else None,
            gradient_bias=grads[bias].item() if bias in grads else None,
            gradient_norm=math.hypot(grads[weight].norm().item(), grads[bias].item()) if weight in grads else None)
    return report


def verify_export(initial, output, learned, active):
    directory = output / "model"
    if directory.exists():
        raise FileExistsError(directory)
    temp = output / "model.part"
    temp.mkdir(exist_ok=True)
    original = load_file(initial / "model.safetensors")
    merged = {**original, **{name: learned[name] for name in active}}
    for path in initial.iterdir():
        if path.is_file() and path.name != "model.safetensors":
            shutil.copy2(path, temp / path.name)
    save_file(merged, temp / "model.safetensors", metadata={"format": "pt"})
    reloaded = load_file(temp / "model.safetensors")
    assert reloaded.keys() == original.keys()
    changed = []
    for name, tensor in original.items():
        new = reloaded[name]
        if name in active:
            assert new.dtype == torch.float32 and torch.equal(new, learned[name])
        else:
            assert new.dtype == tensor.dtype and torch.equal(new, tensor), name
        if not torch.equal(new, tensor):
            changed.append(name)
    assert set(changed) == active, changed
    temp.rename(directory)
    return dict(unchanged_tensors=len(original)-len(changed), changed_tensors=sorted(changed),
                weight_sha256=sha(directory / "model.safetensors"))


@torch.inference_mode()
def validation(obj, corpus, indices, cap, device, bounds):
    obj.eval()
    predictions, gates = new_stats(device, bounds)
    order = sorted(indices, key=lambda index: corpus.length[index])
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j-i+1)*math.ceil(corpus.length[order[j]]/8)*8 <= cap:
            j += 1
        with torch.autocast("cuda", dtype=torch.float16):
            _, _, gate_stats, comparisons = obj(*corpus.batch(order[i:j], device), compare_loops=True)
        gates.add_(gate_stats)
        predictions.add_(comparisons)
        i = j
    obj.train()
    return diagnostics(predictions, gates, bounds)


def main(initial_path, data, output):
    label = "first"
    if sha(initial_path / "model.safetensors") != "9f72bfc812f62f6c658fadb5ab4e025bbce6553181b1c0c2168cc226e43a9dbb":
        raise ValueError("Use the checkpoint produced by export_model.py --variant initial")
    cfg = json.loads((HERE.parent / "configs/train.json").read_text())
    assert cfg["epochs"] == 1 and cfg["train_k"] == 2 and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    device = torch.device("cuda:0")
    expected = json.loads((HERE.parent / "configs/private-inputs.json").read_text())
    for split in ("train.parquet", "validation.parquet", "batch-plan.json"):
        if sha(data / split) != expected[split]["sha256"]:
            raise ValueError(f"Input checksum mismatch: {split}")
    train = Corpus("train", data, SOURCES)
    val = Corpus("validation", data, SOURCES)
    cap = cfg["microbatch_tokens"]
    bounds = tuple(cfg["length_bounds"])
    plan = steps(train, groups(train, 1, cap, length_bounds=bounds), cfg["update_tokens"])
    assert sorted(i for batch in plan for micro in batch for i in micro) == list(range(len(train.length)))
    encoded, plan_hash = digest_plan(plan)
    if plan != json.loads((data / "batch-plan.json").read_text()):
        raise ValueError("Batch plan differs from the original training order")
    output.mkdir(parents=True, exist_ok=False)
    (output / "batch-plan.json").write_bytes(encoded)
    obj = Objective(initial_path, checkpoint=False, sources=SOURCES, length_bounds=bounds).to(device).train()
    assert obj.dual_gate and obj.net.config.num_loops == 2
    obj.net.requires_grad_(False)
    params = gate_parameters(obj.net)
    assert len(params) == 4
    prefixes = tuple(GATE_PREFIXES[i-1] for i in cfg["groups"][label])
    active = {name for name in params if name.startswith(prefixes)}
    for name in active:
        params[name].requires_grad_(True)
    updated = [param for param in obj.parameters() if param.requires_grad]
    assert sum(param.numel() for param in updated) == 1025 * len(prefixes)
    opt = torch.optim.AdamW(updated, lr=cfg["max_lr"], betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=64.)
    initial = gate_state(params)
    prior = initial
    start_time = time.monotonic()
    dump(output / "start.json", dict(utc=utc(), label=label, torch=torch.__version__, cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(device), plan_sha256=plan_hash, n_steps=len(plan),
         trainable_parameters=sum(p.numel() for p in updated), trainable_tensors=sorted(active),
         initial_weight_sha256=sha(initial_path / "model.safetensors")))
    print(f"{utc()} {label} {len(plan)} updates {len(train.length)} rows. Running initial validation.", flush=True)
    small = [int(i) for source in range(len(SOURCES)) for i in np.flatnonzero(val.source == source)[:20]]
    all_valid = list(range(len(val.length)))
    reference = validation(obj, val, all_valid, cap, device, bounds)
    save_file(initial, output / "gates-step-00000.safetensors")
    append(output / "validation.jsonl", dict(step=0, scope="full", utc=utc(), rows=len(all_valid),
           gate_parameters=parameter_metrics(initial, initial, initial, {}, active), **reference))
    total = supervised = 0
    for step, batch in enumerate(plan, 1):
        begin = time.monotonic()
        idx = [i for micro in batch for i in micro]
        tokens = int(train.length[idx].sum())
        count = int(train.count[idx].sum())
        progress = (total + tokens) / int(train.length.sum())
        warmup = cfg["warmup_fraction"]
        lr = cfg["max_lr"] * (progress/warmup if progress < warmup else
                            0.1+0.9*(1+math.cos(math.pi*(progress-warmup)/(1-warmup)))/2)
        opt.param_groups[0]["lr"] = lr
        torch.cuda.reset_peak_memory_stats()
        for attempt in range(6):
            loss_scale = scaler.get_scale()
            opt.zero_grad(set_to_none=True)
            predictions, gates = new_stats(device, bounds)
            for micro in batch:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss, _, gate_stats, comparisons = obj(*train.batch(micro, device), compare_loops=True)
                scaler.scale(loss/count).backward()
                predictions.add_(comparisons)
                gates.add_(gate_stats)
            scaler.unscale_(opt)
            assert all(params[name].grad is not None for name in active)
            grads = {name: params[name].grad.detach().cpu().clone() for name in active}
            norm = float(torch.nn.utils.clip_grad_norm_(updated, cfg["clip_norm"]))
            if math.isfinite(norm):
                scaler.step(opt)
                scaler.update()
                break
            append(output / "events.jsonl", dict(step=step, utc=utc(), event="fp16_retry",
                   attempt=attempt+1, prior_loss_scale=loss_scale))
            scaler.update(new_scale=loss_scale/2)
        else:
            raise FloatingPointError(f"Nonfinite gradients after retries at step {step}")
        if step == 1:
            assert norm > 0 and all(p.grad is None for p in obj.parameters() if not p.requires_grad)
        current = gate_state(params)
        assert all(torch.equal(current[name], initial[name]) for name in params.keys() - active)
        total += tokens
        supervised += count
        elapsed = time.monotonic() - begin
        measured = diagnostics(predictions, gates, bounds)
        assert measured["loop_predictions"]["supervised_tokens"] == count
        row = dict(step=step, utc=utc(), total_steps=len(plan), cumulative_tokens=total,
                   cumulative_supervised_tokens=supervised, rows=len(idx), tokens=tokens, supervised_tokens=count,
                   source_tokens=dict(zip(SOURCES, map(int, source_counts(train, idx, train.length)))),
                   source_supervised=dict(zip(SOURCES, map(int, source_counts(train, idx, train.count)))),
                   lr=lr, loss_scale=loss_scale, fp16_retries=attempt, gradient_norm=norm,
                   clipped=norm>cfg["clip_norm"], seconds=elapsed, tokens_s=tokens/elapsed,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                   gate_parameters=parameter_metrics(current, initial, prior, grads, active), **measured)
        append(output / "steps.jsonl", row)
        dump(output / "live.json", row)
        prior = current
        if step <= 3 or step % 10 == 0 or step == len(plan):
            print(utc(), label, step, len(plan), measured["loop_predictions"]["l2"], f"{row['tokens_s']:.0f} tok/s", flush=True)
        final = step == len(plan)
        if final or step % cfg["validation_interval"] == 0:
            selected = all_valid if final else small
            check = validation(obj, val, selected, cap, device, bounds)
            save_file(current, output / f"gates-step-{step:05d}.safetensors")
            append(output / "validation.jsonl", dict(step=step, scope="full" if final else "fixed40",
                   utc=utc(), rows=len(selected), gate_parameters=row["gate_parameters"], **check))
    assert total == int(train.length.sum()) and supervised == int(train.count.sum())
    verified = verify_export(initial_path, output, current, active)
    dump(output / "summary.json", dict(utc=utc(), label=label, steps=len(plan), tokens=total,
         supervised_tokens=supervised, wall_seconds=time.monotonic()-start_time,
         plan_sha256=plan_hash, initial_validation=reference, final_validation=check,
         gate_parameters=row["gate_parameters"], **verified))
    print(f"{utc()} {label} training complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.initial, args.data, args.output)
