"""Restore a standalone Hugging Face checkpoint from public Qwen weights and small gates."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def export(base, output, variant):
    import torch
    from safetensors.torch import load_file, save_file

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    manifest = json.loads((ROOT / "weights/manifest.json").read_text())
    backbone = base / "model.safetensors"
    with backbone.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != manifest["base_sha256"]:
            raise ValueError("Base weights differ from the recorded Qwen/Qwen3-0.6B snapshot.")
    name = "main" if variant == "initial" else variant
    gate_file = ROOT / "weights" / (name + ".safetensors")
    if hashlib.sha256(gate_file.read_bytes()).hexdigest() != manifest["gate_sha256"][name]:
        raise ValueError("Gate file checksum mismatch")
    weights = load_file(backbone)
    tied_head = weights.pop("lm_head.weight")
    if len(weights) != manifest["backbone_tensors"] or not torch.equal(tied_head, weights["model.embed_tokens.weight"]):
        raise ValueError("Unexpected Qwen backbone or untied LM head")
    del tied_head
    gates = load_file(gate_file)
    if variant == "initial":
        gates = {k:torch.zeros_like(v, dtype=torch.bfloat16) for k,v in gates.items()}
        gates["model.first_loop_gate.bias"].fill_(3)
        gates["model.loop_gate.bias"].fill_(-3)
    weights.update(gates)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        with ZipFile(ROOT / "assets/tokenizer.zip") as archive:
            for asset, digest in manifest["asset_sha256"].items():
                data = archive.read(asset)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Tokenizer asset checksum mismatch: {asset}")
                (stage / asset).write_bytes(data)
        for file in ("modeling_loop_qwen3.py","config.json"):
            shutil.copyfile(ROOT / "models" / name / file, stage / file)
        save_file(weights, stage / "model.safetensors", metadata={"format":"pt"})
        stage.rename(output)
    print(f"{variant} checkpoint ready in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Directory containing the official model.safetensors")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", choices=("main","single","initial"), default="main")
    args = parser.parse_args()
    export(args.base, args.output, args.variant)
