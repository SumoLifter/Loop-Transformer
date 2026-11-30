"""Import hash-matched inputs into a private directory from an archive or flat directory."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(source, dest, subset):
    manifest = json.loads((ROOT / "configs/private-inputs.json").read_text())
    names = list(manifest)
    if subset == "train":
        names.remove("questions.json")
    if subset == "benchmark":
        names = ["questions.json"]
    if dest.exists():
        raise FileExistsError(f"Choose an empty new destination: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, ExitStack() as stack:
        archive = None if source.is_dir() else stack.enter_context(tarfile.open(source,"r:*"))
        stage = Path(tmp) / "data"
        stage.mkdir()
        for name in names:
            item = manifest[name]
            if archive:
                member = archive.getmember(item["member"])
                if not member.isfile():
                    raise ValueError(f"Expected a regular file: {name}")
                stream = archive.extractfile(member)
            else:
                stream = (source / name).open("rb")
            with stream, (stage / name).open("wb") as target:
                shutil.copyfileobj(stream,target)
            with (stage / name).open("rb") as target:
                if hashlib.file_digest(target,"sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Checksum mismatch: {name}")
        stage.rename(dest)
    print(f"Verified {len(names)} private files in {dest}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Local reproduction archive or directory of original files")
    cli.add_argument("--output", type=Path, default=ROOT/"private/inputs")
    cli.add_argument("--subset", choices=("train","benchmark","all"), default="all")
    args = cli.parse_args()
    run(args.source,args.output,args.subset)
