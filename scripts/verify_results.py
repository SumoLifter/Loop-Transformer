"""Recompute archived scores and compare conditions on matching question IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATH = {"gsm8k": 1319, "math500": 500, "mopd_application": 50}
OTHER = {"humaneval": 164, "ifeval": 541}
MATH_SCORES = {
    "main": {"official": 992, "main-k1": 1032, "main-k2": 1050},
    "second-pass": {"baseline": 1050, "attention": 352, "mlp": 446, "both": 714, "branches": 937},
    "single-gate": {
        "dual": 1050, "dual-fresh": 1044, "token-fixed": 1042, "token-full": 292, "token-one": 1025,
        "channel-fixed": 1010, "scalar-fixed": 1019, "scale-fixed": 1006, "layerscale-fixed": 1005, "token-half": 775,
    },
    "refinement": {
        "parent": 1042, "continue": 1040, "residual": 1035, "groups": 1038, "residual-groups": 1041,
        "step-global": 1040, "step-ratio": 1037,
    },
    "transplant": {"initial": 1009, "first": 1022, "second": 1011, "both": 1016, "donor": 845},
}


def study(name):
    path = ROOT / "results" / (name + ".jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    expected_counts = MATH | OTHER if name in {"main", "second-pass"} else MATH
    if Counter(r["dataset"] for r in rows) != expected_counts or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected or repeated items in {name}")
    expected = MATH_SCORES[name]
    for row in rows:
        flags = row["correct"]
        if set(flags) != set(expected) or any(type(v) is not bool for v in flags.values()):
            raise ValueError(f"Invalid condition schema for {row['id']} in {name}")

    math_rows = [row for row in rows if row["dataset"] in MATH]
    totals = {mode: sum(row["correct"][mode] for row in math_rows) for mode in expected}
    if totals != expected:
        raise ValueError(f"Math score mismatch in {name}")
    print(f"{name} (math n={len(math_rows)}): " + ", ".join(f"{k}={v}" for k, v in totals.items()))
    for dataset, count in expected_counts.items():
        subset = [row["correct"] for row in rows if row["dataset"] == dataset]
        print(f"  {dataset} (n={count}): " + ", ".join(f"{k}={sum(flags[k] for flags in subset)}" for k in expected))
    return math_rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", choices=MATH_SCORES)
    cli.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="Compare math items from one study")
    args = cli.parse_args()
    if args.compare and not args.study:
        cli.error("--compare needs --study")
    for name in ([args.study] if args.study else MATH_SCORES):
        rows = study(name)
        if args.compare:
            before, after = args.compare
            if before not in MATH_SCORES[name] or after not in MATH_SCORES[name]:
                cli.error("Use the condition names printed for this study")
            wins = sum(not r["correct"][before] and r["correct"][after] for r in rows)
            losses = sum(r["correct"][before] and not r["correct"][after] for r in rows)
            print(f"wrong-to-right={wins}, right-to-wrong={losses}, net={wins-losses:+d}")


if __name__ == "__main__":
    main()
