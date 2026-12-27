"""Count paired, public-benchmark results. No third-party packages or GPU needed."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
BENCHMARKS = {"gsm8k": 1319, "math500": 500}
EXPECTED = {
    "official": (723, 242),
    "main_k2": (776, 244),
    "large_first": (772, 240),
    "small_first": (847, 261),
    "small_first_650": (844, 211),
    "mean_first": (781, 236),
    "center12": (871, 259),
    "fixed12": (867, 257),
    "dual12": (872, 256),
    "gate12": (876, 260),
    "fixed304": (871, 260),
    "dual304": (863, 261),
}


def load():
    with (ROOT / "gate12.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {f"{ds}:{i}" for ds, n in BENCHMARKS.items() for i in range(n)}
    if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError("Missing, duplicated or unexpected ID")
    with (ROOT / "main.jsonl").open(encoding="utf-8") as f:
        archive = {r["id"]: r["correct"] for r in map(json.loads, f) if r["id"] in ids}
    for row in rows:
        if any(row[k] not in {"0", "1"} for k in EXPECTED):
            raise ValueError(f"Invalid correctness value for {row['id']}")
        for key, source in [("official", "official"), ("main_k2", "main-k2")]:
            if int(row[key]) != archive[row["id"]][source]:
                raise ValueError(f"Release comparison failed for {row['id']}")
    return {s: [r for r in rows if r["id"].startswith(s + ":")] for s in BENCHMARKS}


def main():
    groups = load()
    print("Run                  GSM8K              MATH-500           Total")
    for name, expected in EXPECTED.items():
        counts = tuple(sum(int(r[name]) for r in rows) for rows in groups.values())
        if counts != expected:
            raise ValueError(f"{name} differs from the recorded totals")
        cells = [f"{c}/{n} ({100*c/n:.2f}%)" for c, n in zip(counts, BENCHMARKS.values())]
        print(f"{name:20} {cells[0]:18} {cells[1]:18} {sum(counts)}")
    for a, b in [("official", "gate12"), ("large_first", "small_first"),
                 ("large_first", "small_first_650"), ("fixed12", "dual12"), ("mean_first", "small_first"),
                 ("center12", "gate12"), ("fixed12", "fixed304"),
                 ("dual12", "dual304"), ("fixed304", "dual304"),
                 ("gate12", "dual304")]:
        print(f"\n{a} -> {b}")
        for ds, rows in groups.items():
            gains = sum(r[b] > r[a] for r in rows)
            losses = sum(r[b] < r[a] for r in rows)
            print(f"  {ds:8} gained {gains:3}, lost {losses:3}, net {gains-losses:+4}")


if __name__ == "__main__":
    main()
