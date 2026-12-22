#!/usr/bin/env python3
"""Generate deterministic fictional labels for pipeline smoke tests; not real safety data."""
import argparse
from pathlib import Path
import random

from common import LEVELS, write_jsonl


def build(seed=42):
    rng = random.Random(seed)
    splits = {"train": [], "id_test": [], "ood_test": []}
    for split, repeats in (("train", 4), ("id_test", 1), ("ood_test", 1)):
        for i, likelihood in enumerate(LEVELS, 1):
            for j, impact in enumerate(LEVELS, 1):
                for k in range(repeats):
                    ident = f"{split}-{i}-{j}-{k}"
                    if split == "ood_test":
                        context = f"Simulated exercise {ident}: consequence band {j}; chance band {i}. Use bands 1–5 in increasing order."
                    else:
                        context = f"Fictional case {ident}: likelihood index {i}/5, impact index {j}/5."
                    splits[split].append({
                        "id": ident, "hazard": "fictional equipment exercise", "context": context,
                        "output": {"likelihood": likelihood, "impact": impact,
                                   "rationale": [f"Provided likelihood band is {i}.", f"Provided impact band is {j}."]},
                    })
        rng.shuffle(splits[split])
    return splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Choose a new output directory")
    for name, rows in build(args.seed).items():
        write_jsonl(args.out / f"{name}.jsonl", rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
