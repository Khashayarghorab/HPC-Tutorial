#!/usr/bin/env python3
"""Score risk predictions, including malformed and missing predictions in accuracy denominators."""
import argparse
import json
from pathlib import Path

from common import LEVELS, json_object, read_jsonl, risk_target, sample_ids, strict_json, valid_risk


def evaluate(truth: list[dict], predictions: list[dict]) -> dict:
    ids = sample_ids(truth)
    pred_ids = sample_ids(predictions) if predictions else set()
    if pred_ids - ids:
        raise ValueError("Predictions contain unknown IDs")
    lookup = {r["id"]: r["prediction"] for r in predictions}
    n = len(truth)
    valid_json = valid_schema = exact = 0
    correct = {k: 0 for k in ("likelihood", "impact")}
    error = dict.fromkeys(correct, 0)
    matrices = {k: [[0] * 6 for _ in LEVELS] for k in correct}
    details = []
    for row in truth:
        target = risk_target(row)
        raw = lookup.get(row["id"])
        try:
            strict_json(raw)
            valid_json += 1
        except (ValueError, TypeError):
            pass
        parsed = json_object(raw)
        good = valid_risk(parsed)
        valid_schema += int(good)
        both = good
        for key in correct:
            i = LEVELS.index(target[key])
            j = LEVELS.index(parsed[key]) if good else 5
            matrices[key][i][j] += 1
            match = good and i == j
            correct[key] += int(match)
            both = both and match
            if good:
                error[key] += abs(i - j)
        exact += int(both)
        details.append({"id": row["id"], "schema_valid": good, "joint_correct": bool(both),
                        "missing": row["id"] not in lookup})
    return {
        "n": n, "missing": n - len(pred_ids),
        "json_valid_rate": valid_json / n, "schema_valid_rate": valid_schema / n,
        "joint_accuracy": exact / n,
        **{f"{k}_accuracy": v / n for k, v in correct.items()},
        "mae_on_schema_valid": {k: v / valid_schema if valid_schema else None for k, v in error.items()},
        "mae_coverage": valid_schema / n,
        "confusion_rows": list(LEVELS), "confusion_columns": [*LEVELS, "invalid_or_missing"],
        "confusion": matrices, "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    preds = [] if not Path(args.predictions).read_text(encoding="utf-8").strip() else read_jsonl(args.predictions)
    result = evaluate(read_jsonl(args.data), preds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in {"details", "confusion"}}, indent=2))


if __name__ == "__main__":
    main()
