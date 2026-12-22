#!/usr/bin/env python3
"""Exercise the data and metric stages without GPU, network, or external packages."""
import argparse
import json
from pathlib import Path

from book2qa import export_pairs, preprocess, write_json
from common import read_jsonl, write_jsonl
from create_demo_data import build
from evaluate import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/smoke"))
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Choose a new output directory")
    work = args.out / "book"
    root = Path(__file__).resolve().parent.parent
    chunks = preprocess(root / "examples/sample_text.md", work, 60, 10)
    # Fixed hand-written fixture; not LLM generation or an estimate of quality.
    for i, chunk in enumerate(chunks):
        write_json(work / "generated" / chunk.stem / "pairs.json",
                   {"pairs": [{"question": f"What is fixture chunk {i}?",
                               "answer": "A test-only example for export."}]})
    n = export_pairs(work, args.out / "qa.jsonl")
    splits = build()
    for split, rows in splits.items():
        write_jsonl(args.out / f"{split}.jsonl", rows)
    truth = splits["id_test"]
    preds = [{"id": row["id"], "prediction": json.dumps(row["output"])} for row in truth[:20]]
    preds.append({"id": truth[20]["id"], "prediction": "invalid JSON"})
    write_jsonl(args.out / "mock_predictions.jsonl", preds)
    metrics = evaluate(truth, read_jsonl(args.out / "mock_predictions.jsonl"))
    write_json(args.out / "mock_metrics.json", metrics)
    assert metrics["joint_accuracy"] == 0.8
    assert metrics["missing"] == 4 and metrics["schema_valid_rate"] == 0.8
    print(f"PASS: {len(chunks)} chunks, {n} fixture pairs; metric checks passed.")
    print("Fixture predictions are not model performance.")


if __name__ == "__main__":
    main()
