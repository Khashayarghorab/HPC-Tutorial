import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from book2qa import approx_tokens, export_pairs, generate_chunk, preprocess, read_pairs, split_into_chunks, write_json
from common import correctness_reward, format_reward, valid_risk, to_sft, sample_ids
from create_demo_data import build
from evaluate import evaluate


class ChunkTests(unittest.TestCase):
    def test_bounded_long_paragraph(self):
        chunks = split_into_chunks("abcdefghij " * 100, 10, 2)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(approx_tokens(c) <= 10 for c in chunks))

    def test_bad_arguments(self):
        for text, width, overlap in [("", 5, 0), ("x", 0, 0), ("x", 3, 3), ("x", 3, -1)]:
            with self.assertRaises(ValueError):
                split_into_chunks(text, width, overlap)

    def test_long_word(self):
        chunks = split_into_chunks("x" * 151, 10, 0)
        self.assertEqual("".join(chunks), "x" * 151)

    def test_export_isolated_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "a.txt"
            source.write_text("words " * 30)
            ws = root / "work"
            files = preprocess(source, ws, 8, 1)
            with self.assertRaises(ValueError):
                preprocess(source, ws, 8, 1)
            for chunk in files[:-1]:
                write_json(ws / "generated" / chunk.stem / "pairs.json",
                           {"pairs": [{"question": " Q? ", "answer": "A."}]})
            with self.assertRaises(FileNotFoundError):
                export_pairs(ws, root / "qa.jsonl")
            self.assertEqual(export_pairs(ws, root / "qa.jsonl", allow_partial=True), 1)
            with self.assertRaises(FileExistsError):
                export_pairs(ws, root / "qa.jsonl", allow_partial=True)

    def test_sdk_orchestration_with_stubbed_cli(self):
        # Simulate documented file outputs; does not test the actual SDK.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text("Text for fixture.")
            ws = root / "work"
            chunk = preprocess(source, ws)[0]
            args = SimpleNamespace(base_url="http://127.0.0.1:8000/v1", model="fixture",
                                   temperature=0.2, max_tokens=100, pairs_per_chunk=1,
                                   curate_threshold=8)
            def fake_cli(cmd, check):
                dest = Path(cmd[cmd.index("-o") + 1])
                if "create" in cmd:
                    write_json(dest / "qa.json", {"qa_pairs": [{"question": "Q?", "answer": "A."}]})
                else:
                    write_json(dest, {"filtered_pairs": []})
            fake_yaml = SimpleNamespace(safe_dump=json.dumps)
            with patch.dict(sys.modules, {"yaml": fake_yaml}), patch("book2qa.subprocess.run", fake_cli):
                self.assertEqual(generate_chunk(chunk, ws, args), 0)
                with self.assertRaises(FileExistsError):
                    generate_chunk(chunk, ws, args)
            root = ws / "generated" / chunk.stem
            self.assertTrue((root / "curated.json").is_file())
            self.assertFalse((ws / "generated" / (chunk.stem + ".lock")).exists())
            with self.assertRaises(ValueError):
                export_pairs(ws, Path(tmp) / "pairs.jsonl")

    def test_export_validates_chunk_identity_and_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text("Source text.")
            work = root / "work"
            chunk = preprocess(source, work)[0]
            result = work / "generated" / chunk.stem / "pairs.json"
            for bad in ({"chunk": "wrong.txt", "pairs": []},
                        {"pairs": [{"question": "", "answer": "A"}]},
                        {"pairs": None}):
                write_json(result, bad)
                with self.assertRaises(ValueError):
                    export_pairs(work, root / "qa.jsonl")
            write_json(result, {"chunk": chunk.name, "pairs": [{"question": " Q? ", "answer": " A. "}]})
            self.assertEqual(export_pairs(work, root / "qa.jsonl"), 1)
            self.assertEqual(json.loads((root / "qa.jsonl").read_text())["question"], "Q?")
            with self.assertRaises(ValueError):
                export_pairs(work, root / "invalid.jsonl", export_format="unknown")

    def test_curation_empty_never_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.json"
            write_json(p, {"qa_pairs": [{"question": "Q?", "answer": "A."}], "filtered_pairs": []})
            self.assertEqual(read_pairs(p, curated=True), [])
            self.assertEqual(len(read_pairs(p)), 1)


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.truth = build()["id_test"][:4]

    def test_schema_strict(self):
        self.assertTrue(valid_risk(self.truth[0]["output"]))
        self.assertFalse(valid_risk({**self.truth[0]["output"], "rationale": "not a list"}))
        self.assertFalse(valid_risk({**self.truth[0]["output"], "extra": 1}))

    def test_reward_exact_and_invalid(self):
        gt = self.truth[0]["output"]
        completion = [{"role": "assistant", "content": json.dumps(gt)}]
        self.assertEqual(format_reward([completion, "bad"]), [0.2, 0])
        self.assertEqual(correctness_reward([completion, "bad"], [gt, gt]), [4, 0])
        with self.assertRaises(ValueError):
            correctness_reward(["bad"], [])

    def test_reward_ordinal(self):
        target = {"likelihood": "high", "impact": "low", "rationale": ["fixture"]}
        close = {**target, "likelihood": "medium"}
        self.assertEqual(correctness_reward([json.dumps(close)], [target]), [3])

    def test_metrics_include_failures(self):
        pred = [{"id": self.truth[0]["id"], "prediction": json.dumps(self.truth[0]["output"])},
                {"id": self.truth[1]["id"], "prediction": "[]"},
                {"id": self.truth[2]["id"], "prediction": "invalid"}]
        m = evaluate(self.truth, pred)
        self.assertEqual(m["json_valid_rate"], 0.5)
        self.assertEqual(m["schema_valid_rate"], 0.25)
        self.assertEqual(m["joint_accuracy"], 0.25)
        self.assertEqual(m["missing"], 1)
        self.assertEqual(m["mae_coverage"], 0.25)
        self.assertEqual(sum(map(sum, m["confusion"]["impact"])), 4)

    def test_duplicate_keys_and_nan_not_valid_json(self):
        preds = [{"id": self.truth[0]["id"], "prediction": '{"x":1,"x":2}'},
                 {"id": self.truth[1]["id"], "prediction": '{"x":NaN}'}]
        self.assertEqual(evaluate(self.truth, preds)["json_valid_rate"], 0)

    def test_no_valid_mae(self):
        self.assertIsNone(evaluate(self.truth, [])["mae_on_schema_valid"]["impact"])

    def test_duplicate_or_unknown_prediction_rejected(self):
        row = {"id": "unknown", "prediction": "bad"}
        with self.assertRaises(ValueError):
            evaluate(self.truth, [row])
        row["id"] = self.truth[0]["id"]
        with self.assertRaises(ValueError):
            evaluate(self.truth, [row, row])

    def test_data_deterministic_disjoint(self):
        splits = build()
        self.assertEqual(splits, build())
        ids = [r["id"] for rows in splits.values() for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([len(rows) for rows in splits.values()], [100, 25, 25])

    def test_invalid_qa_input_and_task(self):
        for row in ({"input": "context", "output": "A"},
                    {"instruction": "", "input": "context", "output": "A"},
                    {"instruction": "Q", "input": 123, "output": "A"}):
            with self.assertRaises(ValueError):
                to_sft(row, "qa")
        with self.assertRaises(ValueError):
            to_sft({"question": "Q", "answer": "A"}, "unknown")
        with self.assertRaises(ValueError):
            sample_ids([{"id": "   "}])

    def test_qa_adapter_formats(self):
        for row in [{"question": "Q", "answer": "A"},
                    {"instruction": "Q", "output": "A"},
                    {"messages": [{"role": "user", "content": "Q"},
                                  {"role": "assistant", "content": "A"}]}]:
            self.assertEqual(to_sft(row, "qa")["completion"][0]["content"], "A")
        self.assertEqual(to_sft(self.truth[0], "risk")["prompt"][0]["role"], "system")


if __name__ == "__main__":
    unittest.main()
