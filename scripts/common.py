"""Dataset, prompt and strict output contract shared across training and evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

LEVELS = ("very_low", "low", "medium", "high", "very_high")
KEYS = {"likelihood", "impact", "rationale"}
RISK_SYSTEM = (
    "This is a fictional ordinal classification exercise, not a real safety assessment. "
    "Return only a JSON object with keys likelihood, impact, rationale. "
    "The first two values must be one of very_low, low, medium, high, very_high. "
    "The rationale must be a nonempty list of short strings."
)


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        rows = []
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = strict_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{n}: expected object")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def strict_json(text: str):
    """Reject non-JSON constants and duplicate keys before schema validation."""
    def reject_constant(value):
        raise ValueError(f"Non-JSON number: {value}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)


def json_object(text: str) -> dict | None:
    try:
        obj = strict_json(text)
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def valid_risk(obj: object) -> bool:
    return (isinstance(obj, dict) and set(obj) == KEYS
            and obj["likelihood"] in LEVELS and obj["impact"] in LEVELS
            and isinstance(obj["rationale"], list) and bool(obj["rationale"])
            and all(isinstance(r, str) and r.strip() for r in obj["rationale"]))


def risk_prompt(row: dict) -> list[dict]:
    for key in ("hazard", "context"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing/invalid {key}")
    return [{"role": "system", "content": RISK_SYSTEM},
            {"role": "user", "content": f"Hazard: {row['hazard']}\nContext: {row['context']}"}]


def risk_target(row: dict) -> dict:
    target = row.get("output")
    if not valid_risk(target):
        raise ValueError(f"Invalid risk target: {row.get('id', '<no id>')}")
    return target


def to_sft(row: dict, task: str) -> dict:
    if task not in {"risk", "qa"}:
        raise ValueError(f"Unsupported task: {task}")
    if task == "risk":
        prompt = risk_prompt(row)
        answer = json.dumps(risk_target(row), ensure_ascii=False)
    else:
        if "messages" in row:
            messages = row["messages"]
            if not isinstance(messages, list) or len(messages) != 2 or not all(isinstance(m, dict) for m in messages) or [
                m.get("role") for m in messages
            ] != ["user", "assistant"]:
                raise ValueError("Expected two-turn QA messages")
            question, answer = (m.get("content") for m in messages)
        else:
            question = row.get("question", row.get("instruction"))
            answer = row.get("answer", row.get("output"))
            extra = row.get("input", "")
            if not isinstance(extra, str):
                raise ValueError("Expected a string input")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Expected a nonempty question or instruction")
            if extra.strip():
                question = f"{question}\n{extra}"
        if not all(isinstance(s, str) and s.strip() for s in (question, answer)):
            raise ValueError("Expected nonempty question and answer")
        prompt = [{"role": "user", "content": question}]
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": answer}]}


def sample_ids(rows: list[dict]) -> set:
    if not rows:
        raise ValueError("Expected nonempty records with IDs")
    ids = [row.get("id") for row in rows]
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Rows must have unique nonempty string IDs")
    return set(ids)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def completion_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        value = completion[-1].get("content")
        return value if isinstance(value, str) else ""
    return ""


def format_reward(completions, **kwargs) -> list[float]:
    return [0.2 if valid_risk(json_object(completion_text(c))) else 0.0 for c in completions]


def correctness_reward(completions, parsed_answer, **kwargs) -> list[float]:
    if len(completions) != len(parsed_answer):
        raise ValueError("Rewards and targets are misaligned")
    scores = []
    for completion, target in zip(completions, parsed_answer):
        pred = json_object(completion_text(completion))
        if not valid_risk(target):
            raise ValueError("Invalid reward target")
        if not valid_risk(pred):
            scores.append(0.0)
            continue
        score = 0.0
        for key in ("likelihood", "impact"):
            distance = abs(LEVELS.index(pred[key]) - LEVELS.index(target[key]))
            score += {0: 2.0, 1: 1.0, 2: 0.25}.get(distance, 0.0)
        scores.append(score)
    return scores
