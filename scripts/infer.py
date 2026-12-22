#!/usr/bin/env python3
"""Generate one raw completion per sample, preserving IDs and parsing failures."""
import argparse
import json
from pathlib import Path
import tempfile

from common import read_jsonl, risk_prompt, sample_ids, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--revision")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()
    rows = read_jsonl(args.data)
    sample_ids(rows)
    if args.out.exists() or args.max_new_tokens < 1:
        p.error("Choose an unused output path and positive max-new-tokens")
    if args.adapter:
        meta = json.loads((args.adapter / "run_config.json").read_text(encoding="utf-8"))
        if meta.get("model") != args.model:
            p.error("Adapter base model mismatch")
        if meta.get("task") != "risk":
            p.error("This inference CLI requires a risk-task adapter, not a QA adapter")
        revision = meta.get("resolved_revision") or meta.get("revision")
        if args.revision and revision and revision != args.revision:
            p.error("Adapter model revision mismatch")
        args.revision = revision or args.revision
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.adapter or args.model, **({} if args.adapter else {"revision": args.revision}))
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dtype)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.to(device).eval()

    def predictions():
        with torch.inference_mode():
            for row in rows:
                prompt = risk_prompt(row)
                inputs = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                                       return_tensors="pt", return_dict=True).to(device)
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                           do_sample=False, pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
                text = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                yield {"id": row["id"], "prediction": text}

    # Stage in a unique directory on the destination filesystem. Publish only a
    # completed file without replacing a concurrent run's output.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".infer-", dir=args.out.parent) as directory:
        temp = Path(directory) / "predictions.jsonl"
        write_jsonl(temp, predictions())
        args.out.hardlink_to(temp)


if __name__ == "__main__":
    main()
