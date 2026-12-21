"""Run from the repository root. Use --help to list lab commands."""
import argparse
import json
from pathlib import Path


def read_examples(path):
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) and row[key].strip()
            for key in ("question", "answer")
        ):
            raise ValueError(f"{path}:{number}: expected a question and answer")
        examples.append(row)
    if not examples:
        raise ValueError(f"{path} is empty")
    return examples


def prompt(row):
    return f"Question: {row['question']}\nAnswer:"


def train(model, tokenizer, examples, output):
    import torch
    from peft import LoraConfig, get_peft_model

    output.mkdir(parents=True, exist_ok=False)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]
    ))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    model.train()
    for epoch in range(5):
        total = 0.0
        for index in torch.randperm(len(examples)).tolist():
            row = examples[index]
            prefix = tokenizer.encode(prompt(row), add_special_tokens=False)
            answer = tokenizer.encode(" " + row["answer"], add_special_tokens=False)
            tokens = prefix + answer + [tokenizer.eos_token_id]
            if len(tokens) > 512:
                raise ValueError("Shorten this example to 512 tokens: " + row["question"])
            inputs = torch.tensor([tokens], device=model.device)
            labels = inputs.clone()
            labels[:, :len(prefix)] = -100
            optimizer.zero_grad()
            loss = model(input_ids=inputs, labels=labels).loss
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}: mean answer loss {total / len(examples):.4f}")
    model.save_pretrained(output / "adapter")


def responses(model, tokenizer, rows):
    import torch

    model.eval()
    answers = []
    with torch.inference_mode():
        for row in rows:
            inputs = tokenizer(prompt(row), return_tensors="pt", add_special_tokens=False).to(model.device)
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=24,
                                       pad_token_id=tokenizer.eos_token_id)
            tail = generated[0, inputs.input_ids.shape[1]:]
            answers.append(tokenizer.decode(tail, skip_special_tokens=True).strip())
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "train", "evaluate"])
    parser.add_argument("--model", default="base-model")
    parser.add_argument("--output", type=Path, default=Path("runs/local"))
    args = parser.parse_args()
    train_rows = read_examples(Path("data/train.jsonl"))
    eval_rows = read_examples(Path("data/eval.jsonl"))
    questions = [row["question"].strip().casefold() for row in train_rows + eval_rows]
    if len(set(questions)) != len(questions):
        raise ValueError("Duplicate question within or across splits")
    print(f"Validated {len(train_rows)} training and {len(eval_rows)} evaluation examples.")
    if args.command == "validate":
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("Request a GPU and check your CUDA-enabled PyTorch installation.")
    print(torch.cuda.get_device_name())
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).to("cuda")
    if args.command == "train":
        train(model, tokenizer, train_rows, args.output)
        return
    baseline = responses(model, tokenizer, eval_rows)
    adapted = PeftModel.from_pretrained(model, args.output / "adapter")
    tuned = responses(adapted, tokenizer, eval_rows)
    with (args.output / "comparison.jsonl").open("w", encoding="utf-8") as stream:
        for row, before, after in zip(eval_rows, baseline, tuned):
            print(json.dumps({**row, "baseline": before, "adapted": after}), file=stream)


if __name__ == "__main__":
    main()
