#!/usr/bin/env python3
"""Single-GPU LoRA supervised fine-tuning for QA or fictional ordinal risk labels."""
import argparse

from common import read_jsonl, sample_ids, to_sft
from training import common_args, prepare_gpu, save_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--task", choices=["risk", "qa"], default="risk")
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")
    data = read_jsonl(args.data)
    if args.task == "risk":
        sample_ids(data)
    rows = [to_sft(row, args.task) for row in data]
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    model, tokenizer, bf16 = prepare_gpu(args)
    # Reject overlong examples rather than silently truncating their answers.
    for row in rows:
        tokens = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True)
        if len(tokens) > args.max_length:
            raise ValueError("Example exceeds --max-length; shorten it or change the limit.")
    config = SFTConfig(
        output_dir=str(args.out), max_steps=args.steps, learning_rate=args.lr or 2e-4,
        max_length=args.max_length, completion_only_loss=True, packing=False,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True, optim="adamw_torch",
        logging_steps=1, save_strategy="no", report_to="none", seed=args.seed,
    )
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=config,
                         train_dataset=Dataset.from_list(rows), peft_config=lora)
    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(args.out)
    save_metadata(args, trainer="SFT", precision="bf16" if bf16 else "fp16")


if __name__ == "__main__":
    main()
