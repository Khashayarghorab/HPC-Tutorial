#!/usr/bin/env python3
"""Continue an SFT LoRA adapter using GRPO on the fictional ordinal task."""
import argparse
import json
from pathlib import Path

from common import correctness_reward, format_reward, read_jsonl, risk_prompt, risk_target, sample_ids
from training import common_args, prepare_gpu, save_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, include_rank=False)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--generation-batch-size", type=int, default=4)
    parser.add_argument("--max-prompt-length", type=int, default=384)
    parser.add_argument("--max-completion-length", type=int, default=128)
    args = parser.parse_args()
    if (args.num_generations < 2 or args.generation_batch_size < 1
            or args.generation_batch_size % args.num_generations):
        parser.error("generation batch must be a positive multiple of num_generations (>=2)")
    meta = json.loads((args.sft_adapter / "run_config.json").read_text())
    if meta.get("task") != "risk" or meta["model"] != args.model:
        parser.error("SFT adapter must be from the same model and risk task")
    expected_revision = meta.get("resolved_revision") or meta.get("revision")
    if args.revision and expected_revision and args.revision != expected_revision:
        parser.error("SFT adapter revision differs from requested revision")
    args.revision = expected_revision or args.revision
    if args.max_prompt_length < 1 or args.max_completion_length < 1:
        parser.error("Prompt and completion limits must be positive")
    data = read_jsonl(args.data)
    sample_ids(data)
    rows = [{"prompt": risk_prompt(row), "parsed_answer": risk_target(row)} for row in data]
    # GRPO continues the prior adapter; its rank is not independently configurable.
    args.rank = meta["rank"]

    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    model, _, bf16 = prepare_gpu(args)
    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    for row in rows:
        tokens = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
        if len(tokens) > args.max_prompt_length:
            raise ValueError("Prompt exceeds configured limit.")
    model = PeftModel.from_pretrained(model, str(args.sft_adapter), is_trainable=True)
    # beta=0 avoids a separate reference model and is explicit for this introductory lab.
    # It is not equivalent to KL regularization against a merged SFT reference.
    config = GRPOConfig(
        output_dir=str(args.out), max_steps=args.steps, learning_rate=args.lr or 5e-6,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.generation_batch_size,
        num_generations=args.num_generations, generation_batch_size=args.generation_batch_size,
        max_prompt_length=args.max_prompt_length, max_completion_length=args.max_completion_length,
        beta=0.0, loss_type="dapo", temperature=0.8, use_vllm=False,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True, optim="adamw_torch",
        logging_steps=1, save_strategy="no", report_to="none", seed=args.seed,
    )
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, args=config,
                          train_dataset=Dataset.from_list(rows),
                          reward_funcs=[format_reward, correctness_reward])
    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(args.out)
    save_metadata(args, trainer="GRPO", task="risk", beta=0.0,
                  precision="bf16" if bf16 else "fp16")


if __name__ == "__main__":
    main()
