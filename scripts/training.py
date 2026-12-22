"""Shared GPU setup and metadata for the single-GPU reference recipes."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform

from common import sha256


def common_args(parser: argparse.ArgumentParser, *, include_rank: bool = True) -> None:
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default=None, help="Immutable model commit, recommended for research")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=42)
    if include_rank:
        parser.add_argument("--rank", type=int, default=8)


def prepare_gpu(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. See the environment and Slurm guide.")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise RuntimeError("This teaching recipe supports one GPU/process only.")
    if args.steps < 1 or args.rank < 1 or (args.lr is not None and args.lr <= 0):
        raise ValueError("Invalid training parameters")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose a new output directory; examples do not overwrite checkpoints.")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if not tokenizer.chat_template:
        raise ValueError("Choose an instruction model with a chat template")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dtype)
    # Keep resolved upstream revision before wrapping with PEFT.
    args.resolved_revision = getattr(model.config, "_commit_hash", None)
    return model, tokenizer, bf16


def save_metadata(args, **extra):
    packages = {}
    for name in ("torch", "transformers", "trl", "peft", "accelerate", "datasets"):
        packages[name] = importlib.metadata.version(name)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(extra)
    config.update(data_sha256=sha256(args.data), packages=packages, python=platform.python_version())
    (args.out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
