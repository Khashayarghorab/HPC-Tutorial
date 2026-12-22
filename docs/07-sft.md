# 7. Supervised fine-tuning (SFT) on Colab or a GPU workstation

SFT learns to generate desired responses from labeled prompts. For a causal LLM, the objective is next-token cross-entropy on the target completion. This project uses prompt-completion examples and completion-only loss so the prompt conditions generation but does not provide the target loss.

## Model selection

The default `Qwen/Qwen2.5-0.5B-Instruct` is chosen because it is relatively small and has an instruction chat template. You may instead choose a compatible instruction model such as Llama 3.2 Instruct if you have access and appropriate hardware. A model's license, tokenization, EOS configuration and GPU memory needs must be checked independently.

## Colab setup

1. Copy or clone the repository into the runtime. Set the runtime hardware accelerator to GPU.
2. Confirm CUDA with `nvidia-smi` and check PyTorch in Python.
3. Install `requirements-train.txt` only after ensuring the installed torch build is compatible. Restart the kernel if Colab requires it.
4. Run [the SFT notebook](../notebooks/SFT_Colab.ipynb) or the equivalent CLI below.
5. Save final artifacts to durable authorized storage; the runtime filesystem is temporary.

## Prepare and train

![JSONL validation through chat formatting, LoRA, SFT and artifacts](../assets/training/sft-workflow.png)

*SFT training workflow in the reference implementation.*

From repository root:

```bash
python scripts/create_demo_data.py --out runs/demo
python scripts/sft_train.py --task risk --data runs/demo/train.jsonl \
  --out outputs/sft --steps 20 --rank 8 --max-length 512
```

To train the document QA path instead:

```bash
python scripts/sft_train.py --task qa --data examples/qa.jsonl \
  --out outputs/qa-sft --steps 5
```

Replace the tiny QA fixture with a licensed, reviewed dataset to run a meaningful experiment. The QA CLI accepts the normalized question-answer, Alpaca, and two-turn ChatML formats exported by Module 6.

## Implementation

![System and user prompt loss masked; assistant completion trained](../assets/training/sft-loss-mask.png)

*Completion-only loss targets assistant tokens while retaining prompt context.*

The script validates input, maps each record to conversational `prompt` and `completion`, then uses the tokenizer's chat template. It checks the token length before training and fails if the example exceeds the configured budget. Do not replace a model's actual chat template with a guessed generic template.

The core setup uses TRL's `SFTTrainer` and `LoraConfig`:

| Parameter | Reference setting | Meaning |
| --- | --- | --- |
| Learning rate | 2e-4 | Initial LoRA learning rate |
| LoRA rank | 8 | Rank of adapter matrices |
| LoRA alpha | 16 | Adapter scaling parameter |
| Batch per device | 1 | Number of examples per micro-batch |
| Gradient accumulation | 4 | Micro-batches per optimizer step |
| Sequence length | 512 | Limit on prompt and target tokens |
| Optimizer steps | 20 | Small demonstrator run |
| Precision | BF16 or FP16 | Based on GPU support |

For a single device, nominal effective batch size is micro-batch size times accumulation. This does not imply all steps always contain the same number of tokens. A larger batch may change learning dynamics. Track actual training loss, throughput, and memory usage.

## Artifacts

The output directory contains LoRA adapter weights/config, tokenizer files, and `run_config.json` recording critical parameters, package versions, model revision where available and the data checksum. This tutorial does not save periodic checkpoints by default. For long runs, configure checkpoint frequency, retention and resume behavior in TRL. Do not overwrite previous run directories.

Use the same base model and tokenizer in inference. Do not assume lower training loss means a better held-out model; [Module 10](10-evaluation.md) is required to assess improvements.

Next: [SFT on ARC](08-sft-arc.md).
