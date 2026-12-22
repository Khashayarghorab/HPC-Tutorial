# Illustration library

This collection contains 32 original, repository-local PNG illustrations. They use the same visual language and are embedded throughout the written course. The schematic terminal panels are illustrative examples rather than real ARC screenshots; example reward scores and confusion-matrix counts are explanatory, not model benchmark results. No third-party photographs are included.

| Illustration | Lesson |
| --- | --- |
| [Data and model parallelism](advanced/parallelism.png) | [12-advanced-concepts](../docs/12-advanced-concepts.md) |
| [Vision-language model inputs and architecture](advanced/vlm-architecture.png) | [12-advanced-concepts](../docs/12-advanced-concepts.md) |
| [Repository cover banner](banner.png) | [README](../README.md) |
| [Source spans with overlapping chunks C1, C2 and C3](data/chunk-overlap.png) | [06-data](../docs/06-data.md) |
| [Document extraction, chunking, generation, filtering and export workflow](data/qa-pipeline.png) | [06-data](../docs/06-data.md) |
| [Quality review checklist covering grounding, answerability, coverage, privacy and splits](data/qa-review.png) | [06-data](../docs/06-data.md) |
| [Base model, adapter and tokenizer converge on generation, then validation](deployment/adapter-artifacts.png) | [11-deployment](../docs/11-deployment.md) |
| [Client, access gateway, model worker, validation and response](deployment/service.png) | [11-deployment](../docs/11-deployment.md) |
| [Five ordinal true-label rows and six columns including invalid or missing predictions](evaluation/confusion-matrix.png) | [10-evaluation](../docs/10-evaluation.md) |
| [One fixed split branches to base, SFT and GRPO evaluation](evaluation/fair-comparison.png) | [10-evaluation](../docs/10-evaluation.md) |
| [Schematic comparing fewer CPU cores with many GPU parallel execution units](gpu/cpu-vs-gpu.png) | [01-hpc](../docs/01-hpc.md) |
| [16-bit model weight storage examples and additional training memory components](gpu/memory-budget.png) | [01-hpc](../docs/01-hpc.md) |
| [Connection flow from workstation to compute node through SSH and Slurm](hpc/arc-access.png) | [02-arc-access](../docs/02-arc-access.md) |
| [Workstation, login node, Slurm, compute nodes and shared storage](hpc/cluster-architecture.png) | [01-hpc](../docs/01-hpc.md) |
| [Comparison of ARC, Colab, DGX Spark and a local GPU](hpc/compute-environments.png) | [01-hpc](../docs/01-hpc.md) |
| [Separate CPU data, training, serving and notebook environments](hpc/environment-isolation.png) | [03-environments](../docs/03-environments.md) |
| [Layered GPU driver, PyTorch, Transformers, PEFT, TRL and project dependencies](hpc/environment-stack.png) | [03-environments](../docs/03-environments.md) |
| [Illustrative annotated sbatch job directives](hpc/sbatch-resources.png) | [04-slurm](../docs/04-slurm.md) |
| [One manifest fans out to independent Slurm tasks then merges verified results](hpc/slurm-array.png) | [06-data](../docs/06-data.md) |
| [Slurm lifecycle from submission to pending, running, finished and review](hpc/slurm-lifecycle.png) | [04-slurm](../docs/04-slurm.md) |
| [Comparison of home, project, scratch and archive storage](hpc/storage.png) | [02-arc-access](../docs/02-arc-access.md) |
| [End-to-end course roadmap](overview/course-roadmap.png) | [README](../README.md) |
| [Root to home to project scripts directory path](terminal/paths.png) | [00-terminal](../docs/00-terminal.md) |
| [Illustrative Linux terminal showing pwd, mkdir, cd and ls](terminal/session.png) | [00-terminal](../docs/00-terminal.md) |
| [Prepare, transfer, submit, monitor and preserve an ARC experiment](training/arc-sft.png) | [08-sft-arc](../docs/08-sft-arc.md) |
| [One prompt leads to four completions with example reward values](training/grpo-group.png) | [09-grpo](../docs/09-grpo.md) |
| [Frozen weight matrix plus two trainable low-rank matrices](training/lora.png) | [05-llms](../docs/05-llms.md) |
| [Next-token inference loop from tokenization through decoding](training/next-token.png) | [05-llms](../docs/05-llms.md) |
| [Full fine-tuning, LoRA and QLoRA compared](training/quantization.png) | [05-llms](../docs/05-llms.md) |
| [Reward components and maximum score for the fictional task](training/reward-design.png) | [09-grpo](../docs/09-grpo.md) |
| [System and user prompt loss masked; assistant completion trained](training/sft-loss-mask.png) | [07-sft](../docs/07-sft.md) |
| [JSONL validation through chat formatting, LoRA, SFT and artifacts](training/sft-workflow.png) | [07-sft](../docs/07-sft.md) |

## Regenerate the illustrations

The source is [generate_illustrations.py](../scripts/generate_illustrations.py). Optional visual-generation dependency: Pillow. The tutorial's ordinary CPU tests and model-training scripts do not require it.

```bash
python -m pip install -r requirements-visuals.txt
python scripts/generate_illustrations.py
```

The output is deterministic for the same Pillow version and fonts; minor typography differences may occur across platforms. Figures are schematics, created specifically for this course. The original PowerPoint lecture decks are separate, unchanged supplementary materials.
