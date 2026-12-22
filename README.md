# High-Performance Computing for LLM Fine-Tuning

![High-performance computing for AI — Linux, Slurm, LLM fine-tuning, GRPO and deployment](assets/banner.png)

<div align="center">
  <a href="https://youtu.be/cfIj_1bTOeE"><img src="https://i.ytimg.com/vi/cfIj_1bTOeE/maxresdefault.jpg" width="100%" alt="Play the HPC Tutorial video on YouTube"></a>
  <br>
  <strong><a href="https://youtu.be/cfIj_1bTOeE">▶ Watch on YouTube · HPC Tutorial in 45 seconds</a></strong>
</div>

A practical tutorial for researchers and engineers who want to move language-model experiments from a notebook or local machine to a shared Slurm cluster. The material uses the University of Calgary's Advanced Research Computing (ARC) system as a concrete example while keeping the Python code portable.

**Author:** Khashayar Ghorab · University of Calgary

The course covers synthetic QA generation, parameter-efficient supervised fine-tuning (SFT), group relative policy optimization (GRPO), evaluation, and batch inference. It includes runnable scripts, reproducible teaching datasets, notebooks, job templates, and the original lecture slides as supplementary context.

## Learning objectives

- Distinguish login nodes, compute nodes, modules, environments, GPU memory, and shared storage.
- Submit, monitor, and troubleshoot Slurm jobs and job arrays.
- Convert authorized documents into QA datasets with text extraction, chunking, Synthetic Data Kit, and vLLM.
- Fine-tune an instruction model with LoRA using Hugging Face TRL.
- Continue training with rule-based GRPO rewards and inspect the trade-offs.
- Evaluate raw model output on independent splits and deploy adapters for batch inference.

## Course sequence

![Learning roadmap from Linux and HPC through dataset construction, SFT, GRPO and evaluation](assets/overview/course-roadmap.png)

| Module | Topic | Practical activity |
| --- | --- | --- |
| 0 | [Terminal and Linux](docs/00-terminal.md) | Navigate, inspect files and run commands |
| 1 | [HPC fundamentals](docs/01-hpc.md) | Inspect nodes and request CPU/GPU resources |
| 2 | [Accessing ARC](docs/02-arc-access.md) | SSH, data transfer, storage |
| 3 | [Software environments](docs/03-environments.md) | Create isolated Python environments |
| 4 | [Slurm](docs/04-slurm.md) | Run, monitor, and diagnose jobs |
| 5 | [LLMs and fine-tuning](docs/05-llms.md) | Compare prompting, RAG, SFT and GRPO |
| 6 | [Dataset construction](docs/06-data.md) | Extract text, generate/correct QA, build structured examples |
| 7 | [SFT on Colab and locally](docs/07-sft.md) | Train a LoRA adapter |
| 8 | [SFT on ARC](docs/08-sft-arc.md) | Submit single-GPU Slurm training |
| 9 | [GRPO](docs/09-grpo.md) | Implement and inspect ordinal rewards |
| 10 | [Evaluation](docs/10-evaluation.md) | Compare baseline, SFT and GRPO |
| 11 | [Inference and deployment](docs/11-deployment.md) | Load adapters, validate JSON and package artifacts |
| 12 | [Advanced concepts](docs/12-advanced-concepts.md) | Conceptual introduction to distributed training and VLMs (no runnable lab) |

Explore the [illustration library](assets/README.md) for original diagrams and the reproducible figure-generation instructions.

See [notebooks](notebooks/README.md) for guided labs, [slides](slides/README.md) for original lecture decks and their implementation notes, and [references](docs/references.md) for official documentation.

## Quick start (no GPU required)

Clone this repository (authorized access is required if it is private), then use Python 3.10-3.12 in its root.

```bash
git clone https://github.com/Khashayarghorab/HPC-Tutorial.git
cd HPC-Tutorial
```

```bash
python -m unittest discover -s tests -v
python scripts/smoke_test.py --out runs/smoke
```

The smoke test uses original sample text and deterministic fixtures. It exercises chunking, QA export, split generation and evaluation, but it **does not** run an LLM or establish model quality. Choose a new output directory for each run.

## End-to-end GPU example

On a machine with a compatible NVIDIA GPU, follow [environment setup](docs/03-environments.md) first. The reference model is the small public `Qwen/Qwen2.5-0.5B-Instruct`; the original lectures use Llama examples, which can be substituted with an appropriate instruction model and hardware.

```bash
python scripts/create_demo_data.py --out runs/demo

# 1. Base predictions
python scripts/infer.py --data runs/demo/id_test.jsonl \
  --out runs/predictions/base-id.jsonl

# 2. Supervised training
python scripts/sft_train.py --data runs/demo/train.jsonl \
  --out outputs/sft --steps 20

python scripts/infer.py --data runs/demo/id_test.jsonl --adapter outputs/sft \
  --out runs/predictions/sft-id.jsonl

# 3. Reward optimization, starting from SFT
python scripts/grpo_train.py --data runs/demo/train.jsonl \
  --sft-adapter outputs/sft --out outputs/grpo --steps 20

python scripts/infer.py --data runs/demo/id_test.jsonl --adapter outputs/grpo \
  --out runs/predictions/grpo-id.jsonl

# 4. Compare predictions with labels
for stage in base sft grpo; do
  python scripts/evaluate.py --data runs/demo/id_test.jsonl \
    --predictions "runs/predictions/${stage}-id.jsonl" \
    --out "results/${stage}-id.json"
done
```

Repeat inference and evaluation on `ood_test.jsonl`, using the same checkpoint and decoding settings. The example uses a **fictional ordinal classification task** to demonstrate engineering workflows. It is not a real construction-safety risk assessment or scientific benchmark. The small dataset and limited training steps are for plumbing and debugging rather than a performance claim.

For document-based QA generation and QA-specific SFT, see [Module 6](docs/06-data.md) and [Module 7](docs/07-sft.md). These are distinct from the structured task used in GRPO; only the structured task has verifiable ordinal labels.

## Repository layout

```text
HPC-Tutorial/
├── docs/                 # Complete written course and troubleshooting
├── assets/               # Original technical illustrations
├── notebooks/            # QA, Colab, GRPO and evaluation labs
├── scripts/              # Data, training, inference and Slurm entry points
├── configs/              # SDK configuration and site setup examples
├── examples/             # Public, original teaching inputs
├── slides/               # Original workshop decks and implementation notes
├── tests/                # CPU-only unit/regression checks
├── .github/workflows/    # Automated CPU checks
├── requirements-*.txt    # Separate data, training and notebook dependencies
└── LICENSE
```

## Reproducibility and scope

The training recipe targets TRL 0.23.0, one process and one GPU. The data and evaluation layer runs without GPU packages. The SDK and vLLM are optional and should use their own environment. Cluster-specific partitions, accounts, CUDA builds, quotas, and policies must be checked on your system. The CPU checks do not certify GPU, Slurm or SDK execution; see [validation status](docs/validation.md).

Do not commit private datasets, API tokens, model weights or large checkpoints. Use model/data sources with suitable permissions. Model and source licenses remain independent of the repository license.

## License

[MIT](LICENSE). The included lecture decks are supplied by the author; upstream software and any model or dataset used with the tutorial retain their own terms.
