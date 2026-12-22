# Original lecture compatibility notes

The original slide decks remain byte-for-byte unchanged. The written modules and scripts are the maintained implementation, and override historical slide commands where they differ. The presentation text was inspected, but the decks were not visually redesigned or individually rendered.

| Deck | Correction or update in the written course |
| --- | --- |
| Terminal and Linux | Linux commands are case-sensitive (`pwd`, `ls`); practice in a dedicated folder and inspect targets before deleting. |
| HPC intro | Jobs absent from squeue may have finished, failed, timed out, or been cancelled; check sacct rather than assume success. VRAM and host RAM are distinct. |
| ARC access | Hardware, eligibility, VPN/MFA, storage limits and retention are time-sensitive. Refer to RCS before executing examples. |
| Modules/conda | Install site-compatible PyTorch first. CUDA modules and PyTorch bundled runtimes do not necessarily need identical versions; avoid conflicts. Use separate training and serving environments. |
| Slurm | Create logs before submission; use srun within allocations where required; discover valid partitions instead of hard-coding historical ones. ARC-specific paths/tools are not portable. |
| LLM intro | Next-token generation samples or chooses from a distribution, not always the most likely token. Fine-tuning does not guarantee factuality, safety or generalization. |
| QA pairs | SDK config uses vllm and generation sections. The maintained scripts bound chunk lengths, isolate array outputs, verify curation and export reviewed JSONL. Document-QA and ordinal labels have distinct targets. |
| SFT Colab | Reference code uses standard LoRA with TRL 0.23.0, not the slides' Unsloth/4-bit stack; uses completion-only loss and actual model chat templates. |
| SFT ARC | Correct submission filename is slurm_sft.sbatch, not slurm_sft.sbatchc. All CLI flags, output directories and scripts are documented in Modules 7–8. |
| GRPO | TRL generation batch counts sequences and must be divisible by the number of generations. The group is not multiplied twice to estimate compute. Rewards validate types and labels; no unused placeholder rewards or greedy JSON recovery. KL is explicitly off in the introductory lab. |
| Evaluation | Strict JSON and schema metrics are distinct. Accuracy includes missing and invalid outputs; conditional MAE needs coverage. Confusion matrices include an invalid/missing column. An improved metric is not a guaranteed training outcome. |
| Deployment | Adapter merging does not bypass model access/license obligations. Predictions retain raw completions, and schema validation is separate. Use maintained infer.py and slurm_infer.sbatch arguments. |

For original slide attribution and context, see [slides](../slides/README.md). Consult [official references](references.md) for software interfaces.
