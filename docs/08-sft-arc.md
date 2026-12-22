# 8. Supervised fine-tuning on ARC

The Python training logic remains identical to Module 7. Only resource allocation, software activation, storage and monitoring change.

## Before submission

![Prepare, transfer, submit, monitor and preserve an ARC experiment](../assets/training/arc-sft.png)

*The same Python trainer runs inside an allocated GPU job.*

1. Transfer the repository and permitted datasets using the procedure in [Module 2](02-arc-access.md).
2. Install the training environment once using [Module 3](03-environments.md).
3. Choose a GPU partition and any account required by RCS. Do not assume a fixed partition is available.
4. Run an interactive smoke test on an allocated GPU.
5. Generate the teaching dataset and create the log directory in persistent storage.

```bash
cd ~/HPC-Tutorial
python scripts/create_demo_data.py --out runs/demo
mkdir -p logs
export HPC_VENV="$PWD/.venv-train"
read -r -p "GPU partition: " GPU_PARTITION
sbatch --partition="$GPU_PARTITION" scripts/slurm_sft.sbatch \
  --data runs/demo/train.jsonl --out outputs/sft --steps 20
```

If your environment uses conda, set `HPC_ENV_SETUP` to a local trusted setup file that initializes conda and loads required modules; do not set `HPC_VENV` simultaneously. Add `--account` to sbatch if required. Override memory/time on submission to reflect actual measured resource use.

## Monitor

```bash
squeue -u "$USER"
# Substitute the actual job number in these commands.
tail -f logs/hpc-sft-JOB_ID.out
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

After completion, inspect the adapter and metadata:

```bash
ls -lh outputs/sft
python -m json.tool outputs/sft/run_config.json
```

The job's default current working directory is set to the submission directory. Store code and final outputs on durable shared storage rather than scratch. Use scratch only for replaceable temporary files; see [Module 4](04-slurm.md).

## Common problems

| Problem | Action |
| --- | --- |
| CUDA not available | Verify GPU allocation, active Python, PyTorch build and driver |
| OOM during model load | Choose smaller model or supported quantization; request suitable GPU |
| OOM during training | Reduce context length or micro-batch size; use gradient checkpointing |
| Model repository gated | Authenticate under approved account or choose an accessible alternative |
| Training stalls downloading | Use approved persistent cache and follow cluster network policy |
| Command not found | Ensure the environment is activated within the batch job |
| Invalid data | Validate JSONL, labels and token lengths before spending GPU time |

Next: [GRPO](09-grpo.md).
