# 4. Slurm job scheduling

A Slurm allocation reserves CPUs, memory, GPUs and a wall-time budget. Batch scripts can run unattended after entering the queue; interactive allocations are for short debugging sessions. The institution sets resource and account policies.

## First CPU job

![Slurm lifecycle from submission to pending, running, finished and review](../assets/hpc/slurm-lifecycle.png)

*A job exiting the queue is not sufficient evidence that it succeeded.*

Create `cpu.sbatch` locally:

```bash
#!/bin/bash
#SBATCH --job-name=cpu-demo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
hostname
python -c 'print(sum(range(100)))'
```

Make the log directory **before** submission.

```bash
mkdir -p logs
sbatch cpu.sbatch
squeue -u "$USER"
```

If the site requires a partition or account, supply the appropriate `--partition` and `--account` options to sbatch. Keep `#SBATCH` directives before executable commands. Slurm does not expand normal shell variables inside those directives.

## Interactive GPU debugging

On ARC, first inspect availability using `sinfo` or `arc.hardware`. Set a valid GPU partition and account as appropriate:

```bash
read -r -p "GPU partition: " GPU_PARTITION
srun --partition="$GPU_PARTITION" --gres=gpu:1 --cpus-per-task=2 \
  --mem=8G --time=00:30:00 --pty bash
nvidia-smi
# Run a short test, then release:
exit
```

For systems using `salloc`, follow the site's instructions and start an `srun` job step if needed; allocation itself does not necessarily move the shell to a compute node.

## Batch template

![Illustrative annotated sbatch job directives](../assets/hpc/sbatch-resources.png)

*Example resource directives: host RAM and GPU VRAM are different resources.*

The repository includes GPU templates for SFT, GRPO, inference, and QA arrays. Submit from the repository root and set either:
- `HPC_VENV`: absolute path to an existing venv; or
- `HPC_ENV_SETUP`: absolute path to a trusted shell file that loads modules and activates conda. See the [example](../configs/hpc_env_setup.example.sh).

```bash
export HPC_VENV="$PWD/.venv-train"
mkdir -p logs
sbatch --partition="$GPU_PARTITION" scripts/slurm_sft.sbatch \
    --data runs/demo/train.jsonl --out outputs/sft --steps 20
```

The templates are single-GPU examples, not optimal resource settings for every model. If your site uses different GPU directives, adapt them according to official documentation.

## Monitor and diagnose

```bash
squeue -u "$USER"
scontrol show job JOB_ID
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
# On ARC if supported:
arc.job-info JOB_ID
# Stop only a job you intend to cancel:
scancel JOB_ID
```

| State or symptom | Interpretation / next action |
| --- | --- |
| PENDING | Inspect reason; queue or constraints may prevent allocation |
| RUNNING | Monitor logs and resource use |
| COMPLETED | Check output files and exit code; scientific validity still needs evaluation |
| OUT_OF_MEMORY | Determine host RAM versus VRAM; change the corresponding request or model settings |
| TIMEOUT | Reduce work, use checkpointing, or request a justified duration |
| FAILED | Inspect stderr, exit code, environment and data paths |
| Missing log file | Check that `logs/` existed at submission and submit directory is correct |

For repeated experiments use unique output directories. The sample trainers save final adapters but do not implement periodic checkpoint/resume; enable TRL checkpointing and record resume configuration for long experiments.

Next: [LLMs and fine-tuning](05-llms.md).
