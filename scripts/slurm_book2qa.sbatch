#!/usr/bin/env bash
#SBATCH --job-name=hpc-qa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm_common.sh"
: "${SLURM_ARRAY_TASK_ID:?Submit as an array}"
# Choose a distinct port for concurrent jobs that share a node.
PORT=$((20000 + SLURM_JOB_ID % 30000))
srun python scripts/book2qa.py generate "$@" --chunk-index "$SLURM_ARRAY_TASK_ID" --start-vllm --port "$PORT"
