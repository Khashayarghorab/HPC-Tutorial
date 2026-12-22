#!/usr/bin/env bash
#SBATCH --job-name=hpc-infer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/scripts/slurm_common.sh"
srun python scripts/infer.py "$@"
