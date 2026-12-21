#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -eu
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
python lab.py train --output "runs/$SLURM_JOB_ID"
python lab.py evaluate --output "runs/$SLURM_JOB_ID"
