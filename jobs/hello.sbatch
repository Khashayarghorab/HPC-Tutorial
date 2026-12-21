#!/bin/bash
#SBATCH --time=00:05:00
#SBATCH --mem=1G
set -eu
cd "$SLURM_SUBMIT_DIR"
hostname
python3 lab.py validate
