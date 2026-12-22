#!/usr/bin/env bash
# Source from a submitted job. Submit from the repository root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
# Optional site-specific setup script can load modules and initialize conda.
if [[ -n "${HPC_ENV_SETUP:-}" && -n "${HPC_VENV:-}" ]]; then
    echo "Set HPC_ENV_SETUP or HPC_VENV, not both." >&2
    exit 2
fi
if [[ -n "${HPC_ENV_SETUP:-}" ]]; then
    source "$HPC_ENV_SETUP"
fi
if [[ -n "${HPC_VENV:-}" ]]; then
    source "$HPC_VENV/bin/activate"
fi
: "${SLURM_JOB_ID:?Must be inside a Slurm job}"
if [[ -d "/scratch/$SLURM_JOB_ID" ]]; then
    export TMPDIR="/scratch/$SLURM_JOB_ID"
fi
export TOKENIZERS_PARALLELISM=false
python --version
nvidia-smi
