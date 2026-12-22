#!/usr/bin/env bash
# Activate site-approved Python/CUDA modules before running this script.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
env_path="${1:-.venv}"
python -m venv "$env_path"
source "$env_path/bin/activate"
python -m pip install -r requirements-data.txt
echo "Data environment created. For GPU training, install the site-compatible PyTorch build first, then requirements-train.txt."
