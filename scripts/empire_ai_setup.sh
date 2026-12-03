#!/bin/bash
# One-time setup on an Empire AI LOGIN node, before submitting any job.
#
# Run this on the login node, not inside a Slurm job. Compute nodes usually have
# no internet access, so everything that needs downloading has to happen here.
# A job that tries to download will sit in the queue, start, and then fail.
#
#   ssh <username>@alpha.empire-ai.org
#   git clone https://github.com/ava-yahyapour/ghost-evidence.git
#   cd ghost-evidence
#   bash scripts/empire_ai_setup.sh

set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="$(pwd)"
export HF_HOME="${PROJECT}/.hf"

echo "project: $PROJECT"

# Clusters use environment modules rather than a system Python.
# Check what is there with: module avail
module load python 2>/dev/null || echo "no python module; using system python3"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -q --upgrade pip

echo "=== installing ==="
pip install -q -e ".[dev]"
pip install -q vllm sentence-transformers datasketch

echo "=== tests (no GPU needed) ==="
python -m pytest -q

echo "=== downloading SciFact ==="
python - <<'PY'
from ghost_evidence.data import download_scifact
print("SciFact at:", download_scifact("data"))
PY

echo "=== downloading the model (about 15GB, takes a while) ==="
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen2.5-7B-Instruct",
             "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
             "sentence-transformers/all-MiniLM-L6-v2"]:
    print("fetching", repo)
    snapshot_download(repo)
print("done")
PY

echo
echo "Setup complete. Next:"
echo "  1. sacctmgr show user \$USER format=user,cluster,account%30,QOS%50"
echo "  2. put your account and qos into scripts/empire_ai.slurm"
echo "  3. sbatch scripts/empire_ai.slurm"
