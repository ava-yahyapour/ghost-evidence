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

# Clusters use environment modules rather than a system Python. The default
# python3 on Empire AI Alpha is 3.9, which this project does not support.
# Find what is available with: module spider python
module load Python/3.10.15 2>/dev/null \
  || module load python/3.11 2>/dev/null \
  || module load python3 2>/dev/null \
  || echo "no python module loaded; falling back to system python3"

PYVER=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
echo "python: $PYVER  ($(command -v python3))"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || {
  echo
  echo "ERROR: this project needs Python 3.10 or newer, found $PYVER."
  echo "Run 'module spider python' and load a newer one, then run this script again."
  exit 1
}

# This job needs roughly 25GB: the model is about 15GB, vLLM about 3GB, plus
# SciFact and the run outputs. Check before spending twenty minutes downloading.
NEED_GB=25
AVAIL_GB=$(df -BG --output=avail "$PROJECT" 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "${AVAIL_GB:-}" ] && [ "$AVAIL_GB" -lt "$NEED_GB" ]; then
  echo "WARNING: only ${AVAIL_GB}GB free here, and about ${NEED_GB}GB is needed."
fi
if command -v quota >/dev/null 2>&1; then
  echo "=== your quota ==="
  quota -s 2>/dev/null || true
  echo "If the space column has a * you are over the soft quota. Free space or"
  echo "move this project to scratch before continuing."
  echo
fi

# --clear matters. An existing .venv keeps whichever interpreter built it, so a
# venv created before the right module was loaded stays on the old Python and
# pip then refuses the install with a confusing version error.
python3 -m venv --clear .venv
source .venv/bin/activate

VENV_VER=$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
echo "venv python: $VENV_VER  ($(command -v python))"
python -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || {
  echo "ERROR: the virtual environment is on Python $VENV_VER, not 3.10+."
  echo "Run 'rm -rf .venv', load the right module, and try again."
  exit 1
}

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
