#!/bin/bash
# Run the main experiment on an Empire AI cluster (Slurm).
#
# This is nothing like Colab. There is no notebook and no "run cell". You submit
# a job, it waits in a queue, it runs without you, and you read the log afterwards.
#
# BEFORE THE FIRST SUBMISSION, three things:
#
# 1. Find your account name. Every job must name one. The quickest way is to
#    look at a job you have already run on this cluster:
#        sacct -u $USER --format=JobID,Account,Partition,QOS,State --starttime=2026-01-01
#    Take the Account column and put it below. If sacctmgr shows nothing for
#    your user, that does not mean you have no allocation; check sacct first.
#
# 2. Pre-download the model and the data on the LOGIN node, not here.
#    Compute nodes usually have no internet, so a job that tries to download
#    will fail after queueing. See scripts/empire_ai_setup.sh.
#
# 3. Use the alpha partition with one GPU. Single-GPU jobs there are routed to
#    the RTX 6000 pool, which holds a 7B model at full precision comfortably.
#    The beta partition needs a minimum of four GPUs per job, which this
#    workload does not need and should not ask for.
#
# Submit:   sbatch scripts/empire_ai.slurm
# Watch:    squeue -u $USER
# Log:      tail -f logs/ghost-<jobid>.out
# Cancel:   scancel <jobid>

#SBATCH --job-name=ghost-evidence
#SBATCH --account=CHANGE_ME              # the Account column from the sacct command above
#SBATCH --partition=alpha
# QOS is optional here. Add it only if a submission is rejected asking for one:
# #SBATCH --qos=<your tier>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00                  # the whole run is ~4h; leave headroom
#SBATCH --output=logs/ghost-%j.out
#SBATCH --error=logs/ghost-%j.err

set -euo pipefail
mkdir -p logs

echo "host:     $(hostname)"
echo "started:  $(date)"
nvidia-smi

# Keep model and dataset caches inside the project so nothing is written to a
# home directory that may be small or purged between jobs.
export HF_HOME="${SLURM_SUBMIT_DIR}/.hf"
export HF_HUB_OFFLINE=1                  # fail loudly rather than hanging with no internet
export TOKENIZERS_PARALLELISM=false

module load Python/3.10.15 2>/dev/null || true
source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"

MODEL="Qwen/Qwen2.5-7B-Instruct"

# Step 1: choose lambda and the relevance floor. Skip once you have them.
if [ ! -f runs/sweep/sweep.csv ]; then
  echo "=== sweep ==="
  python scripts/sweep_lambda.py --engine vllm --model "$MODEL" \
    --n-claims 50 --generations 3 --out-dir runs/sweep
  echo "Sweep done. Read runs/sweep/sweep.csv, pick lambda and min-rel, set them below,"
  echo "and submit again. Stopping here so the main run does not use the wrong settings."
  exit 0
fi

# Step 2: the main run. Put the winning values from the sweep here.
LAM=0.25
MIN_REL=0.5

echo "=== main run (lam=$LAM min_rel=$MIN_REL) ==="
python scripts/run_main.py --all --engine vllm --model "$MODEL" \
  --n-claims 150 --generations 6 --seeds 0 1 2 \
  --lam "$LAM" --min-rel "$MIN_REL" --out-dir runs/main

echo "=== ALCE scoring ==="
python scripts/score_alce.py --run-dir runs/main

echo "=== retraction (RQ4) ==="
python scripts/run_retraction.py --engine vllm --model "$MODEL" \
  --n-claims 150 --generations 6 --retract-at 3 \
  --lam "$LAM" --min-rel "$MIN_REL" --out-dir runs/retraction

echo "finished: $(date)"
