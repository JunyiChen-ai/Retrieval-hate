#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$HOME/miniconda3/envs/HateVideo/bin/python"
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | $(date -Iseconds) | args $*"
for pair in "$@"; do
  c="${pair%:*}"
  s="${pair#*:}"
  "$P" experiments/20261130_dynamic_query/replay_all.py --corpus "$c" --seed "$s" --device cuda --threads 2 \
    > "runs/20261130_dynamic_query/replay/${c}_s${s}.log" 2>&1 &
done
wait
echo "DONE $(date -Iseconds)"
