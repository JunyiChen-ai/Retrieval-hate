#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
# usage: sbatch -p <partition> --output=runs/20261212_halt_revision/m1/stage_a/slurm_%j.out launch/sbatch_stage_a.sh <tag> <variant> [<variant> ...]
set -euo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$HOME/miniconda3/envs/HateVideo/bin/python"
tag="$1"; shift
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | $(date -Iseconds) | variants $*"
mkdir -p runs/20261212_halt_revision/m1/stage_a
for c in hatemm hateclipseg dehate; do
  "$P" experiments/20261212_halt_revision/m1/stage_a.py --corpus "$c" --variants "$@" --device cuda --threads 4 \
    > "runs/20261212_halt_revision/m1/stage_a/${c}_${tag}.log" 2>&1 &
done
wait
echo "DONE $(date -Iseconds)"
