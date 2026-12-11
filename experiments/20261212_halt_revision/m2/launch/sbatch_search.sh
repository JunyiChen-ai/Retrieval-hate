#!/usr/bin/env bash
# [M2] sparse-training search of one corpus (seeds concurrently on one GPU), then the official-policy replay.
#   ssh <host> 'cd ~/Retrieval-hate && mkdir -p runs/20261212_halt_revision/m2/<tag> && sbatch -p local-<node> \
#     -J m2_<tag>_<corpus> -o runs/20261212_halt_revision/m2/<tag>/slurm_<corpus>_%j.out \
#     experiments/20261212_halt_revision/m2/launch/sbatch_search.sh <tag> <corpus> <train_calls> <val_calls> ["<seed> ..."]'
# Trial budget: src/qtl/search.py rule 7 (20 trials if the first took <= 1 h, else 5). A search cut by the 1-day
# limit resumes from its optuna.db when the same command is submitted again.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=54G
#SBATCH --time=1-00:00:00
set -uo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$HOME/miniconda3/envs/HateVideo/bin/python"
tag="$1"; c="$2"; tc="$3"; vc="$4"; seeds="${5:-234 2025 3407}"
R=runs/20261212_halt_revision/m2/$tag
O=$R/search
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | $(date -Iseconds) | $tag $c train_calls $tc val_calls $vc | seeds $seeds | code $(git log -1 --format='%s (%ad)')"
pids=()
for s in $seeds; do
  d=$O/$c/seed$s
  mkdir -p $d
  rm -f $d/search.DONE $d/search.FAILED
  ( "$P" experiments/20261212_halt_revision/m2/search.py --corpus $c --seed $s --out-root $O --num-workers 4 \
      --extra-config "{\"train_calls\": $tc, \"val_calls\": $vc}" \
      >> $d/search_stdout.log 2>&1 && touch $d/search.DONE || touch $d/search.FAILED ) &
  pids+=($!)
done
wait "${pids[@]}"
fail=0
for s in $seeds; do [ -f $O/$c/seed$s/search.FAILED ] && fail=1; done
[ $fail -eq 0 ] || { echo "FAILED search $(date -Iseconds)"; exit 1; }
mkdir -p $R/replay
pids=()
for s in $seeds; do
  "$P" experiments/20261212_halt_revision/m2/replay.py --corpus $c --seed $s --src $O --out-root $R/replay \
    > $R/replay/${c}_s${s}.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail -eq 0 ] && echo "DONE $(date -Iseconds)" || echo "FAILED replay $(date -Iseconds)"
