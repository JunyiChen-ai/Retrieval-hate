#!/usr/bin/env bash
# [Reviewer additions, part C] HALT with a state-specific length slope in the answer model: the revision-7 first-level
# search and then the official-policy replay, through the [M2] entry points (m2/search.py, m2/replay.py) with dense
# training calls and --extra-config '{"train_calls": 0, "val_calls": 0, "length_slope": "state"}'. Nothing else
# differs from the shared-slope runs (runs/20261110_prior_weight/search_first_level, runs/20261130_dynamic_query/replay).
# Arguments = <corpus>[:<seed>,<seed>...] tasks, one after the other; the seeds of a task run concurrently on the one
# GPU (default 234,2025,3407; DeHate: at most two seeds per job, memory). 20 trials per seed if the first trial took
# <= 1 h (src/qtl/search.py rule 7). A search cut by the 1-day limit resumes from its optuna.db when the same command
# is submitted again. Submit on the target host:
#   ssh uoa-lab1 'cd ~/Retrieval-hate && mkdir -p runs/20261212_halt_revision/reviewer_additions/c_state_slope && \
#     sbatch -p local-sc474397 -J c_slope -o runs/20261212_halt_revision/reviewer_additions/c_state_slope/slurm_%j.out \
#     experiments/20261212_halt_revision/reviewer_additions/c_state_slope/launch/sbatch_search.sh hateclipseg hatemm'
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=54G
#SBATCH --time=1-00:00:00
set -uo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$HOME/miniconda3/envs/HateVideo/bin/python"
M2=experiments/20261212_halt_revision/m2
R=runs/20261212_halt_revision/reviewer_additions/c_state_slope
O=$R/search
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | $(date -Iseconds) | tasks $* | code $(git log -1 --format='%s (%ad)')"
bad=0
for task in "$@"; do
  c="${task%%:*}"
  seeds="234 2025 3407"
  [ "$task" != "$c" ] && seeds="$(echo "${task#*:}" | tr ',' ' ')"
  echo "$(date -Iseconds) TASK START $c seeds $seeds"
  pids=()
  for s in $seeds; do
    d=$O/$c/seed$s
    mkdir -p $d
    rm -f $d/search.DONE $d/search.FAILED
    ( "$P" $M2/search.py --corpus $c --seed $s --out-root $O --num-workers 4 \
        --extra-config '{"train_calls": 0, "val_calls": 0, "length_slope": "state"}' \
        >> $d/search_stdout.log 2>&1 && touch $d/search.DONE || touch $d/search.FAILED ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  fail=0
  for s in $seeds; do [ -f $O/$c/seed$s/search.FAILED ] && fail=1; done
  if [ $fail -ne 0 ]; then echo "$(date -Iseconds) FAILED search $c"; bad=1; continue; fi
  mkdir -p $R/replay
  pids=()
  for s in $seeds; do
    "$P" $M2/replay.py --corpus $c --seed $s --src $O --out-root $R/replay > $R/replay/${c}_s${s}.log 2>&1 &
    pids+=($!)
  done
  fail=0
  for p in "${pids[@]}"; do wait $p || fail=1; done
  if [ $fail -ne 0 ]; then echo "$(date -Iseconds) FAILED replay $c"; bad=1; else echo "$(date -Iseconds) TASK DONE $c seeds $seeds"; fi
done
[ $bad -eq 0 ] && echo "ALL DONE $(date -Iseconds)" || { echo "FAILED $(date -Iseconds)"; exit 1; }
