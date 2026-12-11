#!/usr/bin/env bash
# [E2 part 2] HALT (revision 7 first-level search) on the Qwen3-VL-8B answers, then the official-policy replay
# (README.md section 3). The search and the replay are the [M2] entry points with dense training calls
# (train_calls = val_calls = 0) and --extra-config '{"answer_source": "soft_both_q3"}'; nothing else differs from
# the Qwen2.5-VL-7B runs. Arguments = corpora, one after the other; per corpus the three seeds run concurrently on
# the one GPU (as in the revision-7 search), 20 trials per seed if the first trial took <= 1 h (src/qtl/search.py
# rule 7). A search cut by the 1-day limit resumes from its optuna.db when the same command is submitted again.
# Submit on the target host:
#   ssh uoa-lab3 'cd ~/Retrieval-hate && sbatch -p local-sc474398 -J e2q3_search \
#     -o runs/20261212_halt_revision/e2_halt_qwen3/slurm_search_%j.out \
#     experiments/20261212_halt_revision/e2_halt_qwen3/launch/sbatch_search.sh hateclipseg hatemm'
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=54G
#SBATCH --time=1-00:00:00
set -uo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$HOME/miniconda3/envs/HateVideo/bin/python"
M2=experiments/20261212_halt_revision/m2
R=runs/20261212_halt_revision/e2_halt_qwen3
O=$R/search
seeds="${SEEDS:-234 2025 3407}"
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | $(date -Iseconds) | corpora $* | seeds $seeds | code $(git log -1 --format='%s (%ad)')"
for c in "$@"; do
  pids=()
  for s in $seeds; do
    d=$O/$c/seed$s
    mkdir -p $d
    rm -f $d/search.DONE $d/search.FAILED
    ( "$P" $M2/search.py --corpus $c --seed $s --out-root $O --num-workers 4 \
        --extra-config '{"answer_source": "soft_both_q3", "train_calls": 0, "val_calls": 0}' \
        >> $d/search_stdout.log 2>&1 && touch $d/search.DONE || touch $d/search.FAILED ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  fail=0
  for s in $seeds; do [ -f $O/$c/seed$s/search.FAILED ] && fail=1; done
  [ $fail -eq 0 ] || { echo "FAILED search $c $(date -Iseconds)"; exit 1; }
  echo "search done $c $(date -Iseconds)"
  mkdir -p $R/replay
  pids=()
  for s in $seeds; do
    "$P" $M2/replay.py --corpus $c --seed $s --src $O --out-root $R/replay > $R/replay/${c}_s${s}.log 2>&1 &
    pids+=($!)
  done
  fail=0
  for p in "${pids[@]}"; do wait $p || fail=1; done
  [ $fail -eq 0 ] || { echo "FAILED replay $c $(date -Iseconds)"; exit 1; }
  echo "replay done $c $(date -Iseconds)"
done
echo "DONE $(date -Iseconds)"
