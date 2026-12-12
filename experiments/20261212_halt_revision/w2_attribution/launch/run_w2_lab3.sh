#!/usr/bin/env bash
# W2 attribution (README.md): CPU only, no Slurm, no GPU. Run on uoa-lab3 from the repository root:
#   cd ~/Retrieval-hate && mkdir -p runs/20261212_halt_revision/w2_attribution && \
#   setsid nohup bash experiments/20261212_halt_revision/w2_attribution/launch/run_w2_lab3.sh \
#       > runs/20261212_halt_revision/w2_attribution/launch.out 2>&1 &
# launch.pid = this script; every python process writes run_*.pid and log_*.log in the same directory.
set -uo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
P="$HOME/miniconda3/envs/HateVideo/bin/python"
E=experiments/20261212_halt_revision/w2_attribution
R=runs/20261212_halt_revision/w2_attribution
mkdir -p "$R"
echo $$ > "$R/launch.pid"
echo "host $(hostname) | $(date -Iseconds)"
for c in hatemm hateclipseg dehate; do
  "$P" "$E/answer_dists.py" --corpus "$c" > "$R/log_answer_dists_${c}.log" 2>&1 &
  for i in 0 1 2 3 4 5; do
    "$P" "$E/run_replay.py" --corpus "$c" --part "$i/6" > "$R/log_replay_${c}_${i}of6.log" 2>&1 &
  done
done
wait
echo "ALLDONE $(date -Iseconds)"
