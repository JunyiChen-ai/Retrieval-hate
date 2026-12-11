#!/usr/bin/env bash
# Reviewer controls (README.md): CPU only, no Slurm, no GPU. Run on uoa-lab3 from the repository root:
#   cd ~/Retrieval-hate && setsid nohup bash experiments/20261212_halt_revision/controls/launch/run_controls_lab3.sh \
#       > runs/20261212_halt_revision/controls/launch.out 2>&1 &
# Every python process writes its pid to runs/20261212_halt_revision/controls/run_*.pid and its log next to it.
set -uo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
P="$HOME/miniconda3/envs/HateVideo/bin/python"
E=experiments/20261212_halt_revision/controls
R=runs/20261212_halt_revision/controls
mkdir -p "$R"
echo "host $(hostname) | $(date -Iseconds)"
CHEAP="halt_callable node_eig uniform8 uniform16 uniform8_fill uniform16_fill random_r0 random_r1 random_r2 random_r3 random_r4 oneshot oneshot_joint8 oneshot_joint16 nowave disjoint_only count_length count_one c1"
for c in hatemm hateclipseg dehate; do
  "$P" "$E/run_controls.py" --corpus "$c" --tag cheap --variants $CHEAP > "$R/log_${c}_cheap.log" 2>&1 &
  "$P" "$E/run_controls.py" --corpus "$c" --tag full_a --variants halt temper_0.5 > "$R/log_${c}_full_a.log" 2>&1 &
  "$P" "$E/run_controls.py" --corpus "$c" --tag full_b --variants temper_0.75 temper_1.0 > "$R/log_${c}_full_b.log" 2>&1 &
  for d in halt enum_sum enum_chain; do
    "$P" "$E/enum_exp.py" --corpus "$c" --drive "$d" > "$R/log_enum_${c}_${d}.log" 2>&1 &
  done
done
wait
echo "ALLDONE $(date -Iseconds)"
