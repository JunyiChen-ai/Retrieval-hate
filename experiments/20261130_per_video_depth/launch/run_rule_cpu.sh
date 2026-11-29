#!/usr/bin/env bash
# The per-video rule on the revision-7 checkpoints (replay_rule.py) on the CPU, no Slurm. The corpora run
# one after another, the three seeds of a corpus concurrently with 2 threads each. Start on the target host,
# detached, from the main checkout:
#   ssh <host> 'cd ~/Retrieval-hate; mkdir -p runs/20261130_per_video_depth/rule; setsid nohup bash \
#     experiments/20261130_per_video_depth/launch/run_rule_cpu.sh "<corpus> [<corpus> ...]" \
#     > runs/20261130_per_video_depth/rule/cpu_<tag>.out 2>&1 < /dev/null & disown'
# Finished trials are skipped. PID: runs/20261130_per_video_depth/rule/cpu_run_<first corpus>.pid.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
P="$HOME/miniconda3/envs/HateVideo/bin/python"
O=runs/20261130_per_video_depth/rule

mkdir -p $O
echo $$ > $O/cpu_run_${1%% *}.pid
echo "host $(hostname) | $(date -Iseconds) | corpora $1 | code $(git log -1 --format='%s (%ad)')"
fail=0
for c in $1; do
  pids=()
  for s in 234 2025 3407; do
    mkdir -p $O/$c/seed$s
    "$P" experiments/20261130_per_video_depth/replay_rule.py --corpus $c --seed $s --threads 2 --device cpu \
      --out-root $O >> $O/$c/seed$s/stdout_cpu.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  echo "corpus $c finished $(date -Iseconds) fail=$fail"
done
[ $fail -eq 0 ] && echo "DONE $(date -Iseconds)" || echo "FAILED $(date -Iseconds)"
