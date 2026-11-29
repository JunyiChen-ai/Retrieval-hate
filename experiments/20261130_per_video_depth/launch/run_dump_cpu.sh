#!/usr/bin/env bash
# Per-video trajectories of the revision-7 checkpoints (dump_trajectories.py) on the CPU, no Slurm. The corpora run
# one after another, the three seeds of a corpus concurrently with 2 threads each. Start on the target host,
# detached, from the main checkout:
#   ssh <host> 'cd ~/Retrieval-hate; mkdir -p runs/20261130_per_video_depth/traj; setsid nohup bash \
#     experiments/20261130_per_video_depth/launch/run_dump_cpu.sh "<corpus> [<corpus> ...]" [max calls] \
#     > runs/20261130_per_video_depth/traj/cpu_<tag>.out 2>&1 < /dev/null & disown'
# Finished trials are skipped. PID: runs/20261130_per_video_depth/traj/cpu_run_<first corpus>.pid.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
P="$HOME/miniconda3/envs/HateVideo/bin/python"
O=runs/20261130_per_video_depth/traj
MC=${2:-32}
mkdir -p $O
echo $$ > $O/cpu_run_${1%% *}.pid
echo "host $(hostname) | $(date -Iseconds) | corpora $1 | max calls $MC | code $(git log -1 --format='%s (%ad)')"
fail=0
for c in $1; do
  pids=()
  for s in 234 2025 3407; do
    mkdir -p $O/$c/seed$s
    "$P" experiments/20261130_per_video_depth/dump_trajectories.py --corpus $c --seed $s --threads 2 --device cpu \
      --max-calls $MC --out-root $O >> $O/$c/seed$s/stdout_cpu.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  echo "corpus $c finished $(date -Iseconds) fail=$fail"
done
[ $fail -eq 0 ] && echo "DONE $(date -Iseconds)" || echo "FAILED $(date -Iseconds)"
