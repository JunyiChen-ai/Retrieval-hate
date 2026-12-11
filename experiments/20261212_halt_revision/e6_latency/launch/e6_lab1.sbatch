#!/bin/bash
#SBATCH --job-name=e6-latency
#SBATCH --partition=local-sc474397
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/20261212_halt_revision/e6_latency/slurm_%x_%j.out
# [E6] wall-clock latency on uoa-lab1 (README.md). Submit on uoa-lab1 from the repository root:
#   sbatch experiments/20261212_halt_revision/e6_latency/launch/e6_lab1.sbatch
# Every stage skips result files that exist, so the same command resumes an interrupted job.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
R=runs/20261212_halt_revision/e6_latency
X=experiments/20261212_halt_revision/e6_latency
P=$HOME/miniconda3/envs/HateVideo/bin/python
mkdir -p $R/_tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TMPDIR=$PWD/$R/_tmp \
  DO_NOT_TRACK=1
echo "host $(hostname) job ${SLURM_JOB_ID:-none} $(date -Is)" | tee -a $R/run.log
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
uptime
failed=()
for c in hatemm hateclipseg dehate; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $P $X/halt_policy.py --corpus $c >> $R/halt_policy_$c.log 2>&1 \
    || failed+=("policy_$c")
  tail -2 $R/halt_policy_$c.log
done
for m in qwen25 qwen3; do
  echo "$(date -Is) START $m"
  $P $X/vlm_timing.py --model $m >> $R/vlm_timing_$m.log 2>&1 || failed+=("vlm_$m")
  grep -E "^(HALT|dense|FAILED|DONE|model loaded)" $R/vlm_timing_$m.log | tail -200
done
$P $X/make_tables.py > $R/make_tables.log 2>&1 || failed+=("tables")
uptime
if [ ${#failed[@]} -eq 0 ]; then echo "$(date -Is) ALL DONE" | tee -a $R/run.log; else echo "$(date -Is) FAILED: ${failed[*]}" | tee -a $R/run.log; exit 1; fi
