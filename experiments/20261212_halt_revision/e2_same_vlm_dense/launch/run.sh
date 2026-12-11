#!/bin/bash
# Body of the dense-prompting Slurm jobs (README.md). Arguments = tasks, run one after the other; every stage is
# resumable per video (units.jsonl), so a job that hits the time limit can be submitted again with the same tasks.
#   <arm>:<Dataset>[:<flags, comma-separated>]   e.g. vlm_qwen25:HateMM:--window,16   vlm:HateMM:--window,0,--max-frames,32
# A failed task prints FAILED and the next one still runs. evaluate.py runs at the end.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
R=$PWD/runs/20261212_halt_revision/e2_same_vlm_dense
X=experiments/20261212_halt_revision/e2_same_vlm_dense
export HF_HOME=$R/_hf_home HF_HUB_OFFLINE=1 TMPDIR=$R/_tmp XDG_CACHE_HOME=$R/_tmp/xdg MPLCONFIGDIR=$R/_tmp/mpl \
  TORCHINDUCTOR_CACHE_DIR=$R/_tmp/torchinductor TRITON_CACHE_DIR=$R/_tmp/triton DO_NOT_TRACK=1 PYTHONUNBUFFERED=1
mkdir -p $R/_tmp/xdg $R/_tmp/mpl
echo "host $(hostname) job ${SLURM_JOB_ID:-none} tasks $* $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
HF=$HOME/miniconda3/envs/HateVLM/bin/python
CPU=$HOME/miniconda3/envs/HateVideo/bin/python
failed=()
for task in "$@"; do
  IFS=: read -r a b c <<< "$task"
  f=${c//,/ }
  echo "$(date -Is) TASK START $task"
  $HF $X/dense.py infer --arm $a --dataset $b $f && $CPU $X/dense.py raster --arm $a --dataset $b $f
  rc=$?
  if [ $rc -eq 0 ]; then echo "$(date -Is) TASK DONE $task"; else echo "$(date -Is) TASK FAILED $task rc=$rc"; failed+=("$task"); fi
done
$CPU $X/evaluate.py || failed+=("evaluate")
if [ ${#failed[@]} -eq 0 ]; then echo "$(date -Is) ALL TASKS DONE"; else echo "$(date -Is) FAILED: ${failed[*]}"; exit 1; fi
