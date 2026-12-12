#!/usr/bin/env bash
# [E2 part 2] HALT's tree answers with the frozen VLM replaced by Qwen/Qwen3-VL-8B-Instruct (README.md section 2):
# experiments/20260925_query_paradigm/extract_tree_soft.py --model Qwen/Qwen3-VL-8B-Instruct --out-tag q3vl8b
# --backend hf --factor 32 --digits 12, every queryable node of manifest_words.jsonl, test, val and train.
# Arguments = corpora, one after the other. Per corpus: when its output file does not exist yet, the documented
# --limit check first (2 videos; the script prints the first-token top-20 of the first calls and stops the job when
# Yes / No are not what the model answers with), then the full run (resumes: videos in the file are skipped).
# Submit on the target host:
#   ssh uoa-lab3 'cd ~/Retrieval-hate && mkdir -p runs/20261212_halt_revision/e2_halt_qwen3/extract && \
#     sbatch -p local-sc474398 -J e2q3_extract -o runs/20261212_halt_revision/e2_halt_qwen3/extract/slurm_%j.out \
#     experiments/20261212_halt_revision/e2_halt_qwen3/launch/sbatch_extract.sh hateclipseg hatemm'
# Output data/vlm_tree/<Corpus>/soft_both_q3vl8b_p1.jsonl; logs runs/20261212_halt_revision/e2_halt_qwen3/extract/.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=54G
#SBATCH --time=1-00:00:00
set -uo pipefail
cd "$HOME/Retrieval-hate"
R=$PWD/runs/20261212_halt_revision/e2_halt_qwen3
L=$R/extract
mkdir -p $L $R/_tmp/xdg $R/_tmp/mpl $R/_hf_home
# weights: the existing copy on this machine (read only, offline); every other cache inside the run directory
export HF_HOME=$R/_hf_home HF_HUB_CACHE="${Q3_HUB:-$HOME/.cache/huggingface/hub}" HF_HUB_OFFLINE=1 TMPDIR=$R/_tmp \
  XDG_CACHE_HOME=$R/_tmp/xdg MPLCONFIGDIR=$R/_tmp/mpl DO_NOT_TRACK=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
P="$HOME/miniconda3/envs/HateVLM/bin/python"
declare -A DIR=([hatemm]=HateMM [hateclipseg]=HateClipSeg [dehate]=DeHate)
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | $(date -Iseconds) | corpora $* | code $(git log -1 --format='%s (%ad)')"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
run() { "$P" -u experiments/20260925_query_paradigm/extract_tree_soft.py --corpus "$1" --splits test,val,train \
          --view both --prompt p1 --model Qwen/Qwen3-VL-8B-Instruct --out-tag q3vl8b --backend hf --factor 32 \
          --hf-batch 32 --videos-per-batch 8 --digits 12 "${@:2}"; }
for c in "$@"; do
  f=data/vlm_tree/${DIR[$c]}/soft_both_q3vl8b_p1.jsonl
  if [ ! -s "$f" ]; then
    run "$c" --limit 2 > "$L/${c}_check_$(hostname).log" 2>&1 || { echo "FAILED check $c $(date -Iseconds)"; exit 1; }
    echo "check passed $c $(date -Iseconds)"
  fi
  run "$c" >> "$L/${c}_$(hostname).log" 2>&1 || { echo "FAILED extract $c $(date -Iseconds)"; exit 1; }
  n=$(wc -l < "$f"); m=$(wc -l < data/vlm_tree/${DIR[$c]}/manifest_words.jsonl)
  [ "$n" -eq "$m" ] || { echo "FAILED extract $c: $n of $m videos $(date -Iseconds)"; exit 1; }
  echo "done $c ($n videos) $(date -Iseconds)"
done
echo "DONE $(date -Iseconds)"
