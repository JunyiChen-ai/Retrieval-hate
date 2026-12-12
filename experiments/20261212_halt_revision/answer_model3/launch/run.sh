#!/usr/bin/env bash
# Answer-model study (README.md): CPU only, no Slurm, no GPU. Run on uoa-lab3 / uoa-lab1 from the repository root:
#   cd ~/Retrieval-hate && R=runs/20261212_halt_revision/answer_model3 && mkdir -p $R && \
#     TAG=<tag> [JOBS="corpus:i/n ..."] setsid nohup bash experiments/20261212_halt_revision/answer_model3/launch/run.sh \
#       <script.py> <arguments without --corpus/--tag/--part> > $R/launch_<tag>.out 2>&1 &
# One single-thread python process per job of JOBS ("corpus:i/n" = part i of n of the corpus's trials; "corpus" alone
# = all). Every process writes its pid file ($R/run_<tag>_*.pid, written by the script) and its log
# $R/log_<tag>_<corpus>_<i>of<n>.log; this launcher's pid is in $R/launch_<tag>.pid.
set -uo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
P="$HOME/miniconda3/envs/HateVideo/bin/python"
E=experiments/20261212_halt_revision/answer_model3
R=runs/20261212_halt_revision/answer_model3
TAG="${TAG:-main}"
JOBS="${JOBS:-hatemm:0/2 hatemm:1/2 hateclipseg:0/2 hateclipseg:1/2 dehate:0/3 dehate:1/3 dehate:2/3}"
mkdir -p "$R"
echo $$ > "$R/launch_${TAG}.pid"
echo "host $(hostname) | $(date -Iseconds) | tag $TAG | jobs $JOBS | $*"
SCRIPT="$1"; shift
for j in $JOBS; do
  c="${j%%:*}"; part="0/1"; [[ "$j" == *:* ]] && part="${j##*:}"
  extra=(); [[ "$SCRIPT" == replay.py || "$SCRIPT" == probe.py ]] && extra=(--part "$part")
  "$P" "$E/$SCRIPT" --corpus "$c" --tag "$TAG" "${extra[@]}" "$@" > "$R/log_${TAG}_${c}_${part/\//of}.log" 2>&1 &
done
wait
echo "ALLDONE $TAG $(date -Iseconds)"
