#!/usr/bin/env bash
# Learned-value study (README.md): CPU only, no Slurm, no GPU. Run on uoa-lab1 or uoa-lab3 from the repository root:
#   cd ~/Retrieval-hate && R=runs/20261212_halt_revision/learned_value && mkdir -p $R && \
#     TAG=<tag> [JOBS="corpus:seed,seed ..."] setsid nohup bash \
#       experiments/20261212_halt_revision/learned_value/launch/run_cpu.sh <script.py> <arguments without \
#       --corpus/--seeds/--tag> > $R/launch_<tag>.out 2>&1 &
# One single-thread python process per job of JOBS (default 6: HateMM and HateClipSeg one per seed pair, DeHate one
# per seed). Every process writes its pid to $R/run_<tag>_<corpus>_<seeds>.pid and its log to
# $R/log_<tag>_<corpus>_<seeds>.log; this launcher's pid is in $R/launch_<tag>.pid; the last line of the launcher's
# output is ALLDONE.
set -uo pipefail
cd "$HOME/Retrieval-hate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
P="$HOME/miniconda3/envs/HateVideo/bin/python"
E=experiments/20261212_halt_revision/learned_value
R=runs/20261212_halt_revision/learned_value
TAG="${TAG:-main}"
JOBS="${JOBS:-hatemm:234,2025,3407 hateclipseg:234,2025,3407 dehate:234 dehate:2025 dehate:3407}"
mkdir -p "$R"
echo $$ > "$R/launch_${TAG}.pid"
echo "host $(hostname) | $(date -Iseconds) | tag $TAG | jobs $JOBS | $*"
SCRIPT="$1"; shift
for j in $JOBS; do
  c="${j%%:*}"; s="${j##*:}"
  nice -n 5 "$P" "$E/$SCRIPT" --corpus "$c" --seeds ${s//,/ } --tag "$TAG" "$@" > "$R/log_${TAG}_${c}_${s//,/-}.log" 2>&1 &
done
wait
echo "ALLDONE $TAG $(date -Iseconds)"
