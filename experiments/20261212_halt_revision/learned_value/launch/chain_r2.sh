#!/usr/bin/env bash
# Learned-value study, round 2 (dataset aggregation) for the corpora in JOBS: rows along the round-1 scorers' own
# trajectories on the training split, then chain_lv.sh for the round-2 variants. BASES = variants without the round
# suffix, e.g. "gb.held_vid.z gb.ref_kish.z".
#   cd ~/Retrieval-hate && R=runs/20261212_halt_revision/learned_value && CH=<name> JOBS="..." BASES="..." \
#     setsid nohup bash experiments/20261212_halt_revision/learned_value/launch/chain_r2.sh > $R/chain_<name>_rec.out 2>&1 &
set -uo pipefail
cd "$HOME/Retrieval-hate"
D=experiments/20261212_halt_revision/learned_value/launch
R=runs/20261212_halt_revision/learned_value
CH="${CH:-r2}"
echo $$ > "$R/chain_${CH}_rec.pid"
REC=""; V2=""; for b in $BASES; do REC="$REC rec_lv:$b.r1"; V2="$V2 $b.r2"; done
export JOBS
TAG="rec_${CH}" bash "$D/run_cpu.sh" lv_run.py --split train --sets O V --policies $REC
CH="$CH" VARIANTS="$V2" bash "$D/chain_lv.sh"
echo "CHAINDONE2 $CH $(date -Iseconds)"
