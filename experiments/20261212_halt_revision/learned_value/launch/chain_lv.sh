#!/usr/bin/env bash
# Learned-value study, steps 3-4 for the corpora in JOBS (run_cpu.sh format): fit the scorers of VARIANTS on the
# training rows, replay them on validation (selection) and on test (O and V trials) next to the baselines.
#   cd ~/Retrieval-hate && R=runs/20261212_halt_revision/learned_value && CH=<name> JOBS="..." VARIANTS="..." \
#     setsid nohup bash experiments/20261212_halt_revision/learned_value/launch/chain_lv.sh > $R/chain_<name>.out 2>&1 &
# pid of this chain: $R/chain_<name>.pid; last line of its output: CHAINDONE.
set -uo pipefail
cd "$HOME/Retrieval-hate"
L=experiments/20261212_halt_revision/learned_value/launch/run_cpu.sh
R=runs/20261212_halt_revision/learned_value
CH="${CH:-lv}"
echo $$ > "$R/chain_${CH}.pid"
LV=""; for v in $VARIANTS; do LV="$LV lv:$v"; done
export JOBS
TAG="fit_${CH}" bash "$L" lv_fit.py --sets O V --variants $VARIANTS
TAG="lvval_${CH}" bash "$L" lv_run.py --split val --sets O V --policies halt oneshot uniform $LV
TAG="lvtest_${CH}" bash "$L" lv_run.py --split test --sets O V --policies halt oneshot uniform $LV
echo "CHAINDONE $CH $(date -Iseconds)"
