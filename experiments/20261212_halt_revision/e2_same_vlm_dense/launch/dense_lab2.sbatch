#!/bin/bash
#SBATCH --job-name=e2-dense
#SBATCH --partition=local-sc474399
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/20261212_halt_revision/e2_same_vlm_dense/slurm_%x_%j.out
# Dense fixed-window prompting on uoa-lab2 (README.md). Submit from the repository root:
#   sbatch experiments/20261212_halt_revision/e2_same_vlm_dense/launch/dense_lab2.sbatch <task> <task> ...
bash experiments/20261212_halt_revision/e2_same_vlm_dense/launch/run.sh "$@"
