#!/bin/bash
#SBATCH --job-name=e2-dense
#SBATCH --partition=local-sc474398
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/20261212_halt_revision/e2_same_vlm_dense/slurm_%x_%j.out
# Dense fixed-window prompting on uoa-lab3 (reviewer_additions/README.md part D: the InternVL3.5-8B validation runs;
# its weights are on uoa-lab3, not on uoa-lab2). Same body as dense_lab2.sbatch. Before the first use on uoa-lab3:
# rsync _hf_code_16104f5/ and _val_cohort/ from uoa-lab2 and link the model into _hf_home/hub. Submit on uoa-lab3
# from the repository root:
#   sbatch experiments/20261212_halt_revision/e2_same_vlm_dense/launch/dense_lab3.sbatch <task> <task> ...
bash experiments/20261212_halt_revision/e2_same_vlm_dense/launch/run.sh "$@"
