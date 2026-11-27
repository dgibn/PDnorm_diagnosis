#!/bin/bash
#SBATCH --job-name=snap_pdnorm_lockstep_figs
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/13_pdnorm_lockstep_triplet/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/13_pdnorm_lockstep_triplet/logs/%x_%j.err
# Every run-13 figure, CPU only.  Works on the partial JSON mid-run.
# The two plots the run exists for:
#   conflict_full_scannet_joint_vs_specialist_pdnorm_lockstep.png
#   conflict_full_semkitti_joint_vs_specialist_pdnorm_lockstep.png
set -euo pipefail
LIB=/projects/vig/divs/PDnorm_diagnosis/experiments/_lib
RUN=/projects/vig/divs/PDnorm_diagnosis/experiments/13_pdnorm_lockstep_triplet
PY=/projects/vig/divs/envs/UFM/bin/python
cd "$LIB"
$PY conflict_heatmaps_all.py --run-dir "$RUN"
$PY whole_model_conflict_lines.py --run-dir "$RUN" --tag pdnorm_lockstep
$PY whole_model_grad_norm_figure.py --run-dir "$RUN" --tag pdnorm_lockstep
$PY grad_norm_figures.py --run-dir "$RUN" --tag pdnorm_lockstep
echo "done"; ls -la "$RUN"/*.png
