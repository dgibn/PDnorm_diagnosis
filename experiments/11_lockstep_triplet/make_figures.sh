#!/bin/bash
#SBATCH --job-name=snap_lockstep_figs
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/11_lockstep_triplet/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/11_lockstep_triplet/logs/%x_%j.err
# Every run-11 figure, CPU only.  Reads lockstep_<tag>.json (or _partial.json).
#   bash experiments/11_lockstep_triplet/make_figures.sh          # now, partial ok
#   sbatch --dependency=afterok:<run11 job> .../make_figures.sh   # after the run
set -euo pipefail
LIB=/projects/vig/divs/PDnorm_diagnosis/experiments/_lib
RUN=/projects/vig/divs/PDnorm_diagnosis/experiments/11_lockstep_triplet
PY=/projects/vig/divs/envs/UFM/bin/python
cd "$LIB"
echo "== heatmaps: whole model (244 layers) + per block (15) + inner layers per block"
$PY conflict_heatmaps_all.py --run-dir "$RUN"
echo "== conflict lines: whole-model cosine, 3 comparisons"
$PY whole_model_conflict_lines.py --run-dir "$RUN" --tag lockstep
echo "== gradient-norm lines: whole model"
$PY whole_model_grad_norm_figure.py --run-dir "$RUN" --tag lockstep
echo "== gradient-norm lines: per block and per layer"
$PY grad_norm_figures.py --run-dir "$RUN" --tag lockstep
echo "done"; ls -la "$RUN"/*.png
