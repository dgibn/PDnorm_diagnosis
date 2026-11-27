#!/bin/bash
#SBATCH --job-name=snap_geomnorm_out_figs
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/15_geomnorm_outdoor_scale/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/15_geomnorm_outdoor_scale/logs/%x_%j.err

# CPU only, ~1 min.  Safe to run mid-run: load() falls back to the _partial
# JSON when the final one is absent.
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/15_geomnorm_outdoor_scale
cd "$SNAP"
CONDA_BASE="${CONDA_BASE:-/shared/EL9/explorer/anaconda3/2024.06}"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP:$SNAP/experiments/_lib${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

python "$SNAP/experiments/_lib/conflict_heatmaps_all.py"      --run-dir "$RUN"
python "$SNAP/experiments/_lib/grad_norm_figures.py"          --run-dir "$RUN" --tag geomnorm_out || true
python "$SNAP/experiments/_lib/whole_model_grad_norm_figure.py" --run-dir "$RUN" --tag geomnorm_out || true
python "$SNAP/experiments/_lib/whole_model_conflict_lines.py"  --run-dir "$RUN" --tag geomnorm_out || true
ls -la "$RUN"/*.png
