#!/bin/bash
# Redraw run 14's figures from whatever JSON/NPZ is on disk, including mid-run
# from the *_partial pair.  CPU only, ~1 min.
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
python "$SNAP/experiments/_lib/step_conflict_figures.py" \
    --run-dir "${1:-$SNAP/experiments/14_joint_step_conflict}"
