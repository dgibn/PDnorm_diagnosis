#!/bin/bash
#SBATCH --job-name=snap_geomnorm_verify
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/14_geomnorm_indoor_scale/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/14_geomnorm_indoor_scale/logs/%x_%j.err
# Spy on the live pipeline before either run is submitted.  Builds the datasets
# native and normalised, pulls the same val item through both, and asserts that
# voxelisation and grid_coord are untouched while coord is recentred + scaled.
# Takes the arm as $1: "in" (default) or "out".
set -euo pipefail
ARM="${1:-in}"
case "$ARM" in
  in)  SI=1.0;        SO=0.084139 ;;
  out) SI=11.885152;  SO=1.0 ;;
  *) echo "usage: $0 [in|out]" >&2; exit 1 ;;
esac

SNAP=/projects/vig/divs/PDnorm_diagnosis
cd "$SNAP"
# shellcheck disable=SC1091
CONDA_BASE="${CONDA_BASE:-/shared/EL9/explorer/anaconda3/2024.06}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP:$SNAP/experiments/_lib${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4

SPLITS=/scratch/gupta.divyam/SNAP/splits
python "$SNAP/experiments/_lib/verify_geometry_norm.py" \
    --geom-scale-indoor  "$SI" \
    --geom-scale-outdoor "$SO" \
    --outdoor-point-max 96000 \
    --force-domain native \
    --plot-dir /tmp/geomnorm_verify \
    --tag verify \
    --steps 1 \
    --seed 42 \
    --val-limit 2 \
    --scannet-root       /scratch/gupta.divyam/scannet_pointcept/scannet \
    --semantickitti-root /scratch/gupta.divyam/SemanticKITTI \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train_no00.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "${@:2}"
