#!/bin/bash
#SBATCH --job-name=snap_geomnorm_out
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/15_geomnorm_outdoor_scale/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/15_geomnorm_outdoor_scale/logs/%x_%j.err

# RUN 15 -- geometry-normalised joint model, PLAIN BatchNorm, EVERYTHING AT
# OUTDOOR SCALE (D_target = 87.309 m, run 07's mean robust SemanticKITTI diagonal).
#
#   coord' = (coord - robust_centre(coord)) * s        per cloud, 3 axes
#   s: indoor 11.885152, outdoor 1.0 (already there)
#
# The control is RUN 11's JOINT ARM (0.4781 indoor / 0.7729 outdoor), not runs
# 04/08/09/10 -- those trained on the old 1,201-frame SemanticKITTI list.  See
# _lib/train_geomnorm_joint.py's docstring for the full relationship to 08/09,
# whose scale constants these are.
#
#   sbatch run.sh                                                   # full
#   sbatch run.sh --steps 40 --conflict-every 10 --val-limit 2 \
#          --tag geomnorm_out_smoke --plot-dir <throwaway>            # smoke
#
# Everything after the script name is forwarded; argparse takes the LAST --tag.
# Smoke runs MUST go to experiments/_throwaway/ -- branch_conflict_figures.py
# --summarize globs branch_conflict_*.json and once drew a 40-step smoke as an
# arm (CLAUDE.md 6).
#
# ONE A6000, deliberately.  The conflict probe needs ~23 GiB and does not
# survive an a5000's 24 GiB (measured).  WORLD=1: the OOM-skip path is unsafe
# under DDP (CLAUDE.md 4e).
#
# --auto-resume CONTINUES $CKPT_DIR/$TAG.pth.  Delete that file before any
# intentional restart from scratch, and check the log says "FROM SCRATCH".

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/15_geomnorm_outdoor_scale
cd "$SNAP"
mkdir -p "$RUN/logs"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP:$SNAP/experiments/_lib${PYTHONPATH:+:$PYTHONPATH}"
# PTv3 hardcodes enable_flash=False (src/snap.py:82), so attention runs the fp32
# quadratic path and the allocator fragments badly without this.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

# Prove a CUDA CONTEXT can be created, not merely that the driver reports
# devices -- d3169 once sat "idle" with eight healthy-looking A6000s while
# every cudaSetDevice failed and device_count() still returned 8.
nvidia-smi -L || true
if ! python -c "
import torch
torch.cuda.set_device(0)
torch.zeros(8, device='cuda')
" 2>/dev/null; then
  echo "NODE $(hostname) CANNOT CREATE A CUDA CONTEXT -- requeueing elsewhere." >&2
  scontrol requeue "${SLURM_JOB_ID}" 2>/dev/null || exit 1
  sleep 60; exit 1
fi
echo "cuda context ok on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

SPLITS=/scratch/gupta.divyam/SNAP/splits
SCANNET=/scratch/gupta.divyam/scannet_pointcept/scannet
SEMKITTI=/scratch/gupta.divyam/SemanticKITTI
CKPT_DIR=/scratch/$USER/snap_geomnorm_out
mkdir -p "$CKPT_DIR"

TAG=geomnorm_out

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
echo "arm: no-PDNorm (plain BatchNorm1d/LayerNorm), geometry normalised to OUTDOOR scale"

python "$SNAP/experiments/_lib/train_geomnorm_joint.py" \
    --geom-scale-indoor  11.885152 \
    --geom-scale-outdoor 1.0 \
    --geom-pct 1.0 \
    --probe-seed 1234 \
    --outdoor-point-max 96000 \
    --force-domain native \
    --plot-dir "$RUN" \
    --tag "$TAG" \
    --ckpt-dir "$CKPT_DIR" \
    --save-every 1000 \
    --scratch \
    --auto-resume \
    --steps 15000 \
    --lr 1e-4 \
    --clip-grad 1.0 \
    --conflict-every 50 \
    --layer-depth 99 \
    --log-every 50 \
    --seed 42 \
    --scannet-root       "$SCANNET" \
    --semantickitti-root "$SEMKITTI" \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train_no00.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"

echo
echo "done. figures and JSON under $RUN/"
ls -la "$RUN"/branch_conflict_*"$TAG"* 2>/dev/null || true
