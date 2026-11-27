#!/bin/bash
#SBATCH --job-name=snap_scale_in2out
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/08_scaled_indoor_to_outdoor/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/08_scaled_indoor_to_outdoor/logs/%x_%j.err

# ARM A: ScanNet scaled UP x11.885152 to SemanticKITTI's mean robust diagonal.
# plain BatchNorm/LayerNorm parameters -- the `nopdnorm` arm, on the two
# datasets that are still on this machine.
#
#   sbatch train_conflict_scannet_semantickitti.sh                     # full
#   sbatch train_conflict_scannet_semantickitti.sh --steps 40 \
#          --conflict-every 10 --val-limit 2 --tag sn_sk_smoke         # smoke
#
# Everything after the script name is forwarded to the trainer, and argparse
# takes the LAST --tag, so overriding the tag works.
#
# ONE A6000, deliberately.  The conflict probe holds two full gradient sets at
# once and needs ~23 GiB, which an A5000 at 24 GiB does not survive (that is a
# measured number, not a guess).  Pin the GRES; do not let this land on a5000.
# World size is 1: a run at a different rank count is not comparable to the
# others, and the OOM-skip path is unsafe under DDP anyway (CLAUDE.md 4e).
#
# --auto-resume CONTINUES AN EXISTING CHECKPOINT AT $CKPT_DIR/$TAG.pth.  That is
# what makes a re-submit after a timeout cheap, and it is also a trap: on
# 2026-11-03 a resubmit silently picked up the checkpoint of a CANCELLED run
# that had been dropping 70% of its steps to OOM, resumed it at step 1000 and
# reported "FROM SCRATCH" two lines earlier.  Before re-running an arm from the
# beginning, DELETE that file.  Check the log for "auto-resumed" whenever a run
# is meant to start clean.
#
# NOT comparable to plots/partials/branch_conflict_scratch_*_partial.json --
# those used KITTI-360 as the outdoor domain, and that data no longer exists
# on /scratch.  See the script's module docstring.

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/08_scaled_indoor_to_outdoor
cd "$SNAP"
mkdir -p "$RUN/logs"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
# PTv3 hardcodes enable_flash=False (src/snap.py:82), so attention runs the fp32
# quadratic path and the allocator fragments badly without this.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

# Prove a CUDA CONTEXT can be created, not merely that the driver reports
# devices.  d3169 sat "idle" in sinfo with eight healthy-looking A6000s while
# every cudaSetDevice on it failed; torch.cuda.device_count() still returned 8
# there, so any check built on device_count passes on a node that cannot run a
# single tensor.  nvidia-smi reads NVML and creates no context.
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
CKPT_DIR=/scratch/$USER/snap_scale_in2out
mkdir -p "$CKPT_DIR"

TAG=scale_in2out

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
echo "arm: no-PDNorm (plain BatchNorm1d/LayerNorm), ScanNet + SemanticKITTI"

python "$SNAP/experiments/_lib/train_conflict_scannet_semantickitti.py" \
  --plot-dir "$RUN" \
  --coord-scale-indoor 11.885152 \
  --coord-scale-outdoor 1.0 \
  --scale-grid-with-coords \
    --scratch \
    --auto-resume \
    --force-domain native \
    --tag "$TAG" \
    --ckpt-dir "$CKPT_DIR" \
    --save-every 1000 \
    --steps 15000 \
    --lr 1e-4 \
    --clip-grad 1.0 \
    --conflict-every 50 \
    --log-every 50 \
    --seed 42 \
    --scannet-root       "$SCANNET" \
    --semantickitti-root "$SEMKITTI" \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"

echo
echo "done. figures and JSON under $RUN/"
ls -la "$RUN"/branch_conflict_*"$TAG"* 2>/dev/null || true
