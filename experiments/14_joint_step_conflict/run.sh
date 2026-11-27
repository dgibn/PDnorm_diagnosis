#!/bin/bash
#SBATCH --job-name=snap_step_conflict
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/14_joint_step_conflict/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/14_joint_step_conflict/logs/%x_%j.err
# RUN 14 -- the domain conflict between the REAL TRAINING GRADIENTS of
# consecutive steps, averaged over 100-step bins.  Joint model only, PDNorm OFF.
#
# Every conflict number on disk is cos(grad indoor, grad outdoor) at ONE fixed
# val cloud per domain, from two EXTRA backward passes every 50 steps.  Here the
# joint stream already alternates domains, so every consecutive pair of steps is
# one indoor and one outdoor gradient: each step's gradient is kept, cosined
# against the previous step's and discarded.  ~99 distinct sample pairs per
# 100-step bin, for ZERO extra passes.
#
# The pair is at theta(t) and theta(t+1), both in train() mode, so it is the
# conflict between the update directions actually applied -- not the same
# quantity as the old probe (see the module docstring).  --calibrate-every 500
# re-measures the same pair the old way (two eval passes at one theta) so the
# difference is measured, not assumed.
#
# PDNorm is off and must stay off: this is a within-model comparison, and with
# PDNorm on the 79 per-domain norms are disjoint parameter sets that score
# n_shared=0 (CLAUDE.md 4g).  The script refuses --pdnorm.
#
# Protocol otherwise identical to run 11's joint arm, so the fixed-cloud probe
# it also records every 50 steps is directly comparable to runs 04/09/10/11:
# no-00 SemKITTI list (916 frames), SemKITTI SphereCrop 96,000 / ScanNet
# 102,400, seed 42, 15,000 steps, batch 1, AdamW 1e-4, OneCycle 3% warmup,
# clip 1.0.
#
#   sbatch experiments/14_joint_step_conflict/run.sh     # full, ~5.5 h
#   bash   experiments/14_joint_step_conflict/smoke.sh   # pre-flight, 40 steps
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/14_joint_step_conflict
cd "$SNAP"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
SPLITS=/scratch/gupta.divyam/SNAP/splits
python "$SNAP/experiments/_lib/train_joint_step_conflict.py" \
    --ckpt-dir /scratch/gupta.divyam/snap_step_conflict \
    --bin-width 100 \
    --calibrate-every 500 \
    --calibrate-seed 7700 \
    --probe-seed 1234 \
    --outdoor-point-max 96000 \
    --plot-dir "$RUN" \
    --tag step_conflict \
    --scratch \
    --force-domain native \
    --steps 15000 \
    --lr 1e-4 \
    --clip-grad 1.0 \
    --conflict-every 50 \
    --layer-depth 3 \
    --seed 42 \
    --scannet-root       /scratch/gupta.divyam/scannet_pointcept/scannet \
    --semantickitti-root /scratch/gupta.divyam/SemanticKITTI \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train_no00.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"
