#!/bin/bash
#SBATCH --job-name=snap_pdnorm_lockstep
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=20:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/13_pdnorm_lockstep_triplet/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/13_pdnorm_lockstep_triplet/logs/%x_%j.err
# RUN 13 -- run 11's lockstep triplet, with PDNorm ON.  ~12 h on an a6000.
#
# Joint + ScanNet-only + SemKITTI-only from ONE init, deep-copied twice, trained
# in lockstep so all three have taken t steps on the same LR schedule, probed
# together every 50 steps under a fixed serialization seed (1234 indoor /
# 1235 outdoor).  Identical to run 11 in every respect EXCEPT --pdnorm.
#
# WHY IT EXISTS: run 12 trained the PDNorm joint model alone, so there is no
# specialist side at any step, and --save-every 1000 overwrites one path per
# model, so no run's intermediate weights survive.  cos( grad L(theta_joint(t)),
# grad L(theta_specialist(t)) ) can only be measured inline while training.
#
# SPECIALISTS ARE PLAIN-NORM (--plain-specialists).  PDNorm on a single-domain
# model drives one branch and leaves three at random init for the whole run, so
# it buys nothing; this also makes run 13's specialists architecturally identical
# to run 11's.  The joint model keeps PDNorm -- it is the variable under test.
#
# The norms therefore do NOT line up by name on their own: the joint has
# "...norm1.0.norm.1.weight" where a specialist has "...norm1.0.weight", and
# _cos_pair intersects names, so every norm would silently vanish from the drift
# rows.  --plain-specialists renames the joint's ACTIVE branch onto the plain
# name per domain (Indoor on the indoor pass, Outdoor on the outdoor pass), so
# the drift rows INCLUDE the normalization layers, keyed exactly as run 11's.
# Joint-vs-joint still excludes them, as in run 12: indoor and outdoor drive
# different branches, so there is nothing shared to form a cosine over.  They
# draw as grey rows in that one figure.
#
#   sbatch experiments/13_pdnorm_lockstep_triplet/run.sh     # full, ~12 h
#   bash   experiments/13_pdnorm_lockstep_triplet/smoke.sh   # pre-flight, 40 steps
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/13_pdnorm_lockstep_triplet
cd "$SNAP"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
SPLITS=/scratch/gupta.divyam/SNAP/splits
python "$SNAP/experiments/_lib/train_lockstep_triplet.py" \
    --ckpt-dir /scratch/gupta.divyam/snap_pdnorm_lockstep \
    --probe-seed 1234 \
    --outdoor-point-max 96000 \
    --plot-dir "$RUN" \
    --tag pdnorm_lockstep \
    --scratch \
    --pdnorm \
    --plain-specialists \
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
