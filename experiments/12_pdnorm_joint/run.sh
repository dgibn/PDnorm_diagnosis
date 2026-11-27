#!/bin/bash
#SBATCH --job-name=snap_pdnorm_joint
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/12_pdnorm_joint/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/12_pdnorm_joint/logs/%x_%j.err
# RUN 12 -- the joint ScanNet + SemanticKITTI run with PDNorm ON.  ~4 h.
#
# --pdnorm makes every backbone BatchNorm1d/LayerNorm a PDNorm holding a 4-way
# ModuleList over ("Outdoor", "Indoor", "Part", "Aerial")
# (ptv3_backbone_domain.py:816); each forward indexes ONE branch by point.domain
# (:283), which the transforms already stamp: ScanNet -> "Indoor"
# (conf_input/scannet.py:44), SemanticKITTI -> "Outdoor" (semantic_kitti.py:28).
# Part and Aerial are never driven and stay at random init for the whole run.
# decouple=True / adaptive=False are the defaults, so this is DECOUPLED NORMS
# ONLY -- no CLIP-conditioned modulation path.
#
# CONTROL: run 11's joint arm.  Sequence 00's labels are gone, so every new run
# is on the 916-frame no-00 list, which rules runs 04 and 10 out as controls.
# The data pipeline here is therefore run 11's, not run 09's: no-00 outdoor
# train list and SemKITTI SphereCrop 96,000 (ScanNet keeps 102,400), applied by
# joint_pdnorm.py so no shared script is edited.
#
# --layer-depth 99 gives the 244-module granularity runs 10 and 11 used, not
# runs 04/09's 38 depth-3 groups: the question is whether the conflict that sat
# in enc3's norm1/norm2 relocates into the shared attention and MLP weights, and
# that needs per-module rows.
#
#   sbatch experiments/12_pdnorm_joint/run.sh      # full
#   sbatch experiments/12_pdnorm_joint/smoke.sh    # pre-flight, see smoke.sh
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/12_pdnorm_joint
TAG=pdnorm_joint
CKPT_DIR=/scratch/gupta.divyam/snap_pdnorm_joint
cd "$SNAP"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
SPLITS=/scratch/gupta.divyam/SNAP/splits

python "$RUN/joint_pdnorm.py" \
    --outdoor-point-max 96000 \
    --pdnorm \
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
    --scannet-root       /scratch/gupta.divyam/scannet_pointcept/scannet \
    --semantickitti-root /scratch/gupta.divyam/SemanticKITTI \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train_no00.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"

echo
echo "done. JSON under $RUN/"
ls -la "$RUN"/branch_conflict_*"$TAG"* 2>/dev/null || true
