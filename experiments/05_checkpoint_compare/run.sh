#!/bin/bash
#SBATCH --job-name=snap_conflict_compare
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/05_checkpoint_compare/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/05_checkpoint_compare/logs/%x_%j.err

# ScanNet-vs-SemanticKITTI gradient conflict probed at several sets of weights.
#
#   sbatch conflict_compare_checkpoints.sh                       # 3 columns
#   sbatch conflict_compare_checkpoints.sh \
#     --ckpt "joint BN=/scratch/$USER/snap_conflict_sn_sk/nopdnorm_sn_sk.pth"
#
# Extra --ckpt arguments are appended to the defaults below, so adding the
# joint run's checkpoint once it exists is a one-line re-submit.
#
# A6000: the probe holds two full gradient sets of a 49.3M-parameter model plus
# a scene's activations and needs ~23 GiB; an A5000 at 24 GiB does not survive.

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/05_checkpoint_compare
cd "$SNAP"
mkdir -p "$RUN/logs"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

SPLITS=/scratch/gupta.divyam/SNAP/splits
SCANNET=/scratch/gupta.divyam/scannet_pointcept/scannet
SEMKITTI=/scratch/gupta.divyam/SemanticKITTI

python "$SNAP/experiments/_lib/conflict_compare_checkpoints.py" \
  --plot-dir "$RUN" \
    --scratch \
    --force-domain native \
    --repeats 2 \
    --out-tag compare_sn_sk \
    --ckpt "ScanNet only=/scratch/gupta.divyam/snap_scannet_scratch/sn_scratch_bn.pth" \
    --ckpt "SemKITTI only=/scratch/gupta.divyam/snap_semantickitti_scratch/sk_scratch_bn_fix.pth" \
    --scannet-root       "$SCANNET" \
    --semantickitti-root "$SEMKITTI" \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"

echo
ls -la "$RUN"/conflict_compare_sn_sk* 2>/dev/null || true
