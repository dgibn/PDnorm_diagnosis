#!/bin/bash
#SBATCH --job-name=snap_branch_conflict_splits
#SBATCH --partition=jiang
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.err

# train_branch_conflict.sh at full scale: the 1,201 / 312 ScanNet + KITTI-360
# splits instead of the five example scenes and the drive rotation.
#
# PREREQUISITES -- both are datasets that do not exist until they are built:
#   1. sbatch recover_kitti360_splits.sh      KITTI-360 ships no per-sweep labels
#   2. tools/preprocess_scannet.py --split all   raw ScanNet -> the .npy layout
# The trainer refuses to start if any split frame is missing its labels, so a
# half-finished prep fails fast rather than training on a silently smaller set.
#
#   sbatch train_branch_conflict_splits.sh
#   sbatch train_branch_conflict_splits.sh --steps 4000     # args pass through
#
# Everything about the EXPERIMENT is unchanged from train_branch_conflict.sh --
# the same three runs (two forced branches plus the native control), the same
# gradient-conflict probe. Only the data is bigger.

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
cd "$SNAP"
mkdir -p "$SNAP/dg_logs" "$SNAP/plots"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
# PTv3 hardcodes enable_flash=False (src/snap.py:82), so attention runs the fp32
# quadratic path and the allocator fragments badly without this.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SPLITS=/scratch/gupta.divyam/SNAP/splits
SCANNET=/scratch/gupta.divyam/ScanNet/preprocessed
CKPT_DIR=/scratch/$USER/snap_branch_conflict_splits
mkdir -p "$CKPT_DIR"

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# The split lists. --val-limit caps the held-out set: prompted_miou() walks the
# whole val set once before and once after training, with a forward pass per
# ground-truth instance, so the official 312 would cost more than the training.
SPLIT_ARGS=(
  --scannet-root        "$SCANNET"
  --indoor-train-list   "$SPLITS/scannet/scannetv2_train.txt"
  --indoor-val-list     "$SPLITS/scannet/scannetv2_val.txt"
  --outdoor-train-list  "$SPLITS/kitti360/kitti360_train.txt"
  --val-limit           16
)

run () {
  local domain=$1 tag=$2
  shift 2
  echo
  echo "=============================================================="
  echo "  forced branch: $domain   (tag: $tag)"
  echo "=============================================================="
  python tools/train_branch_conflict.py \
    --force-domain "$domain" \
    --tag "$tag" \
    --save-ckpt "$CKPT_DIR/$tag.pth" \
    "${SPLIT_ARGS[@]}" \
    "$@"
}

run Indoor  splits_forced_indoor  "$@"
run Outdoor splits_forced_outdoor "$@"
run native  splits_native         "$@"

python tools/train_branch_conflict.py --summarize

echo
echo "done. figures and JSON under $SNAP/plots/"
ls -la "$SNAP"/plots/branch_conflict_*splits* 2>/dev/null || true
