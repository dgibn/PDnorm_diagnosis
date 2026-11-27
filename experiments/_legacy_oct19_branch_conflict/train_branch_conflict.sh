#!/bin/bash
#SBATCH --job-name=snap_branch_conflict
#SBATCH --partition=jiang
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.err

# Two SNAP training runs on a mixed ScanNet + KITTI-360 stream, each forcing
# every sample through one PDNorm branch, plus the native-routing control.
# See tools/train_branch_conflict.py for what is measured and why.
#
#   sbatch train_branch_conflict.sh
#   sbatch train_branch_conflict.sh --steps 400          # args pass through
#
# Interactively instead:
#   srun --partition=jiang --gres=gpu:a6000:1 --cpus-per-task=8 --mem=64G \
#        --time=02:00:00 --pty bash train_branch_conflict.sh

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
cd "$SNAP"

mkdir -p "$SNAP/dg_logs" "$SNAP/plots"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
# PTv3 hardcodes enable_flash=False (src/snap.py:82), so attention runs the
# fp32 quadratic path and the allocator fragments badly without this.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Checkpoints are ~190 MB each and /projects/vig is at its quota, so the
# trained weights go to /scratch.
CKPT_DIR=/scratch/$USER/snap_branch_conflict
mkdir -p "$CKPT_DIR"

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
    "$@"
}

# The two experiments that were asked for: every sample through one branch, so
# one of the two datasets is always mis-routed.
run Indoor  forced_indoor  "$@"
run Outdoor forced_outdoor "$@"

# The control. Each dataset keeps its own branch; everything else is identical,
# which is what makes the two heatmaps above readable as "conflict caused by
# sharing the branch" rather than "conflict between indoor and outdoor data".
# Drop this line if you only want the two forced runs.
run native  native         "$@"

# Cross-run figures: mIoU before/after per run, and the per-layer mean conflict
# with the runs side by side.
python tools/train_branch_conflict.py --summarize

echo
echo "done. figures and JSON under $SNAP/plots/"
ls -la "$SNAP"/plots/branch_conflict_* || true
