#!/bin/bash
#SBATCH --job-name=snap_drift_tl
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/10_joint_specialist_drift/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/10_joint_specialist_drift/logs/%x_%j.err

# Joint ScanNet+SemanticKITTI training that ALSO measures, at every probe step,
# how far the joint model's gradient has moved from each specialist's.
#
# Protocol is run 04's EXACTLY (15,000 steps, --no-pdnorm, batch 1, lr 1e-4
# OneCycle 3% warmup, seed 42, same lists, native geometry) so run 04 remains
# the control and the two depth-3 conflict traces should agree.
#
#   sbatch experiments/10_joint_specialist_drift/run.sh                  # full
#   sbatch experiments/10_joint_specialist_drift/run.sh \
#       --steps 40 --conflict-every 10 --val-limit 2 --tag drift_smoke   # smoke
#
# --no-pdnorm is REQUIRED: all three checkpoints are plain BatchNorm/LayerNorm
# models.  Built with PDNorm the norm keys would not match and load_state_dict
# runs strict=False, silently leaving the specialist norms at random init.

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/10_joint_specialist_drift
cd "$SNAP"
mkdir -p "$RUN/logs"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

SPLITS=/scratch/gupta.divyam/SNAP/splits
SCANNET=/scratch/gupta.divyam/scannet_pointcept/scannet
SEMKITTI=/scratch/gupta.divyam/SemanticKITTI
CKPT=/scratch/gupta.divyam/snap_drift_timeline

python "$SNAP/experiments/_lib/train_joint_drift_timeline.py" \
    --indoor-ckpt  /scratch/gupta.divyam/snap_scannet_scratch/sn_scratch_bn.pth \
    --outdoor-ckpt /scratch/gupta.divyam/snap_semantickitti_scratch/sk_scratch_bn_fix.pth \
    --plot-dir "$RUN" \
    --tag drift_tl \
    --scratch \
    --no-pdnorm \
    --force-domain native \
    --steps 15000 \
    --lr 1e-4 \
    --clip-grad 1.0 \
    --conflict-every 50 \
    --layer-depth 3 \
    --seed 42 \
    --save-ckpt "$CKPT/drift_tl.pth" \
    --save-every 1000 \
    --scannet-root       "$SCANNET" \
    --semantickitti-root "$SEMKITTI" \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"

echo
echo "done. outputs under $RUN/"
ls -la "$RUN"/*.json "$RUN"/*.png 2>/dev/null || true
