#!/bin/bash
#SBATCH --job-name=snap_drift
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/06_specialist_drift/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/06_specialist_drift/logs/%x_%j.err

# Per-domain drift: how far the JOINT model's gradient has moved from the
# gradient that domain's OWN specialist wants, on the same held-out sample.
# Two figures, one per specialist.  See experiments/_lib/specialist_drift.py.
#
#   sbatch experiments/06_specialist_drift/run.sh
#   sbatch experiments/06_specialist_drift/run.sh --n-samples 4      # quick
#
# --no-pdnorm is REQUIRED here, not optional: all three checkpoints are
# plain-BatchNorm/LayerNorm models (49.3M params).  Built with PDNorm the
# architecture has 4-way norm ModuleLists whose key names
# (....norm.1.weight) do not exist in these files, and load_state_dict runs
# strict=False, so it would silently leave every norm layer at random init.

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/06_specialist_drift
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

python "$SNAP/experiments/_lib/specialist_drift.py" \
    --plot-dir "$RUN" \
    --out-tag sn_sk \
    --n-samples 16 \
    --joint-ckpt   /scratch/gupta.divyam/snap_conflict_sn_sk/nopdnorm_sn_sk.pth \
    --indoor-ckpt  /scratch/gupta.divyam/snap_scannet_scratch/sn_scratch_bn.pth \
    --outdoor-ckpt /scratch/gupta.divyam/snap_semantickitti_scratch/sk_scratch_bn_fix.pth \
    --scratch \
    --no-pdnorm \
    --force-domain native \
    --scannet-root       "$SCANNET" \
    --semantickitti-root "$SEMKITTI" \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"

echo
echo "done. figures and JSON under $RUN/"
ls -la "$RUN"/specialist_drift_* 2>/dev/null || true
