#!/bin/bash
#SBATCH --job-name=snap_final_drift
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/12_pdnorm_joint/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/12_pdnorm_joint/logs/%x_%j.err
# Run 12's PDNorm joint vs run 11's specialists, ALL layers (norms included),
# at step 15,000 -- the only step at which both sides exist.  a6000: the probe
# needs ~23 GiB and OOMs on a5000.  Six fwd+bwd passes, one model on the card
# at a time.  Data pipeline is run 11's / run 12's: no-00 SemKITTI list,
# SemKITTI SphereCrop 96,000, ScanNet 102,400.
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/12_pdnorm_joint
cd "$SNAP"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
SPLITS=/scratch/gupta.divyam/SNAP/splits

python "$RUN/final_drift_vs_specialists.py" \
    --probe-seed 1234 \
    --outdoor-point-max 96000 \
    --force-domain native \
    --scratch \
    --steps 15000 \
    --seed 42 \
    --point-max 102400 \
    --num-prompt-points 8 \
    --num-object-points 5 \
    --clicks 3 \
    --scannet-root       /scratch/gupta.divyam/scannet_pointcept/scannet \
    --semantickitti-root /scratch/gupta.divyam/SemanticKITTI \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train_no00.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt"

echo "done"
