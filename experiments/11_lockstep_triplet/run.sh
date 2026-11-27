#!/bin/bash
#SBATCH --job-name=snap_lockstep
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=20:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/11_lockstep_triplet/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/11_lockstep_triplet/logs/%x_%j.err
# Joint + ScanNet-only + SemKITTI-only trained in lockstep from ONE init, probed
# together every 50 steps with a fixed serialization seed.  Protocol = run 10's,
# EXCEPT SemanticKITTI sequence 00 is excluded (its labels were deleted Nov 4):
# outdoor train list = semantickitti_train_no00.txt, 916 of the 1,201 frames.
# SemKITTI SphereCrop cap 96,000 (ScanNet keeps 102,400) -- chosen from
# memory/peak_memory_by_point_max.json: 102,400 OOMs at a 46.5 GiB peak.
#
#   sbatch experiments/11_lockstep_triplet/run.sh                                   # full
#   sbatch experiments/11_lockstep_triplet/run.sh --steps 40 --conflict-every 10 \
#       --val-limit 2 --tag smoke --plot-dir experiments/_throwaway/lockstep_smoke  # smoke
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/11_lockstep_triplet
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
    --ckpt-dir /scratch/gupta.divyam/snap_lockstep \
    --probe-seed 1234 \
    --outdoor-point-max 96000 \
    --plot-dir "$RUN" \
    --tag lockstep \
    --scratch \
    --no-pdnorm \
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
