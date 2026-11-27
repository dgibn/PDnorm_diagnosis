#!/bin/bash
#SBATCH --job-name=epoch_conflict
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/17_epoch_conflict_semseg/logs/run_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/17_epoch_conflict_semseg/logs/run_%j.err
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /projects/vig/divs/PDnorm_diagnosis
exec /home/gupta.divyam/.conda/envs/Lidar_Seg/bin/python \
  experiments/_lib/train_epoch_conflict.py \
    --epochs 10 \
    --scannet20 --include-stuff --flash \
    --seed 42 --lr 1e-4 --weight-decay 0.005 --clip 1.0 --warmup 0.03 \
    --indoor-grid 0.02 --outdoor-grid 0.05 \
    --indoor-point-max 102400 --outdoor-point-max 96000 \
    --log-every 100 \
    --out-dir /projects/vig/divs/PDnorm_diagnosis/experiments/17_epoch_conflict_semseg \
    --tag semseg10 \
    --ckpt /scratch/gupta.divyam/snap_epoch_conflict/epoch_conflict_semseg10.pth
