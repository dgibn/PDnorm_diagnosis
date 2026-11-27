#!/bin/bash
#SBATCH --job-name=epconf_geomout
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --exclude=d3169
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/20_epoch_conflict_geomnorm_out/logs/run_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/20_epoch_conflict_geomnorm_out/logs/run_%j.err
# RUN 20 -- everything at OUTDOOR scale: indoor x11.885152, outdoor x1.0
# = run 18 (18_epoch_conflict_ptv3head/run.sh) byte-for-byte + three --geom-* flags (recentring is on by default).
# coord' = (coord - robust_centre) * s_domain, AFTER GridSample + SphereCrop, so the
# voxel grids stay 0.02 (indoor) / 0.05 (outdoor) and grid_coord is unchanged
# (verified: _lib/verify_geomnorm_semseg.py).  Scale constants = runs 14/15-geomnorm.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /projects/vig/divs/PDnorm_diagnosis
/home/gupta.divyam/.conda/envs/Lidar_Seg/bin/python -c "import torch; torch.cuda.set_device(0); torch.zeros(8, device='cuda')" \
  || { echo "dead GPU on $(hostname), requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 1; }
exec /home/gupta.divyam/.conda/envs/Lidar_Seg/bin/python \
  experiments/_lib/train_epoch_conflict.py \
    --epochs 10 \
    --scannet20 --include-stuff --flash --head ptv3 \
    --seed 42 --lr 1e-4 --weight-decay 0.005 --clip 1.0 --warmup 0.03 \
    --indoor-grid 0.02 --outdoor-grid 0.05 \
    --indoor-point-max 102400 --outdoor-point-max 96000 \
    --geom-scale-indoor 11.885152 --geom-scale-outdoor 1.0 --geom-pct 1.0 \
    --log-every 100 \
    --out-dir /projects/vig/divs/PDnorm_diagnosis/experiments/20_epoch_conflict_geomnorm_out \
    --tag geomout10 \
    --ckpt /scratch/gupta.divyam/snap_epoch_conflict/epoch_conflict_geomout10.pth
