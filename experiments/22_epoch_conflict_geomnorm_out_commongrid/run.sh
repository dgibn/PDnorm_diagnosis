#!/bin/bash
#SBATCH --job-name=epconf_geomoutcg
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --exclude=d3169
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/22_epoch_conflict_geomnorm_out_commongrid/logs/run_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/22_epoch_conflict_geomnorm_out_commongrid/logs/run_%j.err
# RUN 22 -- everything at OUTDOOR scale AND outdoor voxel size: indoor x11.885152, outdoor x1.0, grid 0.05 both
# = run 18 (18_epoch_conflict_ptv3head/run.sh) byte-for-byte + --geom-* flags and --common-grid (recentring on by default).
# Scale applied BEFORE GridSample (tbc ScaleCoord, after the metric augmentations), then BOTH
# domains voxelised at ONE grid (0.05, the target domain's own), recentred after SphereCrop.
# (verified: _lib/verify_commongrid_semseg.py).  Scale constants = runs 14/15-geomnorm and 19/20.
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
    --geom-scale-indoor 11.885152 --geom-scale-outdoor 1.0 --geom-pct 1.0 --common-grid 0.05 \
    --log-every 100 \
    --out-dir /projects/vig/divs/PDnorm_diagnosis/experiments/22_epoch_conflict_geomnorm_out_commongrid \
    --tag geomoutcg10 \
    --ckpt /scratch/gupta.divyam/snap_epoch_conflict/epoch_conflict_geomoutcg10.pth
