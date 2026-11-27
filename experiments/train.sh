#!/bin/bash
#SBATCH --job-name=conflict_kitti2scannet
#SBATCH --partition=jiang
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:a6000:2
#SBATCH --cpus-per-task=12
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.err

set -euo pipefail

DG_LOGS=/projects/vig/divs/PDnorm_diagnosis/dg_logs
RUN_DIR=$DG_LOGS/${SLURM_JOB_NAME}_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR"

cd /projects/vig/divs/PDnorm_diagnosis            # so checkpoints/ and data_examples/ resolve
# source /projects/vig/divs/envs/UFM/bin/activate     # or: conda activate UFM

echo "job $SLURM_JOB_ID on $(hostname)"

torchrun \
  --nproc_per_node=4 \
  gamma_beta.py \
  --ckpt checkpoints/SNAP_Outdoor.pth \
  --source kitti --target scannet \
  --domain_override Outdoor \
  --distributed --steps 15 \
  --outdir "$RUN_DIR" \
  2>&1 | tee "$RUN_DIR/console.log"