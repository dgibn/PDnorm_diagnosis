#!/bin/bash
#SBATCH --job-name=epconf_geomoutcg_figs
#SBATCH --partition=jiang
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/22_epoch_conflict_geomnorm_out_commongrid/logs/figs_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/22_epoch_conflict_geomnorm_out_commongrid/logs/figs_%j.err
set -euo pipefail
cd /projects/vig/divs/PDnorm_diagnosis
exec /home/gupta.divyam/.conda/envs/Lidar_Seg/bin/python \
  experiments/_lib/epoch_conflict_figures.py \
    --run-dir /projects/vig/divs/PDnorm_diagnosis/experiments/22_epoch_conflict_geomnorm_out_commongrid
