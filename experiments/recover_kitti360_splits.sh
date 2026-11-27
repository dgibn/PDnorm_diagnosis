#!/bin/bash
#SBATCH --job-name=kitti360_recover
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.err

# Recover per-sweep semantic + instance labels for every frame in the KITTI-360
# train and val splits. KITTI-360 ships labels only on the accumulated tiles, so
# without this the outdoor half of the training set does not exist: as of the
# first run, 0 of the 1,513 split frames had labels.
#
# CPU only -- no GPU is requested, which is why this goes to `short` rather than
# `jiang`. The work is reading ~400 accumulated tiles and building a KD-tree over
# each; budget roughly 2 GB per worker.
#
#   sbatch recover_kitti360_splits.sh
#   sbatch recover_kitti360_splits.sh --workers 8      # args pass through
#
# Resumable: a frame whose .npz already exists is skipped, so a job that hits the
# time limit can simply be resubmitted.

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
PY=/projects/vig/divs/envs/UFM/bin/python
SPLITS=/scratch/gupta.divyam/SNAP/splits/kitti360
ROOT=/scratch/gupta.divyam/KITTI-360

cd "$SNAP"
mkdir -p "$SNAP/dg_logs"

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
echo "started $(date -Is)"

# Train and val are passed together on purpose: they are sampled from the same
# sequences and share accumulated tiles, so planning them in one go reads each
# shared tile once instead of twice.
"$PY" -I tools/kitti360_recover_batch.py \
  --root "$ROOT" \
  --frames "$SPLITS/kitti360_train.txt" "$SPLITS/kitti360_val.txt" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" \
  "$@"

echo "finished $(date -Is)"
echo "recovered .npz count: $(find "$ROOT/data_3d_recovered" -name '*.npz' | wc -l)"
