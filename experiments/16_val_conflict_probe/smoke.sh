#!/bin/bash
#SBATCH --job-name=snap_val_conflict_smoke
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/16_val_conflict_probe/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/16_val_conflict_probe/logs/%x_%j.err
# RUN 16 -- the domain conflict probed on 32 FROZEN VAL PAIRS every 100 steps.
#
# Runs 04-13 report cos(grad indoor, grad outdoor) at ONE val cloud per domain.
# Run 14-step (CLAUDE.md 4i) showed the training-gradient conflict is ~0 and that
# a random cross-domain pair measured the old way also scatters around zero, so
# the open question is whether -0.25 belongs to that ONE pair or to val pairs in
# general.  Here the SAME probe runs on 32 frozen pairs and the 32 cosines are
# averaged.  pair i = (indoor val item i, outdoor val item i), fixed for the whole
# run; no cross-product is formed, pair i is only ever compared with itself.
# Pair 0 IS the old probe, so the legacy series comes out as one column.
#
# 64 eval fwd+bwd per probe x 151 probes = ~2.7 h of probing on top of ~4.6 h of
# training; ~8 h total.  The probe never touches weights, optimizer or training
# RNG, so the trajectory is run 14-step's.  A pass that OOMs costs that pair at
# that probe (NaN), not the whole probe.
#
# PDNorm is off and must stay off: within-model comparison, and with PDNorm the
# 79 per-domain norms are disjoint and score n_shared=0 (CLAUDE.md 4g).
#
#   sbatch experiments/16_val_conflict_probe/run.sh     # full, ~8 h
#   bash   experiments/16_val_conflict_probe/smoke.sh   # pre-flight, 40 steps
# PRE-FLIGHT: 40 real steps, 8 frozen pairs, probe every 20 steps.  Output to
# _throwaway/ so no figure glob picks it up as an arm (CLAUDE.md 6).
# What to check in the log before launching the full run:
#   - "frozen val pairs: 8 of 8" and no pair dropped for empty prompts
#   - startup |g1-g2| = 0 exactly (the seed pins PTv3's serialization)
#   - pair 0's cosine at step 0 should be ~+0.462, the known init value of the
#     runs 04-14 probe -- pair 0 IS that probe
#   - the spread across the 8 pairs at step 0 (sd / min / max): this is the whole
#     point of the run, visible already at init
#   - seconds per probe -> the runtime estimate for 151 probes x 32 pairs
#   - 0 probe passes OOM
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/16_val_conflict_probe
cd "$SNAP"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
SPLITS=/scratch/gupta.divyam/SNAP/splits
python "$SNAP/experiments/_lib/train_val_conflict_probe.py" \
    --ckpt-dir /scratch/gupta.divyam/snap_val_conflict_smoke \
    --val-probe-every 20 \
    --n-val-pairs 8 \
    --probe-seed 1234 \
    --outdoor-point-max 96000 \
    --plot-dir "$SNAP/experiments/_throwaway/val_conflict_smoke" \
    --tag val_conflict_smoke \
    --scratch \
    --force-domain native \
    --steps 40 \
    --lr 1e-4 \
    --clip-grad 1.0 \
    --seed 42 \
    --scannet-root       /scratch/gupta.divyam/scannet_pointcept/scannet \
    --semantickitti-root /scratch/gupta.divyam/SemanticKITTI \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/semantickitti/semantickitti_train_no00.txt" \
    --outdoor-val-list   "$SPLITS/semantickitti/semantickitti_val_fixed32.txt" \
    "$@"
