#!/bin/bash
#SBATCH --job-name=snap_step_conflict_smoke
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/14_joint_step_conflict/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/14_joint_step_conflict/logs/%x_%j.err
# Run 14 pre-flight: 40 real steps through the full path.  Output goes to
# _throwaway/ so no figure script's glob picks it up as an arm (CLAUDE.md 6).
# What to check in the log before launching the full run:
#   - startup checks: fixed-seed cos ~1.000, FlatGrads whole cos == _cos_pair,
#     0 modules with no cosine (PDNorm off => every parameter shared)
#   - ~39 pairs over 40 steps (one per consecutive pair that both succeeded)
#   - "pairs broken by a dropped step" should equal the empty/OOM step count
#   - seconds per step -- this is the runtime estimate
#   - the two calibration lines, and how far they sit from the training-gradient
#     cosines at the same steps
#   - the .npz is written and its cos matrix is (n_pairs x 244)
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
exec bash "$SNAP/experiments/14_joint_step_conflict/run.sh" \
    --steps 40 --conflict-every 10 --val-limit 2 --dump-every 5 --log-every 1 \
    --calibrate-every 20 \
    --tag step_conflict_smoke \
    --ckpt-dir /scratch/gupta.divyam/snap_step_conflict/smoke \
    --plot-dir "$SNAP/experiments/_throwaway/step_conflict_smoke"
