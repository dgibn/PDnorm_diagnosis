#!/bin/bash
#SBATCH --job-name=snap_pdnorm_lockstep_smoke
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/13_pdnorm_lockstep_triplet/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/13_pdnorm_lockstep_triplet/logs/%x_%j.err
# Run 13 pre-flight: 40 real steps through the full path.  Output goes to
# _throwaway/ so the figure scripts' glob never picks it up as an arm (CLAUDE.md 6).
# What to check in the log before launching the full run:
#   - "three models built from ONE init ... weights asserted identical"
#   - the determinism block: fixed-seed cos ~1.000 and identical norms per domain
#   - step-0 drift cos = +1.000 (the models ARE each other at step 0)
#   - the drift rows carry the norms: n_shared per norm module > 0
#   - OOM count over 40 steps (run 11's smoke OOM'd 7/40 before the 96,000 cap)
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
exec bash "$SNAP/experiments/13_pdnorm_lockstep_triplet/run.sh" \
    --steps 40 --conflict-every 10 --val-limit 2 \
    --tag pdnorm_lockstep_smoke \
    --ckpt-dir /scratch/gupta.divyam/snap_pdnorm_lockstep/smoke \
    --plot-dir "$SNAP/experiments/_throwaway/pdnorm_lockstep_smoke"
