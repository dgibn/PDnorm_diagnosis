#!/bin/bash
#SBATCH --job-name=snap_geomnorm_out_smoke
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/15_geomnorm_outdoor_scale/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/15_geomnorm_outdoor_scale/logs/%x_%j.err

# 40 steps, probe every 10, 2 val items.  Output goes to _throwaway/ because
# branch_conflict_figures.py --summarize globs branch_conflict_*.json and once
# drew a 40-step smoke as a real arm (CLAUDE.md 6).
#
# Checks: the geometry banner prints with the right scales; transform_patches
# in the JSON lists NormalizeGeometry for BOTH domains and the 96,000 cap
# (patched at the leaf builders, so for once that field is honest); probes
# produce finite cosines; the step time and OOM count are sane.
set -euo pipefail
OUT=/projects/vig/divs/PDnorm_diagnosis/experiments/_throwaway/geomnorm_out_smoke
mkdir -p "$OUT"
exec /bin/bash /projects/vig/divs/PDnorm_diagnosis/experiments/15_geomnorm_outdoor_scale/run.sh \
  --steps 40 --conflict-every 10 --val-limit 2 --log-every 5 \
  --tag geomnorm_out_smoke --plot-dir "$OUT" \
  --ckpt-dir /scratch/gupta.divyam/snap_geomnorm_smoke
