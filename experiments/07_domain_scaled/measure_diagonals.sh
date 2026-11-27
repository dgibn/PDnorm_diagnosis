#!/bin/bash
#SBATCH --job-name=snap_diag
#SBATCH --partition=jiang
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/07_domain_scaled/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/07_domain_scaled/logs/%x_%j.err

# Mean bbox diagonal per domain. No GPU, no model -- reads coordinates off
# disk. This is the measurement build_datasets() says is missing before any
# geometry arm can be run on SemanticKITTI.
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/07_domain_scaled
cd "$SNAP"; mkdir -p "$RUN/logs"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
python "$SNAP/experiments/_lib/domain_diagonals.py" --out-dir "$RUN" "$@"
