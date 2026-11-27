#!/bin/bash
#SBATCH --job-name=snap_sk_scratch
#SBATCH --partition=jiang
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/03_semantickitti_scratch_fixed/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/03_semantickitti_scratch_fixed/logs/%x_%j.err

# SNAP from scratch, plain BatchNorm, SemanticKITTI only.
# See experiments/_lib/train_semantickitti_scratch.py for what is measured and why.
#
#   sbatch train_semantickitti_scratch.sh
#   sbatch train_semantickitti_scratch.sh --steps 200 --tag sk_smoke   # args pass through

set -euo pipefail

SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/03_semantickitti_scratch_fixed
cd "$SNAP"
mkdir -p "$RUN/logs"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
# PTv3 hardcodes enable_flash=False (src/snap.py:82), so attention runs the fp32
# quadratic path and the allocator fragments badly without this.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

# A node can show healthy GPUs in nvidia-smi and still refuse to create a CUDA
# context; requeue rather than burn the allocation failing at step 0.
# torch.cuda.device_count() is NOT the test: a bad node reports its GPUs and
# still fails at the first context creation, so set_device + an allocation is
# what actually distinguishes them.
if ! python -c "
import torch
torch.cuda.set_device(0)
torch.zeros(8, device='cuda')
" 2>/dev/null; then
  echo "NODE $(hostname) CANNOT CREATE A CUDA CONTEXT." >&2
  # `scontrol requeue` needs privileges this account does not have -- it was
  # tried on job 11462633 and the job just died with exit 1.  Fail loudly and
  # say what to do instead.
  if scontrol requeue "${SLURM_JOB_ID}" 2>/dev/null; then
    echo "requeued ${SLURM_JOB_ID}." >&2
    sleep 60; exit 1
  fi
  echo "requeue not permitted for this account. Resubmit excluding this node:" >&2
  echo "  sbatch --exclude=$(hostname) $0 $*" >&2
  exit 1
fi
echo "cuda context ok on $(hostname)"

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Checkpoints are ~190 MB and /projects/vig is at its quota, so weights go to
# /scratch.
CKPT_DIR=/scratch/$USER/snap_semantickitti_scratch
mkdir -p "$CKPT_DIR"

TAG=sk_scratch_bn
# Let a --tag in the passthrough args win for the checkpoint path too.
for ((i=1; i<=$#; i++)); do
  if [ "${!i}" = "--tag" ]; then j=$((i+1)); TAG="${!j}"; fi
done

python "$SNAP/experiments/_lib/train_semantickitti_scratch.py" \
  --plot-dir "$RUN" \
  --tag "$TAG" \
  --save-ckpt "$CKPT_DIR/$TAG.pth" \
  --auto-resume \
  --save-every 1000 \
  --steps 15000 \
  "$@"

echo
echo "done. figure and JSON under $RUN/"
ls -la "$RUN"/semantickitti_"$TAG"* 2>/dev/null || true
