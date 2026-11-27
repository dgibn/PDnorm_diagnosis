#!/bin/bash
#SBATCH --job-name=snap_pdnorm_joint_smoke
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/experiments/12_pdnorm_joint/logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/experiments/12_pdnorm_joint/logs/%x_%j.err
# Run 12 pre-flight, before the ~4 h job.
#
#   1. check_pdnorm_wiring.py -- asserts with a spy on PDNorm.forward that
#      ScanNet drives the Indoor branch and SemanticKITTI the Outdoor one, that
#      Part/Aerial take no gradient, and that a pure-PDNorm group comes back
#      n_shared=0 / cos=None.  Non-zero exit stops the script.
#   2. check_outdoor_cap.py -- spies on SphereCrop.__call__ to prove the
#      --outdoor-point-max wrapper reaches the real pipeline.  The result
#      JSON's transform_patches CANNOT show this: it is recomputed from tbc's
#      own builders (run 09's README has the same field claiming a ScaleCoord
#      that fired zero times).
#   3. 40 steps of the real joint loop through joint_pdnorm.py, which is what
#      exercises the new --outdoor-point-max wrapper and --layer-depth 99 with
#      PDNorm rows on.  Writes to experiments/_throwaway/ so the figure
#      scripts, which glob, never pick a smoke run up as an arm.
#
# a6000 on purpose: the probe needs ~23 GiB and OOMs on an a5000.
#
#   sbatch experiments/12_pdnorm_joint/smoke.sh
set -euo pipefail
SNAP=/projects/vig/divs/PDnorm_diagnosis
RUN=$SNAP/experiments/12_pdnorm_joint
cd "$SNAP"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo
echo "============ 1/3  PDNorm wiring check ============"
python "$RUN/check_pdnorm_wiring.py"

echo
echo "============ 2/3  SemanticKITTI crop-cap check ============"
python "$RUN/check_outdoor_cap.py"

echo
echo "============ 3/3  40-step joint smoke ============"
bash "$RUN/run.sh" \
    --steps 40 --conflict-every 10 --val-limit 2 --log-every 10 \
    --tag pdnorm_joint_smoke \
    --plot-dir "$SNAP/experiments/_throwaway/pdnorm_joint_smoke" \
    --ckpt-dir /scratch/gupta.divyam/snap_pdnorm_joint_smoke
