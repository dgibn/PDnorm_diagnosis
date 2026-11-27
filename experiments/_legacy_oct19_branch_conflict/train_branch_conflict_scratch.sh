#!/bin/bash
#SBATCH --job-name=snap_conflict_scratch
#SBATCH --partition=jiang
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --output=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.out
#SBATCH --error=/projects/vig/divs/PDnorm_diagnosis/dg_logs/%x_%j.err

# The gradient-conflict experiment trained FROM SCRATCH on the full splits.
#
# Differences from train_branch_conflict_splits.sh, which fine-tuned SNAP_C:
#   * --scratch        random initialisation, no pretrained weights at all
#   * 4 GPUs via torchrun, DDP, effective batch 4 (one scene per rank)
#   * lr 1e-4, main.py's own training lr, instead of the 1e-5 fine-tuning lr
#   * a FIXED 32+32 scan evaluation set, frozen on disk, not --val-limit
#   * transforms read out of conf_input/ rather than re-typed in the trainer
#
#   sbatch train_branch_conflict_scratch.sh Indoor
#   sbatch train_branch_conflict_scratch.sh Outdoor
#   sbatch train_branch_conflict_scratch.sh native
#   sbatch train_branch_conflict_scratch.sh Indoor --steps 500   # args pass through
#
# Everything after the domain is forwarded to the trainer, and argparse takes
# the LAST --tag, so a geometry arm is submitted as:
#
#   sbatch --job-name=snap_coordonly_in --gres=gpu:a6000:1 \
#     train_branch_conflict_scratch.sh Indoor \
#     --geom-coords-only --tag scratch_coordonly_forced_indoor
#
# Pin the GRES on the command line.  The directive above asks for 2 GPUs of any
# kind; every run in this series actually ran on ONE A6000 (world_size 1,
# effective batch 1), and the conflict probe needs ~23 GiB, which an A5000 at
# 24 GiB does not survive.  A run at a different rank count is not comparable
# to the others.
#
# One arm per job, so the three queue independently instead of serialising
# behind each other in a single 36-hour allocation.  Re-submitting the same arm
# continues it: --auto-resume picks the checkpoint up at the step it stopped at.

set -euo pipefail

DOMAIN="${1:?usage: sbatch train_branch_conflict_scratch.sh <Indoor|Outdoor|native> [extra args]}"
shift || true

SNAP=/projects/vig/divs/PDnorm_diagnosis
cd "$SNAP"
mkdir -p "$SNAP/dg_logs" "$SNAP/plots"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Lidar_Seg

export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
# PTv3 hardcodes enable_flash=False (src/snap.py:82), so attention runs the fp32
# quadratic path and the allocator fragments badly without this.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
# Each rank holds its own CLIP text encoder and one scene's activations; the
# default device-side allocator plus nccl buffers is what fills the card, not
# the model, so nccl is kept to its blocking path for a readable failure.
export NCCL_ASYNC_ERROR_HANDLING=1

# Count GPUs WITHOUT initialising CUDA.  `python -c "import torch;
# torch.cuda.device_count()"` creates a CUDA context in the batch script, and an
# 8-rank preflight created eight more; the contexts do not release instantly,
# and the real run's ranks then died with
#   RuntimeError: CUDA driver initialization failed
# which ProcessGroupNCCL had been reporting as the far more misleading
# "no GPUs found".  That is why this got worse as ranks went 2 -> 4 -> 8, and
# why the preflight meant to protect the run guaranteed its failure instead.
# nvidia-smi reads NVML and creates no context, so nothing here touches CUDA
# before torchrun does.
NGPU=$(nvidia-smi -L | wc -l)

# Prove a CUDA CONTEXT can be created, not merely that the driver reports
# devices.  d3169 sat "idle" in sinfo with eight healthy-looking A6000s and no
# processes, while every cudaSetDevice on it failed -- at ONE rank, not just at
# eight.  torch.cuda.device_count() still returned 8 there, so any check built
# on device_count passes on a node that cannot run a single tensor, and the job
# only discovers it minutes later inside NCCL as "no GPUs found".
if ! python -c "
import torch
torch.cuda.set_device(0)
torch.zeros(8, device='cuda')
" 2>/dev/null; then
  echo "NODE $(hostname) CANNOT CREATE A CUDA CONTEXT -- requeueing elsewhere." >&2
  scontrol requeue "${SLURM_JOB_ID}" 2>/dev/null || exit 1
  sleep 60; exit 1
fi
echo "cuda context ok on $(hostname)"
if [ "$NGPU" -lt 1 ]; then
  echo "no GPUs visible on $(hostname)" >&2; exit 1
fi
echo "$NGPU GPU(s) on $(hostname), per nvidia-smi (no CUDA context created)"
# `torchrun` on PATH is /home/$USER/.local/bin/torchrun, whose shebang is
# anaconda's python 3.12 -- a different interpreter with a different torch and
# no spconv, so every rank dies on an import before it reaches this repo.  Same
# trap as the Jupyter kernelspec with a bare `python` in its argv.  Launching
# through `python -m torch.distributed.run` pins the launcher to whichever
# python conda just activated.
TORCHRUN=(python -m torch.distributed.run)
SPLITS=/scratch/gupta.divyam/SNAP/splits
SCANNET=/scratch/gupta.divyam/scannet_pointcept/scannet
KITTI360=/scratch/gupta.divyam/KITTI-360
CKPT_DIR=/scratch/$USER/snap_conflict_scratch
mkdir -p "$CKPT_DIR"

case "$DOMAIN" in
  native)  TAG=scratch_native ;;
  *)       TAG=scratch_forced_$(echo "$DOMAIN" | tr '[:upper:]' '[:lower:]') ;;
esac

echo "job ${SLURM_JOB_ID:-interactive} on $(hostname), $NGPU GPU(s)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "arm: $DOMAIN   tag: $TAG"

# NOT --standalone.  That pins the rendezvous to a fixed localhost port, so two
# single-node jobs scheduled onto the SAME node rendezvous into each other's
# group: ranks of one job then try to use GPUs outside their own
# CUDA_VISIBLE_DEVICES and every rank dies with "ProcessGroupNCCL is only
# supported with GPUs, no GPUs found" -- while nvidia-smi in the batch script
# has just listed all four.  Deriving the port from the job id keeps the arms
# independent however the scheduler packs them.
PORT=$(( 20000 + (${SLURM_JOB_ID:-$$} % 20000) ))
echo "rendezvous port: $PORT"

"${TORCHRUN[@]}" --nnodes=1 --nproc_per_node="$NGPU" \
  --master_addr=127.0.0.1 --master_port="$PORT" \
  tools/train_branch_conflict.py \
    --scratch \
    --auto-resume \
    --force-domain "$DOMAIN" \
    --tag "$TAG" \
    --ckpt-dir "$CKPT_DIR" \
    --save-every 1000 \
    --steps 15000 \
    --lr 1e-4 \
    --clip-grad 1.0 \
    --conflict-every 50 \
    --log-every 50 \
    --scannet-root       "$SCANNET" \
    --kitti360-root      "$KITTI360" \
    --indoor-train-list  "$SPLITS/scannet/scannetv2_train.txt" \
    --indoor-val-list    "$SPLITS/scannet/scannetv2_val_fixed32.txt" \
    --outdoor-train-list "$SPLITS/kitti360/kitti360_train.txt" \
    --outdoor-val-list   "$SPLITS/kitti360/kitti360_val_fixed32.txt" \
    "$@"

echo
echo "done. figures and JSON under $SNAP/plots/"
ls -la "$SNAP"/plots/branch_conflict_"$TAG"* 2>/dev/null || true
