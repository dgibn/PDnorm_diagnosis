# PDnorm_diagnosis

Diagnosing what **PDNorm** (the per-domain normalization in SNAP's PTv3 backbone)
actually buys when one model is trained on **ScanNet (indoor)** and
**SemanticKITTI (outdoor)** together. The main tool is the cosine between the two
domains' gradients, measured per layer. The question is whether the domains
conflict, where in the network they do, and whether PDNorm or plain geometry
normalization removes the conflict.

All runs: SNAP from random init, one A6000, batch 1, AdamW 1e-4, OneCycle, seed 42.
**Every conclusion is one seed.**

## Headline results

| question | answer | where |
|---|---|---|
| Does PDNorm help mIoU? | Yes. Joint prompted mIoU, indoor +0.080 / +0.088, outdoor +0.023 / +0.041 (2 runs) | 12, 13 |
| Is that just the 11.9× scale gap between domains? | Indoor gain: yes, geometry normalization with plain BN matches it. Outdoor: no, geometry normalization slightly hurts | 14g, 15g |
| Do the domains' gradients conflict? | On **one fixed val pair**: −0.15…−0.27. On the **training gradients**: ≈ 0 throughout. The old number was a property of two clouds | 14s, 16 |
| Semantic segmentation, per-epoch? | ≈ 0 every epoch (±0.002) | 17 |
| A shared 39-class head over both label spaces? | Conflict only in epoch 0 (−0.018, in `heads`/`proj_layers`/`dec0`), then ≈ 0 | 18 |

"14g" = `14_geomnorm_indoor_scale`, "15g" = `15_geomnorm_outdoor_scale`,
"14s" = `14_joint_step_conflict`. Two folders share index 14, so cite them by name.

## Layout

```
experiments/
  _lib/            every training + figure module (flat on purpose: they import
                   each other by bare name)
  NN_<name>/       one folder per run: run.sh / smoke.sh launcher, README with the
                   result, result .json/.npz, figures, logs/
  _index/          symlinks to the early runs' JSONs; _cross_run_figures/
  gamma_beta*.py, plot_scaled_clouds.py, mIOUS.ipynb   PDNorm feature probes and the
                   segment-everything mIoU notebook (inference on released ckpts)
tools/             data prep (ScanNet preprocessing, KITTI-360 label recovery),
                   input-tensor stats, the grid-scaled inference sweep
analysis/          pdnorm_layer_map.py: where the 79 PDNorm modules sit (13 BN + 66 LN)
src/ datasets/ utils/ conf_input/
                   SNAP's model, data and config code (MIT, LICENSE-SNAP), with
                   this work's additions -- see "SNAP code" below
plots/ipython_demo_support/   SegmentationModel helper used by mIOUS.ipynb
checkpoints/       SNAP_{C,Indoor,Outdoor,Aerial}.pth (~199 MB each, NOT in git)
data_examples/     SNAP's example clouds (290 MB, NOT in git)
CLAUDE.md          the full lab notebook: every run, number, caveat and
                   dead end, Oct 2 -> Nov 23 (written against the SNAP/ layout)
docs/patches/      diffs of the local changes against upstream SNAP
env.sh             sets SNAP_ROOT + PYTHONPATH
```

### SNAP code

`src/`, `datasets/`, `utils/` and `conf_input/` are copied from
[neu-vi/SNAP](https://github.com/neu-vi/SNAP) (MIT, see `LICENSE-SNAP`). They differ
from upstream in three ways:
- `src/ptv3_semseg.py`: **new**. Pointcept's PTv3 segmentation head over the 39-class
  ScanNet-20 ∪ SemKITTI-19 union (run 18).
- `src/snap_semseg.py`: **new**. Semantic-segmentation SNAP with per-domain
  class-token heads (run 17).
- `src/snap.py`: `enable_flash=True` → **`False`**
  (`docs/patches/snap_py_enable_flash_false.patch`). Every run used the dense
  attention path unless it passes `--flash` (17, 18).

### Runs

| run | what | PDNorm |
|---|---|---|
| 01 / 03 | single-domain baselines: ScanNet, SemKITTI | off |
| 04 | joint ScanNet+SemKITTI with a per-layer conflict probe (the control) | off |
| 05, 06 | conflict at fixed checkpoints; joint vs specialist at final weights | off |
| 07 | per-domain mean diagonals (7.35 m vs 87.31 m) | – |
| 08, 09 | coordinates rescaled indoor→outdoor (08, cancelled at 11k) / outdoor→indoor | off |
| 11 | joint + both specialists in lockstep from one init | off |
| 12, 13 | joint with PDNorm; PDNorm joint + plain specialists in lockstep | **on** |
| 14g, 15g | per-cloud recentre + per-domain rescale instead of PDNorm | off |
| 14s | conflict measured on the actual training gradients | off |
| 16 | fixed-cloud probe over all 32 frozen val pairs | off |
| 17 | semantic segmentation, per-epoch conflict, class-token head | off |
| 18 | run 17 with Pointcept's PTv3 head over the 39-class union | off |

Not included: run 02 (the OOM-killed SemKITTI run), run 10 (superseded by 11),
smoke tests, and the unfinished Oct 19 branch-conflict arms. They are still in
`SNAP/experiments/`. Some READMEs still mention them.

## Setup

1. The `Lidar_Seg` conda env (torch 2.4.1, spconv, flash_attn, torch_scatter, timm).
2. `checkpoints/` (SNAP's four released checkpoints) and `data_examples/` are copied
   into this working tree but are git-ignored. Each `.pth` exceeds GitHub's 100 MB
   file limit. A fresh clone has neither, so download them as SNAP's README
   describes.

   Results are git-ignored too: the `.json`/`.npz` data, `.png` figures and
   `logs/` under `experiments/`. The repo tracks the code, launchers and READMEs.
   The results live in this working tree and in `SNAP/experiments/`.
3. `source env.sh`. With nothing set, every script finds `src/`, `datasets/`,
   `checkpoints/` etc. in this repo. Set `SNAP_ROOT` first to use another SNAP
   checkout instead.

`docs/patches/python_demo.patch` holds local edits to SNAP's demo script. No
experiment needs it.

Figure scripts are CPU-only and re-draw from the saved `.json`/`.npz`, e.g.
```bash
python experiments/_lib/epoch_conflict_layer_figures.py --run-dir experiments/18_epoch_conflict_ptv3head
python experiments/_lib/val_pair_ranking_figure.py      --run-dir experiments/18_epoch_conflict_ptv3head
python experiments/_lib/conflict_heatmaps_all.py        --run-dir experiments/11_lockstep_triplet
```

### Known path caveats

- The `run.sh` / `smoke.sh` launchers still have absolute paths: `cd
  /projects/vig/divs/SNAP`, data under `/scratch/gupta.divyam/...`, and outputs into
  `SNAP/experiments/<run>/`. **Re-running a launcher as-is runs SNAP's copy of `_lib`,
  not this repo's.** Edit the paths before re-running from here.
- Python modules resolve SNAP's code to this repo, or to `SNAP_ROOT` if it is set.
- Weights are not in the repo. Every final checkpoint is under
  `/scratch/gupta.divyam/snap_*/`, and each run's README names its own.
