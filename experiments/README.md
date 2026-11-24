# `SNAP/experiments/` — training runs, one folder per run

Everything here is a **training** experiment: SNAP trained from random init on a
single GPU. This is a different thing from the inference sweeps of CLAUDE.md
§4–§4c, which ran the *released* checkpoints over three probe clouds and wrote
`plots/mious_*`.

Consolidated 2026-11-03 out of `SNAP/plots/`, `SNAP/tools/` and `SNAP/dg_logs/`.

```
experiments/
├── _lib/                           all the training/figure .py modules
├── _index/                         symlinks to every run JSON (see "cross-run figures")
├── 01_scannet_scratch/             ScanNet only,      Nov 2
├── 02_semantickitti_scratch_oom_dead/  SemKITTI only, Oct 29 — DEAD, evidence only
├── 03_semantickitti_scratch_fixed/ SemKITTI only,     Nov 2
├── 04_joint_scannet_semantickitti/ both at once,      Nov 3
├── 05_checkpoint_compare/          probe 4 weight sets, Nov 3
├── _cross_run_figures/             figures spanning several runs
├── _throwaway/                     smoke + verify runs, NOT results
└── _legacy_oct19_branch_conflict/  Oct 13–20 arms, never finished
```

Weights are **not** here — `/projects/vig` is at its quota, so every `.pth` is
under `/scratch/gupta.divyam/snap_*/`. Each run's README names its checkpoint.

---

## The runs

| # | run | tag | job | when | result |
|---|---|---|---|---|---|
| 01 | ScanNet from scratch | `sn_scratch_bn` | 11570748 | Nov 2, 3h11m | 15,000/15,000 steps, 0 OOM, mIoU 0.0129 → **0.6373** |
| 02 | SemKITTI, first try | `sk_scratch_bn` | 11462727 | Oct 29, 1h05m | 293 steps, then 13,832 OOM — **not a result** |
| 03 | SemKITTI, OOM fix | `sk_scratch_bn_fix` | 11575359 | Nov 2, 4h09m | 14,069/15,000 steps, 56 recovered OOM, 0.0022 → **0.8511** |
| 04 | ScanNet **+** SemKITTI jointly | `nopdnorm_sn_sk` | 11582639 | Nov 3, 4h07m | 15,000 steps, 21 OOM; indoor **0.4981**, outdoor **0.7810** |
| 05 | gradient conflict at 4 weight sets | `compare_sn_sk` | 11586422 | Nov 3, 1m | random init / ScanNet-only / SemKITTI-only / joint |

**Do not read 0.851 vs 0.637 as "outdoor beats indoor."** The two use different
instance definitions (ScanNet counts `wall`/`floor` as instances; SemKITTI uses
`include_stuff=False`) and different grids (0.02 vs 0.05). See CLAUDE.md §4d.
Only before-vs-after *within* one run, and 04-vs-01/03 *within* one column, are
clean comparisons.

---

## Which plot is which

### Per-run training figure — `01/scannet_sn_scratch_bn.png`, `02/…`, `03/…`

Two panels, written by the run's own script at the end of training.

- **left** — training loss against step, one line.
- **right** — prompted mask mIoU on that run's frozen **32-scene val subset**,
  before training (random init) and after.

This mIoU is **not** the segment-everything mIoU of CLAUDE.md §4. `prompted_miou()`
is *given* one prompt group per ground-truth instance and only has to segment it;
§4's number has to find the instances as well, and scores far lower.

### Joint-run figures — `04_joint_scannet_semantickitti/`

The joint run alternates a ScanNet sample and a SemanticKITTI sample, and every
50 steps takes each domain's gradient separately and measures the **cosine between
them, per layer**. +1 = the two domains want the same update, 0 = unrelated,
−1 = directly opposed.

| file | what it shows |
|---|---|
| `branch_conflict_loss_nopdnorm_sn_sk.png` | training loss, **one line per domain** (indoor 19.3→7.8, outdoor 14.1→3.5) |
| `branch_conflict_layers_nopdnorm_sn_sk.png` | per-layer **mean** cosine over the whole run, layers ranked. The "which parts of the net disagree" view |
| `branch_conflict_heatmap_nopdnorm_sn_sk.png` | **layer × step** heatmap of the same cosine — 38 layers down, 301 probes across. The "when did it start" view. Raw, written by the training script |
| `branch_conflict_heatmap_nopdnorm_sn_sk_readable.png` | the same heatmap redrawn by `_lib/branch_conflict_figures.py` — steps binned, colour clipped to a sane range, layers grouped and labelled. **Prefer this one for reading**; keep the raw one for the unbinned detail |

Headline: mean cosine **+0.429 at init → +0.020 at step 7,500 → −0.022 at 15,000**,
and layers in conflict go 3/38 → 24/38. Worst at the end:
`input_encoder.normals_encoder.0` (−0.478), `backbone.proj_layers.0` (−0.225),
`intensity_encoder.0` (−0.179). The heads stay aligned (`iou_head.2` +0.613).

### Checkpoint-comparison figures — `05_checkpoint_compare/`

Not a training run: it loads four *different* sets of weights and measures the
ScanNet-vs-SemanticKITTI gradient cosine on **one fixed pair of samples** at each,
2 repeats. It answers "does conflict depend on where in weight space you are?"
rather than "how did conflict evolve during one run".

| file | what it shows |
|---|---|
| `conflict_compare_sn_sk_heatmap.png` | layer (rows) × weight set (4 columns) cosine |
| `conflict_compare_sn_sk_summary.png` | one whole-model number per weight set |

Result: random init −0.160/−0.140 (33/38 layers negative) · ScanNet-only
**+0.040/+0.035** (13/38) · SemKITTI-only +0.004/−0.004 (27/38) · joint
−0.053/−0.035 (27/38).

### Cross-run figures — `_cross_run_figures/`

Drawn by `_lib/branch_conflict_figures.py --summarize`, which **globs a whole
directory of run JSONs** and puts the arms side by side.

| file | what it shows |
|---|---|
| `branch_conflict_compare_tight.png` | mean cosine per layer, one column per arm |
| `branch_conflict_miou.png` | prompted mIoU after 15k steps, per arm and domain |

⚠ These three were designed for the five-arm branch-conflict experiment
(native / forced / forced+grid / forced+coords / nopdnorm). **Only one arm has
ever finished**, so right now they are one-column figures and the comparison they
exist to draw is not there yet.

⚠ The third figure the script can draw — `branch_conflict_miou_delta.png`, the
paired per-scene difference — **no longer exists here**. Regenerating from the
clean set refuses to draw it: *"no native control to difference against"*. The
delta differences each arm against the **native-routing** arm, which has never
finished. The old 05:13 copy, drawn before the smoke runs were quarantined, is in
`_throwaway/branch_conflict_miou_delta_UNREPRODUCIBLE.png`. Do not cite it.

Both figures above were regenerated from `_index/` on 2026-11-03 and contain the
joint run only.

---

## Re-running things

Each run folder has its own `run.sh`, already pointed at its own folder for
output and logs:

```bash
cd /projects/vig/divs/SNAP
sbatch experiments/01_scannet_scratch/run.sh
sbatch experiments/04_joint_scannet_semantickitti/run.sh --steps 40 --tag sn_sk_smoke --val-limit 2
```

Figures only, no GPU, cross-run (`_index/` is the directory of symlinks that
gives the globbing figure script one place to look):

```bash
/projects/vig/divs/envs/UFM/bin/python experiments/_lib/branch_conflict_figures.py \
    --plot-dir experiments/_index --summarize
```

### Layout rules worth keeping

- **`_lib/` is one flat directory on purpose.** The modules import each other by
  bare name (`import train_branch_conflict as tbc`, and the joint script imports
  `train_semantickitti_scratch`), so splitting them per run would break the
  imports. Each one derives `REPO` as three levels up from `__file__`; **moving a
  file out of `_lib/` breaks that** and it will stop finding `datasets/`,
  `conf_input/` and `src/`.
- **`_throwaway/` exists because the figure script globs.** `branch_conflict_figures.py`
  picks up every `branch_conflict_*.json` in the directory it is given, and once
  drew a 40-step smoke run as if it were an arm. Keep non-results out of the
  directory you point it at.
- Nothing here is in git — `plots/` and `tools/` were untracked, and so is this.

## Still in `SNAP/tools/`, deliberately

Not training: `grid_scaled_sweep.py`, `grid_scaled_figures.py`,
`probe_input_stats.py` (the §4b/§4c inference sweeps),
`kitti360_recover_frame_labels.py`, `kitti360_recover_batch.py`,
`preprocess_scannet.py` (data preparation).

## Missing

The inference-sweep outputs that CLAUDE.md §4–§4c and §5 describe —
`plots/mious_sweep.json`, `plots/mious_geometry_sweep.json`,
`plots/mious_gridscaled_sweep.json`, the 27 `mious_*.png`, `plots/input_stats.txt`
— **are not on disk** anywhere under `/projects/vig/divs`, `/home/gupta.divyam`
or `/scratch/gupta.divyam` as of 2026-11-03, and `plots/` was never in git.
`data_cache/probes/*.npz` (the three probe clouds) did survive. Regenerating the
sweeps means ~90 `segment_everything` calls per sweep on a GPU — the fingerprint
cache that made them cheap went with the JSONs.
