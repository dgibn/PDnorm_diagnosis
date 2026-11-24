# 07 — mean cloud diagonal per domain (the measurement, not a training run)

`domain_diagonals_train.{json,png}` · job 11597243 · 2026-11-03 · CPU only

## Why

`train_conflict_scannet_semantickitti.build_datasets()` refused the geometry
arms outright:

> geometry_for() derives its coordinate scale from the KITTI-360 / ScanNet grid
> pair. Nothing here has measured it for SemanticKITTI, so a geometry arm would
> be quoting a number that was never checked against this data.

This is that measurement. Not one probe cloud per domain — CLAUDE.md §4b/§4c
scaled by the diagonal of a **single** example, a sample of one — but the mean
over all 1,201 items in each domain's own train list.

## What was measured

Coordinates straight off disk: `coord.npy` for ScanNet, the first three float32
columns of each `.bin` for SemanticKITTI. No transform pipeline, no GPU.

That is the right place to measure, because `tbc._set_coord_scale()` inserts
`ScaleCoord` **after** the augmentations and **before** `GridSample` and
`SphereCrop`. `RandomScale(0.9, 1.1)` is mean-1.0 so skipping augmentation does
not bias the mean, and `CenterShift` is a translation which cannot change an
extent.

| domain | full bbox diag | robust (1st–99th pct) | median points |
|---|---|---|---|
| ScanNet | **7.98 ± 2.39 m** (med 7.79) | **7.35 m** | 131,730 |
| SemanticKITTI | **181.90 ± 20.56 m** (med 179.01) | **87.31 m** | 124,594 |

**The two definitions disagree by 2.1× on LiDAR and barely at all indoors.** On
a KITTI sweep the full box is set by a handful of returns out at 150–220 m; the
figure shows the full and robust distributions as two cleanly separated
populations. For a room they almost coincide.

| ratio | outdoor / indoor |
|---|---|
| full bbox | **22.78×** |
| robust | **11.89×** |

For reference the single-probe numbers in CLAUDE.md §4b (8.80 m / 170.11 m,
19.3×) sit between the two and were off in both terms.

## Derived scale factors (robust, the one in use)

| | indoor | outdoor |
|---|---|---|
| scale ScanNet up to SemanticKITTI | ×11.885152 | ×1.0 |
| scale SemanticKITTI down to ScanNet | ×1.0 | ×0.084139 |
| both onto the geometric mean (25.33 m) | ×3.4475 | ×0.2901 |

Runs **08** and **09** are the first two of those.

    sbatch experiments/07_domain_scaled/measure_diagonals.sh --split train
    sbatch experiments/07_domain_scaled/measure_diagonals.sh --split val
