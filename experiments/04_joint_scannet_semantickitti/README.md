# 04 — ScanNet **and** SemanticKITTI trained together

`nopdnorm_sn_sk` · job 11582639 · 2026-11-03 · 4h07m · 1× a6000

One model, both domains, alternating samples, PDNorm **off** — so the two domains
share every weight and there is no per-domain branch to absorb the difference.
Every 50 steps each domain's gradient is taken separately and the **per-layer cosine
between them** is recorded (301 probes × 38 layers).

| | ScanNet (indoor) | SemanticKITTI (outdoor) |
|---|---|---|
| prompted mIoU before | 0.0129 (967 inst) | 0.0021 (426 inst) |
| **mIoU after** | **0.4981** (941 inst) | **0.7810** (426 inst) |
| per-scene after | 0.357 / 0.513 / 0.648 | 0.603 / 0.810 / 0.901 |
| loss first → last-500 mean | 19.29 → 7.79 | 14.13 → 3.52 |

15,000 steps · 21 OOM (all recovered) · 423 empty-prompt ·
checkpoint `/scratch/gupta.divyam/snap_conflict_sn_sk/nopdnorm_sn_sk.pth`

**Against the single-domain runs** — same frozen 32-item val sets, same eval code
(`prompted_miou()` in `_lib/train_branch_conflict.py`, unmodified since Oct 20):

| | alone | joint | Δ |
|---|---|---|---|
| ScanNet | 0.6373 (run 01) | 0.4981 | **−0.139** |
| SemanticKITTI | 0.8511 (run 03) | 0.7810 | **−0.070** |

Training both together costs both, indoor about twice as much. Compare *down* a
column only — 0.498 vs 0.781 across columns is the instance-definition and grid
difference described in CLAUDE.md §4d, not a domain result.

**Gradient conflict:** mean cosine **+0.429 at init → +0.020 at step 7,500 → −0.022
at 15,000**; layers in conflict 3/38 → 24/38. Most negative at the end:
`input_encoder.normals_encoder.0` −0.478, `backbone.proj_layers.0` −0.225,
`input_encoder.intensity_encoder.0` −0.179, `mask_token` −0.167, `text_token` −0.152.
Most positive: `iou_head.2` +0.613, `iou_head.0` +0.428. The input encoders — exactly
the channels the two datasets do not share (normals, intensity) — are where they pull
apart; the heads stay aligned.

Figures: see the table in `../README.md`. Read `*_readable.png` rather than the raw
heatmap. `logs/` also holds two cancelled launches (11582208, 11582573).

    sbatch experiments/04_joint_scannet_semantickitti/run.sh

---

## Full-resolution conflict heatmap (added 2026-11-03)

`conflict_heatmap_full_nopdnorm_sn_sk.png` — **all 38 layer groups × all 301
probes**, steps 0–15,000, one column per probe with **no binning**. 0 empty
cells. A top strip carries the whole-model summary (mean cosine over layers and
the fraction of layers with cos < 0) so the heatmap has a reference line.

This is the unbinned twin of `branch_conflict_heatmap_..._readable.png`, which
bins steps and is still the better first read; use this one when a short-lived
event matters.

```bash
python experiments/_lib/conflict_heatmap_full.py \
    experiments/04_joint_scannet_semantickitti/branch_conflict_nopdnorm_sn_sk.json
```

It also accepts a `*_partial.json` from a live run (derives the row set from the
probe records, since `layers` is only written at the end).

**38 is every layer the run stored, not a selection.** The probe groups at
`--layer-depth 3`; the per-module 244-row granularity exists only in run 06,
which has no time axis. Getting 244 modules × 15,000 steps would need run 04
re-run with a finer `--layer-depth`.
