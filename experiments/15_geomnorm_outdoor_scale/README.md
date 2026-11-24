# Run 15 — geometry-normalised joint model, plain BatchNorm, everything at OUTDOOR scale

**Status:** built 2026-11-10. Pipeline verified (job 11804185), smoke pending, run pending.

## The question

PDNorm bought **+0.080 indoor** prompted mIoU and flipped `backbone.enc3`'s
gradient cosine non-negative (CLAUDE.md §4g, run 12). The two domains differ
**11.885×** in mean robust diagonal — ScanNet 7.346 m, SemanticKITTI 87.309 m
(run 07) — and closing that gap is work a single shared BatchNorm has to do.

So: normalise the input geometry instead, keep plain BN, and see whether the
same thing happens.

| | norm | geometry | prompted mIoU in / out |
|---|---|---|---|
| run 11 joint arm | plain BN | native | **0.4781 / 0.7729** ← the control |
| runs 12 / 13 | PDNorm | native | 0.5583 / 0.7961 |
| run 14 | plain BN | normalised → 7.346 m | — |
| **run 15** | plain BN | normalised → 87.309 m | — |

## What is applied

```
coord' = (coord - robust_centre(coord)) * s_domain
robust_centre(c) = (percentile(c, 1, axis=0) + percentile(c, 99, axis=0)) / 2
```

* **Centre: per cloud, all three axes.** A centre has to be per cloud.
* **Scale: one constant per domain** — run 15 uses **indoor ×11.885152, outdoor
  ×1.0**. Relative sizes *inside* a domain survive; only the between-domain
  gap closes. Individual clouds therefore do **not** land exactly on `D_target`
  (the indoor val item 0 has an 8.20 m robust diagonal, so it becomes 97.47 m,
  not 87.31 — that is the design, not a bug).

`_lib/geometry_norm.py` holds the transform and the full rationale for *where*
it is inserted (end of `transform1`, after `GridSample` **and after
`SphereCrop`**, before `ToTensor`). `_lib/train_geomnorm_joint.py` holds the
wiring and the relationship to runs 08/09.

## Relationship to runs 08 and 09 — read before comparing anything

**The scale constants here are 08's and 09's**, verbatim. For the scale half the
two constructions produce the same tensor (CLAUDE.md §4c). What is new:

1. **Recentring on all three axes**, which 08/09 did not do, computed **after
   `SphereCrop`** — that crop keeps `point_max` points nearest a *randomly
   sampled* centre and leaves the cloud off-centre, so recentring before it
   would be partly undone.
2. **no-00 SemanticKITTI list (916 frames) + the 96,000 outdoor crop**, so this
   is comparable to run 11 and **is not comparable to 08/09**, which trained on
   the old 1,201-frame list at 102,400.
3. **A fixed per-domain probe seed** (1234/1235, run 11's), so the conflict
   curve does not carry run 12's `shuffle_orders` noise.

Scale and recentring are therefore **deliberately confounded** here. Recentring
alone was measured on the inference side in §4b/§4c (+0.095 Top-1 on the
outdoor cloud), which is the prior for including it.

Run 15 also closes open thread (a): run 08 was cancelled at step 11,000 and has
no mIoU at all.

## Known side effect

`compute_loss_weights` normalises distance by `max(‖prompt‖, ‖point‖)` — norms
from the **origin** (`src/snap.py:184-188`). A uniform rescale cancels in that
ratio, so the scale half is a null there. **Recentring is not**: native
SemanticKITTI is sensor-at-origin with ranges to ~80 m, so most points sit near
`w_max`, and moving the origin changes the effective weighting radius. Bounded
(normalised distance ≤ 2), but real, and identical in runs 14 and 15.

## Verification (job 11804185) — the live pipeline, not the patch list

CLAUDE.md §4g: `transform_patches` in a result JSON has lied twice, so
`_lib/verify_geometry_norm.py` builds the datasets **twice** — native and
patched — pulls the same val item through both and compares tensors.

| | indoor val item 0 | outdoor val item 0 |
|---|---|---|
| voxels, native → normalised | 102,400 → **102,400** | 93,272 → **93,272** |
| `grid_coord` | **identical** | **identical** |
| robust centre, native | `[-0.122, 0.006, 1.058]` | `[-6.600, 5.958, -0.919]` |
| robust centre, normalised | `[0, 0, 0]` | `[0, 0, 0]` |
| robust diagonal | 8.2012 → **97.4730** (**×11.885152**) | 145.6653 → 145.6653 (×1.000000) |
| prompts `point` | (26, 5, 3) → (26, 5, 3) | (18, 5, 3) → (18, 5, 3) |

Two things worth noting from that table:

* **Indoor is not a no-op.** `CenterShift(apply_z=False)` centres x/y on the
  *full* bbox and leaves z with its minimum at 0, so the robust centre sits at
  `z = +1.06 m`. Recentring moves indoor by ~1.06 m in z and ~0.12 m in x.
* The outdoor probe cloud is **93,272 points, under the 96,000 cap — uncropped**,
  same as in runs 11 and 13.

## Running it

```
sbatch verify.sh out          # the table above, ~5 min
sbatch smoke.sh              # 40 steps into _throwaway/
sbatch run.sh                # 15,000 steps, ~4-5 h, one a6000
sbatch make_figures.sh       # CPU, ~1 min, safe mid-run from the _partial JSON
```

`--auto-resume` continues `/scratch/$USER/snap_geomnorm_out/geomnorm_out.pth`.
Delete it before any intentional restart and check the log says `FROM SCRATCH`.
