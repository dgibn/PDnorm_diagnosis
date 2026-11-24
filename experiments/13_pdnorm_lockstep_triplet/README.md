# 13 — PDNorm joint vs plain specialists, in lockstep

`pdnorm_lockstep` · designed 2026-11-09 · **not yet run**

Run 11's lockstep triplet with the joint model on PDNorm and the two
specialists on plain norms. ~12 h on an a6000.

## Why it has to be a new run

The two joint-vs-specialist plots are
`cos( ∇L(θ_joint(t)), ∇L(θ_specialist(t)) )` — both models' weights at every
probe step. That is only measurable **inline while training**:
`conflict_probe()` takes the live in-memory model every 50 steps, computes the
cosines, and keeps only the numbers (`train_branch_conflict.py:1693`).

It cannot be reconstructed afterwards. Every `.pth` on disk records step 15,000
or step 40 — nothing in between — because `train_lockstep_triplet.py:320-322`
saves once after the loop and `--save-every` overwrites a single path
(`train_branch_conflict.py:1825-1827`). Run 12 additionally held **one** model
in its process, so there was no specialist to take a gradient from at any step.

## What changes from run 11

| | run 11 | run 13 |
|---|---|---|
| joint | plain norm | **PDNorm** |
| specialists | plain norm | plain norm (unchanged) |
| everything else | — | identical |

Same no-00 SemKITTI list (916 frames), SemKITTI `SphereCrop` 96,000 / ScanNet
102,400, seed 42, 15,000 steps, batch 1, AdamW lr 1e-4, OneCycle 3% warmup,
clip 1.0, probe every 50 steps under a fixed serialization seed (1234 indoor /
1235 outdoor).

## Why the specialists stay plain

PDNorm routes by `point.domain`, so a single-domain model drives one of the four
branches and leaves three at random init for the entire run. Keeping it buys
nothing and costs clarity. It also makes these specialists architecturally
identical to run 11's, which is a free consistency check.

## The consequence, and how it is handled

Plain specialists mean the norms no longer share parameter names with the joint
(`...norm1.0.norm.1.weight` vs `...norm1.0.weight`), and `_cos_pair` intersects
names — so **every norm would silently drop out of the drift rows**. The new
`--plain-specialists` flag handles it in three places:

1. **Init.** The specialists are built plain and then loaded from the joint's
   own init: shared tensors copied straight across, and each specialist's plain
   norm taking the joint's branch for *its* domain. All three still start as the
   same function, so step-0 drift must read cos = +1.000 (the smoke check).
2. **Probe.** `to_plain_names()` renames the joint's active branch onto the plain
   names before the drift comparison — Indoor on the indoor pass, Outdoor on the
   outdoor pass; the other branches take no gradient and are dropped. Branches
   are found by walking PDNorm instances and reading each one's `.domains`
   tuple, never by matching `.norm.<digit>.` on the name — that shape also hits
   32 always-active parameters (`train_branch_conflict.py:1288`).
3. **Figures.** `module_class` is taken from the plain namespace, and
   `conflict_heatmaps_all.py` now builds its row set from the **union** over
   comparisons rather than from joint-vs-joint alone. Without that the drift
   heatmaps would lose their 79 norm rows at draw time with the data still in
   the JSON. Verified not to change run 11's output (244 rows, 3 comparisons).

Joint-vs-joint keeps excluding the per-domain norms — indoor and outdoor drive
different branches, so there is nothing shared. They draw as grey rows there.

## The two plots this run exists for

    conflict_full_scannet_joint_vs_specialist_pdnorm_lockstep.png
    conflict_full_semkitti_joint_vs_specialist_pdnorm_lockstep.png

244 rows × ~300 probes, normalization layers included. Plus block-level
versions, the per-block `blocks/` set, gradient-norm lines, and joint-vs-joint
free alongside (a PDNorm replicate of run 12 with a fixed probe seed).

## Status

`run.sh`, `smoke.sh`, `make_figures.sh` written. `--pdnorm` verified to reach
`use_pdnorm = True` through the lockstep arg path. The all-PDNorm variant of
this triplet already smoke-tested clean on Nov 5 (job 11657137,
`_throwaway/pdnorm_smoke/`): 244 drift rows all carrying cosines, step-0 drift
cos = 1.0003, 1 OOM in 40 steps. **The `--plain-specialists` path is new code
and has not been smoke-tested yet** — that is the next step.
