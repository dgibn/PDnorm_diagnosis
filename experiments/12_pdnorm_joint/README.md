# 12 — the joint run with PDNorm ON

`pdnorm_joint` · 2026-11-05 · **smoke tested, full run not yet launched**

Joint ScanNet + SemanticKITTI training with **PDNorm enabled**, one model,
~4 h. Same trainer as runs 04 / 09 / 10
(`_lib/train_conflict_scannet_semantickitti.py`).

No specialist arms: PDNorm routes by `point.domain`, so a single-domain model
drives one branch and leaves three dead — it is the plain-norm model of run 11
up to the RNG. The specialists would be the same run twice.

## What `--pdnorm` changes

Every backbone `BatchNorm1d` / `LayerNorm` becomes a `PDNorm` holding a 4-way
`ModuleList` over `("Outdoor", "Indoor", "Part", "Aerial")`
(`ptv3_backbone_domain.py:816`); each forward indexes **one** branch by
`point.domain` (`:283`). The transforms already stamp it — ScanNet → `"Indoor"`
(`conf_input/scannet.py:44`), SemanticKITTI → `"Outdoor"`
(`conf_input/semantic_kitti.py:28`). `Part` and `Aerial` are never driven and
stay at random init for the whole run.

`pdnorm_decouple=True`, `pdnorm_adaptive=False` are the defaults and nothing
overrides them: **decoupled norms only**, no CLIP-conditioned modulation path.

Measured on the real model: **79 PDNorm modules, 158 parameters per domain
branch, 0.121M of the model's 49.40M**.

## The control is run 11's joint arm, not runs 04 / 09 / 10

Sequence 00's labels are gone, so any new run uses the 916-frame
`semantickitti_train_no00.txt`, which rules 04 / 09 / 10 out — they trained on
all 1,201. Run 11's joint arm is the only no-PDNorm joint run on that list, so
run 12 reproduces **run 11's** pipeline: no-00 list, SemKITTI `SphereCrop`
96,000 with ScanNet at 102,400, same frozen val32 lists, seed 42, 15,000 steps,
batch 1, AdamW lr 1e-4, OneCycle 3% warmup, clip 1.0, probe every 50 steps.

The per-domain crop cap needs `--outdoor-point-max`, which the joint trainer
does not have (`--point-max` applies to both domains, and cutting ScanNet to
96,000 would move the indoor side too). `joint_pdnorm.py` adds it with the same
module-global rebinding run 11 uses, so no shared script is edited.

Two differences from run 11's joint arm remain, both unavoidable: run 11's
joint model shared a process with two other models, so its RNG stream differs;
and run 11 probed with a fixed per-domain seed, which this trainer does not do,
so run 12's probes carry the `shuffle_orders` noise described in CLAUDE.md §6.

`--layer-depth 99` gives the 244-module granularity of runs 10/11 rather than
runs 04/09's 38 depth-3 groups, because the question is per-module.

## The question

Runs 10 and 11 put the conflict in `enc3`, strongest in its `norm1` / `norm2` —
exactly the LayerNorms PDNorm decouples. Does decoupling them remove the
conflict, or relocate it into the shared attention and MLP weights?

## Reading the output — two things that differ from run 11

- **Per-domain norm parameters are excluded from every cosine.** `grad_groups()`
  skips parameters whose `.grad is None` (`train_branch_conflict.py:1341`) and
  `_cos_pair()` intersects the two sides' names, so the indoor pass contributes
  only `norm.1.*`, the outdoor only `norm.0.*`, and neither survives. A
  pure-PDNorm module reports `n_shared=0, cos=None` and draws as a blank
  heatmap row. Verified on the real model, not assumed.
- **The whole-model cosine is over a different parameter set than run 11's**, so
  the top-line number is not comparable to run 11's −0.086. Block rows over
  shared weights are. (At init the smoke read −0.22 / −0.37 against run 11's
  +0.47 — that is the parameter set and the serialization draw, not an effect.)

## Files

    run.sh                    the full run (~4 h, a6000)
    smoke.sh                  pre-flight: both checks + 40 real steps
    check_pdnorm_wiring.py    asserts the routing with a spy on PDNorm.forward
    check_outdoor_cap.py      asserts the 96,000 cap with a spy on SphereCrop
    joint_pdnorm.py           launcher adding --outdoor-point-max

Checkpoints (final only, `--save-every 1000` overwrites one path):
`/scratch/gupta.divyam/snap_pdnorm_joint/`.

## The crop cap cannot be read off the result JSON

`transform_patches` in the output JSON records the outdoor `SphereCrop` at
**102,400 even when the pipeline is running at 96,000**: tbc recomputes that
field from its own builders rather than reporting the transforms the datasets
were constructed with. Run 09's README has the same field claiming a
`ScaleCoord(0.084139)` that a spy proved fired zero times. Ignore it and run
`check_outdoor_cap.py`, which spies on `SphereCrop.__call__`.

Verified (job 11657571): indoor val item 0 cropped **160,981 -> 102,400**,
outdoor val item 0 **93,272 -> 93,272 with the cap at 96,000** (under it, so
untouched -- the probe cloud is uncropped, as in run 11).

## Pre-flight result (job 11657137, the lockstep-shaped smoke)

All 16 wiring assertions passed: 79 PDNorm modules, all `decouple=True` and
none `adaptive`; ScanNet's forward drove only `Indoor` and SemanticKITTI's only
`Outdoor`; `Part` / `Aerial` took no gradient on either pass; a pure-PDNorm
group returned `n_shared=0, cos=None`; the whole-model cosine over the shared
parameters was finite.

Gradient norms at init matched run 11's smoke bit-for-bit (indoor 32.9656,
outdoor 22.0297, fixed-seed cos 1.0003) — expected, since PDNorm's branches
initialise to constants and draw no random numbers, so step 0 computes the same
function as the plain-norm model.

## Joint-loop smoke (job 11657451)

40 steps through `joint_pdnorm.py`: **0 OOM**, 2 empty-prompt skips, loss
20.1 -> 11.9, 0.8 GiB steady allocation, 5 probes. The probe reports **165
layers**, which is 244 modules minus the 79 PDNorm ones -- every per-domain
norm dropped out of the comparison, as designed.

Figure scripts need no change: `conflict_heatmaps_all.py:44` maps `cos: None`
to `np.nan`, the 99th-percentile colour clip is taken over finite values only
(`drift_timeline_figures.py:71`), and `CMAP.set_bad("#bdbcb8")` draws those
rows grey rather than as zero conflict.

## Results

**Ran and finished**, but in two jobs: 11658310 (Nov 5) died at ~step 12,250
with a CUDA device-side assert; 11684949 (Nov 6) auto-resumed from the
step-12,000 checkpoint and completed 15,000 steps, 0 OOM, 131 empty-prompt
skips.  **`branch_conflict_pdnorm_joint.json` therefore holds only probes
12,000 -> 15,000**; steps 0 -> 12,000 are in
`branch_conflict_pdnorm_joint_partial_step12000_job11658310.json`, and the three
PNGs in this directory were drawn from the final JSON alone, so they show the
last 3,000 steps only.  `stitched/` holds the merged 301-probe series and the
full-run figures.

prompted mIoU, against run 11's joint arm (the control):

| | run 11 joint (PDNorm off) | run 12 (PDNorm on) | delta |
|---|---|---|---|
| indoor  | 0.4781 | **0.5583** | +0.080 |
| outdoor | 0.7729 | **0.7961** | +0.023 |

Indoor is ~25x the 04-vs-10 replicate noise (0.003); outdoor's +0.023 is ~2x
its own (0.010), so weaker.  One seed, no repeat.

**The conflict relocated rather than disappearing.**  Restricting BOTH runs to
the same 165 shared layers (`_lib/pdnorm_vs_nopdnorm_lines.py`), block cosine
averaged over the last 20 probes:

| block | PDNorm on | PDNorm off | delta |
|---|---|---|---|
| backbone.enc3 | **+0.021** | -0.056 | +0.077 |
| backbone.enc4 | **+0.057** | -0.032 | +0.089 |
| backbone.dec3 | -0.007 | -0.057 | +0.051 |
| backbone.enc0 | -0.167 | -0.054 | -0.113 |
| backbone.proj_layers | -0.220 | -0.085 | -0.134 |
| tokens | **-0.550** | -0.198 | -0.351 |
| merge | -0.276 | -0.153 | -0.123 |
| heads | -0.245 | -0.197 | -0.049 |
| **whole model** | **-0.251** | -0.145 | -0.106 |

`enc3` -- the block runs 10/11 identified as the worst, strongest in exactly the
`norm1`/`norm2` PDNorm decouples -- goes **non-negative**, and `enc4`/`dec3`
improve with it.  Everything downstream of the backbone gets worse, and the
whole-model cosine over the shared set is about twice as negative as the
plain-norm run's.  So the answer to "The question" above is **relocate**, not
remove.

Sanity check that the restriction is sound: at step 0 the two runs read +0.451
(PDNorm) and +0.461 (plain) over the same 165 layers, as they must -- PDNorm's
branches initialise to constants, so step 0 computes the same function.  The
README's earlier note that the smoke read -0.22/-0.37 at init was the unrestricted
parameter set, not an effect.

Caveats: run 12 probes with no fixed seed, so every probe carries the
`shuffle_orders` noise of CLAUDE.md section 6, while run 11's probes were
seed-fixed -- run 12's curve is the noisier of the two (the block numbers above
are 20-probe means for that reason).  `tokens` is three 128-parameter modules,
chance level 1/sqrt(128) = 0.088.  One seed, no replicate.

**No specialist arms exist for this run**, so the joint-vs-ScanNet-only and
joint-vs-SemKITTI-only comparisons that run 11 has cannot be drawn from it;
that needs a PDNorm lockstep triplet (run 13).
