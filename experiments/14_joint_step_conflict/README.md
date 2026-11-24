# Run 14 — conflict between the real training gradients, averaged per 100 steps

**One line:** keep each step's gradient, cosine it against the previous step's,
discard it, and report the mean per 100-step bin. No extra forward/backward
passes.

## Why

Every conflict number on disk (runs 04 / 08 / 09 / 10 / 11 / 12 / 13) is

```
cos( ∇L(fixed indoor val cloud, θ(t)),  ∇L(fixed outdoor val cloud, θ(t)) )
```

— two scenes (`scene0568_00` and `08_000058`), re-read every 50 steps from two
*extra* backward passes. Each reading is one draw from the data, which is why
CLAUDE.md §4f has to warn that single probes do not repeat: run 04 and its
replicate run 10 give +0.008 and −0.042 over the same 5k–11k window. Averaging
that series over 100 steps would average **2 probes of the same two clouds**.

The joint stream already alternates ScanNet (even steps) and SemKITTI (odd), so
**every consecutive pair of steps is already one indoor gradient and one outdoor
gradient**. Nothing extra has to be computed:

```
pair at t :  cos( g(x_a, θ(t)),  g(x_b, θ(t+1)) )      a,b = the two domains
bin b     :  mean over the pairs starting in [100b, 100b+100)
```

~99 distinct sample pairs per bin, per module (244) and whole-model, for **zero
extra passes**.

## What this estimator is — two differences from the old probe, both measured

1. **The pair is at θ(t) and θ(t+1), and the step between them was taken along
   `g₁`.** To first order that removes `η·g₁ᵀH₂g₁` from the dot product — a bias
   toward *more* apparent conflict. Alternating the domain order does not cancel
   it: the second gradient is always the one measured after the move.
2. **Both are `train()`-mode gradients**, so each carries its own drop-path mask
   (`drop_path=0.3`, `ptv3_backbone_domain.py:803`, never overridden by SNAP),
   and at batch 1 that drops whole residual branches. Independent masks on both
   sides attenuate the cosine toward 0.

Neither is a defect — this *is* the conflict between the update directions the
optimizer actually applied. But it means **the absolute values are not
comparable to runs 04–13's probe numbers**; within-run trends are.

`--calibrate-every 500` re-measures the *same cross-domain pair* the old way —
two `eval()`-mode passes at the same θ(t) under a fixed serialization seed — so
the size of both effects is measured rather than assumed. 60 extra passes over a
15,000-step run, ~1 minute; `--calibrate-every 0` turns it off. The calibration
points are drawn on the headline figure beside the bin means.

Only **cross-domain** pairs are measured. Consecutive steps always straddle the
two domains, so every pair is one ScanNet gradient against one SemanticKITTI
gradient; nothing same-domain is computed.

The 50-step fixed-val-cloud probe still runs too, so the run also carries the
quantity runs 04/09/10/11 report.

## PDNorm is OFF and the script refuses `--pdnorm`

This is a *within-model* comparison: the two gradients must live on the same
parameters. With PDNorm on, the 79 per-domain norms are disjoint parameter sets,
`_cos_pair` intersects names, and every one reports `n_shared=0` (§4g). Only the
165 shared layers would score. So run 14 is plain-norm, and its control is run
11's joint arm.

## Mechanics

* Gradients are read **before** `clip_grad_norm_`, as in every earlier run.
* One flat buffer over the 484 gradient-carrying parameter tensors;
  `named_parameters()` walks modules in registration order, so each module is
  one contiguous slice and the per-module cosines are one dot per slice.
* The previous step's gradient is staged through host memory by default, so it
  does not hold 0.2 GiB of card during the next forward — the SemKITTI seq-01
  frames peak near the card (§6). `--prev-on-gpu` keeps it resident and saves
  ~80 ms/step if there is headroom.
* A pair is formed only from two **adjacent, successful** steps of **different**
  domains. A dropped step (OOM or empty prompts) breaks the pair and is counted
  as `pair_broken`, never silently bridged.
* Cursors advance only on use, so the data stream is sample-for-sample run 11's
  joint arm.

## Protocol (= run 11's joint arm)

`--no-pdnorm`, batch 1, AdamW lr 1e-4, OneCycle 3% warmup, clip 1.0, wd 0.005,
seed 42, 15,000 steps, ScanNet even steps / SemKITTI odd, SemKITTI
`semantickitti_train_no00.txt` (916 frames), SphereCrop 96,000 outdoor /
102,400 indoor, grids 0.02 / 0.05, frozen val32 lists.

## Outputs

```
step_conflict_step_conflict.json   config, losses, mIoU, the 100-step bin means
                                   per module + whole model, the calibration
                                   series, and the 50-step fixed-cloud probe
step_conflict_step_conflict.npz    RAW per-pair arrays: first step, whole cos,
                                   per-module cos and per-module norms, the
                                   calibration matrix.  Any other bin width can
                                   be recovered from this without re-running.
step_conflict_whole_*.png          headline: every pair faint, the bin mean bold
                                   with a ±1 sd band, the calibration points,
                                   and the old probe dashed
conflict_{full,blocks}_trainbins_*.png   244 modules / 15 blocks × bins
conflict_{full,blocks}_probe_*.png       the same for the fixed-cloud probe
blocks/NN_<block>_*.png                  inner layers per block
```

Per-module **norms** are stored per pair on purpose: a block or whole-model
cosine is `Σ cos_m‖a_m‖‖b_m‖ / ‖a‖‖b‖`, so averaging it over a bin exactly needs
each pair's own norms. Feeding bin-mean cosines bin-mean norms gives a different,
wrong number.

Redraw at any time, including mid-run from the `_partial` pair, and at any bin
width (it re-bins from the `.npz`):

```
bash experiments/14_joint_step_conflict/make_figures.sh
python experiments/_lib/step_conflict_figures.py --run-dir experiments/14_joint_step_conflict --bin-width 250
```

## Startup checks (in the log)

* fixed-seed cos ≈ 1.000 — the seed pins PTv3's serialization order
* `FlatGrads` whole-model cosine vs `tbc._cos_pair`, the function every earlier
  run used
* 0 modules with no cosine (PDNorm off ⇒ every parameter shared)
* **266 modules / 49.22M parameters** carry a gradient in train() mode, against
  244 / 17.09M in eval().  The 22 `cpe.0` spconv layers take no gradient in
  eval, which is what every probe in runs 04-13 silently dropped (32.2M of
  49.3M parameters); `check_cpe_grads.py` is the spy that establishes it.  The
  run records which modules an eval pass can score, so the training-gradient
  cosine can be restricted to that old subset for a like-for-like read.

```
sbatch experiments/14_joint_step_conflict/run.sh     # full
bash   experiments/14_joint_step_conflict/smoke.sh   # pre-flight, 40 steps
```

---

# RESULT (job 11926349, Nov 17, 4 h 37 m, COMPLETED)

`step_conflict_step_conflict.{json,npz}` + the figure set.
**13,781 pairs over 15,000 steps, 150 bins (median 96 pairs each), 1 OOM
(step 11079), 608 empty-prompt steps** — the same 608 run 11's joint arm had,
which is the data stream reproducing exactly. 609 pairs broken by a dropped step.
prompted mIoU after: **indoor 0.5055, outdoor 0.7672** (run 11's joint arm:
0.4781 / 0.7729; one seed either way).

### Whole model

| | |
|---|---|
| per-pair cosine | mean **+0.0142**, sd 0.1095, n = 13,781 |
| SE of a 100-step bin mean | **0.0112** |
| bins 0–1000 / 14,000–15,000 | **+0.0209** → **−0.0029** |
| first half / second half | +0.0211 / +0.0071 |
| bins below zero | 32 of 150 |

**Averaged over the training data the cross-domain conflict is ≈ 0 for the whole
run**, drifting by about 0.02 from slightly positive to zero. Nothing resembling
the −0.20 to −0.26 the fixed-cloud probe reports at the same steps.

### The same run's fixed-cloud probe says something else

Run 14 also records the old quantity every 50 steps, on the same trajectory:
**+0.4619 at init → −0.2461 at 15,000, last-20 mean −0.2646** (run 11's joint
arm: +0.462 → −0.197, last-20 −0.145, so this reproduces it).

Per block, last 20 bins vs last 20 probes:

| block | training gradients | fixed val clouds |
|---|---|---|
| heads | +0.0002 | **−0.3903** |
| tokens | −0.0012 | **−0.3630** |
| merge | +0.0001 | **−0.2642** |
| backbone.proj_layers | −0.0016 | **−0.2265** |
| backbone.dec0 | +0.0012 | **−0.1678** |
| backbone.enc3 | −0.0005 | −0.0167 |
| **whole model** | **+0.0008** | **−0.2646** |

### What the calibration says about that gap

22 points, each the *same cross-domain training pair* re-measured the old way —
two eval()-mode passes at one θ, the identical parameter set (17.1M) and mode the
probe uses. Mean **+0.0250**, scatter ±0.15, and at matched steps:

| step | training gradients (bin) | calibration, same θ, eval | fixed-cloud probe |
|---|---|---|---|
| 12,000 | −0.0333 | **+0.2725** | −0.2532 |
| 13,000 | −0.0047 | **−0.1682** | −0.3631 |
| 14,500 | +0.0280 | **−0.0540** | −0.2495 |

A *random* training pair measured exactly the way the probe measures scatters
around zero. The two fixed val clouds (`scene0568_00`, `08_000058`) sit at −0.25
consistently. **So most of the conflict reported in runs 04–13 is a property of
those two scenes, not of the training distribution** — the probe re-reads one
draw 301 times, so its consistency is the consistency of a fixed sample, not
evidence that the number generalises.

### Not settled by this run

* A train()-mode single-sample gradient carries large per-sample noise (sd 0.11
  per pair). How much of a true signal that attenuates was not measured here.
* One seed.
* 22 calibration points, SE ≈ 0.032 — enough to exclude −0.25, not enough to pin
  the mean closer than about ±0.03.
