# Run 16 — the conflict probe on 32 FROZEN VAL PAIRS, every 100 steps

**One line:** the runs 04–13 probe, unchanged, run on 32 val pairs instead of 1,
and averaged. Pair *i* = (indoor val item *i*, outdoor val item *i*), frozen for
the whole run. No cross-product — pair *i* is only ever compared with itself.

**Status:** launched 2026-11-17, job 11958530 (a6000 `d3167`), ~6.4 h.
Smoke: job 11957756, COMPLETED clean in 3 m 18 s (`_throwaway/val_conflict_smoke/`).

## Why

Every conflict number in CLAUDE.md §4f / §4g is

```
cos( ∇L(scene0568_00, θ(t)),  ∇L(08_000058, θ(t)) )
```

— **one** indoor val cloud against **one** outdoor val cloud, re-read every 50
steps for 301 probes. Run 14-step (§4i) then measured the same thing on the real
training gradients and got ≈ 0 for the whole run, and its 22-point calibration
showed that a *random* cross-domain pair measured the old way also scatters
around zero (mean +0.025, ±0.15). That leaves exactly one question open:

> is −0.25 a property of that **one pair**, or is it what val pairs typically do?

This run answers it by changing one thing: the number of pairs.

**The smoke test already shows the shape of the answer.** At step 0, over 8 pairs:

```
pair cosines  [+0.462, −0.227, −0.220, −0.072, +0.580, +0.505, −0.453, −0.390]
mean +0.0231   sd 0.3973   min −0.4531   max +0.5800   pair0 +0.4617
```

Pair 0 is +0.4617 — the canonical init value (+0.4619 run 14-step, +0.462 runs
11/13), so this **is** the old probe. The mean over pairs is +0.023. At
initialisation the quoted "+0.46" sits near the top of a distribution centred on
zero, before any training has happened.

## What is measured

Every `--val-probe-every` (100) steps, for each frozen pair:

* two eval()-mode fwd+bwd, one per domain, each under a fixed CPU seed
  (`probe_seed + 2i`, `+2i+1`) so PTv3's `shuffle_orders` is pinned (§6);
  the training RNG is saved and restored
* prompts capped to `--num-prompt-points` instances, gradients read raw
* per-module (244) and whole-model cosine between the pair's two gradients

then the mean / sd / min / max / fraction-negative over the 32 pairs.
**Pair 0's column is the legacy series**, so runs 04–13 can be checked against it
at any step; disagreement there is a bug, not a finding.

151 probes × 32 pairs × 2 passes = 9,664 extra fwd+bwd, ~0.6 s each ≈ 1.75 h on
top of ~4.6 h of training.

## What it is NOT

* **No cross-product.** 32×32 all-pairs was considered and rejected (user, Nov 17):
  pairs stay frozen. So there are **no same-domain terms**, and the
  noise-de-attenuation estimator
  `cos_true ≈ mean(gᵢ·hⱼ) / sqrt(mean_{i≠j}(gᵢ·gⱼ)·mean_{i≠j}(hᵢ·hⱼ))`
  is **not** available from this run. It would need same-domain pairings.
* **The pairing is arbitrary** — indoor item *i* with outdoor item *i*, two
  unrelated lists. It is arbitrary but *identical at every probe*, which is what
  makes the series comparable across steps, exactly as the old 1-pair series was.
* **Not a training-gradient measurement.** These are held-out val clouds in eval
  mode, i.e. the §4f/§4g quantity. The training-gradient quantity is run 14-step.

## Protocol = run 14-step = run 11's joint arm

`--no-pdnorm` (and the script **refuses** `--pdnorm`: with PDNorm the 79
per-domain norms are disjoint parameter sets and score `n_shared=0`, §4g), batch 1,
AdamW lr 1e-4, OneCycle 3% warmup, clip 1.0, wd 0.005, seed 42, 15,000 steps,
ScanNet even steps / SemKITTI odd, `semantickitti_train_no00.txt` (916 frames),
SphereCrop 96,000 outdoor / 102,400 indoor, grids 0.02 / 0.05, frozen val32 lists.

**The probe never touches the weights, the optimizer or the training RNG**, so the
trajectory is run 14-step's trajectory — the loss curves of the two runs should
agree, which is itself a check worth making when this finishes.

## Two improvements over runs 11/13

* **A pass that OOMs costs that pair at that probe (recorded NaN), not the whole
  probe.** Runs 11 and 13 dropped entire probes and lost 18 and 11 of them in the
  9.3k–10.5k window (§4f/§4g) — the exact region where "conflict grows after 10k"
  is claimed.
* **The eval-mode parameter set is logged, not assumed**: 244 modules / 17.1M
  entries, the cpe spconv layers excluded because they take no gradient in eval
  (§6). That is deliberately the same set runs 04–13 scored, for comparability.

## Outputs

```
val_conflict_val_conflict.json   config, losses, mIoU, and per probe: mean / sd /
                                 min / max / frac_negative over the frozen pairs,
                                 the legacy pair-0 value, per-module mean
val_conflict_val_conflict.npz    RAW: whole_cos (P × 32), per-pair gradient norms,
                                 module_cos (P × 32 × 244)
```

`_partial.{json,npz}` are rewritten every 5 probes, so the run can be read
mid-flight.

## Startup checks (in the log)

* `frozen val pairs: N of 32` and which were dropped (a pair survives only if
  **both** items produce prompts, so the average is over a constant set)
* pair 0's point counts — must be 102,400 / 93,272, the runs 04–14 probe cloud
* same cloud + same seed twice → `|g₁−g₂|` ≈ 0 (2.27e−07 in the smoke)
* the eval-mode gradient layout, 484 parameters / 244 modules

```
sbatch experiments/16_val_conflict_probe/run.sh     # full, ~6.4 h
sbatch experiments/16_val_conflict_probe/smoke.sh   # pre-flight, 40 steps, 8 pairs
```
