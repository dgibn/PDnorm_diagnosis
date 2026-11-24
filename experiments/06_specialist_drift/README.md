# 06 — drift from the specialist, per domain

`specialist_drift_sn_sk` · built 2026-11-03 · `../_lib/specialist_drift.py`

## The question

Run 04 asks whether the two **domains** disagree with each other, taking both
gradients at the same weights. This asks something different, once per domain:
the joint model and that domain's own specialist are two different sets of
weights — **shown the same scene, do they want to move the same way?**

```
indoor  row:  cos( grad(ScanNet,  θ_joint), grad(ScanNet,  θ_scannet_only) )
outdoor row:  cos( grad(SemKITTI, θ_joint), grad(SemKITTI, θ_semkitti_only) )
```

- **+1** — the joint model wants exactly what the specialist wants here.
- **0** — joint training has left this layer's update unrelated to the specialist's.
- **< 0** — the joint model would move this layer the opposite way.

**Read the departures, not the rank.** The joint model and the specialist were
trained independently, so their gradients are near-orthogonal by default — two
different points in weight space, and in 49.3M dimensions random directions are
almost orthogonal. Near-zero is therefore the *baseline*, not evidence that
anything was distorted. What is informative is a module that departs from it.

## Weights compared

| role | checkpoint |
|---|---|
| joint | `/scratch/gupta.divyam/snap_conflict_sn_sk/nopdnorm_sn_sk.pth` |
| ScanNet specialist | `/scratch/gupta.divyam/snap_scannet_scratch/sn_scratch_bn.pth` |
| SemKITTI specialist | `/scratch/gupta.divyam/snap_semantickitti_scratch/sk_scratch_bn_fix.pth` |

All three are plain-BatchNorm/LayerNorm models, so `--no-pdnorm` is **required**,
not optional — see the note at the top of `run.sh`.

## What makes it a fair comparison

- **The same sample tensor drives both backward passes.** It is built once and
  reused, so `GridSample`'s random point-per-voxel cannot differ between them.
  The *only* thing that changes between the two gradients is the weights.
- **Both passes run in `eval()`**, so BatchNorm uses running statistics and is
  not moved by the measurement, and dropout is off.
- **Averaged over 16 held-out items per domain**, not the single fixed pair the
  in-training probe uses. Figures show min–max across those items as a whisker,
  so a layer-to-layer difference can be read against the actual spread rather
  than guessed at (the in-training probe repeats differ by ~0.02 on their own).

## Granularity

The in-training probe groups at `--layer-depth 3`: 38 coarse prefixes like
`backbone.enc.enc1`, each folding norms, attention and MLP together. Here
grouping is **per module** — the parameter name minus its trailing
`.weight`/`.bias` — so a single `BatchNorm1d` or a single `Linear` is its own
row, and every row is tagged with its `nn.Module` class. The depth-3 view is
computed from the same gradients and stored alongside, so the two can be lined
up.

## Figures

Two, one per specialist. Each carries **every one of the 244 measured
modules**, no truncation, split across three panels:

| panel | contents |
|---|---|
| left | all **84** normalisation layers (71 `LayerNorm` + 13 `BatchNorm1d`), ranked |
| middle | the **80** most-drifted of the 160 non-norm modules, ranked |
| right | the remaining **80** non-norm modules, ranked |

| file | domain |
|---|---|
| `specialist_drift_sn_sk_indoor.png` | ScanNet |
| `specialist_drift_sn_sk_outdoor.png` | SemanticKITTI |

Diverging colour (warm = the joint model pulling the other way, cool =
agreement, neutral at zero), whisker = 95% CI, and a bar whose interval
straddles zero is **faded** — those carry no claim. Only the rows that clear
their interval are value-labelled. All three panels share one x-scale, which
is set by the largest effect in the figure (`text_head.2`), so the bulk looks
flat — that is the result, not a rendering problem. `--top-n N` gives the
compact N-per-panel view instead.

> **An earlier version of these figures drew only the 28 most negative rows
> per panel.** That silently omitted every positive result, including
> `text_head.2` (+0.420 / +0.685) — the strongest effect in the experiment.
> Fixed 2026-11-03; `--top-n` now defaults to 0 = everything.

`specialist_drift_sn_sk.json` holds every per-module and per-depth-3 cosine with
its spread, both gradient norms, the parameter count per module, and the
`nn.Module` class of every module. Re-render without a GPU:

```bash
python experiments/_lib/specialist_drift.py --replot \
    experiments/06_specialist_drift/specialist_drift_sn_sk.json
```

    sbatch experiments/06_specialist_drift/run.sh

---

## Results — job 11596834, 2026-11-03, 16 held-out items per domain

**Headline: the joint model's gradient is essentially orthogonal to each
specialist's.** Whole-model cosine **+0.027 (ScanNet)** and **−0.009
(SemanticKITTI)**. Across 244 modules the mean is +0.009 / +0.002 and the
median −0.001 / +0.002. Norm layers specifically average **−0.003 / +0.000**
over all 84 of them.

Only **28 of 244** (ScanNet) and **19 of 244** (SemanticKITTI) modules have a
95% CI that clears zero, and most of those clear it by a hair at |cos| < 0.05.
Everything else on the figures is faded for exactly that reason.

### What actually departs from the baseline

| domain | module | class | cos ± 95% CI |
|---|---|---|---|
| both | `text_head.2` | Linear | **+0.420 ± 0.026** (ScanNet) · **+0.685 ± 0.016** (SemKITTI) |
| ScanNet | `input_encoder.intensity_encoder.0` | Linear | +0.453 ± 0.344 |
| ScanNet | `input_encoder.normals_encoder.0` | Linear | +0.419 ± 0.336 |
| SemKITTI | `backbone.enc.enc0.block0.norm1.0` | **LayerNorm** | **−0.161 ± 0.127** |
| SemKITTI | `backbone.enc.enc0.block0.attn.qkv` | Linear | −0.078 ± 0.068 |
| SemKITTI | `backbone.enc.enc4.block1.norm2.0` | **LayerNorm** | −0.067 ± 0.030 |
| SemKITTI | `backbone.dec3.dec3.block1.norm2.0` | **LayerNorm** | −0.046 ± 0.036 |
| ScanNet | `backbone.enc.enc3.block2.norm1.0` | **LayerNorm** | −0.056 ± 0.031 |

`text_head.2` is the one strong, tight result in the whole experiment and it
holds in **both** domains — the text head is doing the same thing in the joint
model as in either specialist, which makes sense: it is driven by the frozen
CLIP text features, which joint training does not change.

The two ScanNet input-encoder entries have CIs nearly as wide as their means
(±0.34 on ±0.45); they clear zero but should not be ranked against each other.

### Norm layers specifically

They are **not** where the action is. 84 norm layers, mean cosine ≈ 0 in both
domains, and only 4 (ScanNet) / 7 (SemanticKITTI) clear their CI. The largest
single one is SemanticKITTI's `backbone.enc.enc0.block0.norm1.0` at −0.161 —
the **first LayerNorm in the first encoder block**, i.e. the earliest point
where raw per-domain feature scale hits a normalisation. That is consistent
with the geometry asymmetry (ScanNet recentred at ~8.8 m, SemanticKITTI
sensor-at-origin tens of metres across) but one module at −0.16 ± 0.13 is a
hint, not a finding.

### Caveat that limits all of the above

The comparison is between two **independently trained** networks. Even two runs
of the *same* single-domain recipe with different seeds would show near-zero
cosine here, because nothing ties unit *k* in one network to unit *k* in the
other (permutation symmetry), quite apart from any real difference in what they
want. **This experiment has no such control.** Running one would mean a second
ScanNet-only run at a different seed and measuring specialist-vs-specialist
drift — that number is the true zero point, and without it the only safe
readings are the large, tight departures (`text_head.2`) rather than the
ranking of the near-zero bulk.

---

## Why there is no time axis, and what it would take

This figure is at the **final weights only**, and a step-resolved version
cannot be produced from anything currently on disk.

`train_branch_conflict.save_checkpoint()` (:1572) writes every periodic save to
the *same* path and ends with `os.replace(tmp, path)`. `--save-every` defaults
to 1000, so run 04 wrote its weights 15 times and **overwrote them 14 times**.
Confirmed on disk: `/scratch/gupta.divyam/snap_conflict_sn_sk/` holds exactly
one file, `nopdnorm_sn_sk.pth`, the step-15,000 state.

Note this is *not* the same gap as run 04's heatmap. Run 04 has 301 steps but
measures **domain vs domain at one set of weights**, and it stored only the 38
depth-3 groups — so even that figure cannot be re-rendered at 244-module
resolution without re-running.

A joint-vs-specialist heatmap over time therefore needs a fresh joint run that
either archives per-step snapshots or probes the specialists inline.

> The all-layers heatmap drawn here on 2026-11-03 was deleted at the
> user's request; `_lib/specialist_drift_heatmap.py` still regenerates it.
