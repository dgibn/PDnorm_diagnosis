# Run 17 — epoch-averaged conflict, SEMANTIC segmentation

**Job 12000191**, launched 2026-11-19 on a6000, `--flash`, ETA ~2.9 h.
Figures chained as job 12000192 (`--dependency=afterany`).
First run in the thread on `SNAPSemSeg` rather than the interactive SNAP.

> **The 2026-11-18 attempt (job 11981618) FAILED** after 8 m 29 s with no output
> at all. It is kept here as the post-mortem in "Attention kernel" below, which
> is also why this run passes `--flash`. Nothing from it is on disk.

## What is measured

One epoch = a full sweep over a **fixed set of 916 (indoor, outdoor) pairs** —
pair *i* is (ScanNet scene *i*, SemanticKITTI frame *i*), the same 916 pairs in
the same order in all 10 epochs, so epoch-to-epoch change is change in the
model, not in the sample. Per pair:

```
g1 = ∇L(scene_i, θ_t)    → clip → opt.step() → sch.step()
g2 = ∇L(frame_i, θ_t+1)  → cos(g1,g2) → clip → opt.step() → sch.step()
```

Batch 1, **two optimizer steps per pair**, 18,320 total. The epoch's number is
the mean of its 916 cosines. **Zero extra passes** — both gradients are needed
for the updates anyway, where runs 04–13 paid two extra probe passes every 50
steps and still only ever saw one fixed pair of clouds.

Plus, **once per epoch, a val-pair series**: the 32 frozen val32 pairs, both
gradients at a single θ, serialization order pinned (`--probe-seed 1234`), the
model never updated. Asserted side-effect free — float64 checksums over all
parameters and float buffers must match before and after, or the run aborts.

**The headline figure plots exactly these two series against epoch**: TRAIN
(mean of ~916 per-pair cosines ±1 SE, every pair drawn faint behind it with a
±1 sd band) and VAL (mean of the 32 frozen pairs ±1 SE). They are the two
estimators that §4i showed disagree — measured here on one trajectory, at
matched weights, for the first time.

## Why it exists

Runs 04–13 reported `cos(∇L(scene0568_00), ∇L(08_000058))` — **one** fixed val
pair, re-read 301 times — as −0.15…−0.27. Run 14-step measured the real
training gradients and got ≈0 (§4i); run 16 measured 32 val pairs and got
−0.016 ± 0.016. Both say that number is a property of two clouds. This run
settles it on the training distribution, every pair, every epoch, and carries
the val series alongside **on the same trajectory** so the two estimators can
be compared at matched weights for the first time.

It is also the first conflict measurement where the number is mostly about the
**backbone**: the prompt decoder held 58% of the training-gradient weight and
86% of the fixed-cloud probe's, and semantic segmentation deletes it.

## Attention kernel — why `--flash`, and the Nov 18 post-mortem

Job 11981618 (dense fp32 attention) completed pairs 0–63 of epoch 0, then OOM'd
on the **outdoor** pass of pair 64 and on every pair after it through 915, then
on all 32 val probes, and died when the end-of-epoch `evaluate()` raised an
uncaught OOM. 884 OOM lines, exit 1, nothing written.

**It is not the point count — it is that a LiDAR sweep barely shrinks under
pooling.** PTv3 pools by `code >> 3` (merge 2×2×2 voxels) and doubles the head
count each stage (2, 4, 8, 16, 32). With `enable_flash=False` attention
materialises `(N/K, H, K, K)` = `N_pad · H · K` floats per block
(`ptv3_backbone_domain.py:464`), independent of channel width. So cost per
stage ∝ `N_s · H_s`: flat with depth if pooling halves the points, **growing**
with depth if it does not. Measured on the real pipeline:

| | N | s1 | s2 | s3 | s4 | attn total |
|---|---|---|---|---|---|---|
| ScanNet @0.02, typical | 102,400 | 42k | 11.5k | 2.9k | 760 | ~10.4 GiB |
| SemKITTI @0.05, pair 64 | 96,000 | 75k | 50k | 27k | 11.6k | **31.7 GiB** |

Per-stage reduction indoor **2.4× / 3.7× / 3.9× / 3.9×**, outdoor **1.3× / 1.5×
/ 1.8× / 2.3×**. A room at 0.02 is volumetrically dense and 2×2×2 blocks really
merge; a 100 m sweep at 0.05 is a thin shell of returns in a huge volume, so
most blocks hold one occupied voxel. `enc3` alone (6 blocks × 16 heads) is
**10.1 GiB outdoor against 1.1 GiB indoor**. Pairs 0–68 of
`semantickitti_train_no00.txt` are sequence 01, the highway — the sparsest
geometry in the set, which is why CLAUDE.md §6 already fingered it.

The repeated `Tried to allocate 800.00 MiB` in that log is indoor `enc0`
exactly — 102,400 × 2 heads × 1024 × 4 B = 800.0 MiB. Indoor was never big; it
was asking for its first normal tensor on a card the outdoor failure left full.

**Fix: `--flash`, as an ARGUMENT.** `SNAPSemSeg(enable_flash=...)` is a
constructor kwarg threaded into `PointTransformerV3`; it defaults to `False`
and **`src/snap.py:82` keeps its own hardcoded `False` and is untouched**, per
CLAUDE.md §4e item 3 — no earlier result and no cached sweep is affected. The
flash path never builds the `(N',H,K,K)` tensor. `flash_attn` 2.8.3 is in
`Lidar_Seg`; the three asserts it needs (`enable_rpe`, `upcast_attention`,
`upcast_softmax` all False) already hold at PTv3's defaults, and `attn_drop=0.0`
so its `dropout_p` is 0.

Bench, job 12000016 (`_lib/bench_flash.py`, output in
`_throwaway/flash_bench/`), one fwd+bwd per cell on an a6000:

| pair | domain | dense | flash | | dense s | flash s |
|---|---|---|---|---|---|---|
| 0 | outdoor | 44.29 GiB | 11.46 | 3.9× | 1.46 | 0.53 |
| **63** | **outdoor** | **OOM** | **12.48** | — | — | 0.61 |
| **64** | **outdoor** | **OOM** | **12.55** | — | — | 0.61 |
| 66 | outdoor | 39.77 | 10.37 | 3.8× | 1.31 | 0.50 |
| 100 | indoor | 20.91 | 5.72 | 3.7× | 0.65 | 0.28 |

Dense OOM'd on exactly the two pairs that killed the Nov 18 run; flash on none,
at 3.5–3.9× less memory and 2.3–2.6× faster.

**Flash changes numerics (fp16 attention), and that was measured, not assumed.**
Same weights loaded from one `state_dict`, same seeds, one pass each kernel:
`cos(g_flash, g_dense)` = **0.99994–0.99996**, relative L2 gap 0.0087–0.0110,
over 5 cloud × domain comparisons. Against a per-pair cross-domain sd of ~0.11
that is negligible, so the epoch cosine keeps its meaning.

Smoke, job 12000017 (`_throwaway/epoch_conflict_smoke_flash/`), 250 pairs, the
Nov 18 dense smoke's flags otherwise verbatim:

| | dense (Nov 18) | flash |
|---|---|---|
| pairs scored | 200 / 250 | **250 / 250** |
| OOMs | 49 indoor + 1 outdoor | **0** |
| wall clock | 8.8 min | **5.4 min** |
| per-pair peak | 19–42 GiB | **5–10 GiB** |
| TRAIN cos | +0.0052 ± 0.0040 | −0.0010 ± 0.0035 |
| VAL cos | +0.0169 ± 0.0094 | −0.0054 ± 0.0105 |

**Do not read the cosine columns as a kernel effect** — the dense smoke dropped
50 pairs, so it trained on a different sample and followed a different
trajectory, and both gaps are ~1.2–1.5 SE. The controlled kernel test is the
0.99995 above.

## Scored parameters

236 modules. The only exclusions are the two per-domain class-token banks
(`class_tokens.Indoor/Outdoor`, 4,992 of 48.44M params = **0.01%**), which are
disjoint by construction. Both passes run in `train()` mode, so the 22 `cpe.0`
spconv layers (32.2M params) **are** scored — every eval-mode probe in runs
04–13 silently dropped them (§6).

`--pdnorm` is refused: its 79 norms are per-domain and would drop out of the
cosine, making "whole model" mean a different parameter set than plain norm.

## Config

seed 42 · lr 1e-4 · OneCycle 3% warmup · clip 1.0 · wd 0.005 · batch 1
**`--flash`** (fp16 attention; see above)
ScanNet-20 (`is_scannet_20=True`, NOT the ScanNet-200 every earlier run used)
SemanticKITTI-19 with **stuff kept** (`--include-stuff`; without it
`segment[panoptic==0] = ignore_index` makes ~80% of each sweep unlabelled)
grids 0.02 / 0.05 · SphereCrop 102,400 / 96,000 · ScanNet truncated to its
first 916 scenes so both pools match.

Every flag except `--flash` is byte-identical to the Nov 18 submission.

## Known caveats

- **One seed.** As is every conclusion in §4g, §4h and §4i.
- **fp16 attention**, from `--flash`. Bounded above at cos 0.99995 against the
  dense kernel at fixed weights; not re-measured during training.
- The training pairs carry a one-step staleness (g2 at θ(t+1), the step between
  them along g1 — §4i's `η·g₁ᵀH₂g₁` term). The val pairs do not. That is the
  only systematic difference between the two series.
- Both passes carry their own drop-path mask (`drop_path=0.3`, batch 1), which
  attenuates the cosine toward 0. A property of the applied updates, documented
  not corrected.
- Run-to-run variation on an epoch mean is ~1e-4, ~30× below the 916-pair SE
  of ~0.0036.
- mIoU here is **semantic** mIoU — a fourth quantity, not comparable to §4's
  segment-everything mIoU, §4d's prompted mIoU, or anything in §4f–§4h.

## Outputs

```
epoch_conflict_semseg10.{json,npz}          final
epoch_conflict_semseg10_partial.{json,npz}  rewritten after EVERY epoch
epoch_conflict_semseg10.png                 headline: TRAIN + VAL per epoch
epoch_conflict_blocks_semseg10.png          15 blocks × epochs, exact block cos
epoch_conflict_blocks_val_semseg10.png      the same for the 32 FROZEN val pairs
epoch_conflict_miou_semseg10.png            mIoU + loss per epoch
logs/run_12000191.{out,err}  logs/figs_12000192.{out,err}
```

**The two block heatmaps share one forced colour scale** (±0.066, the larger of
the two 99th percentiles) so they can be read side by side — the deliberate
exception to CLAUDE.md §4f's per-figure rule, stated on both colour-bars.
`drift_timeline_figures.draw()` gained `vmax=` and `xlabel=` for this; both
default to `None` and runs 10–13 are byte-unaffected.

The val rows are the same blocks and the same exact-block-cosine formula; only
the protocol differs — both gradients at one θ (no θ_t/θ_t+1 staleness) and the
serialization + drop-path seeds pinned per pair. They are averaged over **32**
pairs against the train figure's 916, so they are ~5× noisier per cell.

`.npz` holds raw per-pair cosines AND per-module norms for both series, so any
regrouping needs no GPU. The figure script falls back to the `_partial` files,
so the chained job draws plots even if the run does not finish:

```
python experiments/_lib/epoch_conflict_figures.py --run-dir experiments/17_epoch_conflict_semseg
```

Code: `_lib/train_epoch_conflict.py`, `_lib/semseg_data.py`,
`_lib/epoch_conflict_figures.py`, `_lib/bench_flash.py`,
`src/snap_semseg.py` (`src/snap.py` untouched).
