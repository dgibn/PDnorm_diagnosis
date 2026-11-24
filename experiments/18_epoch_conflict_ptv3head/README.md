# Run 18 — run 17 again, with PTv3's own head over the class union

**One line:** run 17 (`17_epoch_conflict_semseg`) re-run with ONE change —
`--head ptv3`. The SNAPSemSeg class-token head is replaced by Pointcept's PTv3
segmentation head, verbatim: one `Linear(128, 39)` over the union of
ScanNet-20 and SemanticKITTI-19 (`src/ptv3_semseg.py`, CLAUDE.md §4j).

Submitted 2026-11-23 as a chain:

| job | what | dependency |
|---|---|---|
| 12092169 | smoke: 1 epoch × 40 pairs, 4 val items (`_throwaway/epoch_conflict_smoke_ptv3/`) | – |
| 12092170 | **this run**, 10 epochs × 916 pairs | `afterok` on the smoke |
| 12092171 | figures (`make_figures.sh`) | `afterany` on the run |

Run 17 took 2.6 h; expect about the same.

## What is measured — identical to run 17

Per epoch, over the same fixed 916 (indoor, outdoor) training pairs in the same
order:

```
g1 = ∇L(scene_i, θ_t)    → clip → step
g2 = ∇L(frame_i, θ_t+1)  → cos(g1, g2) → clip → step
```

TRAIN = the epoch mean of the 916 per-pair cosines. VAL = once per epoch, the
32 frozen val32 pairs, both gradients at one θ, seeds pinned, the model never
updated (checksummed). Both in train() mode, so the 22 `cpe.0` layers are scored.

## What differs from run 17

| | run 17 | run 18 |
|---|---|---|
| head | SNAPSemSeg: per-domain class-token banks + shared `mask_head` | PTv3: one shared `Linear(128, 39)` |
| softmax | per domain, 20-way / 19-way | **39-way for every point**; the head is not told the domain |
| params | 48.44M | 48.40M (head 5,031) |
| excluded from the cosine | the two class-token banks (4,992 params) — disjoint | **nothing** — the head is shared, so it is scored |
| extra metric | – | per epoch, the share of valid val points predicted into the OTHER domain's classes |

Every other flag is byte-identical to run 17's `run.sh` (seed 42, lr 1e-4,
OneCycle 3%, clip 1.0, wd 0.005, `--flash`, ScanNet-20, stuff kept, grids
0.02/0.05, crops 102,400/96,000, 916 pairs). The two `.sh` files add only
`--exclude=d3169` and a `set_device` preflight (CLAUDE.md memory: d3169 cannot
create a CUDA context and killed job 12091772 the same day).

## How to read it against run 17

- The cosines are over **different parameter sets**: run 18 includes the head,
  run 17 excludes its class tokens. The head is 5,031 of 48.4M params; whether
  it carries much gradient weight is in the per-module norms in the `.npz`.
- The losses are not comparable (39-way vs 20/19-way cross-entropy).
- The mIoUs are: both are per-domain semantic mIoU over that domain's own
  present classes; in run 18 a point predicted into the other domain's block
  counts as an error, which run 17's per-domain softmax cannot make.
- One seed, as in run 17.

Run 17's numbers for reference: TRAIN epoch means within ±0.002 of 0 in every
epoch (SE ~0.001); mIoU after 10 epochs indoor 0.3247 / outdoor 0.3258.

## Outputs (same layout as run 17)

```
epoch_conflict_ptv3head10.{json,npz}          final
epoch_conflict_ptv3head10_partial.{json,npz}  rewritten every epoch
epoch_conflict_ptv3head10.png                 TRAIN + VAL per epoch
epoch_conflict_blocks{,_val}_ptv3head10.png   block heatmaps (seg_head is in "heads")
epoch_conflict_miou_ptv3head10.png
logs/run_12092170.{out,err}  logs/figs_12092171.{out,err}
checkpoint: /scratch/gupta.divyam/snap_epoch_conflict/epoch_conflict_ptv3head10.pth
```

## Result

Job 12092170, d3168, **2 h 45 m, COMPLETED, 0 OOM**; figures job 12092171 ran clean.
Epoch 0 took 21.8 min (a 48-CPU co-tenant job shared the node), epochs 1–9 15.6–16.5 min.

| epoch | TRAIN cos (run 18) | run 17 | VAL cos (run 18) | run 17 | mIoU in / out (run 18) | run 17 | val pts into other domain in / out |
|---|---|---|---|---|---|---|---|
| 0 | **−0.0182 ± 0.0021** | +0.0020 | +0.0039 | +0.0081 | 0.107 / 0.161 | 0.139 / 0.184 | 45.8% / 3.9% |
| 1 | +0.0010 | +0.0010 | +0.0036 | +0.0035 | 0.124 / 0.194 | 0.183 / 0.211 | 48.2% / 0.8% |
| 2 | +0.0010 | +0.0013 | +0.0038 | +0.0029 | 0.129 / 0.186 | 0.200 / 0.209 | 41.7% / 0.7% |
| 3 | +0.0011 | +0.0016 | −0.0009 | −0.0124 | 0.125 / 0.235 | 0.227 / 0.232 | 55.3% / 0.7% |
| 4 | +0.0013 | +0.0013 | +0.0008 | −0.0109 | 0.230 / 0.266 | 0.265 / 0.273 | 20.5% / 1.7% |
| 5 | +0.0012 | +0.0004 | +0.0010 | −0.0026 | 0.255 / 0.284 | 0.282 / 0.275 | 9.5% / 1.4% |
| 6 | +0.0012 | +0.0019 | +0.0000 | +0.0093 | 0.271 / 0.296 | 0.285 / 0.300 | 5.0% / 2.3% |
| 7 | +0.0006 | +0.0010 | +0.0013 | +0.0156 | 0.290 / 0.302 | 0.291 / 0.305 | 4.0% / 2.8% |
| 8 | +0.0003 | +0.0006 | +0.0017 | +0.0114 | 0.304 / 0.319 | 0.320 / 0.328 | 4.1% / 3.0% |
| 9 | −0.0006 ± 0.0005 | −0.0019 | +0.0031 ± 0.0031 | +0.0115 | 0.311 / 0.311 | 0.328 / 0.336 | 3.5% / 3.6% |

TRAIN SE is ~0.0005 from epoch 1 on (run 17 ~0.0010); VAL SE ~0.002–0.003 (run 17 ~0.006).
Final mIoU (after): **indoor 0.3183 / outdoor 0.3076** vs run 17's 0.3247 / 0.3258.

- **The conflict is still ≈ 0.** Apart from epoch 0, every TRAIN epoch mean is
  within ±0.0013 of zero, the same as run 17. A shared 39-way head does not create a
  lasting conflict.
- **Epoch 0 is the one exception: −0.018, about 9 SE.** The block figure puts it in
  `heads`, `proj_layers` and `dec0` (red in epoch 0, gray after). That is the
  structural head conflict predicted from the smoke test. It only lasts while the
  head is learning which block of 39 logits belongs to which domain.
- **Indoor took ~5 epochs to stop predicting outdoor classes**: 42–55% of valid
  indoor val points went to SemKITTI classes through epoch 3, then dropped to 3.5%.
  Outdoor was below 4% from epoch 1. Indoor mIoU stalled at 0.12–0.13 over the same
  epochs 1–3, against run 17's 0.18–0.23. Run 18 catches up by epoch 7.
- **Final mIoU is slightly lower** (−0.006 indoor, −0.018 outdoor). That is one
  seed with no replicate of this protocol, so it is not shown to be a real gap.
- VAL cosine is flatter than run 17's (|mean| ≤ 0.004 against run 17's swings to
  ±0.015), with half the SE.
