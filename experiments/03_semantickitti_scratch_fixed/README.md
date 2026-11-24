# 03 — SemanticKITTI from scratch, OOM fix applied

`sk_scratch_bn_fix` · job 11575359 · 2026-11-02 · 4h09m · 1× a6000 · **the usable outdoor baseline**

Run 02 with three changes and nothing else touched about the memory budget — same
`point_max=102400`, same `enable_flash=False`, same card. Grid 0.05,
`conf_input/semantic_kitti.py`, `--no-pdnorm`, `include_stuff=False`.

1. `loss = loss_dict = seg_logits = None` cleared on **every** iteration, not just the OOM path.
2. The except clause binds `as exc` and logs the real CUDA string plus allocated / reserved / peak / free measured after `empty_cache()`.
3. `--abort-after-oom` (default 500 consecutive) — did not fire, `aborted_at: null`.

| | |
|---|---|
| steps that updated weights | **14,069 / 15,000** |
| OOM-dropped / empty-prompt | **56 / 875** — all recovered |
| prompted mIoU | 0.0022 (426 inst) → **0.8511** (426 inst) |
| per-scene after | min 0.681 · med 0.866 · max 0.963 |
| loss | 14.7 → 2.81 (last-500 mean 3.27) |
| LR | full OneCycle, 14,069 schedule steps, ended just short of the 1.0e-7 floor |
| checkpoint | `/scratch/gupta.divyam/snap_semantickitti_scratch/sk_scratch_bn_fix.pth` |

**The fix is confirmed by intervention, not argument.** First OOM at step 285 —
essentially where run 02 died (296) — so the *trigger* was never the problem; the
inability to leave the state was. The 56 OOMs are scattered, longest cluster 2–4
(5089, 5090, 5092, 5100).

`include_stuff=False` maps stuff classes out, avoiding the whole-road-is-one-instance
trap: **426 compact, well-separated instances over 32 frames**. That is why this
number is higher than run 01's and why the two cannot be differenced.

Still open: what triggers the 56 individual OOMs. The real CUDA strings are in
`logs/snap_sk_scratch_11575359.out` and were never read.

    sbatch experiments/03_semantickitti_scratch_fixed/run.sh
