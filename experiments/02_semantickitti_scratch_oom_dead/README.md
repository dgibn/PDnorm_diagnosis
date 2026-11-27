# 02 — SemanticKITTI from scratch — DEAD RUN, kept as evidence

`sk_scratch_bn` · job 11462727 · 2026-10-29 · 1h05m

**This is not a result. Do not cite 0.0905.** It is here only because it is the
evidence for CLAUDE.md §4e, and because run 03 is the intervention that settles it.

Steps 0–295 ran at ~1 s/step. **Every step from 296 to 14,999 then OOM'd — 14,704
consecutive failures, zero recoveries** — and the job still exited 0.

| | |
|---|---|
| steps that updated weights | 293 / 15,000 |
| OOM-dropped | 13,832 |
| mIoU after | 0.0905 — meaningless at 293 steps |
| LR | never left warmup, peaked 6.3e-5 |
| checkpoint | `/scratch/gupta.divyam/snap_semantickitti_scratch/sk_scratch_bn.pth` (dead) |

**Cause: a self-sustaining lock-in via the `loss` local.** `loss, _, _ = forward_loss(...)`
binds a function-scope local that was never deleted; the OOM path freed only `sample`.
When the *forward* OOMs, `loss` is never rebound, so the previous step's autograd graph
stays pinned, leaving less memory for the next forward, which also OOMs. Once entered,
the state cannot be left. Not the data (step 296's frame is smaller than 630 others),
not allocator fragmentation (`empty_cache()` ran on all 14,704).

This run's except clause was bare, so CUDA's real "tried to allocate X" string was
discarded 13,832 times. Run 03 fixed that and proved the mechanism by intervention.

No `run.sh` here — it is the same launcher as run 03, which carries the fixes.
