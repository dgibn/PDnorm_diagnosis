
## `miou_specialist_vs_joint.png` (2026-11-03)

Prompted mIoU, specialist vs joint, **paired per val item**. Drawn by
`_lib/miou_compare.py` (no GPU).

Both runs score the same 32 frozen val items with the same shared
`prompted_miou()`, so the per-item values pair by name and the difference is
testable rather than a bar-height comparison.

| domain | specialist | joint | paired Δ (95% CI) | items worse |
|---|---|---|---|---|
| ScanNet | 0.650 | 0.510 | **−0.140 (−0.158 .. −0.123)** | **32 / 32** |
| SemanticKITTI | 0.862 | 0.797 | **−0.065 (−0.085 .. −0.046)** | 28 / 32 |

Both intervals clear zero comfortably, and ScanNet degrades on *every single
item* — so the drop is real, not a few bad scenes.

**The size of it is still confounded.** The joint run alternates domains, so
each domain sees ~7,500 of the 15,000 steps against the specialist's ~15,000.
Some unknown part of both deltas is halved exposure rather than interference.
Separating them needs a 30,000-step joint run (equal per-domain exposure) or a
7,500-step specialist. Neither has been run.

The two domains are never put in one bar group: different instance definitions
and different grids (CLAUDE.md §4d). Means here are over items; the run-level
mIoU in each JSON is instance-weighted, hence 0.650 here vs 0.637 there.
