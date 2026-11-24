# 01 — ScanNet from scratch, plain BatchNorm

`sn_scratch_bn` · job 11570748 · 2026-11-02 · 3h11m · 1× a6000 · **the clean indoor baseline**

SNAP trained from random init on ScanNet only, PDNorm off (`--no-pdnorm`), grid 0.02,
`conf_input/scannet.py`.

| | |
|---|---|
| steps that updated weights | **15,000 / 15,000** |
| OOM-dropped / empty-prompt | **0 / 0** |
| prompted mIoU | 0.0129 (967 inst) → **0.6373** (953 inst) |
| per-scene after | min 0.469 · med 0.667 · max 0.800 |
| loss | 19.1 → 7.4 |
| LR | full OneCycle ramp → 1.0e-7 |
| checkpoint | `/scratch/gupta.divyam/snap_scannet_scratch/sn_scratch_bn.pth` |

This run is also the **control for the OOM post-mortem** (CLAUDE.md §4e): 15,000
consecutive steps through the same loop, with the same never-deleted `loss` local
that killed run 02, and zero OOM. The lock-in needs a first OOM to latch onto.

Instance definition is upstream's (`instance.npy`, −1 dropped, masked to
`segment != -1`), which **counts `wall` and `floor` as instances** — 953 instances
over 32 scenes, many of them huge planar ones. Not comparable to run 03's number.

`logs/snap_sn_scratch_11570686.*` is a failed launch just before the real one.

    sbatch experiments/01_scannet_scratch/run.sh
