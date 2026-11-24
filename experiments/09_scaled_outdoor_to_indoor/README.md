# 09 — ARM B: SemanticKITTI scaled DOWN to ScanNet

`scale_out2in` · job 11598043 · 2026-11-03

Outdoor coordinates ×**0.084139**, indoor left at ×1.0, so both domains sit at
ScanNet's mean robust diagonal of **7.35 m**. Grids become indoor 0.02 /
outdoor 0.00420695.

Scale factor measured over all 1,201 ScanNet train scenes and 1,201
SemanticKITTI train frames by run 07, using the robust (1st–99th percentile)
diagonal.

This is the cleaner of the two directions: ScanNet is left exactly as runs 01
and 04 saw it, so anything that moves is attributable to the outdoor side
alone. Its twin, run **08**, moves the indoor side instead.

Checkpoint: `/scratch/gupta.divyam/snap_scale_out2in/scale_out2in.pth`

### Verified clean

On val frame 0 with augmentation off, scaling changed **nothing** but the
coordinate magnitude: voxels 93,272 → 93,272, `grid_coord` span
[3154, 3086, 509] → [3154, 3086, 509], coordinate extent 158.655 m → 13.349 m
(= 158.655 × 0.084139 exactly). This arm is the pure manipulation.

## Protocol

Identical to run 04 in every respect except the geometry: 15,000 steps,
`--no-pdnorm`, batch 1, lr 1e-4 OneCycle 3% warmup, seed 42, same train and
frozen val32 lists, alternating indoor/outdoor. So 04 is the control and the
only variable is coordinate magnitude.

**The grid is co-scaled with the coordinates** (`--scale-grid-with-coords`).
`GridSample` buckets on `coord / grid_size`, so multiplying both leaves the
bucketing unchanged: `grid_coord` identical, `feat` identical, and `coord` —
what reaches `input_encoder.xyz_encoder` (a bare `nn.Linear(3,10)`) and
`PositionEmbeddingCoordsSine` (`xyz * 2π` against a fixed wavelength ladder) —
is the only thing that moves. That is the CLAUDE.md §4c manipulation. Scaling
coordinates alone would also move the voxelisation and reintroduce the §4b
confound.

Verified empirically before launch, on the same val frame with augmentation
off: voxel count and `grid_coord` span unchanged, coordinate extent scaled by
exactly the intended factor.

## The bug this experiment surfaced

The first smoke run of arm B OOM'd on **every odd step** — 20 of 40 — while
even steps sailed through. Odd steps are the outdoor stream, so the full run
would have silently trained on ScanNet alone and reported itself as joint.

Cause: `build_transform_outdoor()` in `train_conflict_scannet_semantickitti.py`
accepted the (already co-scaled) grid but **never forwarded `coord_scale`**,
which defaulted to 1.0. Native coordinates were therefore divided by a scaled
grid: `grid_coord` span went 3,154 → 20,994, `SphereCrop`'s 102,400 cap bit on
a fraction of the sweep, and each outdoor step asked for ~5.3 GiB.

It was invisible from the result JSON, which is the part worth remembering:
`tbc.transform_patches()` recomputes the transforms independently **with** the
scale, so the provenance record said `ScaleCoord(0.084139) inserted` on a run
where `ScaleCoord` was never once invoked. A spy on `ScaleCoord.__call__`
proved it fired 0 times. The indoor path was always correct, because
`build_datasets` passes `coord_scale=scales["indoor"]` to
`tbc.indoor_transform` directly.

Fixed 2026-11-03; re-smoked arm B at 0 OOM in 40 steps.
