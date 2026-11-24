# 08 — ARM A: ScanNet scaled UP to SemanticKITTI

`scale_in2out` · job 11598039 · 2026-11-03

Indoor coordinates ×**11.885152**, outdoor left at ×1.0, so both domains sit at
SemanticKITTI's mean robust diagonal of **87.31 m**. Grids become indoor
0.237703 / outdoor 0.05.

Scale factor measured over all 1,201 ScanNet train scenes and 1,201
SemanticKITTI train frames by run 07, using the robust (1st–99th percentile)
diagonal.

This is the harder direction: it puts indoor coordinates in a magnitude range
no indoor checkpoint has ever seen. Its twin, run **09**, moves the outdoor
side instead.

Checkpoint: `/scratch/gupta.divyam/snap_scale_in2out/scale_in2out.pth`

### One caveat specific to this arm

Scaling the indoor side leaves the voxel **count** identical (102,400, the
`SphereCrop` cap) but shifts the `grid_coord` span by about 5% — measured
[255, 331, 121] → [273, 316, 125] on val frame 0. `coord × s / (grid × s)` is
only equal to `coord / grid` up to float32 rounding, and a few points landing
in a different bucket changes the pre-crop voxel count, which changes the index
`SphereCrop(mode="random")` draws for its centre, which crops a slightly
different region. The outdoor arm (09) does not show this — its counts and
spans are bit-identical. Minor, but it means arm A is not quite the pure
coordinate-magnitude manipulation that arm B is.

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
