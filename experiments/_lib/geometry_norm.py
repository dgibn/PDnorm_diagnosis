#!/usr/bin/env python
"""
geometry_norm.py -- per-cloud recentring + per-domain rescaling of `coord`.

What this is
------------
The transform behind runs 14 and 15 (CLAUDE.md 7's "per-cloud geometry
normalisation", built 2026-11-10).  For every cloud:

    c' = (c - robust_centre(c)) * s_domain

    robust_centre(c) = (percentile(c, 1, axis=0) + percentile(c, 99, axis=0)) / 2

The CENTRE is per cloud, on all three axes -- a centre has to be, there is no
such thing as a domain's centre.  The SCALE is one measured constant per domain
(experiments/07_domain_scaled, the mean 1st-99th-percentile box diagonal:
ScanNet 7.346 m, SemanticKITTI 87.309 m), so relative sizes INSIDE a domain
survive and only the 11.885x BETWEEN-domain gap is closed.

Where it goes in the pipeline, and why that is the whole design
--------------------------------------------------------------
Inserted at the END of transform1 -- index len(t)-2, immediately before
ToTensor.  DefaultDataset_new splits the chain as
transform1 = Compose(transform[:-2]) / transform2 = Compose(transform[-2:])
(datasets/defaults.py:181-182) and runs transform1 -> process_data ->
transform2 (:235-239).  Three consequences, all of them load-bearing:

1. It is AFTER GridSample, so `grid_coord`, the voxel count and which point
   survived each voxel are bit-for-bit what the native run produced.  No grid
   co-scaling is needed or wanted.  Runs 08/09 inserted ScaleCoord BEFORE
   GridSample and had to pass --scale-grid-with-coords to get the same
   invariance; this is the same tensor by a shorter route.
2. It is AFTER SphereCrop, which keeps point_max points nearest a RANDOMLY
   sampled centre and therefore leaves the cloud off-centre.  Recentring
   before the crop would be partly undone by it.  This is the reason the
   recentring could not simply be bolted onto the runs 08/09 construction.
3. It is BEFORE process_data, which is what creates "point" (the prompts), so
   prompts are sampled in the normalised frame and follow automatically.

What the model then sees move
-----------------------------
`coord` only.  It reaches exactly three places, none of which normalises it
(CLAUDE.md 6): InputEncoder.xyz_encoder, a bare nn.Linear(3,10) on raw
coordinates (src/snap.py:36); PositionEmbeddingCoordsSine, xyz * 2*pi into a
fixed wavelength ladder (src/prompt_encoder.py:41); and point.coord, used for
the prompt->point cdist (src/snap.py:225) and compute_loss_weights (:236).
Serialisation, cpe and every sparse op read grid_coord, which does not move.

KNOWN SIDE EFFECT, and it is the recentring's not the rescaling's.
compute_loss_weights normalises distance by max(||prompt||, ||point||) -- norms
from the ORIGIN (src/snap.py:184-188).  A uniform rescale cancels in that ratio,
so the scale half is a null there.  Recentring is not: native SemanticKITTI is
sensor-at-origin with ranges to ~80 m, so most points currently sit near w_max,
and moving the origin to the box centre changes the effective weighting radius.
Bounded (normalised distance <= 2 by the triangle inequality), but real, and it
hits runs 14 and 15 identically.

Draws no randomness -- see ScaleCoord's docstring in train_branch_conflict.py.
A single np.random draw here would desynchronise SphereCrop's crop centre from
the run this is compared against, which is run 11's joint arm.
"""

import numpy as np

from train_branch_conflict import register_transform


@register_transform
class NormalizeGeometry(object):
    """coord -> (coord - robust_centre) * scale, in place, no RNG draws.

    pct is the percentile used for the robust box: 1.0 means the 1st-99th,
    matching experiments/_lib/domain_diagonals.py, which is where the scale
    constants come from.  pct=0.0 would be the literal bounding box.
    """

    def __init__(self, scale=1.0, recenter=True, pct=1.0):
        self.scale = float(scale)
        self.recenter = bool(recenter)
        self.pct = float(pct)

    def __call__(self, data_dict):
        c = data_dict.get("coord")
        if c is None or len(c) == 0:
            return data_dict
        dtype = c.dtype
        c = np.asarray(c, dtype=np.float64)
        if self.recenter:
            lo = np.percentile(c, self.pct, axis=0)
            hi = np.percentile(c, 100.0 - self.pct, axis=0)
            c = c - (lo + hi) / 2.0
        if self.scale != 1.0:
            c = c * self.scale
        data_dict["coord"] = c.astype(dtype, copy=False)
        return data_dict

    def __repr__(self):
        return ("NormalizeGeometry(scale=%g, recenter=%s, pct=%g)"
                % (self.scale, self.recenter, self.pct))


def insert_geometry_norm(transform, scale, patches, recenter=True, pct=1.0,
                         label=""):
    """Append NormalizeGeometry as the LAST step of transform1.

    transform1/transform2 are split at [-2], and upstream always ends a chain
    with ToTensor then Collect, so index len(t)-2 is the last transform1 slot.
    Both are asserted rather than assumed: a chain that ended differently would
    silently put this after ToTensor, where `coord` is a tensor and np
    percentile on it is a different code path, or after Collect, where it would
    never run at all.
    """
    if not recenter and float(scale) == 1.0:
        return
    if len(transform) < 2:
        raise SystemExit("transform too short to carry NormalizeGeometry")
    tail = [transform[-2].get("type"), transform[-1].get("type")]
    if tail != ["ToTensor", "Collect"]:
        raise SystemExit(
            "expected the chain to end ToTensor,Collect so NormalizeGeometry "
            "lands at the end of transform1; found %s" % tail)
    transform.insert(len(transform) - 2,
                     dict(type="NormalizeGeometry", scale=float(scale),
                          recenter=bool(recenter), pct=float(pct)))
    patches.append(
        "NormalizeGeometry(scale=%g, recenter=%s, pct=%g) appended to "
        "transform1 -- after GridSample/SphereCrop, before ToTensor%s"
        % (float(scale), bool(recenter), float(pct),
           (" [%s]" % label) if label else ""))
