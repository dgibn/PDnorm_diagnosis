#!/usr/bin/env python
"""
train_geomnorm_joint.py -- the joint ScanNet+SemanticKITTI run of
train_conflict_scannet_semantickitti.py, with per-cloud geometry
normalisation applied to `coord` and NOTHING else changed.

Why this run exists
-------------------
PDNorm bought +0.080 indoor prompted mIoU and flipped backbone.enc3's gradient
cosine non-negative (CLAUDE.md 4g, run 12).  The two domains differ 11.885x in
mean robust diagonal (7.346 m vs 87.309 m, run 07), and that gap is what a
single shared BatchNorm has to absorb.  So: normalise the input geometry
instead, keep PLAIN BatchNorm, and see whether the same thing happens.

    run 11 joint arm   plain BN    native geometry      <- THE CONTROL, 0.4781 / 0.7729
    runs 12 / 13       PDNorm      native geometry      0.5583 / 0.7961
    runs 14 / 15       plain BN    normalised geometry  <- this script

Relationship to runs 08 and 09 -- read this before comparing anything
---------------------------------------------------------------------
The scale constants here ARE 08's and 09's: run 15 uses indoor x11.885152,
run 14 uses outdoor x0.084139, verbatim from those run.sh files.  For the
SCALE half the two constructions produce the same tensor (pre-GridSample
scaling with a co-scaled grid, and post-GridSample scaling, both leave
grid_coord identical and move only coord -- CLAUDE.md 4c).  What is new:

  * RECENTRING, on all three axes, which 08/09 did not do at all, computed
    AFTER SphereCrop (see geometry_norm.py's docstring for why that matters);
  * the no-00 SemanticKITTI list and the 96,000 outdoor crop, so these runs
    are comparable to run 11 and are NOT comparable to 08/09, which trained on
    the old 1,201-frame list at 102,400;
  * a fixed per-domain probe seed, so the conflict curve does not carry the
    shuffle_orders noise that run 12's does.

So scale and recentring are deliberately confounded here.  Recentring alone was
measured on the inference side in CLAUDE.md 4b/4c (+0.095 Top-1 on the outdoor
cloud), which is the prior for including it.

How it is wired
---------------
Nothing on disk is edited.  Three module attributes are reassigned, each one
resolved by its caller at call time:

  tbc.indoor_transform   -> inserts NormalizeGeometry with the indoor scale
  tbc.outdoor_transform  -> inserts it with the outdoor scale, and forces the
                            SemanticKITTI-only SphereCrop cap
  tbc.backward_grads     -> seeds the CPU RNG per domain for the probe

Patching the two LEAF builders rather than joint.build_transform_outdoor (which
is what run 11 wrapped) is deliberate: joint.build_transform_outdoor calls
tbc.outdoor_transform, so it picks the patch up anyway, and so does
tbc.transform_patches() -- which means the `transform_patches` block in the
result JSON reports the real chain for once.  CLAUDE.md 4g flagged that field
as untrustworthy because tbc recomputes it from its own builders; patched at
the leaf, those builders ARE the real ones.  Verify it anyway with
verify_transform.py, which spies on the live pipeline.

tbc.backward_grads is called from exactly one place, conflict_probe(:1391-1392),
so seeding it cannot touch a training step.
"""

import argparse
import copy
import sys

import torch

import train_branch_conflict as tbc
import train_conflict_scannet_semantickitti as joint
from geometry_norm import insert_geometry_norm


def install(scale_indoor, scale_outdoor, recenter, pct, outdoor_point_max,
            probe_seed):
    """Reassign the three module attributes.  Returns nothing; idempotent-ish."""

    _orig_indoor = tbc.indoor_transform
    _orig_outdoor = tbc.outdoor_transform
    _orig_backward = tbc.backward_grads

    def indoor_transform(*a, **k):
        t, patches = _orig_indoor(*a, **k)
        insert_geometry_norm(t, scale_indoor, patches, recenter=recenter,
                             pct=pct, label="indoor")
        return t, patches

    def outdoor_transform(*a, **k):
        # point_max is the 4th positional parameter
        # (split, domain, grid_size, point_max, keep_features, coord_scale=1.0)
        if outdoor_point_max is not None:
            if "point_max" in k:
                k["point_max"] = outdoor_point_max
            elif len(a) >= 4:
                a = list(a)
                a[3] = outdoor_point_max
                a = tuple(a)
            else:
                raise SystemExit("outdoor_transform called without point_max; "
                                 "cannot apply --outdoor-point-max")
        t, patches = _orig_outdoor(*a, **k)
        if outdoor_point_max is not None:
            patches.append("SemKITTI SphereCrop point_max forced to %d "
                           "(--outdoor-point-max)" % outdoor_point_max)
        insert_geometry_norm(t, scale_outdoor, patches, recenter=recenter,
                             pct=pct, label="outdoor")
        return t, patches

    seed_for = {tbc.INDOOR_CONDITION: probe_seed,
                joint.OUTDOOR_CONDITION: probe_seed + 1}

    def backward_grads(model, sample, text_features, args, scaler):
        """_orig_backward under a fixed CPU seed chosen by the sample's domain.

        PTv3 re-rolls its serialization on every forward even in eval
        (shuffle_orders, CLAUDE.md 6), so without this the two probe passes see
        different 1024-point attention windows and the cosine carries that
        noise.  The training RNG stream is saved and restored, so this changes
        the measurement and not the run.
        """
        cond = sample.get("condition")
        cond = cond[0] if isinstance(cond, (list, tuple)) and cond else cond
        seed = seed_for.get(cond)
        if seed is None:
            tbc.log("  [probe] WARNING: unseeded pass, condition=%r" % (cond,))
            return _orig_backward(model, sample, text_features, args, scaler)
        state = torch.get_rng_state()
        torch.manual_seed(seed)
        try:
            return _orig_backward(model, sample, text_features, args, scaler)
        finally:
            torch.set_rng_state(state)

    tbc.indoor_transform = indoor_transform
    tbc.outdoor_transform = outdoor_transform
    tbc.backward_grads = backward_grads


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--geom-scale-indoor", type=float, required=True,
                     help="multiply ScanNet coord by this after recentring "
                          "(1.0 for the all-at-indoor-scale arm)")
    pre.add_argument("--geom-scale-outdoor", type=float, required=True,
                     help="multiply SemanticKITTI coord by this after "
                          "recentring (1.0 for the all-at-outdoor-scale arm)")
    pre.add_argument("--geom-pct", type=float, default=1.0,
                     help="percentile for the robust box, matching "
                          "domain_diagonals.py (default 1.0 -> 1st-99th)")
    pre.add_argument("--geom-no-recenter", dest="recenter",
                     action="store_false", default=True,
                     help="scale only, leave the origin where the pipeline "
                          "put it (this makes the arm a re-run of 08/09)")
    pre.add_argument("--probe-seed", type=int, default=1234,
                     help="indoor probe seed; outdoor gets +1.  Run 11's "
                          "values, so the curves are comparable.")
    pre.add_argument("--outdoor-point-max", type=int, default=None,
                     help="SphereCrop cap for SemanticKITTI only; ScanNet "
                          "keeps --point-max.  Run 11 used 96000.")
    mine, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    install(mine.geom_scale_indoor, mine.geom_scale_outdoor, mine.recenter,
            mine.geom_pct, mine.outdoor_point_max, mine.probe_seed)

    tbc.log("=" * 70)
    tbc.log("GEOMETRY NORMALISED: coord' = (coord - robust_centre) * s")
    tbc.log("  recentre: %s, all three axes, per cloud, %gth-%gth percentile box"
            % (mine.recenter, mine.geom_pct, 100.0 - mine.geom_pct))
    tbc.log("  scale:    indoor x%.6f   outdoor x%.6f   (per domain, measured "
            "in run 07)" % (mine.geom_scale_indoor, mine.geom_scale_outdoor))
    tbc.log("  inserted at the end of transform1: grid_coord, voxel count and "
            "the crop are native; only coord moves")
    if mine.outdoor_point_max is not None:
        tbc.log("  SemKITTI SphereCrop cap: %d" % mine.outdoor_point_max)
    tbc.log("  probe seed: indoor %d / outdoor %d (shuffle_orders pinned)"
            % (mine.probe_seed, mine.probe_seed + 1))
    tbc.log("=" * 70)

    joint.main()


if __name__ == "__main__":
    main()
