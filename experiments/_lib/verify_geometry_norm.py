#!/usr/bin/env python
"""
verify_geometry_norm.py -- spy on the LIVE pipeline and prove NormalizeGeometry
does what runs 14/15 claim.

CLAUDE.md 4g: the `transform_patches` block in a result JSON has lied twice
(run 12's outdoor crop, run 09's ScaleCoord that a spy proved never fired),
because tbc recomputes that field from its own builders instead of reporting
the transforms the datasets were actually built with.  So this does not read
any patch list.  It builds the datasets twice -- once native, once patched --
pulls the same val item through both, and compares the tensors.

Four assertions per domain:
  1. voxel count identical          native vs normalised
  2. grid_coord identical           bit-for-bit
  3. robust centre of coord == 0    (all three axes, to tolerance)
  4. robust diagonal of coord == D_target * (native robust diag / native) ...
     i.e. == native_robust_diag * scale, which for the arm where that domain's
     scale is 1.0 means UNCHANGED, and for the other arm means scaled exactly.

Takes the same flags as the run scripts.  No GPU work, but it imports torch and
spconv, so run it on a compute node, not the login node.
"""

import sys

import numpy as np
import torch

import train_branch_conflict as tbc
import train_conflict_scannet_semantickitti as joint
import train_geomnorm_joint as gn


def robust(c, pct=1.0):
    lo = np.percentile(c, pct, axis=0)
    hi = np.percentile(c, 100.0 - pct, axis=0)
    return (lo + hi) / 2.0, float(np.linalg.norm(hi - lo))


def pull(args, idx, seed):
    """(train_sets, val_sets) -> the val sample for each domain, at fixed RNG."""
    out = {}
    tbc.set_seed(seed)
    _, val_sets, _ = joint.build_datasets(args)
    for dom in ("indoor", "outdoor"):
        tbc.set_seed(seed)
        out[dom] = val_sets[dom][idx]
    return out


def main():
    pre = __import__("argparse").ArgumentParser(add_help=False)
    pre.add_argument("--geom-scale-indoor", type=float, required=True)
    pre.add_argument("--geom-scale-outdoor", type=float, required=True)
    pre.add_argument("--geom-pct", type=float, default=1.0)
    pre.add_argument("--probe-seed", type=int, default=1234)
    pre.add_argument("--outdoor-point-max", type=int, default=None)
    pre.add_argument("--item", type=int, default=0)
    mine, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = joint.get_args()

    scales = {"indoor": mine.geom_scale_indoor,
              "outdoor": mine.geom_scale_outdoor}

    print("=" * 72)
    print("NATIVE build")
    print("=" * 72)
    native = pull(args, mine.item, args.seed)

    print("=" * 72)
    print("NORMALISED build  (indoor x%g, outdoor x%g, recentre on 3 axes)"
          % (scales["indoor"], scales["outdoor"]))
    print("=" * 72)
    gn.install(scales["indoor"], scales["outdoor"], True, mine.geom_pct,
               mine.outdoor_point_max, mine.probe_seed)
    normed = pull(args, mine.item, args.seed)

    failures = []
    for dom in ("indoor", "outdoor"):
        a, b = native[dom], normed[dom]
        ca = np.asarray(a["coord"], dtype=np.float64)
        cb = np.asarray(b["coord"], dtype=np.float64)
        ga = np.asarray(a["grid_coord"])
        gb = np.asarray(b["grid_coord"])
        cen_a, dia_a = robust(ca, mine.geom_pct)
        cen_b, dia_b = robust(cb, mine.geom_pct)
        s = scales[dom]

        print("\n--- %s  (val item %d) ---" % (dom, mine.item))
        print("  voxels           native %-8d normalised %-8d"
              % (ca.shape[0], cb.shape[0]))
        print("  grid_coord       %s"
              % ("IDENTICAL" if ga.shape == gb.shape and np.array_equal(ga, gb)
                 else "DIFFERENT"))
        print("  coord min        native %s" % np.round(ca.min(0), 3))
        print("                   normed %s" % np.round(cb.min(0), 3))
        print("  coord max        native %s" % np.round(ca.max(0), 3))
        print("                   normed %s" % np.round(cb.max(0), 3))
        print("  robust centre    native %s" % np.round(cen_a, 4))
        print("                   normed %s" % np.round(cen_b, 6))
        print("  robust diagonal  native %10.4f  normed %10.4f  (x%.6f, "
              "expected x%.6f)" % (dia_a, dia_b, dia_b / dia_a if dia_a else 0, s))
        print("  prompts 'point'  native %s  normed %s"
              % (tuple(np.asarray(a["point"]).shape),
                 tuple(np.asarray(b["point"]).shape)))

        if ca.shape[0] != cb.shape[0]:
            failures.append("%s: voxel count moved" % dom)
        if not (ga.shape == gb.shape and np.array_equal(ga, gb)):
            failures.append("%s: grid_coord moved" % dom)
        if np.max(np.abs(cen_b)) > 1e-3 * max(1.0, dia_b):
            failures.append("%s: robust centre not at origin (%s)"
                            % (dom, cen_b))
        if dia_a > 0 and abs(dia_b / dia_a - s) > 1e-4:
            failures.append("%s: robust diagonal scaled by %.6f, expected %.6f"
                            % (dom, dia_b / dia_a, s))
        # prompts must live in the same frame as coord
        pb = np.asarray(b["point"], dtype=np.float64).reshape(-1, 3)
        if pb.size and (pb.min() < cb.min() - 1e-3 or pb.max() > cb.max() + 1e-3):
            failures.append("%s: prompts outside the normalised coord range"
                            % dom)

    print("\n" + "=" * 72)
    if failures:
        print("FAILED:")
        for f in failures:
            print("  - %s" % f)
        raise SystemExit(1)
    print("ALL CHECKS PASSED: voxelisation and grid_coord are native, coord is "
          "recentred and scaled, prompts followed.")


if __name__ == "__main__":
    main()
