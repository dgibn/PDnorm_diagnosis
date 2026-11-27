#!/usr/bin/env python
"""Pre-flight for runs 21/22: scale before GridSample, ONE common voxel grid.

Builds train_epoch_conflict.build() three ways with the same RNG per item:
  A = runs 19/20 mode (scale after GridSample, per-domain grids)
  B = --common-grid mode
and checks, per (domain, split, item):
  * the domain whose scale is 1.0 and whose grid already equals the common grid
    is BIT-IDENTICAL between A and B (it must be: nothing changes for it);
  * in B the robust centre is ~0 and grid_coord * G reproduces coord to within
    one voxel (coord and grid_coord share one frame and one voxel size G);
  * voxel counts and robust diagonals, A vs B, are printed -- the scaled
    domain's voxel count is EXPECTED to change (that is the experiment).
CPU only.
    python verify_commongrid_semseg.py --geom-scale-indoor 1.0 \
        --geom-scale-outdoor 0.084139 --common-grid 0.02
"""
import argparse, sys
import numpy as np

sys.argv, USER_ARGS = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, "/projects/vig/divs/PDnorm_diagnosis/experiments/_lib")
src = open("/projects/vig/divs/PDnorm_diagnosis/experiments/_lib/verify_geomnorm_semseg.py").read()
exec(src.split("ap = argparse.ArgumentParser()")[0])          # imports, tec
exec("def get" + src.split("def get")[1].split("native, _ = tec.build")[0])

ap = argparse.ArgumentParser()
ap.add_argument("--geom-scale-indoor", type=float, required=True)
ap.add_argument("--geom-scale-outdoor", type=float, required=True)
ap.add_argument("--common-grid", type=float, required=True)
ap.add_argument("--items", type=int, default=2)
a = ap.parse_args(USER_ARGS)
exec("def mkargs" + src.split("def mkargs")[1].split("def get")[0])


def args_for(common):
    ns = mkargs(True)
    ns.common_grid = a.common_grid if common else None
    return ns


A, _ = tec.build(args_for(False))
B, _ = tec.build(args_for(True))
ok = True
for key in A:
    dom, split = key
    s = a.geom_scale_indoor if dom == "indoor" else a.geom_scale_outdoor
    native_grid = 0.02 if dom == "indoor" else 0.05
    untouched = (s == 1.0 and abs(native_grid - a.common_grid) < 1e-12)
    for i in range(a.items):
        x, y = get(A[key], i, 1000 + i), get(B[key], i, 1000 + i)
        cx, cy = (np.asarray(d["coord"], np.float64) for d in (x, y))
        dg = lambda c: np.linalg.norm(np.percentile(c, 99, 0) - np.percentile(c, 1, 0))
        cen = np.abs((np.percentile(cy, 1, 0) + np.percentile(cy, 99, 0)) / 2).max()
        gc = np.asarray(y["grid_coord"], np.float64) * a.common_grid
        # grid_coord is relative to the cloud's min corner before recentring:
        # compare offsets, which must be a constant shift within one voxel
        off = cy - gc
        spread = (off.max(0) - off.min(0)).max()
        line = (f"{dom:7s} {split:5s} {i}: voxels A {len(cx):6d}  B {len(cy):6d}  "
                f"diag A {dg(cx):7.2f}  B {dg(cy):7.2f}  centre_B {cen:.1e}  "
                f"coord-vs-grid_coord*G spread {spread:.4f} (G={a.common_grid})")
        if untouched:
            same = all(np.array_equal(np.asarray(x[k]), np.asarray(y[k]))
                       for k in x if not isinstance(x[k], str))
            line += "  untouched domain bit-identical: %s" % same
            ok &= same
        print(line)
        ok &= (cen < 1e-3 and spread <= 2.0 * a.common_grid + 1e-6)
print("VERIFY OK" if ok else "VERIFY FAILED")
sys.exit(0 if ok else 1)
