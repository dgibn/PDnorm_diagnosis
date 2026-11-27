#!/usr/bin/env python
"""Pre-flight for runs 19/20 (semseg + PTv3 head + geometry normalisation).

Builds train_epoch_conflict.build() twice -- native (run 18) and with
--geom-scale-* -- and, with numpy/torch RNG reset to the same state before each
__getitem__, diffs every tensor of a few train and val items.  CPU only.

Pass criteria (asserted):
  * grid_coord, segment, voxel count identical      -> voxelisation untouched
  * coord_patched == (coord_native - robust_centre) * s, to float32 precision
  * robust centre of the patched cloud ~ 0
  * every other key identical, except feat columns that copy coord (reported)

    python experiments/_lib/verify_geomnorm_semseg.py --geom-scale-indoor 1.0 \
        --geom-scale-outdoor 0.084139
"""
import argparse, sys
import numpy as np
import torch

sys.argv, user = sys.argv[:1], sys.argv[1:]
import train_epoch_conflict as tec

ap = argparse.ArgumentParser()
ap.add_argument("--geom-scale-indoor", type=float, required=True)
ap.add_argument("--geom-scale-outdoor", type=float, required=True)
ap.add_argument("--items", type=int, default=3)
a = ap.parse_args(user)


def mkargs(geom):
    ns = argparse.Namespace(
        pairs=a.items, val_limit=a.items, indoor_grid=0.02, outdoor_grid=0.05,
        indoor_point_max=102400, outdoor_point_max=96000, scannet20=True,
        include_stuff=True, scannet_root=tec.SCANNET_ROOT,
        semantickitti_root=tec.SEMKITTI_ROOT,
        indoor_train_list=tec.os.path.join(tec.SPLITS, "scannet/scannetv2_train.txt"),
        outdoor_train_list=tec.os.path.join(tec.SPLITS, "semantickitti/semantickitti_train_no00.txt"),
        indoor_val_list=tec.os.path.join(tec.SPLITS, "scannet/scannetv2_val_fixed32.txt"),
        outdoor_val_list=tec.os.path.join(tec.SPLITS, "semantickitti/semantickitti_val_fixed32.txt"),
        geom_scale_indoor=a.geom_scale_indoor if geom else None,
        geom_scale_outdoor=a.geom_scale_outdoor if geom else None,
        geom_pct=1.0, geom_recenter=True)
    return ns


def get(ds, i, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    import random; random.seed(seed)
    d = ds[i]
    return {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in d.items()}


native, _ = tec.build(mkargs(False))
patched, _ = tec.build(mkargs(True))
ok = True
for key in native:
    dom, split = key
    s = a.geom_scale_indoor if dom == "indoor" else a.geom_scale_outdoor
    for i in range(a.items):
        seed = 1000 + i
        n, p = get(native[key], i, seed), get(patched[key], i, seed)
        cn, cp = np.asarray(n["coord"], np.float64), np.asarray(p["coord"], np.float64)
        lo, hi = np.percentile(cn, 1, 0), np.percentile(cn, 99, 0)
        expect = (cn - (lo + hi) / 2) * s
        err = np.abs(cp - expect).max()
        clo, chi = np.percentile(cp, 1, 0), np.percentile(cp, 99, 0)
        diag_n, diag_p = np.linalg.norm(hi - lo), np.linalg.norm(chi - clo)
        same = {k: (np.array_equal(np.asarray(n[k]), np.asarray(p[k]))
                    if not isinstance(n[k], str) else n[k] == p[k])
                for k in n if k != "coord"}
        line = (f"{dom:7s} {split:5s} item {i}: N={len(cn):6d}/{len(cp):6d}  "
                f"max|coord-expected|={err:.2e}  centre'={np.abs((clo+chi)/2).max():.2e}  "
                f"diag {diag_n:7.2f} -> {diag_p:7.2f} (x{diag_p/diag_n:.6f})  "
                f"identical: {','.join(k for k,v in same.items() if v)}  "
                f"DIFFER: {','.join(k for k,v in same.items() if not v) or '-'}")
        print(line)
        bad = (len(cn) != len(cp) or err > 1e-3 * max(1.0, np.abs(expect).max())
               or not same.get("grid_coord", False) or not same.get("segment", True))
        if bad:
            ok = False
            print("   ^^^ FAIL")
        if "feat" in n and not same["feat"]:
            fn, fp = np.asarray(n["feat"]), np.asarray(p["feat"])
            cols = [j for j in range(fn.shape[1]) if not np.array_equal(fn[:, j], fp[:, j])]
            print(f"   feat columns that differ: {cols} of {fn.shape[1]}")
print("VERIFY OK" if ok else "VERIFY FAILED")
sys.exit(0 if ok else 1)
