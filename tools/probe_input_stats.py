#!/usr/bin/env python
"""What the model actually receives, per (cloud x branch x condition).

The geometry sweep in mIOUS.ipynb scales a cloud and then voxelises it at the
BRANCH's grid. That composition is easy to get wrong in a way no mIoU number
explains on its own -- a configuration can score 0 because the checkpoint is
out of its depth, or because voxelisation already destroyed the scene and the
ground truth before any weight was touched. This script separates the two by
reporting the input tensor itself, with no model and no GPU involved.

It replays exactly the preprocessing in mIOUS.ipynb's run_segment_everything:
the same DemoDatset(domain=branch, grid_size=...), the same widening of
GridSample/Collect to carry "instance", the same constant backfill for fields
the branch's Collect list does not keep, and the same SEED.

The number to look at first is grid/spacing -- the branch's voxel edge over the
median nearest-neighbour distance of the cloud being fed in. Every domain's own
probe through its own pipeline sits near 1-1.6: the grid is about one point
apart, so voxelisation thins without destroying. Far below 1 means the grid
resolves nothing and the point count barely drops; far above 1 means whole
objects collapse into single voxels and the GT goes with them.

    python tools/probe_input_stats.py                 # all 54, geometry + features
    python tools/probe_input_stats.py --cloud Outdoor # one cloud
    python tools/probe_input_stats.py --out FILE      # also write the report

Run it with the env that has spconv/torch, e.g.
    PYTHONPATH=/projects/vig/divs/PDnorm_diagnosis /projects/vig/divs/envs/UFM/bin/python \
        tools/probe_input_stats.py
"""

import argparse
import glob
import math
import os
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

from datasets.demo import DemoDatset
from datasets.transforms import GridSample, Collect

# ---------------------------------------------------------------------------
# the notebook's configuration, mirrored (see mIOUS.ipynb cell 2)
# ---------------------------------------------------------------------------
DOMAINS = ("Aerial", "Indoor", "Outdoor")
BRANCHES = ("Indoor", "Outdoor", "Aerial")
CONDITIONS = ("native", "centred", "scaled")
NATIVE_GRID = {"Aerial": 0.33, "Indoor": 0.02, "Outdoor": 0.05}
PROMPT_VOXEL = {"Aerial": 20.0, "Indoor": 10.0, "Outdoor": 20.0}
IGNORE_INSTANCE_IDS = (-1, -100)
MIN_GT_POINTS = 100
SEED = 0
PROBE_CACHE_DIR = "data_cache/probes"
CACHE_TAG = {"Aerial": "example_1", "Indoor": "scene0046", "Outdoor": "0000002337"}


def load_probes():
    """The three probe clouds, straight out of the notebook's own cache."""
    raw = {}
    for d in DOMAINS:
        hits = [f for f in sorted(glob.glob(os.path.join(PROBE_CACHE_DIR, "*.npz")))
                if CACHE_TAG[d] in os.path.basename(f)]
        if not hits:
            raise SystemExit(f"no cached probe for {d} in {PROBE_CACHE_DIR}/ "
                             f"-- run mIOUS.ipynb cell 5 once to populate it")
        z = np.load(hits[0], allow_pickle=True)
        r = {"coord": z["raw_coord"].astype(np.float64)}
        for src, dst in (("raw_color", "color"), ("raw_normal", "normal"),
                         ("raw_intensity", "intensity")):
            if src in z.files:
                r[dst] = z[src].astype(np.float64)
        raw[d] = (r, z["gt"].astype(np.int64), str(z["probe_id"]))
    return raw


def rescaled(raw, s):
    """mIOUS.ipynb's rescaled(): recentre on the bbox centre, then scale."""
    c = raw["coord"]
    return dict(raw, coord=(c - 0.5 * (c.max(0) + c.min(0))) * s)


def median_nn(coord, n_sample=5000, seed=0):
    """Median nearest-neighbour distance -- the cloud's own sampling scale."""
    c = np.asarray(coord, dtype=np.float64)
    if len(c) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    sub = c[rng.choice(len(c), min(n_sample, len(c)), replace=False)]
    return float(np.median(cKDTree(c).query(sub, k=2)[0][:, 1]))


def preprocess(raw, gt, branch, grid):
    """Exactly run_segment_everything's preprocessing, minus the model."""
    ds = DemoDatset(domain=branch, grid_size=grid)
    for t in ds.transform1.transforms:
        if isinstance(t, (GridSample, Collect)) and "instance" not in tuple(t.keys):
            t.keys = tuple(t.keys) + ("instance",)

    coord = raw["coord"].astype(np.float32)
    color = raw["color"].astype(np.float32) if "color" in raw else np.ones_like(coord)
    normal = raw["normal"].astype(np.float32) if "normal" in raw else np.zeros_like(coord)
    stren = (raw["intensity"].astype(np.float32) if "intensity" in raw
             else np.zeros((len(coord), 1), np.float32))
    inst = gt if gt is not None else np.full(len(coord), -1, np.int64)

    np.random.seed(SEED)
    return ds.transform1(dict(coord=coord, color=color, normal=normal,
                              strength=stren, instance=inst))


def np_of(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def surviving_gt(gt_vec):
    """GT instances left after the ignore list and MIN_GT_POINTS, as the sweep counts them."""
    ids = np.unique(gt_vec[~np.isin(gt_vec, IGNORE_INSTANCE_IDS)])
    if ids.size == 0:
        return 0, 0
    sizes = np.array([(gt_vec == i).sum() for i in ids])
    keep = sizes >= MIN_GT_POINTS
    return int(keep.sum()), int(sizes[keep].max()) if keep.any() else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloud", choices=DOMAINS, help="restrict to one cloud")
    ap.add_argument("--branch", choices=BRANCHES, help="restrict to one branch")
    ap.add_argument("--out", help="also write the report to this file")
    args = ap.parse_args()

    raw_all = load_probes()
    diag = {d: float(np.linalg.norm(raw_all[d][0]["coord"].max(0)
                                    - raw_all[d][0]["coord"].min(0))) for d in DOMAINS}
    clouds = [args.cloud] if args.cloud else list(DOMAINS)
    branches = [args.branch] if args.branch else list(BRANCHES)

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out("probe clouds as loaded (before any transform)")
    out(f"  {'cloud':<9}{'N':>10}{'bbox diag':>11}{'median NN':>11}   fields")
    for d in DOMAINS:
        r = raw_all[d][0]
        fields = [k for k in ("color", "normal", "intensity") if k in r]
        out(f"  {d:<9}{len(r['coord']):>10,}{diag[d]:>11.2f}{median_nn(r['coord']):>11.4f}"
            f"   {','.join(fields)}")

    rows = []
    for cloud in clouds:
        raw, gt, _ = raw_all[cloud]
        for branch in branches:
            grid = NATIVE_GRID[branch]
            for cond in CONDITIONS:
                s = diag[branch] / diag[cloud] if cond == "scaled" else 1.0
                probe = raw if cond == "native" else rescaled(raw, s)

                spacing_in = median_nn(probe["coord"])
                data = preprocess(probe, gt, branch, grid)
                gt_vec = np_of(data["instance"])
                c = np_of(data["coord"]).astype(np.float64)
                gc = np_of(data["grid_coord"]).astype(np.int64)
                n_gt, biggest = surviving_gt(gt_vec)

                ext = c.max(0) - c.min(0)
                span = int(max(gc.max(0) - gc.min(0)) + 1)
                rows.append(dict(
                    cloud=cloud, branch=branch, cond=cond, scale=s, grid=grid,
                    n_in=len(probe["coord"]), n_vox=len(c),
                    ratio=grid / spacing_in if spacing_in > 0 else float("nan"),
                    ext=ext, diag=float(np.linalg.norm(ext)),
                    off=float(np.linalg.norm(0.5 * (c.max(0) + c.min(0)))),
                    span=span, depth=int(math.ceil(math.log2(max(span, 2)))),
                    n_gt=n_gt, biggest=biggest,
                    keys=sorted(k for k in data.keys()
                                if k in ("color", "normal", "strength")),
                    const={k: (float(np_of(data[k]).std()) < 1e-9,
                               float(np_of(data[k]).reshape(-1)[0]))
                           for k in ("color", "normal", "strength") if k in data.keys()},
                    prompt=PROMPT_VOXEL[branch],
                ))

    native = {(r["cloud"], r["cond"]): r for r in rows if r["cloud"] == r["branch"]}

    out()
    out("=" * 122)
    out("GEOMETRY -- what the xyz encoder, the sine embedding and the serialization see")
    out("=" * 122)
    out(f"  {'cloud':<8}{'branch':<8}{'cond':<8}{'scale':>9}{'grid':>7}{'grid/spacing':>13}"
        f"{'N in':>10}{'N vox':>9}{'keep':>7}{'diag':>9}{'|offset|':>10}{'depth':>6}{'gt':>5}")
    out("  " + "-" * 118)
    for r in rows:
        star = " *" if r["cloud"] == r["branch"] and r["cond"] == "native" else "  "
        out(f"  {r['cloud']:<8}{r['branch']:<8}{r['cond']:<8}{r['scale']:>9.4f}"
            f"{r['grid']:>7.3f}{r['ratio']:>13.2f}{r['n_in']:>10,}{r['n_vox']:>9,}"
            f"{100 * r['n_vox'] / r['n_in']:>6.1f}%{r['diag']:>9.2f}{r['off']:>10.2f}"
            f"{r['depth']:>6}{r['n_gt']:>5}{star}")
    out("  * the in-distribution reference: that domain's own probe, own pipeline, own grid")
    out()
    out("  grid/spacing  branch voxel edge / median NN distance of the cloud going in.")
    out("                The starred rows are what training looked like. << 1 means the")
    out("                grid resolves nothing; >> 1 means objects collapse into voxels")
    out("                and the GT dies with them -- check the gt column when it does.")
    out("  |offset|      distance of the voxelised bbox centre from the origin. Nonzero")
    out("                only where the branch pipeline has no CenterShift (Outdoor).")
    out("  depth         bits needed for the serialization code; PTv3 asserts <= 16.")

    out()
    out("=" * 122)
    out("FEATURES -- which input channels are real and which the pipeline invented")
    out("=" * 122)
    out("  A branch keeps only the fields in ITS Collect list; anything the cloud had but")
    out("  the branch does not collect is dropped, and anything the branch wants but the")
    out("  cloud lacks is backfilled with a constant (color=1s -> -0.992 after")
    out("  NormalizeColor, normal/strength=0s). A constant channel carries no information,")
    out("  so those dimensions of the 40-channel input are dead before any learning.")
    out()
    out(f"  {'cloud':<8}{'branch':<8}{'collected':<28}{'constant (dead) channels':<40}")
    out("  " + "-" * 118)
    seen = set()
    for r in rows:
        if (r["cloud"], r["branch"]) in seen:
            continue
        seen.add((r["cloud"], r["branch"]))
        dead = [f"{k}={v:.3f}" for k, (is_const, v) in r["const"].items() if is_const]
        had = [k for k in ("color", "normal", "intensity")
               if k in raw_all[r["cloud"]][0]]
        lost = [k for k in had
                if (k if k != "intensity" else "strength") not in r["keys"]]
        note = ", ".join(dead) if dead else "none -- every channel carries data"
        out(f"  {r['cloud']:<8}{r['branch']:<8}{','.join(r['keys']):<28}{note:<40}"
            + (f"  LOST {lost}" if lost else ""))

    out()
    out("=" * 122)
    out("DISTANCE FROM THE IN-DISTRIBUTION REFERENCE")
    out("=" * 122)
    out("  Each row against that cloud's own native configuration: how far the scaling")
    out("  moved the input away from what the sweep's native condition fed in.")
    out(f"  {'cloud':<8}{'branch':<8}{'cond':<8}{'vox vs native':>15}{'gt vs native':>14}"
        f"{'grid/spacing':>14}")
    out("  " + "-" * 118)
    for r in rows:
        ref = native.get((r["cloud"], "native"))
        if ref is None:
            continue
        out(f"  {r['cloud']:<8}{r['branch']:<8}{r['cond']:<8}"
            f"{r['n_vox'] / ref['n_vox']:>14.2f}x{r['n_gt']:>9} / {ref['n_gt']:<3}"
            f"{r['ratio']:>14.2f}")

    if args.out:
        with open(args.out, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
