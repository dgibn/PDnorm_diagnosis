"""domain_diagonals.py -- the mean bounding-box diagonal of each domain.

Why this exists.  train_conflict_scannet_semantickitti.build_datasets() refuses
the geometry arms outright:

    "geometry_for() derives its coordinate scale from the KITTI-360 / ScanNet
     grid pair.  Nothing here has measured it for SemanticKITTI, so a geometry
     arm would be quoting a number that was never checked against this data."

This measures it.  Not from one probe cloud -- CLAUDE.md 4b/4c scaled by the
diagonal of a *single* example per domain, which is a sample of one -- but as
the average over every scene in the domain's own split.

What is measured, and where.  tbc._set_coord_scale() inserts ScaleCoord
directly before GridSample, which is AFTER the augmentations and BEFORE
SphereCrop.  So the quantity the scale factor should be derived from is the
cloud as loaded, pre-voxelisation and pre-crop.  That is what this reads:
coordinates straight off disk, no transform pipeline, no GPU.

RandomScale(0.9, 1.1) is mean-1.0, so skipping augmentation does not bias the
mean; CenterShift is a translation and does not change an extent at all.

Two diagonals per scene, because they disagree badly on LiDAR:

  full    norm(coord.max(0) - coord.min(0)) -- the literal bounding box.  One
          stray return at 80 m sets it for the whole sweep.
  robust  the same on the 1st-99th percentile box per axis.  For a room these
          are nearly equal; for a KITTI sweep the full box is set by a handful
          of distant points and the robust one describes where the mass is.

Report both, and say which was used for any scale that gets derived.

    python experiments/_lib/domain_diagonals.py --split train
    python experiments/_lib/domain_diagonals.py --split train --limit 200

Writes <out-dir>/domain_diagonals_<split>.json and one figure.
"""

import argparse
import json
import os
import sys

import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8884"
GRID = "#e6e5e1"
BLUE = "#3987e5"
RED = "#e34948"

SCANNET_ROOT = "/scratch/gupta.divyam/scannet_pointcept/scannet"
SEMKITTI_ROOT = "/scratch/gupta.divyam/SemanticKITTI"
SPLITS = "/scratch/gupta.divyam/SNAP/splits"


def read_list(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(line)
    return out


def diagonals(coord):
    """(full, robust) bbox diagonal in metres."""
    lo, hi = coord.min(0), coord.max(0)
    full = float(np.linalg.norm(hi - lo))
    p1 = np.percentile(coord, 1, axis=0)
    p99 = np.percentile(coord, 99, axis=0)
    robust = float(np.linalg.norm(p99 - p1))
    return full, robust


def scannet_coords(root, split, scene):
    return np.load(os.path.join(root, split, scene, "coord.npy")).astype(np.float64)


def semkitti_coords(root, rel):
    raw = np.fromfile(os.path.join(root, rel), dtype=np.float32)
    return raw.reshape(-1, 4)[:, :3].astype(np.float64)


def measure(items, loader, label, limit):
    rows = []
    n = len(items) if not limit else min(limit, len(items))
    for i, it in enumerate(items[:n]):
        try:
            c = loader(it)
        except Exception as exc:                       # noqa: BLE001
            print("  skip %s: %s" % (it, exc))
            continue
        if c.shape[0] == 0:
            continue
        full, robust = diagonals(c)
        rows.append(dict(item=it, n_points=int(c.shape[0]),
                         full=full, robust=robust))
        if (i + 1) % 200 == 0:
            print("  %s %d/%d" % (label, i + 1, n), flush=True)
    return rows


def stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    return dict(n=int(a.size), mean=float(a.mean()), std=float(a.std(ddof=1)),
                median=float(np.median(a)), p5=float(np.percentile(a, 5)),
                p95=float(np.percentile(a, 95)),
                min=float(a.min()), max=float(a.max()))


def figure(out, out_dir, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRID, "font.size": 9})

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    for ax, (dom, colour) in zip(axes, (("indoor", BLUE), ("outdoor", RED))):
        d = out["domains"][dom]
        full = [r["full"] for r in d["scenes"]]
        rob = [r["robust"] for r in d["scenes"]]
        bins = np.linspace(0, max(full) * 1.02, 46)
        ax.hist(full, bins=bins, color=colour, alpha=0.32, label="full bbox")
        ax.hist(rob, bins=bins, color=colour, alpha=0.85, label="1st–99th pct")
        for k, (v, ls, lab) in enumerate(((d["full"]["mean"], "-", "mean full"),
                                          (d["robust"]["mean"], "--", "mean robust"))):
            ax.axvline(v, color=INK_2, lw=1.1, ls=ls)
            ax.text(v, ax.get_ylim()[1] * (0.97 - 0.09 * k),
                    "  %s %.1f m" % (lab, v),
                    fontsize=7, color=INK_2, va="top")
        ax.set_title("%s  ·  %s  ·  n=%d"
                     % (d["name"], dom, d["full"]["n"]),
                     loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("bounding-box diagonal (m)")
        ax.set_ylabel("scenes")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.legend(frameon=False, fontsize=7.5)

    fig.suptitle("Per-scene cloud extent by domain  ·  %s split" % split,
                 x=0.006, ha="left", fontsize=11.5, color=INK)
    fig.text(0.006, 0.925,
             "Measured on coordinates as loaded: before voxelisation and before "
             "SphereCrop, which is where ScaleCoord is inserted.\n"
             "The full box on a LiDAR sweep is set by a few distant returns; "
             "the robust box describes where the points actually are.",
             fontsize=7.4, color=INK_MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    p = os.path.join(out_dir, "domain_diagonals_%s.png" % split)
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("  -> %s" % p)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=0, help="0 = every scene")
    ap.add_argument("--scannet-root", default=SCANNET_ROOT)
    ap.add_argument("--semantickitti-root", default=SEMKITTI_ROOT)
    ap.add_argument("--indoor-list", default=None)
    ap.add_argument("--outdoor-list", default=None)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    suffix = "train" if args.split == "train" else "val_fixed32"
    ilist = args.indoor_list or os.path.join(
        SPLITS, "scannet", "scannetv2_%s.txt" % suffix)
    olist = args.outdoor_list or os.path.join(
        SPLITS, "semantickitti", "semantickitti_%s.txt" % suffix)

    scenes = read_list(ilist)
    frames = read_list(olist)
    print("indoor  %d scenes from %s" % (len(scenes), ilist))
    print("outdoor %d frames from %s" % (len(frames), olist))

    sn_split = "train" if args.split == "train" else "val"
    irows = measure(scenes, lambda s: scannet_coords(args.scannet_root,
                                                     sn_split, s),
                    "indoor", args.limit)
    orows = measure(frames, lambda f: semkitti_coords(args.semantickitti_root, f),
                    "outdoor", args.limit)

    out = dict(
        kind="domain_diagonals", split=args.split,
        note=("Mean bounding-box diagonal per domain, measured on coordinates "
              "as loaded -- before voxelisation and before SphereCrop, which "
              "is where tbc._set_coord_scale inserts ScaleCoord. 'full' is the "
              "literal bbox; 'robust' uses the 1st-99th percentile box, which "
              "on a LiDAR sweep is the honest extent."),
        domains={
            "indoor": dict(name="ScanNet", scenes=irows,
                           full=stats([r["full"] for r in irows]),
                           robust=stats([r["robust"] for r in irows]),
                           points=stats([r["n_points"] for r in irows])),
            "outdoor": dict(name="SemanticKITTI", scenes=orows,
                            full=stats([r["full"] for r in orows]),
                            robust=stats([r["robust"] for r in orows]),
                            points=stats([r["n_points"] for r in orows])),
        })

    for which in ("full", "robust"):
        i = out["domains"]["indoor"][which]["mean"]
        o = out["domains"]["outdoor"][which]["mean"]
        out.setdefault("ratios", {})[which] = dict(
            indoor_mean=i, outdoor_mean=o,
            outdoor_over_indoor=o / i,
            # scale to apply to each domain to land on the other's mean
            scale_outdoor_to_indoor=i / o,
            scale_indoor_to_outdoor=o / i,
            # or both onto the geometric mean of the two
            common=float(np.sqrt(i * o)),
            scale_indoor_to_common=float(np.sqrt(i * o)) / i,
            scale_outdoor_to_common=float(np.sqrt(i * o)) / o,
        )

    os.makedirs(args.out_dir, exist_ok=True)
    p = os.path.join(args.out_dir, "domain_diagonals_%s.json" % args.split)
    with open(p, "w") as fh:
        json.dump(out, fh)
    print("\nresults -> %s" % p)

    print("\n%-10s %-9s %8s %8s %8s %8s %8s" %
          ("domain", "measure", "mean", "median", "std", "p5", "p95"))
    for dom in ("indoor", "outdoor"):
        d = out["domains"][dom]
        for which in ("full", "robust"):
            s = d[which]
            print("%-10s %-9s %8.2f %8.2f %8.2f %8.2f %8.2f"
                  % (d["name"] if which == "full" else "", which,
                     s["mean"], s["median"], s["std"], s["p5"], s["p95"]))
        print("%-10s %-9s %8.0f points median" % ("", "size", d["points"]["median"]))

    print("\nderived scale factors")
    for which in ("full", "robust"):
        r = out["ratios"][which]
        print("  [%s]  outdoor/indoor = %.3f" % (which, r["outdoor_over_indoor"]))
        print("          outdoor -> indoor scale  x%.4f" % r["scale_outdoor_to_indoor"])
        print("          indoor  -> outdoor scale x%.4f" % r["scale_indoor_to_outdoor"])
        print("          both -> common %.2f m:  indoor x%.4f, outdoor x%.4f"
              % (r["common"], r["scale_indoor_to_common"],
                 r["scale_outdoor_to_common"]))

    figure(out, args.out_dir, args.split)


if __name__ == "__main__":
    main()
