#!/usr/bin/env python
"""Freeze a fixed-size evaluation set for the gradient-conflict runs.

prompted_miou() costs one forward pass per ground-truth instance and runs twice
per arm (before and after training), so the official 312-scene ScanNet val split
and the 285 usable KITTI-360 val frames are both too expensive to evaluate every
run.  Earlier runs capped them with --val-limit, which takes the first N in file
order: cheap, but the subset silently changes whenever the split file changes,
and "the first 32" is a biased sample -- the ScanNet list is scene-id ordered and
the KITTI-360 list is drive ordered, so the first 32 KITTI frames all come from
one drive.

This writes the subsets to disk instead, once, so every arm evaluates the exact
same scans and the files can be diffed and cited.  Selection is an even stride
over the source list, which spreads ScanNet scene ids and KITTI-360 drives
without using a random seed -- rerunning this script on the same inputs
reproduces the same subset byte-for-byte.

KITTI-360 frames with no recovered labels are dropped BEFORE striding: a frame
without a .npz cannot be evaluated at all, and including one would silently
shrink the evaluation set below N.

    python experiments/_lib/make_val_subsets.py --n 32
"""

import argparse
import json
import os

SPLITS = "/scratch/gupta.divyam/SNAP/splits"
KITTI360_ROOT = "/scratch/gupta.divyam/KITTI-360"
SCANNET_ROOT = "/scratch/gupta.divyam/scannet_pointcept/scannet"


def read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def stride(items, n):
    """n items spread evenly over the list, in list order, no duplicates."""
    if n >= len(items):
        return list(items)
    idx = [round(i * (len(items) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
    return [items[i] for i in sorted(set(idx))]


def kitti_key(line):
    """'data_3d_raw/<seq>/velodyne_points/data/<frame>.bin' -> (seq, int frame)."""
    parts = line.split("/")
    return parts[-4], int(os.path.splitext(parts[-1])[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=32,
                   help="scans per domain (default 32)")
    p.add_argument("--splits", default=SPLITS)
    p.add_argument("--scannet-root", default=SCANNET_ROOT)
    p.add_argument("--kitti360-root", default=KITTI360_ROOT)
    args = p.parse_args()

    # ---- indoor ---------------------------------------------------------- #
    src = os.path.join(args.splits, "scannet", "scannetv2_val.txt")
    scenes = read_list(src)
    present = set(os.listdir(os.path.join(args.scannet_root, "val")))
    missing = [s for s in scenes if s not in present]
    if missing:
        raise SystemExit("%d val scene(s) are not under %s/val, e.g. %s"
                         % (len(missing), args.scannet_root, missing[:3]))
    indoor = stride(scenes, args.n)
    out_i = os.path.join(args.splits, "scannet", "scannetv2_val_fixed%d.txt" % args.n)
    with open(out_i, "w") as f:
        f.write("# %d of %d scenes from %s, even stride, frozen evaluation set\n"
                % (len(indoor), len(scenes), os.path.basename(src)))
        f.write("\n".join(indoor) + "\n")
    print("indoor  %4d of %4d -> %s" % (len(indoor), len(scenes), out_i))

    # ---- outdoor --------------------------------------------------------- #
    src = os.path.join(args.splits, "kitti360", "kitti360_val.txt")
    frames = read_list(src)
    rec = os.path.join(args.kitti360_root, "data_3d_recovered")
    usable = [l for l in frames
              if os.path.exists(os.path.join(rec, "%s/%010d.npz" % kitti_key(l)))]
    dropped = len(frames) - len(usable)
    if len(usable) < args.n:
        raise SystemExit("only %d of %d val frames have recovered labels, fewer "
                         "than the requested %d -- run recover_kitti360_splits.sh"
                         % (len(usable), len(frames), args.n))
    outdoor = stride(usable, args.n)
    out_o = os.path.join(args.splits, "kitti360", "kitti360_val_fixed%d.txt" % args.n)
    with open(out_o, "w") as f:
        f.write("# %d of %d recoverable frames (%d of %d listed had no .npz and "
                "were dropped first), even stride, frozen evaluation set\n"
                % (len(outdoor), len(usable), dropped, len(frames)))
        f.write("\n".join(outdoor) + "\n")
    print("outdoor %4d of %4d usable (%d listed, %d unrecoverable) -> %s"
          % (len(outdoor), len(usable), len(frames), dropped, out_o))

    drives = {}
    for l in outdoor:
        seq = kitti_key(l)[0]
        drives[seq] = drives.get(seq, 0) + 1
    print("  drives covered: %s"
          % ", ".join("%s:%d" % (k.split("drive_")[1][:4], v)
                      for k, v in sorted(drives.items())))


if __name__ == "__main__":
    main()
