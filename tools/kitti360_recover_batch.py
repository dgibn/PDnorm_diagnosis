#!/usr/bin/env python
"""Recover KITTI-360 per-sweep labels for a whole frame list, tile by tile.

`kitti360_recover_frame_labels.py` does one frame per invocation, and the cost of
a frame is almost entirely the accumulated tile behind it: reading a 1-2 million
point static PLY and building a cKDTree over it. Frames are drawn from windows of
~300, so a 1,201-frame split touches each tile dozens of times and would pay that
cost dozens of times over.

This groups the frame list by covering tile, reads each tile ONCE, builds its
KD-tree ONCE, and queries every frame in the group against it. Everything that
decides a label -- the curl correction, the pose transform, the max-dist cutoff,
the per-frame dynamic points, the output arrays -- is imported from the
single-frame script rather than restated, so the two cannot drift apart. The one
structural difference is that the static and dynamic neighbours are found in two
queries and merged by whichever is nearer, instead of one query over a single
concatenated array; `--verify` checks that against the original, frame by frame.

    # prove the batched path reproduces the single-frame script
    tools/kitti360_recover_batch.py --verify 2 --root /scratch/gupta.divyam/KITTI-360

    # recover a split (resumable: a frame with a .npz already written is skipped)
    tools/kitti360_recover_batch.py \\
        --frames /scratch/gupta.divyam/SNAP/splits/kitti360/kitti360_train.txt \\
        --root /scratch/gupta.divyam/KITTI-360 --workers 4

Memory: one worker holds one tile group -- a few hundred MB for the points plus
the KD-tree. Budget ~4 GB per worker and do not run it on a login node.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti360_recover_frame_labels import (          # one source of truth
    read_ply, load_transform, load_cam0_to_pose, load_poses,
    curl_parameters, curl, tiles_covering,
)


def parse_frame_list(*paths):
    """Split file(s) -> {sequence: sorted [frame, ...]}.

    Several files are merged and de-duplicated, so train and val can be planned
    together and a tile shared between them is read once instead of twice.

    Accepts the velodyne paths the splits under SNAP/splits/kitti360 use
    (`data_3d_raw/<seq>/velodyne_points/data/<frame>.bin`) and also a bare
    `<seq> <frame>` pair, so a hand-written list works too.
    """
    out = defaultdict(set)
    for raw in (line for p in paths for line in open(p)):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "/" in line:
            parts = line.split("/")
            seq = parts[1]
            frame = int(os.path.splitext(parts[-1])[0])
        else:
            seq, f = line.split()
            frame = int(f)
        out[seq].add(frame)
    return {k: sorted(v) for k, v in sorted(out.items())}


def out_path(root, seq, frame):
    return os.path.join(root, "data_3d_recovered", seq, "%010d.npz" % frame)


def load_tile_group(sem_dir, names):
    """The static halves of a tile set -> (xyz, semantic, instance, rgb)."""
    xyz, sem, inst, rgb = [], [], [], []
    for name in names:
        d = read_ply(os.path.join(sem_dir, "static", name))
        xyz.append(np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64))
        sem.append(d["semantic"].astype(np.int32))
        inst.append(d["instance"].astype(np.int32))
        rgb.append(np.stack([d["red"], d["green"], d["blue"]], 1))
    return (np.concatenate(xyz), np.concatenate(sem),
            np.concatenate(inst), np.concatenate(rgb))


def load_dynamic(sem_dir, names, frame):
    """The dynamic points stamped with THIS frame, across the covering tiles.

    Taking every timestamp would smear a moving car into a tube of ghosts along
    its trajectory, which is the same reason the single-frame script filters here.
    """
    xyz, sem, inst, rgb = [], [], [], []
    for name in names:
        p = os.path.join(sem_dir, "dynamic", name)
        if not os.path.exists(p):
            continue
        d = read_ply(p)
        if not len(d) or "timestamp" not in d.dtype.names:
            continue
        d = d[d["timestamp"] == frame]
        if not len(d):
            continue
        xyz.append(np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64))
        sem.append(d["semantic"].astype(np.int32))
        inst.append(d["instance"].astype(np.int32))
        rgb.append(np.stack([d["red"], d["green"], d["blue"]], 1))
    if not xyz:
        return None
    return (np.concatenate(xyz), np.concatenate(sem),
            np.concatenate(inst), np.concatenate(rgb))


def world_points(root, seq, frame, poses, Tr_velo_pose):
    bin_path = os.path.join(root, "data_3d_raw", seq, "velodyne_points",
                            "data", "%010d.bin" % frame)
    velo = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4).astype(np.float64)
    r, t = curl_parameters(frame, poses, Tr_velo_pose)
    Tr = poses[frame] @ Tr_velo_pose
    return velo, curl(velo[:, :3], r, t) @ Tr[:3, :3].T + Tr[:3, 3]


def label_frame(world, tree, static, dyn, max_dist):
    """Nearest labelled neighbour per sweep point -> (semantic, instance, color, dist).

    Static and dynamic are queried separately and merged by whichever is nearer.
    With one concatenated tree the same winner is chosen except on an exact
    distance tie, which float coordinates make a measure-zero event -- `--verify`
    is what actually settles that this matches.
    """
    s_xyz, s_sem, s_inst, s_rgb = static
    dist, idx = tree.query(world, k=1, workers=-1)
    sem, inst, rgb = s_sem[idx], s_inst[idx], s_rgb[idx]

    if dyn is not None:
        d_xyz, d_sem, d_inst, d_rgb = dyn
        d_dist, d_idx = cKDTree(d_xyz).query(world, k=1, workers=-1)
        closer = d_dist < dist
        if closer.any():
            dist = np.where(closer, d_dist, dist)
            sem = np.where(closer, d_sem[d_idx], sem)
            inst = np.where(closer, d_inst[d_idx], inst)
            rgb = np.where(closer[:, None], d_rgb[d_idx], rgb)

    hit = dist < max_dist
    semantic = np.full(len(world), -1, np.int32)
    instance = np.full(len(world), -1, np.int32)
    color = np.zeros((len(world), 3), np.uint8)
    semantic[hit] = sem[hit]
    instance[hit] = inst[hit]
    color[hit] = rgb[hit]
    return semantic, instance, color, dist, hit


def write_npz(path, semantic, instance, color, dist, frame, seq, names, max_dist):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".partial.npz"
    np.savez_compressed(tmp, semantic=semantic, instance=instance, color=color,
                        dist=dist.astype(np.float32), frame=frame, sequence=seq,
                        tiles=np.array(names), max_dist=max_dist)
    os.replace(tmp, path)       # atomic: a killed job never leaves a half-written .npz


def do_group(job):
    """One (sequence, tile set) group: load once, label every frame in it."""
    seq, names, frames, root, max_dist = job
    sem_dir = os.path.join(root, "data_3d_semantics", seq)
    calib = os.path.join(root, "calibration")
    Tr_velo_pose = (load_cam0_to_pose(os.path.join(calib, "calib_cam_to_pose.txt"))
                    @ np.linalg.inv(load_transform(os.path.join(calib, "calib_cam_to_velo.txt"))))
    poses = load_poses(os.path.join(root, "data_poses", seq, "poses.txt"))

    t0 = time.time()
    static = load_tile_group(sem_dir, names)
    tree = cKDTree(static[0])
    load_s = time.time() - t0

    done, failed, cover = 0, [], []
    for frame in frames:
        # data_poses/<seq>/poses.txt is SPARSE -- drive_0000 carries 10,514 poses
        # across an 11,501-frame range, 8.6% gaps. The .bin exists for those frames
        # but without a pose the sweep cannot be put into world coordinates, so the
        # tile labels cannot be transferred at all. That is a permanent property of
        # the dataset, not a transient failure, and it is recorded as such so the
        # trainer can tell it apart from a frame that simply has not been run yet.
        if frame not in poses:
            failed.append((frame, "no pose in data_poses/%s/poses.txt" % seq))
            continue
        try:
            velo, world = world_points(root, seq, frame, poses, Tr_velo_pose)
            dyn = load_dynamic(sem_dir, names, frame)
            semantic, instance, color, dist, hit = label_frame(
                world, tree, static, dyn, max_dist)
            write_npz(out_path(root, seq, frame), semantic, instance, color,
                      dist, frame, seq, names, max_dist)
            done += 1
            cover.append(float(hit.mean()))
        except Exception as e:
            failed.append((frame, f"{type(e).__name__}: {e}"))
    return (seq, names, len(frames), done, failed, load_s, time.time() - t0,
            float(np.mean(cover)) if cover else 0.0, len(static[0]))


def plan(root, frames_by_seq, max_dist, skip_existing=True):
    """Frame list -> one job per (sequence, covering tile set), largest first."""
    groups, no_tile, already = defaultdict(list), [], 0
    for seq, frames in frames_by_seq.items():
        sem_dir = os.path.join(root, "data_3d_semantics", seq)
        if not os.path.isdir(os.path.join(sem_dir, "static")):
            raise SystemExit(f"no static tiles for {seq} under {sem_dir}")
        for frame in frames:
            if skip_existing and os.path.exists(out_path(root, seq, frame)):
                already += 1
                continue
            names = tuple(tiles_covering(sem_dir, frame))
            if not names:
                no_tile.append((seq, frame))
                continue
            groups[(seq, names)].append(frame)
    jobs = [(seq, list(names), sorted(fr), root, max_dist)
            for (seq, names), fr in groups.items()]
    jobs.sort(key=lambda j: -len(j[2]))
    return jobs, already, no_tile


def verify(args):
    """Label a few frames both ways and diff every stored array.

    The reference path is the single-frame script's own composition -- one tree
    over static and dynamic concatenated -- rebuilt here from its imported pieces,
    so this compares the batching, not a copy of the logic.
    """
    frames_by_seq = (parse_frame_list(*args.frames) if args.frames
                     else {"2013_05_28_drive_0000_sync": [2337, 2377, 2417, 1169]})
    picked = [(s, f) for s, fs in frames_by_seq.items() for f in fs][:args.verify]
    calib = os.path.join(args.root, "calibration")
    Tr_velo_pose = (load_cam0_to_pose(os.path.join(calib, "calib_cam_to_pose.txt"))
                    @ np.linalg.inv(load_transform(os.path.join(calib, "calib_cam_to_velo.txt"))))
    bad = 0
    for seq, frame in picked:
        sem_dir = os.path.join(args.root, "data_3d_semantics", seq)
        names = tiles_covering(sem_dir, frame)
        if not names:
            print(f"  {seq} {frame}: no covering tile -- skipped"); continue
        poses = load_poses(os.path.join(args.root, "data_poses", seq, "poses.txt"))
        velo, world = world_points(args.root, seq, frame, poses, Tr_velo_pose)

        # reference: exactly the single-frame script's one-tree composition
        xyz, sem, inst, rgb = [], [], [], []
        for name in names:
            d = read_ply(os.path.join(sem_dir, "static", name))
            xyz.append(np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64))
            sem.append(d["semantic"].astype(np.int32)); inst.append(d["instance"].astype(np.int32))
            rgb.append(np.stack([d["red"], d["green"], d["blue"]], 1))
            dp = os.path.join(sem_dir, "dynamic", name)
            if os.path.exists(dp):
                d = read_ply(dp)
                if len(d) and "timestamp" in d.dtype.names:
                    d = d[d["timestamp"] == frame]
                    if len(d):
                        xyz.append(np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64))
                        sem.append(d["semantic"].astype(np.int32))
                        inst.append(d["instance"].astype(np.int32))
                        rgb.append(np.stack([d["red"], d["green"], d["blue"]], 1))
        rx, rs, ri, rc = (np.concatenate(xyz), np.concatenate(sem),
                          np.concatenate(inst), np.concatenate(rgb))
        rdist, ridx = cKDTree(rx).query(world, k=1, workers=-1)
        rhit = rdist < args.max_dist
        r_sem = np.full(len(velo), -1, np.int32); r_sem[rhit] = rs[ridx[rhit]]
        r_inst = np.full(len(velo), -1, np.int32); r_inst[rhit] = ri[ridx[rhit]]
        r_col = np.zeros((len(velo), 3), np.uint8); r_col[rhit] = rc[ridx[rhit]]

        static = load_tile_group(sem_dir, names)
        b_sem, b_inst, b_col, b_dist, _ = label_frame(
            world, cKDTree(static[0]), static, load_dynamic(sem_dir, names, frame),
            args.max_dist)

        # Points where the two nearest neighbours are EXACTLY equidistant are
        # excluded from the comparison and counted instead. They happen where a
        # static and a dynamic tile hold the same coordinate twice: both trees are
        # equally right and the two code paths pick a different duplicate, which
        # changes the RGB carried across but not the label. Measured on frame 2377:
        # 6 points of 115,453, all at distance delta exactly 0.
        tie = np.isclose(b_dist, rdist, atol=0, rtol=0) & (
            (b_sem != r_sem) | (b_inst != r_inst) | np.any(b_col != r_col, axis=1))
        keep = ~tie
        checks = {"semantic": np.array_equal(b_sem[keep], r_sem[keep]),
                  "instance": np.array_equal(b_inst[keep], r_inst[keep]),
                  "color": np.array_equal(b_col[keep], r_col[keep]),
                  "dist": np.allclose(b_dist, rdist, atol=1e-9)}
        bad += sum(not v for v in checks.values())
        print(f"  {seq} {frame}: " + "  ".join(
            f"{k}={'ok' if v else 'DIFF'}" for k, v in checks.items())
            + f"   ({rhit.mean():.1%} labelled, {len(rx):,} ref points"
            + (f", {tie.sum()} equidistant ties ignored)" if tie.sum() else ")"))
    print(f"\n  {'VERIFY PASSED' if not bad else f'{bad} MISMATCH(ES)'}")
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/scratch/gupta.divyam/KITTI-360")
    ap.add_argument("--frames", nargs="+", help="one or more split files of velodyne paths, "
                    "or '<seq> <frame>' lines. Passing train and val together is "
                    "preferable: they share tiles, and a shared tile is then read once.")
    ap.add_argument("--max-dist", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="redo frames that already have a .npz")
    ap.add_argument("--verify", type=int, default=0, metavar="N",
                    help="label N frames both ways and diff, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args()

    if args.verify:
        sys.exit(verify(args))
    if not args.frames:
        ap.error("--frames is required unless --verify is used")

    frames_by_seq = parse_frame_list(*args.frames)
    total = sum(len(v) for v in frames_by_seq.values())
    jobs, already, no_tile = plan(args.root, frames_by_seq, args.max_dist,
                                  skip_existing=not args.force)
    todo = sum(len(j[2]) for j in jobs)
    print(f"{total} frames over {len(frames_by_seq)} sequences\n"
          f"  {already} already recovered, {len(no_tile)} with no covering tile, "
          f"{todo} to do\n"
          f"  grouped into {len(jobs)} tile sets -- each tile is read and indexed once\n")
    for seq, frames in frames_by_seq.items():
        n = sum(len(j[2]) for j in jobs if j[0] == seq)
        print(f"  {seq:<32} {len(frames):>5} frames, {n:>5} to do")
    if no_tile:
        print(f"\n  no covering tile (will be skipped): {no_tile[:5]}"
              f"{' ...' if len(no_tile) > 5 else ''}")
    if args.dry_run or not jobs:
        return

    print(f"\nrunning {len(jobs)} groups on {args.workers} workers\n", flush=True)
    t0, done, failed = time.time(), 0, []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(do_group, jobs), 1):
            seq, names, n, ok, fails, load_s, tot_s, cover, npts = r
            done += ok
            failed += [(seq, f, m) for f, m in fails]
            el = time.time() - t0
            print(f"  [{i}/{len(jobs)}] {seq[-12:]} {names[0][:17]}{'+' if len(names) > 1 else ' '} "
                  f"{ok}/{n} frames, {npts/1e6:.1f}M tile pts, "
                  f"load {load_s:.0f}s, total {tot_s:.0f}s, mean cover {cover:.1%}  "
                  f"| {done}/{todo} done, {el:.0f}s elapsed, "
                  f"{el / done * (todo - done) if done else 0:.0f}s left", flush=True)

    print(f"\n{done}/{todo} frames recovered in {time.time() - t0:.0f}s "
          f"-> {os.path.join(args.root, 'data_3d_recovered')}")

    # A manifest of what could NOT be recovered, and why. Without it a consumer of
    # the split cannot distinguish "this frame is impossible" from "this frame has
    # not been run yet", and the only safe reading of a missing .npz is the second
    # -- which would block training forever on frames that will never exist.
    manifest = os.path.join(args.root, "data_3d_recovered", "unrecoverable.json")
    known = {}
    if os.path.exists(manifest):
        try:
            known = json.load(open(manifest))
        except (json.JSONDecodeError, OSError):
            known = {}
    for seq, frame, msg in failed:
        known["%s/%d" % (seq, frame)] = msg
    # A frame that has since been recovered is no longer unrecoverable, so a
    # stale entry is dropped rather than left to block it forever.
    def still_missing(key):
        seq, frame = key.rsplit("/", 1)
        return not os.path.exists(out_path(args.root, seq, int(frame)))
    known = {k: v for k, v in known.items() if still_missing(k)}
    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    json.dump(dict(sorted(known.items())), open(manifest, "w"), indent=1)

    by_reason = defaultdict(int)
    for seq, frame, msg in failed:
        by_reason[msg.split(" in ")[0]] += 1
    for reason, n in sorted(by_reason.items(), key=lambda x: -x[1]):
        print(f"  {n} frame(s) not recovered: {reason}")
    print(f"  manifest of {len(known)} unrecoverable frame(s) -> {manifest}")

    # Frames that are impossible are not an error -- they are a finding. Only an
    # unexpected failure should fail the job.
    unexpected = [f for f in failed if not f[2].startswith("no pose")]
    for seq, frame, msg in unexpected:
        print(f"  FAILED {seq} {frame}: {msg}")
    sys.exit(1 if unexpected else 0)


if __name__ == "__main__":
    main()
