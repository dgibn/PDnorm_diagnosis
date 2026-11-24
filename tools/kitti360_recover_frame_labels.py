#!/usr/bin/env python
"""Recover per-point semantic + instance labels for a single KITTI-360 raw velodyne frame.

KITTI-360 ships labels only on the *accumulated* tiles under `data_3d_semantics`;
the raw sweeps under `data_3d_raw` carry x/y/z/intensity and nothing else. This
transfers the tile labels back onto one sweep: curl-correct the sweep for vehicle
motion, push it to world coordinates with the frame pose, then nearest-neighbour
it against the static tile (+ the dynamic tile points stamped with this frame).

It is a narrowed re-implementation of recoverKITTI360label/recoverLabels.py. That
script accumulates a whole 300-frame window to label every frame in it, keeps only
the `semantic` column, parses the PLYs with a per-point struct.unpack loop, and
writes int16 -- which overflows the instance encoding (semantic*1000 + localId
reaches ~44000). Here one frame is labelled directly, semantic/instance/RGB are all
carried across, the PLYs are read with a numpy structured dtype, and the output is
int32. RGB comes from the same neighbour as the labels: the raw sweep has no color
of its own, and without it a downstream model conditioned on color would see a
constant channel.

Labels are index-aligned with the raw .bin: row i of the output describes row i of
the sweep. Points with no tile neighbour within --max-dist get -1 (occluded,
out of tile range, or a moving object the accumulation dropped).

Expected layout under --root:

    data_3d_raw/<seq>/velodyne_points/data/<frame>.bin   the sweeps
    data_3d_semantics/<seq>/{static,dynamic}/*.ply       the labelled tiles
    data_poses/<seq>/poses.txt                           per-frame pose -> world
    calibration/calib_cam_to_{pose,velo}.txt             velodyne -> pose

On this machine `data_3d_semantics` is a symlink to
/projects/vig/divs/data_3d_semantics/train, and data_poses.zip / calibration.zip came
from the KITTI-360 S3 bucket (they are ~11 MB and 3 KB, and are not part of the
velodyne archives).

Usage:
    python tools/kitti360_recover_frame_labels.py \
        --root /scratch/gupta.divyam/KITTI-360 \
        --sequence 2013_05_28_drive_0000_sync --frame 2337
"""
import argparse
import os
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

PLY_NP = {"float": "<f4", "double": "<f8", "int": "<i4", "uint": "<u4",
          "uchar": "u1", "char": "i1", "short": "<i2", "ushort": "<u2"}


def read_ply(path):
    """Binary little-endian PLY -> numpy structured array (all properties kept)."""
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[1:])
            elif line == "end_header":
                break
        dt = np.dtype([(p[1], PLY_NP[p[0]]) for p in props])
        return np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)


def load_transform(path):
    """First line of a KITTI-360 calib file -> 4x4 (12 values, row-major 3x4)."""
    v = [float(x) for x in open(path).readline().split()]
    T = np.eye(4)
    T[:3, :4] = np.asarray(v[:12]).reshape(3, 4)
    return T


def load_cam0_to_pose(path):
    for line in open(path):
        p = line.split()
        if p and p[0].startswith("image_00"):
            T = np.eye(4)
            T[:3, :4] = np.asarray([float(x) for x in p[1:13]]).reshape(3, 4)
            return T
    raise ValueError(f"no image_00 entry in {path}")


def load_poses(path):
    """poses.txt -> {frame: 4x4 pose->world}. Frames without a pose are absent."""
    out = {}
    for line in open(path):
        p = line.split()
        if not p:
            continue
        T = np.eye(4)
        T[:3, :4] = np.asarray([float(x) for x in p[1:13]]).reshape(3, 4)
        out[int(p[0])] = T
    return out


def curl_parameters(frame, poses, Tr_velo_pose):
    """Rotation vector / translation describing the vehicle motion during one sweep.

    Ported from recoverKITTI360label.accumulation.curlParametersFromPoses (which
    uses cv2.Rodrigues; scipy gives the same rotation vector without the cv2 dep).
    """
    Tr_pose_pose = np.eye(4)
    if frame == 0:
        if frame + 1 in poses:
            Tr_pose_pose = np.linalg.inv(poses[frame + 1]) @ poses[frame]
    elif frame - 1 in poses:
        Tr_pose_pose = np.linalg.inv(poses[frame]) @ poses[frame - 1]
    Tr_delta = np.linalg.inv(Tr_velo_pose) @ Tr_pose_pose @ Tr_velo_pose
    return Rotation.from_matrix(Tr_delta[:3, :3]).as_rotvec(), Tr_delta[:, 3]


def curl(velo, r, t):
    """Undo intra-sweep motion: rotate/translate each point by its azimuth fraction.

    s = 0.5*atan2(y, x)/pi is the fraction of the sweep elapsed when the point was
    hit, and both the rotation vector and the translation are scaled by it -- the
    form used by KITTI-360's own accumuLaser.

    recoverKITTI360label/utils.py::curlVelodyneData differs twice: it takes the
    azimuth as atan2(y, z) rather than atan2(y, x), and it adds t unscaled (the
    `t[0]*theta_pos[theta_pos]` term multiplies by a boolean, i.e. by 1, so the s
    factor is lost). Measured against the static tile of drive_0003, that port is
    worse than applying no curl at all -- at frame 80 it leaves 78.8% of points
    within 10 cm of a labelled neighbour versus 87.5% uncorrected, while this form
    reaches 91.3%. Hence the deviation.
    """
    s = 0.5 * np.arctan2(velo[:, 1], velo[:, 0])[:, None] / np.pi
    rs = s * r.reshape(1, 3)
    theta = np.linalg.norm(rs, axis=1)[:, None]
    k = rs / (theta + 1e-11)
    ct, st = np.cos(theta), np.sin(theta)
    kv = np.sum(k * velo, axis=1)[:, None]
    return ct * velo + np.cross(k, velo) * st + (1 - ct) * k * kv + s * t[:3]


def tiles_covering(sem_dir, frame):
    """Tile basenames whose [first, last] frame window contains `frame`.

    Windows overlap by ~10 frames, so a frame can land in two; both are used and
    the nearer neighbour wins, which is what matters at a window seam.
    """
    out = []
    for name in sorted(os.listdir(os.path.join(sem_dir, "static"))):
        if not name.endswith(".ply"):
            continue
        first, last = (int(x) for x in os.path.splitext(name)[0].split("_"))
        if first <= frame <= last:
            out.append(name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="KITTI-360 root (data_3d_raw, data_3d_semantics, data_poses, calibration)")
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--max-dist", type=float, default=0.3, help="metres; beyond this a point is left unlabelled")
    ap.add_argument("--out", default=None, help="output .npz (default: <root>/data_3d_recovered/<seq>/<frame>.npz)")
    args = ap.parse_args()

    calib = os.path.join(args.root, "calibration")
    Tr_cam_pose = load_cam0_to_pose(os.path.join(calib, "calib_cam_to_pose.txt"))
    Tr_cam_velo = load_transform(os.path.join(calib, "calib_cam_to_velo.txt"))
    Tr_velo_pose = Tr_cam_pose @ np.linalg.inv(Tr_cam_velo)

    poses = load_poses(os.path.join(args.root, "data_poses", args.sequence, "poses.txt"))
    if args.frame not in poses:
        raise SystemExit(f"frame {args.frame} has no pose in {args.sequence}")

    bin_path = os.path.join(args.root, "data_3d_raw", args.sequence,
                            "velodyne_points", "data", "%010d.bin" % args.frame)
    velo = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4).astype(np.float64)
    print(f"frame {args.frame}: {len(velo)} raw points from {bin_path}")

    r, t = curl_parameters(args.frame, poses, Tr_velo_pose)
    Tr = poses[args.frame] @ Tr_velo_pose
    world = curl(velo[:, :3], r, t) @ Tr[:3, :3].T + Tr[:3, 3]

    sem_dir = os.path.join(args.root, "data_3d_semantics", args.sequence)
    names = tiles_covering(sem_dir, args.frame)
    if not names:
        raise SystemExit(f"no labelled tile covers frame {args.frame}")

    ref_xyz, ref_sem, ref_inst, ref_rgb = [], [], [], []
    for name in names:
        d = read_ply(os.path.join(sem_dir, "static", name))
        ref_xyz.append(np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64))
        ref_sem.append(d["semantic"].astype(np.int32))
        ref_inst.append(d["instance"].astype(np.int32))
        ref_rgb.append(np.stack([d["red"], d["green"], d["blue"]], 1))
        n_static = len(d)

        # Dynamic tiles hold moving objects at every timestamp in the window. Taking
        # all of them would smear a driving car into a tube of ghosts along its path,
        # so only the points stamped with this frame are used.
        dyn_path = os.path.join(sem_dir, "dynamic", name)
        n_dyn = 0
        if os.path.exists(dyn_path):
            d = read_ply(dyn_path)
            if len(d) and "timestamp" in d.dtype.names:
                d = d[d["timestamp"] == args.frame]
                n_dyn = len(d)
                if n_dyn:
                    ref_xyz.append(np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64))
                    ref_sem.append(d["semantic"].astype(np.int32))
                    ref_inst.append(d["instance"].astype(np.int32))
                    ref_rgb.append(np.stack([d["red"], d["green"], d["blue"]], 1))
        print(f"  tile {name}: {n_static} static + {n_dyn} dynamic@frame points")

    ref_xyz = np.concatenate(ref_xyz)
    ref_sem = np.concatenate(ref_sem)
    ref_inst = np.concatenate(ref_inst)
    ref_rgb = np.concatenate(ref_rgb)

    print(f"  building KD-tree over {len(ref_xyz)} labelled points ...")
    dist, idx = cKDTree(ref_xyz).query(world, k=1, workers=-1)
    hit = dist < args.max_dist

    semantic = np.full(len(velo), -1, np.int32)
    instance = np.full(len(velo), -1, np.int32)
    color = np.zeros((len(velo), 3), np.uint8)
    semantic[hit] = ref_sem[idx[hit]]
    instance[hit] = ref_inst[idx[hit]]
    color[hit] = ref_rgb[idx[hit]]

    thing = hit & (instance % 1000 != 0)
    print(f"  labelled {hit.sum()}/{len(velo)} points ({hit.mean():.1%}), "
          f"median match dist {np.median(dist[hit]):.3f} m")
    print(f"  {len(np.unique(instance[thing]))} thing instances, "
          f"{thing.sum()} thing points ({thing.mean():.1%})")

    out = args.out or os.path.join(args.root, "data_3d_recovered", args.sequence,
                                   "%010d.npz" % args.frame)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, semantic=semantic, instance=instance, color=color,
                        dist=dist.astype(np.float32), frame=args.frame,
                        sequence=args.sequence, tiles=np.array(names),
                        max_dist=args.max_dist)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
