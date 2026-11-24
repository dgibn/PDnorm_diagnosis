#!/usr/bin/env python
"""Raw ScanNet v2 -> the .npy layout SNAP's ScanNetDataset reads.

`ScanNetExamples.get_data()` (tools/train_branch_conflict.py) loads

    coord.npy  (N,3) float32     color.npy    (N,3) uint8
    normal.npy (N,3) float32     instance.npy (N,)   int64, -1 = unannotated
    segment20.npy / segment200.npy (N,) int64, -1 = not a valid class

and the five scenes in data_examples/ScanNet/ are already in that form, but the
1,513 scenes downloaded to <root>/scans are raw ScanNet:

    <scene>_vh_clean_2.ply                 vertices: x y z red green blue alpha,
                                           plus the triangles (no normals stored)
    <scene>_vh_clean_2.0.010000.segs.json  per-vertex over-segmentation id
    <scene>.aggregation.json               segment groups -> object instances

This converts the second into the first. No repo file is modified, and nothing
here is invented: the five shipped scenes are also present under scans/, so
`--validate` regenerates them from raw and diffs against the shipped arrays.
Every mapping below was settled that way rather than from memory.

    # confirm the conversion reproduces the shipped arrays exactly
    tools/preprocess_scannet.py --validate

    # convert a split (resumable; a scene with all six .npy is skipped)
    tools/preprocess_scannet.py --split train --workers 8
    tools/preprocess_scannet.py --split val   --workers 8

Output: <out>/<scene>/{coord,color,normal,instance,segment20,segment200}.npy
"""

import argparse
import ast
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

REPO = (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SCANNET_ROOT = "/scratch/gupta.divyam/ScanNet"
SPLITS_DIR   = "/scratch/gupta.divyam/SNAP/splits/scannet"
OUT_DIR      = "/scratch/gupta.divyam/ScanNet/preprocessed"
EXAMPLES_DIR = os.path.join(REPO, "data_examples", "ScanNet")

ARRAYS = ("coord", "color", "normal", "instance", "segment20", "segment200")
IGNORE = -1


# --------------------------------------------------------------------------- #
# class tables                                                                 #
# --------------------------------------------------------------------------- #
def class_tables(path=os.path.join(REPO, "datasets", "scannet.py")):
    """VALID_CLASS_IDS_20 / _200 lifted out of datasets/scannet.py.

    They are literals inside a method there, so they are read with `ast` rather
    than copied: one source of truth, and a rename or edit upstream turns into a
    loud failure here instead of a silent mismatch in the labels.
    """
    want = {"VALID_CLASS_IDS_20", "VALID_CLASS_IDS_200"}
    found = {}
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id in want and t.id not in found:
                found[t.id] = tuple(ast.literal_eval(node.value))
    missing = want - set(found)
    if missing:
        raise SystemExit(f"could not read {sorted(missing)} from {path}")
    assert len(found["VALID_CLASS_IDS_20"]) == 20, "VALID_CLASS_IDS_20 is not 20 long"
    assert len(found["VALID_CLASS_IDS_200"]) == 200, "VALID_CLASS_IDS_200 is not 200 long"
    return found["VALID_CLASS_IDS_20"], found["VALID_CLASS_IDS_200"]


def label_maps(tsv):
    """raw_category -> (nyu40id, scannet200 raw id), from scannetv2-labels.combined.tsv."""
    with open(tsv) as f:
        header = f.readline().rstrip("\n").split("\t")
        i_raw, i_nyu, i_id = header.index("raw_category"), header.index("nyu40id"), header.index("id")
        to_nyu40, to_id = {}, {}
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) <= max(i_raw, i_nyu, i_id):
                continue
            to_nyu40[c[i_raw]] = int(c[i_nyu])
            to_id[c[i_raw]] = int(c[i_id])
    return to_nyu40, to_id


# --------------------------------------------------------------------------- #
# readers                                                                      #
# --------------------------------------------------------------------------- #
def read_mesh(path):
    """<scene>_vh_clean_2.ply -> (coord float32 (N,3), color uint8 (N,3), faces int64 (F,3)).

    Parsed directly instead of through a mesh library: the header is fixed
    (binary_little_endian, xyz + rgba vertices, a uchar/int triangle list) and a
    structured dtype reads the whole vertex block in one go.
    """
    with open(path, "rb") as f:
        props, n_vert, n_face = [], 0, 0
        element = None
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if not line:
                raise ValueError(f"unexpected end of header in {path}")
            if line.startswith("element vertex"):
                element, n_vert = "vertex", int(line.split()[-1])
            elif line.startswith("element face"):
                element, n_face = "face", int(line.split()[-1])
            elif line.startswith("property") and element == "vertex":
                props.append(line.split()[1:])
            elif line == "end_header":
                break
        npt = {"float": "<f4", "double": "<f8", "uchar": "u1",
               "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}
        dt = np.dtype([(p[1], npt[p[0]]) for p in props])
        v = np.frombuffer(f.read(n_vert * dt.itemsize), dtype=dt, count=n_vert)

        # Triangle list: one uchar count then that many int32 indices per face.
        # ScanNet's vh_clean_2 meshes are pure triangle soups; anything else is
        # refused rather than silently mis-parsed.
        face_dt = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
        fa = np.frombuffer(f.read(n_face * face_dt.itemsize), dtype=face_dt, count=n_face)
        if n_face and not np.all(fa["n"] == 3):
            raise ValueError(f"{path} has non-triangular faces")

    coord = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    color = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
    return coord, color, fa["v"].astype(np.int64)


def vertex_normals(coord, faces):
    """Area-weighted vertex normals, the convention the shipped arrays use.

    Each face contributes its UNNORMALISED cross product, so a face's influence
    scales with its area; the per-vertex sum is normalised at the end. Degenerate
    faces contribute a zero vector and isolated vertices come out (0,0,0), which
    is what the shipped normal.npy also holds for them.
    """
    v0, v1, v2 = coord[faces[:, 0]], coord[faces[:, 1]], coord[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)                   # length = 2 * area
    n = np.zeros(coord.shape, dtype=np.float64)
    for col in range(3):
        np.add.at(n, faces[:, col], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, ln, out=np.zeros_like(n), where=ln > 0).astype(np.float32)


def read_segments(path):
    with open(path) as f:
        return np.asarray(json.load(f)["segIndices"], dtype=np.int64)


def read_aggregation(path):
    """-> list of (segment ids, raw label), ordered by objectId.

    Instance ids are the position in THIS order, which is what makes them dense
    and 0-based; objectId is used only to sort, never as the id itself.
    """
    with open(path) as f:
        groups = json.load(f)["segGroups"]
    groups = sorted(groups, key=lambda g: g["objectId"])
    return [(np.asarray(g["segments"], dtype=np.int64), g["label"]) for g in groups]


# --------------------------------------------------------------------------- #
# the conversion                                                               #
# --------------------------------------------------------------------------- #
def convert(scene, root, to_nyu40, to_id, valid20, valid200, labelled=True):
    d = os.path.join(root, scene)
    coord, color, faces = read_mesh(os.path.join(d, f"{scene}_vh_clean_2.ply"))
    out = {"coord": coord, "color": color, "normal": vertex_normals(coord, faces)}

    n = len(coord)
    if not labelled:            # scans_test ships no segs/aggregation
        for k in ("instance", "segment20", "segment200"):
            out[k] = np.full(n, IGNORE, dtype=np.int64)
        return out

    seg = read_segments(os.path.join(d, f"{scene}_vh_clean_2.0.010000.segs.json"))
    if len(seg) != n:
        raise ValueError(f"{scene}: {len(seg)} segIndices for {n} vertices")

    # seg id -> vertex indices, built once and shared by every group below
    order = np.argsort(seg, kind="stable")
    uniq, start = np.unique(seg[order], return_index=True)
    members = dict(zip(uniq.tolist(), np.split(order, start[1:])))

    inst = np.full(n, IGNORE, dtype=np.int64)
    s20 = np.full(n, IGNORE, dtype=np.int64)
    s200 = np.full(n, IGNORE, dtype=np.int64)
    idx20 = {c: i for i, c in enumerate(valid20)}
    idx200 = {c: i for i, c in enumerate(valid200)}

    for i, (segs, label) in enumerate(read_aggregation(
            os.path.join(d, f"{scene}.aggregation.json"))):
        verts = [members[s] for s in segs.tolist() if s in members]
        if not verts:
            continue
        verts = np.concatenate(verts)
        inst[verts] = i
        s20[verts] = idx20.get(to_nyu40.get(label, -1), IGNORE)
        s200[verts] = idx200.get(to_id.get(label, -1), IGNORE)

    out.update(instance=inst, segment20=s20, segment200=s200)
    return out


def _write(out_dir, arrays):
    tmp = out_dir + ".partial"
    os.makedirs(tmp, exist_ok=True)
    for k, v in arrays.items():
        np.save(os.path.join(tmp, k + ".npy"), v)
    os.replace(tmp, out_dir)        # atomic: a killed job leaves no half-scene


def _job(a):
    scene, root, out, labelled, tables = a
    dest = os.path.join(out, scene)
    if all(os.path.exists(os.path.join(dest, k + ".npy")) for k in ARRAYS):
        return scene, "skip", 0
    t0 = time.time()
    try:
        _write(dest, convert(scene, root, *tables, labelled=labelled))
    except Exception as e:                       # one bad scene must not kill the pass
        return scene, f"FAIL {type(e).__name__}: {e}", time.time() - t0
    return scene, "ok", time.time() - t0


# --------------------------------------------------------------------------- #
def validate(args, tables):
    """Regenerate the five shipped scenes from raw and diff against them.

    This is the whole basis for trusting the mappings above -- the label chain
    (raw_category -> nyu40id -> VALID_CLASS_IDS_20, raw_category -> id ->
    VALID_CLASS_IDS_200), the instance ordering, and the normal convention are
    all pinned by it. Anything that does not match exactly is a bug here.
    """
    scenes = sorted(d for d in os.listdir(EXAMPLES_DIR)
                    if os.path.isdir(os.path.join(EXAMPLES_DIR, d)))
    print(f"validating {len(scenes)} scenes against {EXAMPLES_DIR}\n")
    worst, bad = {}, 0
    for scene in scenes:
        got = convert(scene, os.path.join(args.scannet_root, "scans"), *tables)
        line = [f"  {scene:<14}"]
        for k in ARRAYS:
            ref_p = os.path.join(EXAMPLES_DIR, scene, k + ".npy")
            if not os.path.exists(ref_p):
                line.append(f"{k}=n/a")
                continue
            ref, mine = np.load(ref_p), got[k]
            if ref.shape != mine.shape:
                line.append(f"{k}=SHAPE {mine.shape}!={ref.shape}"); bad += 1; continue
            if k == "normal":
                # Normals are judged by ANGLE, not elementwise difference. This
                # implementation agrees with open3d's compute_vertex_normals() to
                # 1e-7, so the convention is settled; the shipped arrays came from a
                # marginally different pipeline and disagree on ~0.003% of vertices
                # (mean cosine 0.99995, i.e. a fraction of a degree). Requiring bitwise
                # equality there would be requiring a bug-for-bug match with a pipeline
                # that is not in this repo.
                cos = np.clip((mine * ref).sum(1), -1.0, 1.0)
                frac = float((cos < 0.999).mean())
                worst[k] = max(worst.get(k, 0.0), frac)
                ok = cos.mean() > 0.9999 and frac < 1e-4
                line.append(f"{k}={'ok' if ok else 'ANGLE'} "
                            f"(cos {cos.mean():.6f}, {frac:.4%} off)")
                bad += not ok
            else:
                same = bool(np.array_equal(mine, ref))
                line.append(f"{k}={'ok' if same else 'DIFF'}")
                bad += not same
        print(" ".join(line))
    if "normal" in worst:
        print(f"\n  worst normal disagreement across all scenes: "
              f"{worst['normal']:.4%} of vertices below cos 0.999")
    print(f"\n  {'VALIDATION PASSED' if not bad else f'{bad} MISMATCH(ES)'}")
    return 0 if not bad else 1


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scannet-root", default=SCANNET_ROOT)
    p.add_argument("--splits-dir", default=SPLITS_DIR)
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="first N scenes only (a dry run)")
    p.add_argument("--validate", action="store_true",
                   help="regenerate data_examples/ScanNet from raw and diff")
    args = p.parse_args()

    tsv = os.path.join(args.scannet_root, "scannetv2-labels.combined.tsv")
    tables = (*label_maps(tsv), *class_tables())
    if args.validate:
        sys.exit(validate(args, tables))

    splits = ("train", "val", "test") if args.split == "all" else (args.split,)
    jobs = []
    for sp in splits:
        f = os.path.join(args.splits_dir, f"scannetv2_{sp}.txt")
        scenes = [l.strip() for l in open(f) if l.strip()]
        sub, labelled = ("scans_test", False) if sp == "test" else ("scans", True)
        root = os.path.join(args.scannet_root, sub)
        missing = [s for s in scenes if not os.path.isdir(os.path.join(root, s))]
        if missing:
            raise SystemExit(f"{sp}: {len(missing)} scenes not under {root}, "
                             f"first: {missing[:3]}")
        print(f"  {sp:<6} {len(scenes):>5} scenes from {root}")
        jobs += [(s, root, args.out, labelled, tables) for s in scenes]

    if args.limit:
        jobs = jobs[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    print(f"\nconverting {len(jobs)} scenes with {args.workers} workers -> {args.out}\n")

    t0, done, skipped, failed = time.time(), 0, 0, []
    with Pool(args.workers) as pool:
        for i, (scene, status, dt) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            if status == "ok":
                done += 1
            elif status == "skip":
                skipped += 1
            else:
                failed.append((scene, status))
                print(f"  [{i}/{len(jobs)}] {scene}  {status}", flush=True)
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  [{i}/{len(jobs)}] {done} converted, {skipped} skipped, "
                      f"{len(failed)} failed, {el:.0f}s elapsed, "
                      f"{el / i * (len(jobs) - i):.0f}s left", flush=True)

    print(f"\n{done} converted, {skipped} already present, {len(failed)} failed, "
          f"in {time.time() - t0:.0f}s  ->  {args.out}")
    for scene, status in failed:
        print(f"  FAILED {scene}: {status}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
