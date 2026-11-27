#!/usr/bin/env python
"""Scale the coordinates AND the voxel grid by the same factor.

The geometry sweep in mIOUS.ipynb cell 7 lets the BRANCH set the grid, so when it
rescales a cloud the voxelisation changes underneath the comparison: the ScanNet room
at the Outdoor branch's fixed 0.05 goes from 33,866 voxels to 199,773, and the KITTI
sweep at the Indoor branch's 0.02, scaled down by 0.043, collapses from 35 ground-truth
instances to 4. A difference in mIoU there can be the coordinate scale, or it can be
that a different point cloud and a different ground truth went in.

This sweep removes that. Each cloud keeps ITS OWN grid in every branch -- the cell-5
convention, so the branch changes only the conditioning and the collected features --
and the `scaled` condition multiplies the grid by exactly the factor it multiplies the
coordinates by:

    native    coord                          grid = NATIVE_GRID[cloud]
    centred   (coord - bbox centre)          grid = NATIVE_GRID[cloud]
    scaled    (coord - bbox centre) * s      grid = NATIVE_GRID[cloud] * s
              s = DIAG[branch] / DIAG[cloud]

GridSample buckets on coord / grid_size, so multiplying both leaves the bucketing
arithmetically unchanged: the same points survive, into the same voxels, carrying the
same features and the same GT ids. The prompt voxel is scaled by s for the same reason
-- segment_everything voxel-downsamples `point_features["coord"]` to seed its prompts,
so an unscaled seed grid would change the prompt schedule purely because the units
moved. Every branch pipeline is scale-equivariant too (CenterShift subtracts
bbox-derived offsets, which scale with s; no pipeline normalises coordinates), so the
tensor reaching the model is literally `s *` the centred condition's.

That leaves exactly one thing different between `centred` and `scaled`:

    grid_coord   identical          (integer voxel indices)
    feat         identical          (colour / normal / strength are scale-free)
    coord        multiplied by s    <- the only change

and `coord` is read by InputEncoder.xyz_encoder, a bare nn.Linear(3, 10) on raw
coordinates (src/snap.py:14,54), and by two PositionEmbeddingCoordsSine modules
(src/snap.py:106,114), which multiply by 2*pi and sin/cos against a fixed wavelength
ladder with no normalisation (src/prompt_encoder.py:41). So this sweep asks one
question and only one: how much does SNAP care about the absolute magnitude of the
coordinates it is handed, with the discretisation, the features and the ground truth
all held fixed?

`centred` is still here as the control -- it separates the translation from the scaling
exactly as it does in cell 7 -- and for a cloud at its own branch s = 1.0, so
`scaled` is a pure repeat of `centred` and the gap between them reads as the noise
floor.

    PYTHONPATH=/projects/vig/divs/PDnorm_diagnosis /projects/vig/divs/envs/UFM/bin/python \
        tools/grid_scaled_sweep.py

Needs a GPU, so it goes through srun. Results are cached and fingerprinted exactly as
the notebook's sweeps are: re-running computes only what actually changed.
"""

import argparse
import hashlib
import json
import os
import sys
import time

# Set before the first CUDA allocation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

HERE = (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # .../SNAP
sys.path[:0] = [HERE, os.path.join(HERE, "plots")]   # ipython_demo_support lives in plots/

from ipython_demo_support.utils import SegmentationModel
from datasets.demo import DemoDatset
from datasets.transforms import GridSample, Collect

# ---------------------------------------------------------------------------
# the notebook's configuration, mirrored (mIOUS.ipynb cell 2)
# ---------------------------------------------------------------------------
CHECKPOINT = "checkpoints/SNAP_C.pth"
CHECKPOINTS = {
    "SNAP-C":       "checkpoints/SNAP_C.pth",
    "SNAP-Indoor":  "checkpoints/SNAP_Indoor.pth",
    "SNAP-Outdoor": "checkpoints/SNAP_Outdoor.pth",
    "SNAP-Aerial":  "checkpoints/SNAP_Aerial.pth",
}
CONFIGS = (("SNAP-C", "Indoor"), ("SNAP-C", "Outdoor"), ("SNAP-C", "Aerial"),
           ("SNAP-Indoor", None), ("SNAP-Outdoor", None), ("SNAP-Aerial", None))

KITTI360_ROOT  = "/scratch/gupta.divyam/KITTI-360"
KITTI360_SEQ   = "2013_05_28_drive_0000_sync"
KITTI360_FRAME = 2337
PROBE_FILE = {
    "Aerial":  "data_examples/STPLS3D/example_1.pth",
    "Indoor":  "data_examples/ScanNet/scene0046_02",
    "Outdoor": f"{KITTI360_ROOT}/data_3d_raw/{KITTI360_SEQ}/velodyne_points/data/{KITTI360_FRAME:010d}.bin",
}
DOMAINS      = ("Aerial", "Indoor", "Outdoor")
NATIVE_GRID  = {"Aerial": 0.33, "Indoor": 0.02, "Outdoor": 0.05}
PROMPT_VOXEL = {"Aerial": 20.0, "Indoor": 10.0, "Outdoor": 20.0}

IGNORE_INSTANCE_IDS = (-1, -100)
MIN_GT_POINTS       = 100
TOPK                = (1, 3, 5)
SEED                = 0
CONDITIONS          = ("native", "centred", "scaled")

SEGMENT_EVERYTHING_KW = dict(max_iters=3, iou_score_thresh=0.5, nms_iou_thresh=0.1)

CACHE_VERSION   = 1
PROBE_CACHE_DIR = "data_cache/probes"
GRID_CACHE      = "plots/mious_gridscaled_sweep.json"


# ---------------------------------------------------------------------------
# helpers, copied from mIOUS.ipynb cell 3 so the numbers stay comparable.
# Change the scoring there and it must be changed here too (and CACHE_VERSION
# bumped) -- the fingerprint covers the configuration, not the code.
# ---------------------------------------------------------------------------
def _file_id(path):
    if os.path.isdir(path):
        return [[f, os.path.getsize(os.path.join(path, f))]
                for f in sorted(os.listdir(path))]
    st = os.stat(path)
    return [st.st_size, int(st.st_mtime)]


def load_probe_cached(path):
    """(raw, gt, probe_id) out of the notebook's own probe cache.

    Deliberately read-only: the Outdoor probe's labels exist only because
    tools/kitti360_recover_frame_labels.py was run on frame 2337, and rebuilding the
    cache is the notebook's job, not this script's.
    """
    tag = os.path.basename(path.rstrip("/")) or "probe"
    cache = os.path.join(PROBE_CACHE_DIR,
                         f"{tag}.{hashlib.sha1(path.encode()).hexdigest()[:12]}.npz")
    if not os.path.exists(cache):
        raise SystemExit(f"no cached probe at {cache}\n"
                         f"run mIOUS.ipynb cell 5 once to populate {PROBE_CACHE_DIR}/")
    z = np.load(cache, allow_pickle=False)
    raw = {k[4:]: z[k].astype(np.float64) for k in z.files if k.startswith("raw_")}
    gt = z["gt"].astype(np.int64) if "gt" in z.files else None
    return raw, gt, json.loads(str(z["probe_id"]))


def run_segment_everything(model, raw, gt_raw, branch, grid_size, prompt_voxel, seed=SEED):
    model.domain  = branch
    model.dataset = DemoDatset(domain=branch, grid_size=grid_size)
    for t in model.dataset.transform1.transforms:
        if isinstance(t, (GridSample, Collect)) and "instance" not in tuple(t.keys):
            t.keys = tuple(t.keys) + ("instance",)

    coord  = raw["coord"].astype(np.float32)
    color  = raw["color"].astype(np.float32)     if "color"     in raw else np.ones_like(coord)
    normal = raw["normal"].astype(np.float32)    if "normal"    in raw else np.zeros_like(coord)
    stren  = raw["intensity"].astype(np.float32) if "intensity" in raw else np.zeros((len(coord), 1), np.float32)
    inst   = gt_raw if gt_raw is not None else np.full(len(coord), -1, np.int64)

    np.random.seed(seed)
    data = model.dataset.transform1(dict(coord=coord, color=color, normal=normal,
                                         strength=stren, instance=inst))
    gt_vec = data.pop("instance").cpu().numpy()

    model.extract_backbone_features(data)
    masks, text_labels, pred_scores, _ = model.segment_everything(
        data, initial_voxel_size=prompt_voxel, **SEGMENT_EVERYTHING_KW)

    mc = model.point_features["coord"].detach().cpu().numpy()
    vc = data["coord"].detach().cpu().numpy()
    assert mc.shape == vc.shape and np.allclose(mc, vc, atol=1e-5), \
        "backbone reordered points; remap GT by nearest neighbour before scoring"
    conf = np.array([float(np.asarray(s).reshape(-1)[0]) for s in pred_scores])
    return list(masks), [str(t) for t in text_labels], conf, gt_vec


def build_gt_masks(gt_vec):
    ids = np.unique(gt_vec[~np.isin(gt_vec, IGNORE_INSTANCE_IDS)])
    if ids.size == 0:
        return None, None
    gm = np.stack([(gt_vec == i) for i in ids])
    keep = gm.sum(1) >= MIN_GT_POINTS
    return (gm[keep], ids[keep]) if keep.any() else (None, None)


def iou_matrix(masks, gt_masks, device):
    G = torch.from_numpy(gt_masks).to(device).float()
    P = torch.stack([m.reshape(-1) for m in masks]).to(device).bool().float()
    inter = P @ G.T
    union = P.sum(1, keepdim=True) + G.sum(1).unsqueeze(0) - inter
    iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
    return iou.cpu().numpy(), float((P.sum(0) > 0).float().mean())


def topk_iou(iou_mat, conf, ks=TOPK):
    assign = iou_mat.argmax(axis=1)
    G = iou_mat.shape[1]
    out = {k: np.zeros(G) for k in ks}
    for g in range(G):
        cand = np.where((assign == g) & (iou_mat[:, g] > 0))[0]
        if cand.size == 0:
            continue
        order = cand[np.argsort(-conf[cand], kind="stable")]
        running_best = np.maximum.accumulate(iou_mat[order, g])
        for k in ks:
            out[k][g] = running_best[min(k, order.size) - 1]
    return out


def run_fingerprint(**kw):
    fp = dict(version=CACHE_VERSION, seed=SEED, min_gt=MIN_GT_POINTS,
              ignore=list(IGNORE_INSTANCE_IDS), topk=list(TOPK), **kw)
    return json.dumps(fp, sort_keys=True, default=str)


def load_cache(path, force):
    if force or not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"  cache at {path} unusable ({e}) -- recomputing everything")
        return {}


def cache_view(full, n):
    return {k: (v[:n] if isinstance(v, list) else v) for k, v in full.items()}


# ---------------------------------------------------------------------------
# the transform under test
# ---------------------------------------------------------------------------
def rescaled(raw, s):
    """Recentre on the bbox centre, then scale by s. Only `coord` changes."""
    c = raw["coord"]
    return dict(raw, coord=(c - 0.5 * (c.max(0) + c.min(0))) * s)


def chunk_for(n_points):
    return 16 if n_points <= 100_000 else 8 if n_points <= 160_000 else 4


def run_or_oom(model, probe, gt_raw, branch, grid, prompt):
    """run_segment_everything, halving the decoder chunk on OOM rather than dying."""
    chunk = chunk_for(len(probe["coord"]))
    while chunk >= 1:
        try:
            model.num_object_chunk = chunk
            return run_segment_everything(model, probe, gt_raw, branch, grid, prompt)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            chunk //= 2
            print(f"      OOM -- retrying at num_object_chunk={chunk}")
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-iters", type=int, default=3,
                    help="prompt rounds; 3 matches the geometry sweep in cell 7")
    ap.add_argument("--cloud", choices=DOMAINS, action="append",
                    help="restrict to one or more clouds (default: all three)")
    ap.add_argument("--out", default=GRID_CACHE)
    ap.add_argument("--force", action="store_true", help="ignore every cached record")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    os.chdir(HERE)                       # every path in the config is relative to SNAP
    SEGMENT_EVERYTHING_KW["max_iters"] = args.max_iters
    clouds = tuple(args.cloud) if args.cloud else DOMAINS

    RAW, PROBE_ID = {}, {}
    for d in DOMAINS:
        raw_d, gt_d, PROBE_ID[d] = load_probe_cached(PROBE_FILE[d])
        RAW[d] = (raw_d, gt_d)
        print(f"  {d:<8} {raw_d['coord'].shape[0]:>9} raw points   {PROBE_FILE[d]}")

    DIAG = {d: float(np.linalg.norm(RAW[d][0]["coord"].max(0) - RAW[d][0]["coord"].min(0)))
            for d in DOMAINS}
    print("  bbox diagonals: " + "  ".join(f"{d} {DIAG[d]:.2f}" for d in DOMAINS))

    model = SegmentationModel(checkpoint_path=CHECKPOINT, domain="Indoor")
    print("model ready\n")

    CACHED = load_cache(args.out, args.force)
    RUNS, STORE, t0, n_ran = {}, {}, time.time(), 0
    _loaded = None

    for ckpt_name, ckpt_path in CHECKPOINTS.items():
        for cloud in clouds:
            raw, gt_raw = RAW[cloud]
            for ck, br in CONFIGS:
                if ck != ckpt_name:
                    continue
                branch = br or cloud
                for cond in CONDITIONS:
                    s = DIAG[branch] / DIAG[cloud] if cond == "scaled" else 1.0
                    # The grid and the prompt voxel ride along with the coordinates,
                    # so the voxelisation and the prompt schedule are invariant.
                    grid   = NATIVE_GRID[cloud] * s
                    prompt = PROMPT_VOXEL[cloud] * s

                    key = f"{cloud}|{ckpt_name}|{branch}|{cond}"
                    fp = run_fingerprint(sweep="gridscaled", cloud=cloud,
                                         probe=PROBE_ID[cloud], ckpt=ckpt_name,
                                         ckpt_id=_file_id(ckpt_path), branch=branch,
                                         grid=round(grid, 9), prompt=round(prompt, 9),
                                         cond=cond, scale=round(s, 9),
                                         kw=dict(SEGMENT_EVERYTHING_KW))

                    full = CACHED.get(key)
                    if full is None or full.get("fingerprint") != fp:
                        full = {f"top{k}": [] for k in TOPK}
                        full.update(n_masks=[], n_vox=None, n_gt=0, scale=s, grid=grid,
                                    prompt=prompt, cloud=cloud, ckpt=ckpt_name,
                                    branch=branch, cond=cond, scorable=True, reason="",
                                    fingerprint=fp)
                    need = 0 if not full["scorable"] else max(0, args.repeats - len(full["top1"]))

                    if need:
                        probe = raw if cond == "native" else rescaled(raw, s)
                        if _loaded != ckpt_name:
                            model.loadweights(ckpt_path)
                            _loaded = ckpt_name
                        for _ in range(need):
                            n_ran += 1
                            out = run_or_oom(model, probe, gt_raw, branch, grid, prompt)
                            if out is None:
                                full["scorable"] = False
                                full["reason"] = "out of GPU memory even at chunk 1"
                                for k in TOPK:
                                    full[f"top{k}"].append(None)
                                break
                            masks, _, conf, gt_vec = out
                            gt_masks, gt_ids = build_gt_masks(gt_vec)
                            full["n_vox"] = len(gt_vec)
                            if gt_masks is None:
                                full["scorable"] = False
                                full["reason"] = "no instance cleared MIN_GT_POINTS at this grid"
                                for k in TOPK:
                                    full[f"top{k}"].append(None)
                                full["n_masks"].append(len(masks))
                            else:
                                full["n_gt"] = len(gt_ids)
                                if not masks:
                                    for k in TOPK:
                                        full[f"top{k}"].append(0.0)
                                    full["n_masks"].append(0)
                                else:
                                    iou_np, _ = iou_matrix(masks, gt_masks, model.device)
                                    tk = topk_iou(iou_np, conf)
                                    for k in TOPK:
                                        full[f"top{k}"].append(float(tk[k].mean()))
                                    full["n_masks"].append(len(masks))
                            del masks
                            torch.cuda.empty_cache()

                    STORE[key] = full
                    rec = cache_view(full, args.repeats)
                    RUNS[key] = rec

                    if rec["scorable"] and rec["top1"] and rec["top1"][0] is not None:
                        t1 = rec["top1"]
                        val = (f"top1={np.mean(t1):.4f} [{min(t1):.4f}-{max(t1):.4f}]  "
                               f"{rec['n_gt']:>3} gt")
                    else:
                        val = f"mIoU undefined -- {rec['reason']}"
                    nvox = f"{rec['n_vox']:>7,}" if rec["n_vox"] else f"{'-':>7}"
                    print(f"  {cloud:<8} {ckpt_name:<13} {branch:<8} {cond:<7} "
                          f"x{s:<8.4f} grid={grid:<7.4f} {nvox}v  {val}   "
                          f"{'cached' if not need else f'ran {need}'}",
                          flush=True)

    if _loaded is not None:
        model.loadweights(CHECKPOINT)
        model.num_object_chunk = 16
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(STORE, open(args.out, "w"), indent=1)
    print(f"\n{len(RUNS)} configurations x {args.repeats} runs, {n_ran} newly computed, "
          f"in {time.time() - t0:.0f}s  ->  saved {args.out}")

    check_invariance(RUNS, clouds)
    report(RUNS, clouds, args.repeats)
    if not args.no_figures:
        from grid_scaled_figures import draw_all      # tools/ is on sys.path as __main__'s dir
        draw_all(RUNS, clouds, args.repeats, PROBE_FILE, DOMAINS, CONFIGS,
                 CONDITIONS, TOPK)


def check_invariance(RUNS, clouds):
    """The premise of the sweep: co-scaling the grid must leave voxelisation alone.

    The pair that has to match is centred vs scaled -- they differ by the coordinate
    multiplication and nothing else, so an unequal voxel or GT count there means the
    co-scaling did not cancel and the comparison is measuring something other than
    coordinate magnitude.

    native vs centred is a different matter and is reported separately. The Indoor and
    Aerial pipelines open with CenterShift, which absorbs the recentring entirely, so
    their inputs are bit-identical and any mIoU difference is run-to-run drift. The
    Outdoor pipeline has no CenterShift, so translating the cloud moves it relative to
    the voxel lattice and a few points cross a boundary -- a real, if small, change.
    """
    print("\n" + "=" * 100)
    print("INVARIANCE CHECK")
    print("=" * 100)
    bad = phase = 0
    for cloud in clouds:
        for ck, br in CONFIGS:
            branch = br or cloud
            rs = {c: RUNS[f"{cloud}|{ck}|{branch}|{c}"] for c in CONDITIONS}
            if (rs["centred"]["n_vox"] != rs["scaled"]["n_vox"]
                    or rs["centred"]["n_gt"] != rs["scaled"]["n_gt"]):
                bad += 1
                print(f"  BROKEN   {cloud:<8} {ck} · {branch:<8} centred/scaled "
                      f"voxels {rs['centred']['n_vox']:,} vs {rs['scaled']['n_vox']:,}  "
                      f"gt {rs['centred']['n_gt']} vs {rs['scaled']['n_gt']}")
            if rs["native"]["n_vox"] != rs["centred"]["n_vox"]:
                phase += 1
                print(f"  phase    {cloud:<8} {ck} · {branch:<8} native/centred "
                      f"voxels {rs['native']['n_vox']:,} vs {rs['centred']['n_vox']:,}  "
                      f"(expected: {branch} pipeline has no CenterShift)"
                      if branch == "Outdoor" else
                      f"  UNEXPECTED phase shift {cloud} {ck} · {branch}")
    print(f"  centred vs scaled: "
          f"{'INVARIANT everywhere -- the co-scaling cancels' if not bad else f'{bad} BROKEN'}")
    print(f"  native vs centred: {phase} configuration(s) re-voxelised by the translation")


def report(RUNS, clouds, repeats):
    print("\n" + "=" * 118)
    print(f"TABLE -- cloud-pinned grid, co-scaled with the coordinates. "
          f"mean [min-max] over {repeats} runs")
    print("=" * 118)
    for cloud in clouds:
        print(f"\n{cloud} cloud  ({os.path.basename(PROBE_FILE[cloud].rstrip('/'))})")
        print(f"  {'configuration':<30}{'cond':<8}{'scale':>9}{'grid':>9}{'voxels':>9}"
              f"{'gt':>5}{'masks':>7}" + "".join(f"{'Top-' + str(k):>20}" for k in TOPK))
        for ck, br in CONFIGS:
            for cond in CONDITIONS:
                r = RUNS[f"{cloud}|{ck}|{br or cloud}|{cond}"]
                name = f"{ck} · {br or cloud} branch" if cond == "native" else ""
                if not r["scorable"]:
                    cells = f"{'n/a — ' + r['reason']:>60}"
                else:
                    cells = "".join(f"{np.mean(r[f'top{k}']):>9.4f} "
                                    f"[{min(r[f'top{k}']):.3f}-{max(r[f'top{k}']):.3f}]"
                                    for k in TOPK)
                nm = f"{np.mean(r['n_masks']):>7.0f}" if r["n_masks"] else f"{'-':>7}"
                print(f"  {name:<30}{cond:<8}{r['scale']:>9.4f}{r['grid']:>9.4f}"
                      f"{r['n_vox'] or 0:>9,}{r['n_gt']:>5}{nm}{cells}")

    print("\n" + "=" * 118)
    print("TOP-1 DECOMPOSITION -- translation vs coordinate scale, voxelisation held fixed")
    print("=" * 118)
    print(f"  {'cloud':<9}{'configuration':<30}{'scale':>9}{'native':>10}{'centred':>10}"
          f"{'scaled':>10}{'translation':>13}{'scaling':>10}{'total':>9}")
    for cloud in clouds:
        for ck, br in CONFIGS:
            rs = {c: RUNS[f"{cloud}|{ck}|{br or cloud}|{c}"] for c in CONDITIONS}
            label = f"{ck} · {br or cloud} branch"
            if not all(r["scorable"] for r in rs.values()):
                print(f"  {cloud:<9}{label:<30}{rs['scaled']['scale']:>9.4f}"
                      f"{'n/a — one or more conditions unscorable':>62}")
                continue
            m = {c: float(np.mean(rs[c]["top1"])) for c in CONDITIONS}
            print(f"  {cloud:<9}{label:<30}{rs['scaled']['scale']:>9.4f}"
                  f"{m['native']:>10.4f}{m['centred']:>10.4f}{m['scaled']:>10.4f}"
                  f"{m['centred'] - m['native']:>+13.4f}"
                  f"{m['scaled'] - m['centred']:>+10.4f}{m['scaled'] - m['native']:>+9.4f}")
    print("\n  translation = centred - native   (recentring alone, scale 1.0)")
    print("  scaling     = scaled - centred   (coordinate magnitude alone: same voxels,")
    print("                                    same features, same GT, coord x s)")
    print("  At the branch's OWN cloud s = 1.0, so `scaling` there is pure run-to-run")
    print("  drift and sets the scale of a null difference. Under the Indoor and Aerial")
    print("  branches `translation` is structurally zero too -- CenterShift absorbs the")
    print("  recentring -- so those entries are a second read of the same noise floor.")


if __name__ == "__main__":
    main()
