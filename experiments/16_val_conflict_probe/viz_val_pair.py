"""Visualise one frozen val pair of run 16: both clouds + that pair's conflict curve.

    python viz_val_pair.py --pair 9

pair i = (indoor val item i, outdoor val item i) of the frozen val32 lists
(0-indexed, header comment skipped), exactly as train_val_conflict_probe.py builds it.
Clouds are shown RAW (before GridSample / SphereCrop), top-down, subsampled for drawing.
CPU only, Agg backend.
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SPL = "/scratch/gupta.divyam/SNAP/splits"
SN_ROOT = "/scratch/gupta.divyam/scannet_pointcept/scannet/val"
SK_ROOT = "/scratch/gupta.divyam/SemanticKITTI"

SN20 = ["wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window",
        "bookshelf", "picture", "counter", "desk", "curtain", "refrigerator",
        "shower curtain", "toilet", "sink", "bathtub", "otherfurniture"]
SK = {0: "unlabeled", 1: "outlier", 10: "car", 11: "bicycle", 13: "bus", 15: "motorcycle",
      16: "on-rails", 18: "truck", 20: "other-vehicle", 30: "person", 31: "bicyclist",
      32: "motorcyclist", 40: "road", 44: "parking", 48: "sidewalk", 49: "other-ground",
      50: "building", 51: "fence", 52: "other-structure", 60: "lane-marking",
      70: "vegetation", 71: "trunk", 72: "terrain", 80: "pole", 81: "traffic-sign",
      99: "other-object", 252: "moving-car", 253: "moving-bicyclist", 254: "moving-person",
      255: "moving-motorcyclist", 256: "moving-on-rails", 257: "moving-bus",
      258: "moving-truck", 259: "moving-other-vehicle"}
SK_THINGS = {10, 11, 13, 15, 16, 18, 20, 30, 31, 32, 252, 253, 254, 255, 256, 257, 258, 259}


def items(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def cat_colors(ids, ignore=None, seed=0):
    """Stable random colour per id; ignored ids light grey."""
    uniq = np.unique(ids)
    rng = np.random.default_rng(seed)
    lut = {u: rng.uniform(0.15, 0.95, 3) for u in uniq}
    c = np.array([lut[i] for i in ids]) if len(ids) else np.zeros((0, 3))
    if ignore is not None:
        c[np.isin(ids, ignore)] = (0.85, 0.85, 0.85)
    return c, lut


def tab_colors(ids, names):
    cmap = plt.get_cmap("tab20")
    uniq = [u for u in np.unique(ids)]
    lut = {u: cmap(k % 20)[:3] for k, u in enumerate(uniq)}
    return np.array([lut[i] for i in ids]), lut


def legend(ax, ids, lut, namefn, top=10):
    u, n = np.unique(ids, return_counts=True)
    order = np.argsort(-n)[:top]
    h = [plt.Line2D([], [], ls="", marker="s", ms=7, color=lut[u[k]],
                    label="%s (%.0f%%)" % (namefn(u[k]), 100 * n[k] / n.sum())) for k in order]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, frameon=False)


def scatter(ax, xyz, c, s, title, lim=None):
    o = np.argsort(xyz[:, 2])              # draw low points first, top-down view
    if lim is not None:
        o = o[(np.abs(xyz[o, 0]) < lim) & (np.abs(xyz[o, 1]) < lim)]
    ax.scatter(xyz[o, 0], xyz[o, 1], c=c[o], s=s, linewidths=0, rasterized=True)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    if lim is not None:
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(title, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, default=9)
    ap.add_argument("--max-draw", type=int, default=80000)
    ap.add_argument("--run-dir", default=None,
                    help="an epoch-conflict run (17, 18): draw ITS per-epoch val cosine "
                         "for this pair and save the figure there; default = run 16")
    a = ap.parse_args()
    i = a.pair

    sn_name = items(f"{SPL}/scannet/scannetv2_val_fixed32.txt")[i]
    sk_rel = items(f"{SPL}/semantickitti/semantickitti_val_fixed32.txt")[i]
    sk_tag = sk_rel.split("/")[2] + "_" + os.path.basename(sk_rel)[:-4]

    # ---- indoor ------------------------------------------------------------
    d = f"{SN_ROOT}/{sn_name}"
    sxyz = np.load(f"{d}/coord.npy"); srgb = np.load(f"{d}/color.npy") / 255.0
    sseg = np.load(f"{d}/segment20.npy").astype(int); sins = np.load(f"{d}/instance.npy").astype(int)
    # ---- outdoor -----------------------------------------------------------
    pts = np.fromfile(f"{SK_ROOT}/{sk_rel}", dtype=np.float32).reshape(-1, 4)
    lab = np.fromfile(f"{SK_ROOT}/{sk_rel.replace('velodyne', 'labels')[:-4]}.label", dtype=np.uint32)
    kxyz, kint = pts[:, :3], pts[:, 3]
    ksem = (lab & 0xFFFF).astype(int); kinst_raw = (lab >> 16).astype(int)
    thing = np.isin(ksem, list(SK_THINGS)) & (kinst_raw > 0)
    kins = np.where(thing, ksem * 1000 + kinst_raw, -1)      # include_stuff=False

    n_sn_inst = len(np.unique(sins[(sins >= 0) & (sseg >= 0)]))
    n_sk_inst = len(np.unique(kins[kins >= 0]))
    sdiag = np.linalg.norm(np.percentile(sxyz, 99, 0) - np.percentile(sxyz, 1, 0))
    kdiag = np.linalg.norm(np.percentile(kxyz, 99, 0) - np.percentile(kxyz, 1, 0))

    rng = np.random.default_rng(0)
    si = rng.permutation(len(sxyz))[:a.max_draw]; ki = rng.permutation(len(kxyz))[:a.max_draw]

    # ---- conflict curve: run 16 (default) or an epoch-conflict run --------
    if a.run_dir:
        import glob
        rd = os.path.abspath(a.run_dir)
        npz = [f for f in sorted(glob.glob(f"{rd}/epoch_conflict_*.npz"))
               if not f.endswith("_partial.npz")][0]
        z = np.load(npz, allow_pickle=False)
        vp, ve, vw = z["val_pair"], z["val_epoch"], z["val_whole_cos"]
        steps = np.array(sorted(set(ve.tolist())))
        pairs = sorted(set(vp.tolist()))
        W = np.full((len(steps), len(pairs)), np.nan)
        for r, e in enumerate(steps):
            for c_, pp in enumerate(pairs):
                m = (ve == e) & (vp == pp)
                if m.any():
                    W[r, c_] = vw[m][0]
        col = pairs.index(i)
        rank = int(np.where(np.argsort(np.nanmean(W, 0)) == col)[0][0]) + 1
    else:
        z = np.load(f"{HERE}/val_conflict_val_conflict.npz", allow_pickle=True)
        steps, W = z["probe_steps"], z["whole_cos"]
        col = int(np.where(z["pair_items"] == i)[0][0])

    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.8], hspace=0.28, wspace=0.42)

    ax = fig.add_subplot(gs[0, 0]); scatter(ax, sxyz[si], srgb[si], 1.2, "RGB")
    ax.set_ylabel(f"INDOOR  {sn_name}\n{len(sxyz):,} pts raw, diag {sdiag:.1f} m", fontsize=10)
    c, lut = tab_colors(sseg, SN20); c[sseg < 0] = (0.85, 0.85, 0.85); lut[-1] = (0.85,) * 3
    ax = fig.add_subplot(gs[0, 1]); scatter(ax, sxyz[si], c[si], 1.2, "semantic (segment20)")
    legend(ax, sseg, lut, lambda u: "ignore" if u < 0 else SN20[u])
    c, _ = cat_colors(np.where(sseg >= 0, sins, -1), ignore=[-1])
    ax = fig.add_subplot(gs[0, 2]); scatter(ax, sxyz[si], c[si], 1.2,
                                          f"instances: {n_sn_inst} (wall/floor count)")

    L = 35.0
    ax = fig.add_subplot(gs[1, 0])
    scatter(ax, kxyz[ki], plt.get_cmap("viridis")(np.clip(kint[ki] / 0.6, 0, 1))[:, :3], 1.0,
            f"intensity  (±{L:.0f} m around sensor)", lim=L)
    ax.set_ylabel(f"OUTDOOR  {sk_tag}\n{len(kxyz):,} pts raw, diag {kdiag:.1f} m", fontsize=10)
    c, lut = tab_colors(ksem, None)
    ax = fig.add_subplot(gs[1, 1]); scatter(ax, kxyz[ki], c[ki], 1.0, "semantic (raw SemKITTI ids)", lim=L)
    legend(ax, ksem, lut, lambda u: SK.get(u, str(u)))
    c, _ = cat_colors(kins, ignore=[-1])
    ax = fig.add_subplot(gs[1, 2]); scatter(ax, kxyz[ki], c[ki], 1.0,
                                          f"instances: {n_sk_inst} things (stuff grey)", lim=L)

    ax = fig.add_subplot(gs[2, :])
    lo, hi = np.nanpercentile(W, 10, 1), np.nanpercentile(W, 90, 1)
    ax.fill_between(steps, lo, hi, color="0.85", label="10–90% over 32 pairs")
    ax.plot(steps, np.nanmean(W, 1), color="0.35", lw=1.5, label="mean over 32 pairs")
    ax.plot(steps, W[:, 0], color="#e34948", lw=1, ls="--", label="pair 0 (legacy probe)")
    ax.plot(steps, W[:, col], color="#2a78d6", lw=2, label=f"pair {i}",
            marker="o" if a.run_dir else None, ms=5)
    ax.axhline(0, color="k", lw=0.6)
    if a.run_dir:
        ax.set_xticks(steps)
        ax.set_xlabel(f"epoch ({os.path.basename(rd)}, PDNorm off)")
        ax.set_ylabel("whole-model cos")
        ax.set_title(f"pair {i}: cross-domain gradient cosine, same θ, seeds pinned — "
                     f"epoch 0 {W[0, col]:+.4f}, last {W[-1, col]:+.4f}, "
                     f"mean {np.nanmean(W[:, col]):+.4f}  ·  rank {rank} of {W.shape[1]} "
                     f"(1 = most conflict)  ·  32-pair mean {np.nanmean(W):+.4f}",
                     fontsize=10)
    else:
        ax.set_xlabel("training step (run 16, PDNorm off)"); ax.set_ylabel("whole-model cos")
        ax.set_title(f"pair {i}: eval-mode cross-domain gradient cosine — init {W[0, col]:+.3f}, "
                     f"end {W[-1, col]:+.3f}, last-20 {np.nanmean(W[-20:, col]):+.3f}  "
                     f"(32-pair mean last-20 {np.nanmean(W[-20:]):+.3f})", fontsize=10)
    ax.legend(fontsize=8, loc="best" if a.run_dir else "upper right", ncol=4)

    fig.suptitle(f"Frozen val pair {i}  —  {sn_name}  ×  SemanticKITTI {sk_tag}   (top-down, raw clouds)",
                 fontsize=13)
    out_dir = rd if a.run_dir else HERE
    out = f"{out_dir}/val_pair{i:02d}_{sn_name}_{sk_tag}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)
    print(f"indoor {len(sxyz)} pts, {n_sn_inst} inst; outdoor {len(kxyz)} pts, {n_sk_inst} inst")
    print("pair cos first/last/mean:", W[0, col], W[-1, col], np.nanmean(W[:, col]))


if __name__ == "__main__":
    main()
