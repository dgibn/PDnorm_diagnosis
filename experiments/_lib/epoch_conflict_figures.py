#!/usr/bin/env python
"""Figures for the epoch-averaged ScanNet/SemanticKITTI conflict (run 17).

  epoch_conflict_<tag>.png         THE headline: one point per epoch, the mean
                                   over that epoch's pairs, with +/-1 SE bars
                                   and a +/-1 sd band, every pair faint behind.
  epoch_conflict_blocks_<tag>.png  15 blocks x epochs, EXACT block cosine per
                                   pair then averaged over the epoch.
  epoch_conflict_blocks_val_<tag>.png
                                   the same, for the 32 FROZEN val pairs: both
                                   gradients at one theta (no theta_t/theta_t+1
                                   staleness), serialization + drop-path seeds
                                   pinned per pair.  Same block definitions and
                                   same formula as the train figure, and both
                                   are drawn at one FORCED shared vmax (the
                                   larger of the two 99th percentiles), so the
                                   two heatmaps are colour-comparable -- the
                                   deliberate exception to CLAUDE.md 4f.
  epoch_conflict_miou_<tag>.png    mIoU and training loss per epoch, the
                                   context for reading the cosine.

A block cosine is  sum_m cos_m |a_m||b_m| / |a||b| , so averaging it over an
epoch needs each PAIR's own norms -- feeding epoch-mean cosines and epoch-mean
norms into that formula gives a different and wrong number.  The per-module
norms are in the .npz for exactly this reason (CLAUDE.md 4f).

    python experiments/_lib/epoch_conflict_figures.py --run-dir experiments/17_epoch_conflict_semseg
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_timeline_figures import CMAP, GRID, INK, MUTED, block_of, draw

TITLE = "ScanNet vs SemanticKITTI gradient conflict, semantic segmentation"
SUB = ("cos( ∇L(scene_i, θ_t),  ∇L(frame_i, θ_t+1) )  over the shared "
       "parameters · one cosine per fixed pair, averaged per epoch")
BLUE, DARK, RED = "#2a78d6", "#0d366b", "#e34948"


def load(run_dir):
    js = sorted(glob.glob(os.path.join(run_dir, "epoch_conflict_*.json")))
    full = [p for p in js if not p.endswith("_partial.json")]
    path = (full or js)[0]
    d = json.load(open(path))
    z = np.load(path[:-len(".json")] + ".npz", allow_pickle=False)
    return d, z, path.endswith("_partial.json")


def headline(d, z, out, partial):
    ep = np.asarray(z["epoch"], int)
    w = np.asarray(z["whole_cos"], float)
    eps = sorted(set(ep.tolist()))
    mean = np.array([np.nanmean(w[ep == e]) for e in eps])
    sd = np.array([np.nanstd(w[ep == e]) for e in eps])
    n = np.array([int((ep == e).sum()) for e in eps])
    se = sd / np.sqrt(np.maximum(n, 1))

    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    ax.axhline(0, color=INK, lw=1.0, zorder=3)
    rng = np.random.RandomState(0)
    ax.scatter(ep + rng.uniform(-0.17, 0.17, size=len(ep)), w, s=3.2,
               color="#9aa7b4", alpha=0.22, lw=0, zorder=2,
               label="every pair (%d per epoch)" % int(np.median(n)))
    ax.fill_between(eps, mean - sd, mean + sd, color=BLUE, alpha=0.17, lw=0,
                    zorder=4, label="±1 sd over the epoch's pairs")
    ax.errorbar(eps, mean, yerr=se, color=DARK, lw=2.6, marker="o", ms=6.5,
                capsize=4, capthick=1.6, zorder=6,
                label="TRAIN: mean of %d pairs ±1 SE" % int(np.median(n)))
    for e, m in zip(eps, mean):
        ax.annotate("%+.4f" % m, xy=(e, m), xytext=(0, 13 if m >= 0 else -20),
                    textcoords="offset points", ha="center", fontsize=8.2,
                    color=DARK, fontweight="bold")

    # the val-pair series, measured at the SAME weights, both gradients at one
    # theta (the training pairs carry a one-step staleness; this does not)
    if "val_whole_cos" in z.files and len(z["val_whole_cos"]):
        vep = np.asarray(z["val_epoch"], int)
        vw = np.asarray(z["val_whole_cos"], float)
        veps = sorted(set(vep.tolist()))
        vmean = np.array([np.nanmean(vw[vep == e]) for e in veps])
        vn = np.array([int((vep == e).sum()) for e in veps])
        vse = np.array([np.nanstd(vw[vep == e]) for e in veps]) / np.sqrt(np.maximum(vn, 1))
        ax.errorbar(veps, vmean, yerr=vse, color=RED, lw=2.2, marker="s",
                    ms=5.5, capsize=4, capthick=1.4, ls=(0, (5, 2)), zorder=7,
                    label="VAL: mean of %d frozen pairs ±1 SE" % int(np.median(vn)))

    ax.set_xlabel("epoch  (a full sweep over the same %d fixed pairs)"
                  % d["n_pairs"], fontsize=10.5, color=INK)
    ax.set_ylabel("whole-model cosine", fontsize=10.5, color=INK)
    ax.set_xticks(eps)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7, zorder=0)
    ax.legend(loc="best", fontsize=9, frameon=True, framealpha=0.94,
              edgecolor=GRID)
    note = ("%d epochs · %d pairs · %d scored modules / %.2fM params "
            "(train mode: cpe.0 included)%s"
            % (len(eps), len(w), len(z["modules"]),
               48.437 - 0.004992, " · PARTIAL" if partial else ""))
    ax.set_title(TITLE + "\n" + SUB + "\n" + note, fontsize=11.4, color=INK,
                 loc="left", pad=14)
    fig.tight_layout()
    fig.savefig(out, dpi=165, facecolor="white")
    plt.close(fig)
    return eps, mean, se, n


def block_rows(z, modules, blocks, prefix=""):
    """Exact block cosine per pair, then the epoch mean.  (len(blocks), E).

    prefix "" reads the training pairs, "val_" the frozen val pairs; the two
    series carry identical module ordering, so the block index is shared.
    """
    ep = np.asarray(z[prefix + "epoch"], int)
    C = np.asarray(z[prefix + "cos"], float)
    A = np.asarray(z[prefix + "norm_indoor"], float)
    B = np.asarray(z[prefix + "norm_outdoor"], float)
    idx = {b: [i for i, m in enumerate(modules) if block_of(m) == b] for b in blocks}
    eps = sorted(set(ep.tolist()))
    M = np.full((len(blocks), len(eps)), np.nan)
    for bi, b in enumerate(blocks):
        col = idx[b]
        if not col:
            continue
        num = np.nansum(C[:, col] * A[:, col] * B[:, col], axis=1)
        den = np.sqrt(np.nansum(A[:, col] ** 2, axis=1)
                      * np.nansum(B[:, col] ** 2, axis=1))
        per_pair = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
        for ei, e in enumerate(eps):
            M[bi, ei] = np.nanmean(per_pair[ep == e])
    return M, eps


def miou_figure(d, out, partial):
    eps = [e["epoch"] for e in d["epochs"]]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    for key, col, lab in (("indoor", BLUE, "ScanNet (indoor)"),
                          ("outdoor", RED, "SemanticKITTI (outdoor)")):
        ax.plot(eps, [e["miou"][key]["miou"] for e in d["epochs"]], color=col,
                lw=2.4, marker="o", ms=5, label=lab)
        bx.plot(eps, [e["loss_%s" % key] for e in d["epochs"]], color=col,
                lw=2.4, marker="o", ms=5, label=lab)
    if "miou_before" in d:
        for key, col in (("indoor", BLUE), ("outdoor", RED)):
            ax.axhline(d["miou_before"][key]["miou"], color=col, lw=1.1,
                       ls=(0, (4, 3)), alpha=0.7)
    ax.set_ylabel("semantic mIoU (val32)", fontsize=10.5, color=INK)
    bx.set_ylabel("mean training loss", fontsize=10.5, color=INK)
    for a, t in ((ax, "mIoU per epoch  (dashed = random init)"),
                 (bx, "training loss per epoch")):
        a.set_xlabel("epoch", fontsize=10.5, color=INK)
        a.set_xticks(eps)
        a.set_title(t, fontsize=11, color=INK, loc="left")
        a.tick_params(colors=MUTED, labelsize=9)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.grid(True, color=GRID, lw=0.6, alpha=0.7, zorder=0)
        a.legend(fontsize=9, frameon=True, framealpha=0.94, edgecolor=GRID)
    fig.suptitle(TITLE + (" — PARTIAL" if partial else ""), fontsize=12.2,
                 color=INK, x=0.012, ha="left", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    run = os.path.abspath(a.run_dir)
    d, z, partial = load(run)
    tag = d["tag"]
    modules = [str(m) for m in np.asarray(z["modules"]).tolist()]
    print("%s: tag %s, %d epochs, %d pairs, %d modules%s"
          % (os.path.basename(run), tag, len(d["epochs"]),
             len(z["whole_cos"]), len(modules), "  PARTIAL" if partial else ""))

    eps, mean, se, n = headline(
        d, z, os.path.join(run, "epoch_conflict_%s.png" % tag), partial)
    print("  epoch_conflict_%s.png" % tag)
    for e, m, s, k in zip(eps, mean, se, n):
        print("    epoch %2d  %+.4f +- %.4f SE  (n=%d)" % (e, m, s, k))

    blocks = []
    for m in modules:
        if block_of(m) not in blocks:
            blocks.append(block_of(m))
    M, _ = block_rows(z, modules, blocks)
    has_val = "val_whole_cos" in z.files and len(z["val_whole_cos"])
    VM = block_rows(z, modules, blocks, prefix="val_")[0] if has_val else None

    # ONE colour scale for both heatmaps, so train and val can be read side by
    # side.  Drawn separately each panel picks its own 99th percentile and the
    # same colour means a different number in the two figures.
    def _p99(X):
        f = np.abs(X[np.isfinite(X)])
        return float(np.clip(np.percentile(f, 99), 0.05, 1.0)) if f.size else 0.05
    SHARED_VMAX = max(_p99(M), _p99(VM)) if has_val else _p99(M)

    note = "%d epochs × %d pairs%s" % (len(eps), d["n_pairs"],
                                            " · PARTIAL" if partial else "")
    draw(M, mean, np.asarray(eps, float), blocks,
         TITLE + " — per block, epoch means",
         ("%s\n%s   ·   %s\nrows = exact block cosine per pair, then averaged "
          "over the epoch%s" % (SUB, os.path.basename(run), note,
                                "  ·  colour scale shared with the val figure"
                                if has_val else "")),
         os.path.join(run, "epoch_conflict_blocks_%s.png" % tag),
         vmax=SHARED_VMAX,
         xlabel="epoch  (a full sweep over the same %d fixed pairs)"
                % d["n_pairs"])
    print("  epoch_conflict_blocks_%s.png" % tag)

    # --- the same heatmap for the 32 frozen val pairs -----------------------
    # Both gradients at ONE theta here, so no one-step staleness; seeds pinned
    # per pair, so the drop-path masks and the PTv3 serialization order repeat
    # every epoch (train pairs re-draw both).  Those are the only protocol
    # differences -- block definitions, module set and formula are identical.
    if has_val:
        vep = np.asarray(z["val_epoch"], int)
        vw = np.asarray(z["val_whole_cos"], float)
        veps = sorted(set(vep.tolist()))
        vmean = np.array([np.nanmean(vw[vep == e]) for e in veps])
        vn = int(np.median([int((vep == e).sum()) for e in veps]))
        draw(VM, vmean, np.asarray(veps, float), blocks,
             TITLE + " — per block, epoch means, FROZEN VAL PAIRS",
             "cos( ∇L(val scene_i, θ_t),  ∇L(val frame_i, θ_t) )  — both "
             "gradients at the SAME θ, serialization + drop-path seeds pinned"
             "\n%s   ·   %d epochs × %d frozen val pairs%s\nrows = exact "
             "block cosine per pair, then averaged over the epoch  ·  "
             "colour scale shared with the train figure (forced ±%.3f)"
             % (os.path.basename(run), len(veps), vn,
                " · PARTIAL" if partial else "", SHARED_VMAX),
             os.path.join(run, "epoch_conflict_blocks_val_%s.png" % tag),
             vmax=SHARED_VMAX,
             xlabel="epoch  (the same %d frozen val pairs every epoch)" % vn)
        print("  epoch_conflict_blocks_val_%s.png" % tag)
        for b, row in zip(blocks, VM):
            print("    %-26s val %+.4f   train %+.4f"
                  % (b, np.nanmean(row),
                     np.nanmean(M[blocks.index(b)])))

    miou_figure(d, os.path.join(run, "epoch_conflict_miou_%s.png" % tag), partial)
    print("  epoch_conflict_miou_%s.png" % tag)


if __name__ == "__main__":
    main()
