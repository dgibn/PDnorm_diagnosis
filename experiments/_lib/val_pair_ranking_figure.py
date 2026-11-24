#!/usr/bin/env python
"""Which of the 32 frozen val pairs conflict most / least -- epoch-conflict runs (17, 18).

  val_pair_ranking_<tag>.png
    left : the 32 pairs ranked by their whole-model cosine averaged over all
           epochs; dot = that mean, bar = min..max over epochs, small ticks =
           each epoch.  The 5 most conflicting (most negative) are red, the 5
           least conflicting (most positive) blue.
    right: the same pairs in the same order x epoch, cell = whole-model cosine.

Pair i = (indoor val32 item i, outdoor val32 item i), 0-indexed, comment lines
skipped.  Each val pair is measured once per epoch with both gradients at one
theta and seeds pinned, so epoch-to-epoch change is change in the model.

    python experiments/_lib/val_pair_ranking_figure.py --run-dir experiments/18_epoch_conflict_ptv3head
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_timeline_figures import CMAP, GRID, INK, MUTED
from epoch_conflict_figures import load

RED, BLUE, GREY = "#e34948", "#2a78d6", "#9aa7b4"
K = 5


def items(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    run = os.path.abspath(a.run_dir)
    d, z, partial = load(run)
    tag = d["tag"]
    cfg = d["config"]
    sn = items(cfg["indoor_val_list"])
    sk = ["%s/%s" % (p.split("/")[-3], p.split("/")[-1].replace(".bin", ""))
          for p in items(cfg["outdoor_val_list"])]

    vp = np.asarray(z["val_pair"], int)
    ve = np.asarray(z["val_epoch"], int)
    vw = np.asarray(z["val_whole_cos"], float)
    pairs = sorted(set(vp.tolist()))
    eps = sorted(set(ve.tolist()))
    C = np.full((len(pairs), len(eps)), np.nan)
    for i, p in enumerate(pairs):
        for j, e in enumerate(eps):
            m = (vp == p) & (ve == e)
            if m.any():
                C[i, j] = vw[m][0]
    mean = np.nanmean(C, axis=1)
    order = np.argsort(mean)                    # most negative first
    C, mean = C[order], mean[order]
    P = [pairs[i] for i in order]
    lab = ["pair %2d  %s × %s" % (p, sn[p], sk[p]) for p in P]
    n = len(P)
    col = [RED if r < K else (BLUE if r >= n - K else GREY) for r in range(n)]

    fig = plt.figure(figsize=(17, 0.34 * n + 2.6), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 0.03], wspace=0.06,
                          left=0.2, right=0.95, top=1 - 1.3 / (0.34 * n + 2.6),
                          bottom=0.7 / (0.34 * n + 2.6))
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(n)
    lo, hi = np.nanmin(C, axis=1), np.nanmax(C, axis=1)
    ax.hlines(y, lo, hi, color=col, lw=2.2, alpha=0.45)
    for j in range(len(eps)):
        ax.scatter(C[:, j], y, s=9, color=col, alpha=0.5, lw=0, zorder=3)
    ax.scatter(mean, y, s=55, color=col, edgecolor=INK, lw=0.6, zorder=4)
    gm = float(np.nanmean(mean))
    ax.axvline(0, color=INK, lw=0.9)
    ax.axvline(gm, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(gm, -1.1, " 32-pair mean %+.4f" % gm, fontsize=8, color=MUTED,
            va="bottom")
    for r in range(n):
        ax.text(hi[r] + 0.004, r, "%+.3f" % mean[r], va="center", fontsize=7.3,
                color=col[r] if col[r] != GREY else MUTED,
                fontweight="bold" if col[r] != GREY else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=7.6, family="monospace", color=INK)
    for t, c in zip(ax.get_yticklabels(), col):
        if c != GREY:
            t.set_color(c)
            t.set_fontweight("bold")
    ax.set_ylim(n - 0.4, -1.4)
    span = np.nanmax(hi) - np.nanmin(lo)
    ax.set_xlim(np.nanmin(lo) - 0.04 * span, np.nanmax(hi) + 0.14 * span)
    ax.set_xlabel("whole-model cosine  (dot = mean over %d epochs, bar = min–max, "
                  "ticks = each epoch)" % len(eps), fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("ranked: most conflict (top, red) → least conflict (bottom, blue)",
                 fontsize=10.5, color=INK, loc="left")

    bx = fig.add_subplot(gs[0, 1], sharey=ax)
    f = np.abs(C[np.isfinite(C)])
    vmax = float(np.clip(np.percentile(f, 99), 0.02, 1.0))
    im = bx.imshow(C, aspect="auto", cmap=CMAP, vmin=-vmax, vmax=vmax,
                   interpolation="nearest",
                   extent=(eps[0] - 0.5, eps[-1] + 0.5, n - 0.5, -0.5))
    bx.set_ylim(n - 0.4, -1.4)
    bx.axhline(K - 0.5, color=INK, lw=0.8)
    bx.axhline(n - K - 0.5, color=INK, lw=0.8)
    bx.set_xticks(eps)
    bx.set_xlabel("epoch", fontsize=9, color=INK)
    bx.tick_params(axis="y", labelleft=False, length=0)
    bx.tick_params(axis="x", labelsize=8, colors=MUTED)
    bx.set_title("per epoch, same order", fontsize=10.5, color=INK, loc="left")
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 2]), extend="both")
    cb.set_label("whole-model cosine, clipped ±%.3f  (red = opposed, blue = aligned)"
                 % vmax, fontsize=8)
    cb.ax.tick_params(labelsize=7)

    H = 0.34 * n + 2.6
    fig.suptitle("Which frozen val pairs conflict most and least — %s%s"
                 % (os.path.basename(run), " (PARTIAL)" if partial else ""),
                 x=0.2, ha="left", y=1 - 0.3 / H, fontsize=13.5, color=INK,
                 fontweight="bold")
    fig.text(0.2, 1 - 0.68 / H,
             "cos( ∇L(val scene_i, θ_e), ∇L(val frame_i, θ_e) ) — both gradients at "
             "the same θ, seeds pinned, model not updated · pair i = indoor val32 "
             "item i × outdoor val32 item i (0-indexed)",
             fontsize=8.5, color=MUTED, ha="left", va="top")
    out = os.path.join(run, "val_pair_ranking_%s.png" % tag)
    fig.savefig(out, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", out)
    print("rank pair  mean     min      max     ep0      last   indoor × outdoor")
    for r in range(n):
        print("%3d  %3d  %+.4f  %+.4f  %+.4f  %+.4f  %+.4f  %s × %s"
              % (r + 1, P[r], mean[r], lo[r], hi[r], C[r, 0], C[r, -1],
                 sn[P[r]], sk[P[r]]))


if __name__ == "__main__":
    main()
