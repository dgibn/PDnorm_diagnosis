#!/usr/bin/env python
"""Figures for tools/grid_scaled_sweep.py -- nine PNGs, one per (cloud x K).

Same grammar as mIOUS.ipynb cell 8 so the two experiments can be read side by side:
three bars per configuration, in the order native -> recentred -> recentred+scaled,
each adding one change to the bar on its left. What differs is the third bar's
meaning: here the voxel grid was scaled with the coordinates, so the bar is the
coordinate magnitude alone and not a different voxelisation.
"""

import os

import matplotlib
matplotlib.use("Agg")           # compute node, no display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle

DARK = False

# Categorical slots 1-3 of the documented palette, used verbatim. The hue follows the
# ENTITY, not the bar position, and matches cell 8: native blue, centred aqua, scaled
# orange -- so a bar that means the same thing in the other experiment is the same
# colour here. Aqua sits under 3:1 on the light surface, so the relief rule applies:
# every bar carries a visible direct label and the table repeats every number.
PAL3 = dict(
    light=dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e3e2de",
               none="#b8b7b1", series=["#2a78d6", "#1baf7a", "#eb6834"],
               whisker="#0b0b0b"),
    dark=dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#3a3a38",
              none="#6b6a65", series=["#3987e5", "#199e70", "#d95926"],
              whisker="#f0efec"),
)["dark" if DARK else "light"]

COND_LABEL = {"native":  "native geometry",
              "centred": "recentred only (scale 1.0)",
              "scaled":  "recentred + coords and grid × s"}


def config_label(ckpt, branch, cloud):
    if ckpt == "SNAP-C":
        return f"{branch}\nbranch" + ("\n(native)" if branch == cloud else "")
    return ckpt.replace("SNAP-", "SNAP-\n")


def _bar2(ax, x0, w, h, color, r_px=4):
    """A bar with a rounded top, in data coordinates with a pixel-sized radius."""
    r_px *= ax.figure.dpi / 100.0
    if h <= 0:
        return
    o = ax.transData.inverted().transform
    (xa, ya), (xb, yb) = o((0, 0)), o((r_px, r_px))
    rx, ry = min(abs(xb - xa), w / 2), min(abs(yb - ya), abs(h))
    verts = [(x0, 0), (x0, h - ry), (x0, h), (x0 + rx, h),
             (x0 + w - rx, h), (x0 + w, h), (x0 + w, h - ry), (x0 + w, 0), (x0, 0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def draw_all(RUNS, clouds, repeats, PROBE_FILE, DOMAINS, CONFIGS, CONDITIONS, TOPK):
    scorable = [r for r in RUNS.values() if r["scorable"] and r["top1"]]
    peak = max(max(v for v in r[f"top{k}"] if v is not None)
               for r in scorable for k in TOPK)
    ymax = float(np.ceil(peak * 1.12 * 20) / 20)        # derived, never typed
    print(f"\ntallest bar {peak:.4f} -> shared y-ceiling {ymax:.2f}")

    for cloud in clouds:
        for k in TOPK:
            _plot(RUNS, cloud, k, ymax, repeats, PROBE_FILE, CONFIGS, CONDITIONS)


def _plot(RUNS, cloud, k, ymax, repeats, PROBE_FILE, CONFIGS, CONDITIONS):
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=200)
    fig.patch.set_facecolor(PAL3["surface"]); ax.set_facecolor(PAL3["surface"])
    xs = [i + (0.9 if i >= 3 else 0) for i in range(len(CONFIGS))]
    ax.set_xlim(-0.8, xs[-1] + 0.8); ax.set_ylim(0, ymax)       # before _bar2()

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=PAL3["grid"], lw=0.8, ls="-")
    ax.xaxis.grid(False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(PAL3["grid"]); ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", length=0, labelsize=8.5, colors=PAL3["ink2"])

    gw, gap = 0.80, 0.035
    bw = (gw - gap * (len(CONDITIONS) - 1)) / len(CONDITIONS)
    for x, (ck, br) in zip(xs, CONFIGS):
        for ci, cond in enumerate(CONDITIONS):
            r = RUNS[f"{cloud}|{ck}|{br or cloud}|{cond}"]
            x0 = x - gw / 2 + ci * (bw + gap)
            if not r["scorable"]:
                ax.add_patch(Rectangle((x0, 0), bw, ymax * 0.045, facecolor="none",
                                       edgecolor=PAL3["none"], hatch="///", lw=0.7,
                                       zorder=3))
                ax.text(x0 + bw / 2, ymax * 0.062, "n/a", ha="center", va="bottom",
                        fontsize=7.5, color=PAL3["ink2"], zorder=6)
                continue
            v = r[f"top{k}"]
            m = float(np.mean(v))
            _bar2(ax, x0, bw, m, PAL3["series"][ci])
            lo, hi = min(v), max(v)
            if hi > lo:
                ax.plot([x0 + bw / 2] * 2, [lo, hi], color=PAL3["whisker"], lw=1.3, zorder=5)
                for y in (lo, hi):
                    ax.plot([x0 + bw * 0.3, x0 + bw * 0.7], [y, y],
                            color=PAL3["whisker"], lw=1.3, zorder=5)
            # Three narrow bars put three labels within ~0.25 data units of each other;
            # lifting the middle one separates it from both neighbours at once.
            lift = 0.055 if ci == 1 else 0.02
            ax.text(x0 + bw / 2, max(hi, m) + ymax * lift, f"{m:.3f}", ha="center",
                    va="bottom", fontsize=7.0, color=PAL3["ink2"], zorder=6)

    ax.set_xticks(xs)
    ax.set_xticklabels([config_label(ck, br or cloud, cloud) for ck, br in CONFIGS],
                       fontsize=8.5, color=PAL3["ink2"], linespacing=1.35)
    ax.set_yticks(np.arange(0, ymax + 0.001, 0.1))
    ax.set_ylabel(f"Top-{k} mIoU", fontsize=9.5, color=PAL3["ink2"])
    for lo_i, hi_i, cap in ((0, 2, "SNAP-C · branch swept"),
                            (3, 5, "native branch · checkpoint swept")):
        ax.text((xs[lo_i] + xs[hi_i]) / 2, -0.205, cap, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8.5, color=PAL3["ink"])

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=PAL3["series"][i], edgecolor="none")
               for i in range(len(CONDITIONS))]
    ax.legend(handles, [COND_LABEL[c] for c in CONDITIONS],
              loc="upper left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5,
              labelcolor=PAL3["ink2"], handlelength=1.1, handleheight=1.1,
              ncol=len(CONDITIONS), columnspacing=1.4)

    probe = os.path.basename(PROBE_FILE[cloud].rstrip("/"))
    ax.set_title(f"Top-{k} mIoU — {cloud} point cloud, coordinates and voxel grid scaled together",
                 fontsize=11.5, color=PAL3["ink"], loc="left", pad=22)
    ax.text(0, 1.02, f"{probe}  ·  cloud keeps its own grid under every branch  ·  "
                     f"scaled multiplies coords AND grid by s, so the voxelisation is "
                     f"unchanged  ·  mean of {repeats} runs, whisker = min–max",
            transform=ax.transAxes, fontsize=8.5, color=PAL3["ink2"], va="bottom")

    fig.subplots_adjust(bottom=0.26)
    out = f"plots/mious_gridscaled_top{k}_{cloud.lower()}_cloud.png"
    fig.savefig(out, dpi=200, facecolor=PAL3["surface"], bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")
