#!/usr/bin/env python
"""Whole-model gradient norms ||g1||, ||g2|| for the three comparisons of run 10 or 11.

    python whole_model_grad_norm_figure.py --run-dir ../10_joint_specialist_drift --tag drift_tl
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from drift_timeline_figures import INK, MUTED, GRID
from grad_norm_figures import smooth, SMOOTH, SN, SK, SURF, load_norms

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--tag", default="lockstep")
a = ap.parse_args()
steps, _, _, whole, source = load_norms(a.run_dir, a.tag)
run = os.path.basename(os.path.normpath(a.run_dir))
g = lambda dom, k: whole[dom][k]
SPEC = "#6250d6"
comps = [
    ("Joint vs joint", [(g("indoor", "norm_joint"), SN, "-", "‖g₁‖  ScanNet on joint"),
                        (g("outdoor", "norm_joint"), SK, "-", "‖g₂‖  SemKITTI on joint")]),
    ("SemKITTI: joint vs specialist", [(g("outdoor", "norm_joint"), SK, "-", "‖g₁‖  joint"),
                                       (g("outdoor", "norm_specialist"), SPEC, (0, (4, 2)), "‖g₂‖  SemKITTI specialist")]),
    ("ScanNet: joint vs specialist", [(g("indoor", "norm_joint"), SN, "-", "‖g₁‖  joint"),
                                      (g("indoor", "norm_specialist"), SPEC, (0, (4, 2)), "‖g₂‖  ScanNet specialist")]),
]
ymax = max(np.nanmax(y) for _, ls in comps for y, *_ in ls) * 1.05
fig, axs = plt.subplots(1, 3, figsize=(20, 5.6), dpi=150, sharey=True)
for ax, (title, lines) in zip(axs, comps):
    for y, col, ls, lab in lines:
        ax.plot(steps, y, color=col, lw=0.7, alpha=0.3)
        ys = smooth(y)
        ax.plot(steps, ys, color=col, lw=2.2, ls=ls, label=lab)
        ax.annotate("%.1f" % ys[-1], (steps[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="center", annotation_clip=False)
    ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=12, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel("training step", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
axs[0].set_ylabel("whole-model gradient norm ‖g‖₂", fontsize=9, color=INK)
fig.suptitle("Whole-model gradient norms over training (%s)" % run, x=0.01, ha="left",
             fontsize=14, color=INK, fontweight="bold")
fig.text(0.01, 0.905, source + " · norm over all 49.3M parameters · raw probe gradient, before clipping (training clips "
         "each step to 1.0) · same fixed val cloud per domain at every probe · bold = running median of "
         "%d probes, faint = raw, end value labelled" % SMOOTH, fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0, 0.985, 0.89))
out = os.path.join(a.run_dir, "grad_norm_whole_model_%s.png" % a.tag)
fig.savefig(out, facecolor=SURF)
print("wrote", out)
for title, lines in comps:
    print(title, " | ".join("%s start %.1f end %.1f" % (lab, smooth(y)[0], smooth(y)[-1]) for y, _, _, lab in lines))
