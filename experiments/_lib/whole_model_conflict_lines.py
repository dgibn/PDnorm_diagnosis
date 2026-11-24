#!/usr/bin/env python
"""Whole-model gradient-conflict lines: cos(g1, g2) over training, 3 comparisons.

    cos = g1·g2 / (‖g1‖‖g2‖) over all 49.3M parameters (no layer averaging).
    Reads run 11's lockstep_<tag>[_partial].json (all models at step t).

    python whole_model_conflict_lines.py --run-dir ../11_lockstep_triplet --tag lockstep
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from drift_timeline_figures import INK, MUTED, GRID   # noqa: E402
from grad_norm_figures import smooth, SMOOTH, SN, SK, SURF   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--tag", default="lockstep")
a = ap.parse_args()
p = os.path.join(a.run_dir, "lockstep_%s.json" % a.tag)
partial = not os.path.exists(p)
d = json.load(open(p[:-5] + "_partial.json" if partial else p))
steps = np.array(d["probe_steps"])
arr = lambda rows: np.array([np.nan if r["cos"] is None else r["cos"] for r in rows])
comps = [
    ("Joint vs joint", "cos( ∇L_SN(θ_joint(t)),  ∇L_SK(θ_joint(t)) )", arr(d["joint_vs_joint_whole"]), "#6250d6"),
    ("SemanticKITTI: joint vs specialist", "cos( ∇L_SK(θ_joint(t)),  ∇L_SK(θ_SK-only(t)) )",
     arr(d["drift_whole"]["outdoor"]), SK),
    ("ScanNet: joint vs specialist", "cos( ∇L_SN(θ_joint(t)),  ∇L_SN(θ_SN-only(t)) )",
     arr(d["drift_whole"]["indoor"]), SN),
]
lim = max(0.2, max(np.nanmax(np.abs(y)) for *_, y, _ in comps) * 1.08)
fig, axs = plt.subplots(1, 3, figsize=(20, 5.6), dpi=150, sharey=True)
for ax, (title, sub, y, col) in zip(axs, comps):
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.plot(steps, y, color=col, lw=0.8, alpha=0.35)
    ys = smooth(y)
    ax.plot(steps, ys, color=col, lw=2.2)
    ax.annotate("%+.3f" % ys[-1], (steps[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                fontsize=8, color=INK, va="center", annotation_clip=False)
    ax.set_ylim(-lim, lim)
    ax.set_title(title, fontsize=12, color=INK, loc="left", fontweight="bold", pad=20)
    ax.text(0.0, 1.012, sub, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    ax.text(0.99, 0.03, "start %+.3f · end %+.3f · mean %+.3f"
            % (y[0], y[-1], np.nanmean(y)), transform=ax.transAxes, ha="right",
            fontsize=8.5, color=INK)
    ax.set_xlabel("training step", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("whole-model cosine  (−1 opposed · 0 unrelated · +1 aligned)", fontsize=9, color=INK)
run = os.path.basename(os.path.normpath(a.run_dir))
fig.suptitle("Whole-model gradient conflict over training (%s)%s"
             % (run, "  —  PARTIAL, up to step %d" % steps[-1] if partial else ""),
             x=0.01, ha="left", fontsize=14, color=INK, fontweight="bold")
fig.text(0.01, 0.905, "all models at the same step t (lockstep) · cosine over all 49.3M parameters "
         "(gradient-weighted, not a layer average) · fixed probe cloud and serialization seed · "
         "bold = running median of %d probes, faint = raw, end value labelled" % SMOOTH,
         fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0, 0.985, 0.86))
out = os.path.join(a.run_dir, "conflict_lines_whole_model_%s.png" % a.tag)
fig.savefig(out, facecolor=SURF)
print("wrote", out, "(%d probes%s)" % (len(steps), ", partial" if partial else ""))
