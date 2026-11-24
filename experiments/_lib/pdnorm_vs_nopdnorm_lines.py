#!/usr/bin/env python
"""Run 12 (PDNorm ON) vs run 11's joint arm (PDNorm OFF): whole-model gradient
conflict over the SAME parameter set.

Run 12's per-domain PDNorm parameters cannot enter a joint-vs-joint cosine --
the indoor pass contributes only the Indoor branch, the outdoor pass only the
Outdoor branch, so `_cos_pair` finds no shared names and the row reports
cos=None.  Run 12 therefore compares 165 shared layers where run 11 compares
244.  Its stored whole-model number is over a different parameter set and is
NOT comparable to run 11's.

This restricts BOTH runs to the same 165 shared layers and rebuilds the
whole-model cosine exactly (cos = Sigma cos_m |a_m| |b_m| / (|a||b|)), which is
the only like-for-like reading of "does decoupling the norms remove the
conflict or relocate it into the shared weights?".

    python pdnorm_vs_nopdnorm_lines.py
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from drift_timeline_figures import INK, MUTED, GRID, block_of, whole_model  # noqa: E402
from grad_norm_figures import smooth                                        # noqa: E402

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PD, NOPD = "#b5441f", "#2a6fd6"

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=os.path.join(EXP, "_cross_run_figures"))
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

d12 = json.load(open(os.path.join(EXP, "12_pdnorm_joint", "stitched",
                                  "branch_conflict_pdnorm_joint.json")))
d11 = json.load(open(os.path.join(EXP, "11_lockstep_triplet", "lockstep_lockstep.json")))

shared = d12["shared_layers"]
missing = [m for m in shared if m not in d11["joint_vs_joint"][-1]]
assert not missing, "run 11 is missing %d of run 12's shared layers: %s" % (len(missing), missing[:5])
print("%d shared layers, all present in both runs (run 11 also has %d per-domain norms, dropped)"
      % (len(shared), len(d11["joint_vs_joint"][-1]) - len(shared)))

s12, s11 = np.array(d12["probe_steps"]), np.array(d11["probe_steps"])
y12 = whole_model(d12["conflict"],         shared, "norm_indoor", "norm_outdoor")
y11 = whole_model(d11["joint_vs_joint"],   shared, "norm_indoor", "norm_outdoor")

# sanity: rebuilding run 11 over ALL its rows must reproduce its stored whole value
allrows = list(d11["joint_vs_joint"][-1])
reb = whole_model(d11["joint_vs_joint"], allrows, "norm_indoor", "norm_outdoor")
stored = np.array([r["cos"] for r in d11["joint_vs_joint_whole"]])
print("run 11 rebuild over all 244 rows vs stored: max |delta| = %.1e" % np.nanmax(np.abs(reb - stored)))

series = [("PDNorm ON (run 12)", s12, y12, PD), ("PDNorm OFF (run 11 joint arm)", s11, y11, NOPD)]

fig, axs = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=150)

ax = axs[0]
ax.axhline(0, color=MUTED, lw=0.9)
for lbl, x, y, c in series:
    ax.plot(x, y, color=c, lw=0.8, alpha=0.3)
    ys = smooth(y)
    ax.plot(x, ys, color=c, lw=2.3, label=lbl)
    ax.annotate("%+.3f" % ys[-1], (x[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                fontsize=8.5, color=c, va="center", fontweight="bold", annotation_clip=False)
ax.set_title("Whole model, 165 shared layers", fontsize=12, color=INK, loc="left",
             fontweight="bold", pad=20)
ax.text(0.0, 1.012, "cos( grad L_SN(theta_joint(t)),  grad L_SK(theta_joint(t)) )   "
        "- per-domain norms excluded from BOTH runs",
        transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
for i, (lbl, x, y, c) in enumerate(series):
    ax.text(0.99, 0.06 - 0.055 * i, "%s   start %+.3f - end %+.3f - mean %+.3f"
            % (lbl, y[0], y[-1], np.nanmean(y)), transform=ax.transAxes, ha="right",
            fontsize=8.5, color=c)
ax.set_ylabel("whole-model cosine  (-1 opposed / 0 unrelated / +1 aligned)", fontsize=9, color=INK)
ax.legend(frameon=False, fontsize=9, loc="upper right")

# per-block end-state: mean cosine over the last 20 probes (~1000 steps)
blocks = []
for m in shared:
    b = block_of(m)
    if b not in blocks:
        blocks.append(b)
tail = lambda rows, mods: np.nanmean(whole_model(rows[-20:], mods, "norm_indoor", "norm_outdoor"))
b12 = [tail(d12["conflict"], [m for m in shared if block_of(m) == b]) for b in blocks]
b11 = [tail(d11["joint_vs_joint"], [m for m in shared if block_of(m) == b]) for b in blocks]

ax = axs[1]
yy = np.arange(len(blocks))
ax.axvline(0, color=MUTED, lw=0.9)
ax.barh(yy - 0.2, b12, height=0.38, color=PD, label="PDNorm ON (run 12)")
ax.barh(yy + 0.2, b11, height=0.38, color=NOPD, label="PDNorm OFF (run 11)")
ax.set_yticks(yy); ax.set_yticklabels(blocks, fontsize=8)
ax.invert_yaxis()
ax.set_title("Per block, mean over the last 20 probes", fontsize=12, color=INK, loc="left",
             fontweight="bold", pad=20)
ax.text(0.0, 1.012, "exact block cosine over that block's shared parameters",
        transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
ax.set_xlabel("block cosine", fontsize=9, color=INK)
ax.legend(frameon=False, fontsize=9, loc="upper left")

for ax in axs:
    ax.grid(axis="y" if ax is axs[0] else "x", color=GRID, lw=0.6)
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_xlabel("training step", fontsize=9, color=INK)

fig.suptitle("Does decoupling the norms remove the conflict?  PDNorm ON vs OFF, shared layers only",
             fontsize=13.5, color=INK, fontweight="bold", x=0.5, y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(a.out_dir, "conflict_pdnorm_vs_nopdnorm_shared_layers.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)

print("\nblock cosine, mean of last 20 probes (shared layers only)")
print("  %-26s %>9s %9s %9s".replace(">", "") % ("block", "PDNorm", "noPDNorm", "delta"))
for b, v12, v11 in zip(blocks, b12, b11):
    print("  %-26s %+9.4f %+9.4f %+9.4f" % (b, v12, v11, v12 - v11))
print("  %-26s %+9.4f %+9.4f %+9.4f" % ("WHOLE MODEL",
      np.nanmean(y12[-20:]), np.nanmean(y11[-20:]), np.nanmean(y12[-20:]) - np.nanmean(y11[-20:])))
