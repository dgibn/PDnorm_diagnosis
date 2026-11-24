#!/usr/bin/env python
"""Prompted-mIoU figures.

Two figures, both from the result JSONs already on disk (CPU, seconds):

  1. run 11 lockstep triplet - joint / ScanNet-only / SemKITTI-only on each
     domain's frozen val32, before and after 15,000 steps, with the per-scene
     spread drawn on top of each bar.
       -> 11_lockstep_triplet/miou_lockstep.png

  2. the joint model's mIoU across the gradient-conflict runs that have one
     (04 control, 10 replicate, 09 outdoor-scaled, 11 lockstep), with the
     04-vs-10 replicate difference drawn as a noise band.
       -> _cross_run_figures/miou_joint_by_run.png

    python miou_figures.py                     # both
    python miou_figures.py --only lockstep     # or --only by-run

NOTE prompted_miou() prompts one group per GROUND-TRUTH instance; this is not
the segment-everything mIoU of CLAUDE.md section 4, and indoor/outdoor numbers
are not comparable to each other (different instance definitions and grids,
section 4d).  Compare within a panel only.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from drift_timeline_figures import INK, MUTED, GRID   # noqa: E402
from grad_norm_figures import SN, SK, SURF            # noqa: E402

EXP = os.path.dirname(os.path.abspath(__file__)).rsplit("/_lib", 1)[0]
JOINT = "#6250d6"                       # same slot the conflict lines use

ap = argparse.ArgumentParser()
ap.add_argument("--exp-dir", default=EXP)
ap.add_argument("--only", choices=["lockstep", "by-run"], default=None)
a = ap.parse_args()


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def finish(ax):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


# --------------------------------------------------------------- figure 1
def fig_lockstep():
    run = os.path.join(a.exp_dir, "11_lockstep_triplet")
    p = os.path.join(run, "lockstep_lockstep.json")
    partial = not os.path.exists(p)
    d = load(p[:-5] + "_partial.json" if partial else p)
    if d is None:
        print("no run-11 json, skipping lockstep figure")
        return
    arms = [("joint", "joint", JOINT),
            ("scannet_only", "ScanNet-only", SN),
            ("semkitti_only", "SemKITTI-only", SK)]
    panels = [("indoor", "ScanNet  -  32 val scenes", SN),
              ("outdoor", "SemanticKITTI  -  32 val frames (seq 08)", SK)]
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=150)
    fig.patch.set_facecolor("white")
    for ax, (dom, title, domcol) in zip(axs, panels):
        base = d["miou_before"]["joint"][dom]["miou"]
        spread = []
        for i, (arm, lab, col) in enumerate(arms):
            v = d["miou_after"][arm][dom]
            ax.bar(i, v["miou"], width=0.62, color=col, alpha=0.88,
                   edgecolor=col, linewidth=0)
            per = np.array([s["miou"] for s in v["per_scene"]])
            x = i + (rng.random(per.size) - 0.5) * 0.30
            ax.scatter(x, per, s=11, color=INK, alpha=0.40, linewidths=0, zorder=3)
            ax.annotate("%.3f" % v["miou"], (i, v["miou"]), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=11,
                        color=INK, fontweight="bold")
            spread.append("%.2f  %.2f  %.2f"
                          % (per.min(), np.median(per), per.max()))
        ax.axhline(base, color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.annotate("random init  %.3f" % base, (-0.55, base), xytext=(0, 5),
                    textcoords="offset points", ha="left", fontsize=8, color=MUTED,
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=1.5))
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(["%s\n%s" % (l, sp) for (_, l, _), sp in zip(arms, spread)],
                           fontsize=10, color=INK)
        ax.text(0.5, -0.145, "per-scene  min   median   max", transform=ax.transAxes,
                ha="center", fontsize=8, color=MUTED)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=12, color=INK, loc="left",
                     fontweight="bold", pad=22)
        ax.text(0.0, 1.012, "evaluated on %d GT instances"
                % d["miou_after"]["joint"][dom]["n_instances"],
                transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
        finish(ax)
    axs[0].set_ylabel("prompted mask mIoU  (one prompt group per GT instance)",
                      fontsize=10, color=INK)
    fig.suptitle("Run 11 lockstep triplet: mIoU after 15,000 steps from one shared init%s"
                 % ("  -  PARTIAL" if partial else ""),
                 fontsize=15, color=INK, fontweight="bold", x=0.035, ha="left", y=0.985)
    fig.text(0.035, 0.945,
             "All three models start from the same weights and take the same number of steps on the same LR schedule; the joint arm alternates ScanNet / SemanticKITTI samples.",
             fontsize=9, color=MUTED, ha="left", va="top")
    fig.text(0.035, 0.912,
             "Dots are individual val scenes.  The two panels are NOT comparable to each other "
             "(different instance definitions and grids, CLAUDE.md 4d).",
             fontsize=9, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.875))
    out = os.path.join(run, "miou_lockstep.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


# --------------------------------------------------------------- figure 2
def fig_by_run():
    runs = [
        ("04_joint_scannet_semantickitti/branch_conflict_nopdnorm_sn_sk.json",
         "04\ncontrol\nnative geometry", False),
        ("10_joint_specialist_drift/branch_conflict_drift_tl.json",
         "10\nreplicate of 04\nnative geometry", False),
        ("09_scaled_outdoor_to_indoor/branch_conflict_scale_out2in.json",
         "09\noutdoor coords x0.0841\ngrid co-scaled", False),
        ("11_lockstep_triplet/lockstep_lockstep.json",
         "11\nlockstep\nno-00 train list", True),
    ]
    rows = []
    for rel, lab, is_lockstep in runs:
        d = load(os.path.join(a.exp_dir, rel))
        if d is None:
            print("missing", rel, "- skipping")
            continue
        m = d["miou_after"]["joint"] if is_lockstep else d["miou_after"]
        rows.append((lab, m["indoor"], m["outdoor"], is_lockstep))
    if not rows:
        return
    ctrl = [r for r in rows if r[0].startswith(("04", "10"))]
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=150)
    fig.patch.set_facecolor("white")
    for ax, (dom, idx, col, title) in zip(axs, [
            ("indoor", 1, SN, "ScanNet  -  32 val scenes"),
            ("outdoor", 2, SK, "SemanticKITTI  -  32 val frames (seq 08)")]):
        vals = [r[idx]["miou"] for r in rows]
        if len(ctrl) == 2:
            lo, hi = sorted(c[idx]["miou"] for c in ctrl)
            ax.axhspan(lo, hi, color=MUTED, alpha=0.16, lw=0, zorder=0)
            ax.text(0.99, 0.90, "grey band = 04-vs-10 replicate spread  %.3f" % (hi - lo),
                    transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
        for i, (lab, _, _, is_lock) in enumerate(rows):
            ax.bar(i, vals[i], width=0.60, color=col,
                   alpha=0.45 if i < 2 else 0.88, lw=0, zorder=2)
            ax.annotate("%.3f" % vals[i], (i, vals[i]), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=11,
                        color=INK, fontweight="bold", zorder=4)
            per = np.array([t["miou"] for t in rows[i][idx]["per_scene"]])
            ax.scatter(i + (rng.random(per.size) - 0.5) * 0.30, per, s=10,
                       color=INK, alpha=0.35, linewidths=0, zorder=3)
            if len(ctrl) == 2 and i >= 2:
                dlt = vals[i] - np.mean([c[idx]["miou"] for c in ctrl])
                ax.annotate("%+.3f vs control" % dlt, (i, 0.012), ha="center",
                            fontsize=8, color=INK, zorder=4)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[0] for r in rows], fontsize=9, color=INK)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=12, color=INK, loc="left",
                     fontweight="bold", pad=10)
        finish(ax)
    axs[0].set_ylabel("prompted mask mIoU, joint model after 15,000 steps",
                      fontsize=10, color=INK)
    for ax, idx in zip(axs, (1, 2)):
        ax.text(0.99, 0.955, "dots = individual val scenes", transform=ax.transAxes,
                ha="right", fontsize=8, color=MUTED)
    fig.suptitle("Joint-model mIoU across the gradient-conflict runs",
                 fontsize=15, color=INK, fontweight="bold", x=0.035, ha="left", y=0.985)
    fig.text(0.035, 0.945,
             "Run 08 (the other scaling arm, indoor coords x11.885) was cancelled at step 11,000 and has no mIoU at all.",
             fontsize=9, color=MUTED, ha="left", va="top")
    fig.text(0.035, 0.912,
             "Run 11 trained on the no-00 SemanticKITTI list (916 frames, not 1,201), so its outdoor bar is not strictly comparable to 04 / 09 / 10.",
             fontsize=9, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.875))
    out_dir = os.path.join(a.exp_dir, "_cross_run_figures")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "miou_joint_by_run.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if a.only in (None, "lockstep"):
    fig_lockstep()
if a.only in (None, "by-run"):
    fig_by_run()
