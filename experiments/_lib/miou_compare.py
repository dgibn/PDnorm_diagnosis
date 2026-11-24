"""miou_compare.py -- specialist vs joint prompted mIoU, paired per scene.

The comparison that IS legal here is within one domain, across runs: the two
runs score the SAME 32 frozen val items with the SAME shared prompted_miou(),
so the per-scene values pair up by name and the difference can be tested.

What is NOT legal, and is deliberately not drawn as one chart: ScanNet against
SemanticKITTI.  Different instance definitions (ScanNet counts wall/floor;
SemKITTI uses include_stuff=False) and different grids (0.02 vs 0.05).  The two
domains therefore get their own panel and their own axis, never a shared bar
group.  See CLAUDE.md 4d.
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8884"
GRID = "#e6e5e1"
BLUE = "#3987e5"
RED = "#e34948"
SPEC = "#4a4845"


def load(path):
    with open(path) as fh:
        return json.load(fh)


def getm(d, which, dom=None):
    v = d[which]
    if dom and dom in v:
        v = v[dom]
    return v


def paired(spec, joint):
    """{name: (specialist miou, joint miou)} over the items present in both."""
    a = {r["name"]: r["miou"] for r in spec["per_scene"]}
    b = {r["name"]: r["miou"] for r in joint["per_scene"]}
    names = [n for n in a if n in b]
    return names, np.array([a[n] for n in names]), np.array([b[n] for n in names])


def ci95(x):
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return 0.0
    return 1.96 * x.std(ddof=1) / np.sqrt(x.size)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indoor-specialist",
                    default="01_scannet_scratch/scannet_sn_scratch_bn.json")
    ap.add_argument("--outdoor-specialist",
                    default="03_semantickitti_scratch_fixed/semantickitti_sk_scratch_bn_fix.json")
    ap.add_argument("--joint",
                    default="04_joint_scannet_semantickitti/branch_conflict_nopdnorm_sn_sk.json")
    ap.add_argument("--out", default="_cross_run_figures/miou_specialist_vs_joint.png")
    args = ap.parse_args()

    J = load(args.joint)
    S = {"indoor": load(args.indoor_specialist),
         "outdoor": load(args.outdoor_specialist)}
    NAME = {"indoor": "ScanNet", "outdoor": "SemanticKITTI"}
    COL = {"indoor": BLUE, "outdoor": RED}

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRID, "font.size": 9})

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.5),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.12]))
    summary = {}

    for ax, dom in zip(axes[:2], ("indoor", "outdoor")):
        sp = getm(S[dom], "miou_after")
        jo = getm(J, "miou_after", dom)
        names, a, b = paired(sp, jo)
        d = b - a
        summary[dom] = (a, b, d, names)

        for ai, bi in zip(a, b):
            ax.plot([0, 1], [ai, bi], color=INK_MUTED, lw=0.8, alpha=0.45,
                    zorder=1)
        ax.plot(np.zeros_like(a), a, ls="none", marker="o", ms=5,
                mfc=SPEC, mec=SURFACE, mew=1.2, zorder=3, label="specialist")
        ax.plot(np.ones_like(b), b, ls="none", marker="o", ms=5,
                mfc=COL[dom], mec=SURFACE, mew=1.2, zorder=3, label="joint")
        for x, v, c in ((0, a, SPEC), (1, b, COL[dom])):
            m, e = v.mean(), ci95(v)
            ax.errorbar(x, m, yerr=e, color=INK, lw=2.2, capsize=7,
                        capthick=2.2, zorder=4)
            ax.plot(x, m, marker="_", ms=26, color=INK, mew=2.6, zorder=5)
            # Place the label clear of the cloud: above a low mean, below a
            # high one, so it never lands on the points.
            dy = -26 if m > 0.70 else 17
            ax.annotate("%.3f" % m, (x, m), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=10.5,
                        fontweight="bold", color=INK)

        ax.set_xlim(-0.42, 1.42)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["trained on\n%s alone" % NAME[dom],
                            "trained jointly\nwith the other domain"],
                           fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("prompted mask mIoU  (%d val items)" % len(names),
                      fontsize=8.5)
        ax.set_title("%s  ·  %s" % (NAME[dom], dom), loc="left",
                     fontsize=10.5, color=INK, pad=22)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower left")

    # Paired difference, the only panel where a number is being tested.
    ax = axes[2]
    ax.axvline(0, color=INK_2, lw=1.1, zorder=2)
    ypos = {"indoor": 1, "outdoor": 0}
    for dom in ("indoor", "outdoor"):
        a, b, d, names = summary[dom]
        y = ypos[dom]
        ax.plot(d, y + np.random.default_rng(0).uniform(-0.12, 0.12, d.size),
                ls="none", marker="o", ms=4.5, mfc=COL[dom], mec=SURFACE,
                mew=0.9, alpha=0.85, zorder=3)
        m, e = d.mean(), ci95(d)
        ax.errorbar(m, y + 0.26, xerr=e, color=INK, lw=2.4, capsize=7,
                    capthick=2.4, zorder=4)
        ax.plot(m, y + 0.26, marker="|", ms=20, color=INK, mew=2.6, zorder=5)
        ax.annotate("%+.3f  (95%% CI %+.3f..%+.3f)  ·  %d of %d items worse"
                    % (m, m - e, m + e, int((d < 0).sum()), d.size),
                    (m, y + 0.26), textcoords="offset points", xytext=(0, 13),
                    ha="center", fontsize=8.5, color=INK)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["SemanticKITTI", "ScanNet"], fontsize=9.5)
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlabel("per-item change from joint training  (joint − specialist)",
                  fontsize=8.5)
    ax.set_title("Paired difference, same val items", loc="left",
                 fontsize=10.5, color=INK, pad=22)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.suptitle("Does training both domains together cost each one? "
                 "prompted mIoU, specialist vs joint",
                 x=0.004, y=0.993, ha="left", fontsize=13, color=INK)
    fig.text(0.004, 0.948,
             "Each line is one of the 32 frozen val items, scored by the same shared prompted_miou() "
             "before and after. Thick bar = mean with 95% CI.\n"
             "The two domains are NEVER compared to each other: different instance definitions "
             "(ScanNet counts wall/floor as instances, SemanticKITTI uses include_stuff=False) and "
             "different grids (0.02 vs 0.05). Separate panels, separate claims.\n"
             "CONFOUND, not yet separated: the joint run alternates domains, so each domain gets "
             "~7,500 of the 15,000 steps against the specialist's ~15,000. Part of every drop below "
             "is halved exposure, not interference.\n"
             "Means here are over ITEMS (unweighted); the run-level mIoU in each JSON is weighted by "
             "instance count, so e.g. ScanNet reads 0.650 here against 0.637 there. Same data, "
             "different weighting \u2014 the paired difference is unaffected.",
             fontsize=7.6, color=INK_MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.855))

    out = args.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=185)
    plt.close(fig)
    print("-> %s" % out)
    for dom in ("indoor", "outdoor"):
        a, b, d, names = summary[dom]
        print("  %-8s specialist %.4f  joint %.4f  delta %+.4f +/- %.4f  "
              "(%d/%d worse)"
              % (dom, a.mean(), b.mean(), d.mean(), ci95(d),
                 int((d < 0).sum()), d.size))


if __name__ == "__main__":
    main()
