"""conflict_heatmap_full.py -- the per-layer conflict trace, every probe, every layer.

One cell = cos( grad(ScanNet), grad(SemanticKITTI) ) for one layer group at one
probe step, taken at the SAME weights.  Rows are every layer group the run
stored, in forward-pass order; columns are every probe from step 0 to the last.

Unbinned on purpose.  branch_conflict_figures.py --summarize draws a readable
version that bins steps and clips colour; this is the full-resolution twin, so
a short-lived event is not averaged away.

    python experiments/_lib/conflict_heatmap_full.py \
        experiments/04_joint_scannet_semantickitti/branch_conflict_nopdnorm_sn_sk.json
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8884"
GRID = "#e6e5e1"
BLUE = "#3987e5"
RED = "#e34948"
NEUTRAL = "#f2f1ee"
CMAP = LinearSegmentedColormap.from_list(
    "conflict", [(0.0, RED), (0.5, NEUTRAL), (1.0, BLUE)])

ORDER = [
    ("input_encoder", "input"),
    ("backbone.embedding", "embed"),
    ("backbone.enc.enc0", "enc"), ("backbone.enc.enc1", "enc"),
    ("backbone.enc.enc2", "enc"), ("backbone.enc.enc3", "enc"),
    ("backbone.enc.enc4", "enc"),
    ("backbone.proj_layers", "proj"),
    ("backbone.ups", "up"),
    ("backbone.dec3", "dec"), ("backbone.dec2", "dec"),
    ("backbone.dec1", "dec"), ("backbone.dec0", "dec"),
    ("merge", "merge"),
    ("iou_", "head"), ("mask_", "head"), ("text_", "head"),
]


def fwd_sort(layers):
    def key(m):
        for i, (pref, _) in enumerate(ORDER):
            if m.startswith(pref):
                return (i, m)
        return (len(ORDER), m)
    return sorted(layers, key=key)


def section(m):
    for pref, lab in ORDER:
        if m.startswith(pref):
            return lab
    return "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--clip", type=float, default=0.6)
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()

    d = json.load(open(args.json))
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.json))
    tag = d.get("tag", "run")
    steps = np.asarray(d["probe_steps"], dtype=float)
    recs = d["conflict"]
    # A *_partial.json written mid-run has no "layers" key -- derive the row set
    # from the probe records themselves so a live run can still be drawn.
    layers = d.get("layers")
    if not layers:
        seen = []
        for r in recs:
            for k in (r or {}):
                if k not in seen:
                    seen.append(k)
        layers = seen
    rows = fwd_sort(list(layers))

    M = np.full((len(rows), len(steps)), np.nan)
    for j, r in enumerate(recs):
        if not r:
            continue
        for i, L in enumerate(rows):
            c = (r.get(L) or {}).get("cos")
            if c is not None:
                M[i, j] = c
    mean_t = np.nanmean(M, axis=0)
    frac_neg = np.nanmean(M < 0, axis=0)

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRID, "font.size": 9})

    fig = plt.figure(figsize=(15.2, 2.6 + len(rows) * 0.207))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, len(rows) * 0.40],
                          hspace=0.055, left=0.175, right=0.985,
                          top=0.872, bottom=0.088)

    # Top: the whole-model summary, so the heatmap below has a reference line.
    ax0 = fig.add_subplot(gs[0])
    ax0.axhline(0, color=INK_MUTED, lw=0.9)
    ax0.plot(steps, mean_t, color=INK, lw=2.0, label="mean cosine over layers")
    ax0.plot(steps, frac_neg, color=RED, lw=2.0, alpha=0.75,
             label="fraction of layers in conflict (cos < 0)")
    ax0.set_xlim(steps.min(), steps.max())
    ax0.set_ylabel("cosine / fraction", fontsize=8)
    ax0.yaxis.grid(True, color=GRID, lw=0.8)
    ax0.set_axisbelow(True)
    ax0.tick_params(labelbottom=False, length=0, labelsize=8)
    for s in ax0.spines.values():
        s.set_visible(False)
    ax0.legend(frameon=False, fontsize=8, ncol=2,
               loc="lower right", bbox_to_anchor=(1.0, 1.005))

    # Bottom: every layer x every probe.
    ax = fig.add_subplot(gs[1])
    im = ax.imshow(M, aspect="auto", cmap=CMAP,
                   norm=TwoSlopeNorm(vmin=-args.clip, vcenter=0.0, vmax=args.clip),
                   interpolation="nearest",
                   extent=[steps.min(), steps.max(), len(rows) - 0.5, -0.5])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.replace("backbone.", "").replace("input_encoder.", "in.")
                        for r in rows], fontsize=7, color=INK_2)
    ax.set_xlabel("training step", fontsize=9)
    ax.tick_params(length=0, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    prev = None
    for y, r in enumerate(rows):
        sec = section(r)
        if prev is not None and sec != prev:
            ax.axhline(y - 0.5, color=INK_MUTED, lw=0.7, alpha=0.6)
        prev = sec

    cax = fig.add_axes([0.175, 0.040, 0.22, 0.008])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("cos( grad(ScanNet), grad(SemanticKITTI) )  —  red = conflict",
                 fontsize=7.5, color=INK_2)
    cb.ax.tick_params(labelsize=7, length=0, colors=INK_2)
    cb.outline.set_visible(False)

    nb = int(np.isnan(M).sum())
    fig.suptitle("Gradient conflict between the two domains  ·  %s  ·  all %d layers "
                 "× all %d probes (steps %d–%d)"
                 % (tag, len(rows), len(steps), steps.min(), steps.max()),
                 x=0.004, y=0.992, ha="left", fontsize=12.5, color=INK)
    fig.text(0.004, 0.962,
             "Both gradients are taken at the SAME weights on one fixed held-out sample per domain, "
             "every %d steps, in eval() so the probe does not move the model.  +1 = the two domains want "
             "the same update, 0 = unrelated, −1 = directly opposed.\n"
             "Unbinned: one column per probe, no averaging.  Rows in forward-pass order with rules between "
             "architecture sections.  Colour clipped at ±%.1f.%s\n"
             "This is domain-vs-domain, NOT joint-vs-specialist — a specialist comparison over time would "
             "need joint weights at intermediate steps, and only the final checkpoint was kept."
             % (int(steps[1] - steps[0]) if len(steps) > 1 else 0, args.clip,
                ("  %d empty cells (probe skipped or layer not co-active)." % nb) if nb else ""),
             fontsize=7.4, color=INK_MUTED, ha="left", va="top")

    name = args.out_name or ("conflict_heatmap_full_%s.png" % tag)
    p = os.path.join(out_dir, name)
    fig.savefig(p, dpi=175)
    plt.close(fig)
    print("-> %s" % p)
    print("   %d layers x %d probes, steps %d..%d, %d empty cells"
          % (len(rows), len(steps), steps.min(), steps.max(), nb))
    print("   mean cos: start %+.3f  mid %+.3f  end %+.3f"
          % (mean_t[0], mean_t[len(mean_t) // 2], mean_t[-1]))


if __name__ == "__main__":
    main()
