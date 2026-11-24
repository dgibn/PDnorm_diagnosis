"""specialist_drift_heatmap.py -- joint-vs-specialist drift as a heatmap, ALL layers.

Rows are the 244 measured modules in forward-pass order, columns are the two
domains.  Cell = cos( grad(domain, theta_joint), grad(domain, theta_specialist) )
at the FINAL weights of each run.

There is no time axis here and there cannot be one from the artefacts on disk:
train_branch_conflict.save_checkpoint() writes every periodic save to the SAME
path with os.replace(), so only the last set of joint weights survives.  A
step-resolved version of this figure needs a joint run that archives snapshots.

    python experiments/_lib/specialist_drift_heatmap.py \
        experiments/06_specialist_drift/specialist_drift_sn_sk.json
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

# Diverging: two hues, neutral grey midpoint, no hue at zero.
CMAP = LinearSegmentedColormap.from_list(
    "drift", [(0.0, RED), (0.5, NEUTRAL), (1.0, BLUE)])

# Forward-pass order.  Anything unmatched falls to the end, so a renamed
# module shows up rather than being silently dropped.
ORDER = [
    ("input_encoder", "input encoder"),
    ("backbone.embedding", "embedding"),
    ("backbone.enc.enc0", "encoder 0"),
    ("backbone.enc.enc1", "encoder 1"),
    ("backbone.enc.enc2", "encoder 2"),
    ("backbone.enc.enc3", "encoder 3"),
    ("backbone.enc.enc4", "encoder 4"),
    ("backbone.proj_layers", "proj"),
    ("backbone.ups", "upsample"),
    ("backbone.dec3", "decoder 3"),
    ("backbone.dec2", "decoder 2"),
    ("backbone.dec1", "decoder 1"),
    ("backbone.dec0", "decoder 0"),
    ("merge", "merge / mask decoder"),
    ("iou_", "iou head"),
    ("mask_", "mask head"),
    ("text_", "text head"),
]


def forward_sort(modules):
    def key(m):
        for i, (pref, _) in enumerate(ORDER):
            if m.startswith(pref):
                return (i, m)
        return (len(ORDER), m)
    return sorted(modules, key=key)


def section_of(m):
    for pref, label in ORDER:
        if m.startswith(pref):
            return label
    return "other"


def panel(ax, rows, data, sig, klass, vlim, show_cbar_src):
    n = len(rows)
    im = ax.imshow(data, aspect="auto", cmap=CMAP,
                   norm=TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim),
                   interpolation="nearest")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ScanNet\nvs its specialist",
                        "SemanticKITTI\nvs its specialist"], fontsize=8)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(range(n))
    ABBR = {"LayerNorm": "LN", "BatchNorm1d": "BN", "Linear": "Lin",
            "Conv1d": "Conv", "Embedding": "Emb", "Parameter": "P"}
    labels, is_norm = [], []
    for m in rows:
        c = klass.get(m, "")
        is_norm.append("Norm" in c)
        short = m.replace("backbone.", "").replace("input_encoder.", "in.")
        labels.append(("%s  %s" % (short, ABBR.get(c, c))) if c else short)
    ax.set_yticklabels(labels, fontsize=5.4, color=INK_2)
    # Norm layers are the thing most often asked about -- make them findable
    # without reading every row.
    for lab, nrm in zip(ax.get_yticklabels(), is_norm):
        if nrm:
            lab.set_color(INK)
            lab.set_fontweight("bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    # A dot marks a cell whose 95% CI clears zero.  Everything without one
    # carries no claim -- that is most of the figure, and it is the result.
    ys, xs = np.where(sig)
    ax.plot(xs, ys, ls="none", marker="o", ms=1.9, mfc=INK, mec="none", zorder=3)

    # Value-label anything the colour scale had to clip.
    for y in range(n):
        for x in range(2):
            v = data[y, x]
            if abs(v) > vlim:
                ax.text(x, y, "%+.2f" % v, ha="center", va="center",
                        fontsize=5.2, color="#ffffff", fontweight="bold",
                        zorder=4)

    # Thin separators between architecture sections.
    prev = None
    for y, m in enumerate(rows):
        sec = section_of(m)
        if prev is not None and sec != prev:
            ax.axhline(y - 0.5, color=INK_MUTED, lw=0.6, alpha=0.55)
        prev = sec
    ax.set_xlim(-0.5, 1.5)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--panels", type=int, default=3)
    ap.add_argument("--clip", type=float, default=0.12,
                    help="colour-scale limit; cells beyond it are value-labelled")
    args = ap.parse_args()

    d = json.load(open(args.json))
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.json))
    klass = d.get("module_class", {})
    doms = ("indoor", "outdoor")
    mods = forward_sort(list(d["domains"]["indoor"]["modules"]))

    cos = np.array([[d["domains"][dm]["modules"][m]["cos"] for dm in doms]
                    for m in mods], dtype=float)
    sig = np.array([[bool(d["domains"][dm]["modules"][m]["significant"])
                     for dm in doms] for m in mods], dtype=bool)

    chunks = np.array_split(np.arange(len(mods)), args.panels)
    tallest = max(len(c) for c in chunks)

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRID, "font.size": 9})

    fig_h = 2.3 + tallest * 0.108
    fig, axes = plt.subplots(1, args.panels,
                             figsize=(4.35 * args.panels, fig_h))
    axes = np.atleast_1d(axes)
    im = None
    for ax, idx in zip(axes, chunks):
        rows = [mods[i] for i in idx]
        im = panel(ax, rows, cos[idx], sig[idx], klass, args.clip, True)

    wj = d["domains"]["indoor"]["whole_model_cos"]
    wo = d["domains"]["outdoor"]["whole_model_cos"]
    ni = d["domains"]["indoor"]["n_samples"]

    fig.suptitle("Joint model vs. each domain's own specialist  ·  all %d modules  "
                 "·  final weights" % len(mods),
                 x=0.004, y=0.9955, ha="left", fontsize=12.5, color=INK)
    fig.text(0.004, 0.9775,
             "cos( grad(domain, θ_joint), grad(domain, θ_specialist) ) on the same held-out sample, "
             "mean of %d items per domain.  Blue = the joint model wants what the specialist wants; "
             "red = it pulls the other way; near-white = unrelated.\n"
             "A dot marks a cell whose 95%% CI clears zero — everything undotted carries no claim, "
             "and that is most of the figure.  Colour clipped at ±%.2f; the %d cells beyond it are "
             "value-labelled.\n"
             "Rows in forward-pass order, with rules between architecture sections; "
             "normalisation layers are in bold (LN = LayerNorm, BN = BatchNorm1d).\n"
             "Whole-model cosine: ScanNet %+.3f, SemanticKITTI %+.3f — both near-orthogonal.  "
             "These are two INDEPENDENTLY trained networks, so near-zero is the expected baseline, "
             "not evidence of distortion (see README caveat)."
             % (ni, args.clip, int((np.abs(cos) > args.clip).sum()), wj, wo),
             fontsize=7.3, color=INK_MUTED, ha="left", va="top")

    cax = fig.add_axes([0.35, 0.028, 0.30, 0.009])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("cosine(joint, specialist)", fontsize=7.5, color=INK_2)
    cb.ax.tick_params(labelsize=7, length=0, colors=INK_2)
    cb.outline.set_visible(False)

    fig.tight_layout(rect=(0, 0.045, 1, 0.928))
    p = os.path.join(out_dir, "specialist_drift_heatmap_all_layers.png")
    fig.savefig(p, dpi=190)
    plt.close(fig)
    print("-> %s" % p)
    print("   %d modules x %d domains, %d significant cells"
          % (len(mods), len(doms), int(sig.sum())))


if __name__ == "__main__":
    main()
