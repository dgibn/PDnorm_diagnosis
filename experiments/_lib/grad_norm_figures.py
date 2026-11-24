#!/usr/bin/env python
"""Gradient L2 norms (not cosines) from the probes of run 10 or 11.or run 11, per block and per layer.

Norms are of the raw probe gradient (before any clipping), on the same fixed
val cloud per domain at every probe.  Block norm = sqrt(sum of its layers'
squared norms), exact since the layers partition the parameters.

    python grad_norm_figures.py --run-dir ../10_joint_specialist_drift --tag drift_tl
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from drift_timeline_figures import block_of, INK, MUTED, GRID  # noqa: E402

SN, SK = "#2a78d6", "#eb6834"          # categorical slots 1, 2
SURF = "#fcfcfb"
SMOOTH = 9                              # probes (= 450 steps) for the bold line


def smooth(y, k=SMOOTH):
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    h = k // 2
    for i in range(len(y)):
        w = y[max(0, i - h): i + h + 1]
        w = w[np.isfinite(w)]
        if w.size:
            out[i] = np.median(w)
    return out


def layer_norms(rows, mods, key):
    M = np.full((len(mods), len(rows)), np.nan)
    for j, r in enumerate(rows):
        for i, m in enumerate(mods):
            v = r.get(m)
            if v and v.get(key) is not None:
                M[i, j] = v[key]
    return M


def block_norm(M):
    return np.sqrt(np.nansum(M ** 2, axis=0))


def style(ax, ylog=True):
    if ylog:
        ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, lw=0.6, which="major")
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load_norms(run_dir, tag):
    """-> steps, modules, rows{dom: [per-module dicts]}, whole{dom: {norm_joint, norm_specialist}}, label.

    Reads run 11's lockstep_<tag>.json (specialist at step t) or run 10's
    drift_<tag>.json (specialist = final checkpoint)."""
    ls = os.path.join(run_dir, "lockstep_%s.json" % tag)
    if not os.path.exists(ls) and os.path.exists(ls[:-5] + "_partial.json"):
        ls = ls[:-5] + "_partial.json"
    if os.path.exists(ls):
        d = json.load(open(ls))
        steps = np.array(d["probe_steps"])
        modules = [m for m in d["module_class"] if m in set(d["joint_vs_joint"][0])]
        rows = {dom: d["drift"][dom] for dom in ("indoor", "outdoor")}
        whole = {dom: {k: np.array([np.nan if r[k] is None else r[k] for r in d["drift_whole"][dom]])
                       for k in ("norm_joint", "norm_specialist")} for dom in rows}
        return steps, modules, rows, whole, "lockstep: specialist at step t"
    d = json.load(open(os.path.join(run_dir, "drift_%s.json" % tag)))
    steps = np.array(json.load(open(os.path.join(
        run_dir, "branch_conflict_%s.json" % tag)))["probe_steps"])
    modules = [m for m in d["module_class"] if m in set(d["domain_conflict_full"][0])]
    rows = {dom: [r[dom]["modules"] for r in d["drift"]] for dom in ("indoor", "outdoor")}
    whole = {dom: {k: np.array([np.nan if r[dom][k] is None else r[dom][k] for r in d["drift"]])
                   for k in ("norm_joint", "norm_specialist")} for dom in rows}
    return steps, modules, rows, whole, "specialist = FINAL checkpoint"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", default="drift_tl")
    a = ap.parse_args()

    steps, modules, rows, _, source = load_norms(a.run_dir, a.tag)
    spec_t = "(t)" if source.startswith("lockstep") else "(final)"

    order = []
    for m in modules:
        b = block_of(m)
        if b not in order:
            order.append(b)

    # ---------------- 1. overview: one panel per block ----------------------
    ncol = 5
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(22, 3.3 * nrow + 1.2), dpi=150,
                             sharex=True)
    axes = axes.ravel()
    for k, b in enumerate(order):
        ax = axes[k]
        mods = [m for m in modules if block_of(m) == b]
        for dom, col, lab in (("indoor", SN, "ScanNet"), ("outdoor", SK, "SemKITTI")):
            j = block_norm(layer_norms(rows[dom], mods, "norm_joint"))
            s = block_norm(layer_norms(rows[dom], mods, "norm_specialist"))
            ax.plot(steps, j, color=col, lw=0.6, alpha=0.3)
            ax.plot(steps, smooth(j), color=col, lw=2, label="joint · %s" % lab)
            ax.plot(steps, smooth(s), color=col, lw=1.4, ls=(0, (4, 2)),
                    label="%s specialist" % lab)
        style(ax)
        ax.set_title("%s  (%d layers)" % (b, len(mods)), fontsize=10, color=INK,
                     loc="left", fontweight="bold")
    for ax in axes[len(order):]:
        ax.set_visible(False)
    for ax in axes[-ncol:]:
        ax.set_xlabel("training step", fontsize=8, color=INK)
    for r_ in range(nrow):
        axes[r_ * ncol].set_ylabel("‖∇‖₂ (log)", fontsize=8, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=4, fontsize=9, frameon=False,
               bbox_to_anchor=(0.99, 0.995))
    fig.suptitle("Gradient norm per block, joint model vs specialists", x=0.01,
                 ha="left", y=0.995, fontsize=14, color=INK, fontweight="bold")
    fig.text(0.01, 0.965, "raw probe gradient, before clipping · same fixed val cloud per "
             "domain at every probe (every 50 steps) · bold = running median of %d probes, "
             "faint = raw · dashed = specialist on the same cloud · %s" % (SMOOTH, source),
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = os.path.join(a.run_dir, "grad_norm_blocks_%s.png" % a.tag)
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)
    print("wrote", out)

    # ---------------- 1b. one figure per comparison (g1 vs g2 norms) -------
    comps = [
        ("joint_vs_joint", "Joint vs joint — gradient norms",
         "g₁ = ∇L_ScanNet(θ_joint(t)),  g₂ = ∇L_SemKITTI(θ_joint(t))",
         [(rows["indoor"], "norm_joint", SN, "-", "g₁  ScanNet on joint"),
          (rows["outdoor"], "norm_joint", SK, "-", "g₂  SemKITTI on joint")]),
        ("semkitti_joint_vs_specialist", "SemanticKITTI: joint vs specialist — gradient norms",
         "g₁ = ∇L_SemKITTI(θ_joint(t)),  g₂ = ∇L_SemKITTI(θ_SemKITTI-only" + spec_t + ")",
         [(rows["outdoor"], "norm_joint", SK, "-", "g₁  joint"),
          (rows["outdoor"], "norm_specialist", "#6250d6", (0, (4, 2)), "g₂  SemKITTI specialist")]),
        ("scannet_joint_vs_specialist", "ScanNet: joint vs specialist — gradient norms",
         "g₁ = ∇L_ScanNet(θ_joint(t)),  g₂ = ∇L_ScanNet(θ_ScanNet-only" + spec_t + ")",
         [(rows["indoor"], "norm_joint", SN, "-", "g₁  joint"),
          (rows["indoor"], "norm_specialist", "#6250d6", (0, (4, 2)), "g₂  ScanNet specialist")]),
    ]
    panels = [("whole model", modules)] + [(b, [m for m in modules if block_of(m) == b])
                                           for b in order]
    for stem, title, sub, lines in comps:
        ncol = 4
        nrow = int(np.ceil(len(panels) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(20, 3.2 * nrow + 1.2), dpi=150,
                                 sharex=True)
        axes = axes.ravel()
        for k, (b, mods) in enumerate(panels):
            ax = axes[k]
            for rows_, key, col, ls, lab in lines:
                y = block_norm(layer_norms(rows_, mods, key))
                ax.plot(steps, y, color=col, lw=0.6, alpha=0.3, ls="-")
                ax.plot(steps, smooth(y), color=col, lw=2, ls=ls, label=lab)
            style(ax)
            ax.set_title("%s  (%d layers)" % (b, len(mods)), fontsize=10, color=INK,
                         loc="left", fontweight="bold")
            if k == 0:
                for s in ax.spines.values():
                    s.set_linewidth(1.6)
        for ax in axes[len(panels):]:
            ax.set_visible(False)
        for ax in axes[(nrow - 1) * ncol:]:
            ax.set_xlabel("training step", fontsize=8, color=INK)
        for r_ in range(nrow):
            axes[r_ * ncol].set_ylabel("‖g‖₂ (log)", fontsize=8, color=INK)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper right", ncol=2, fontsize=10, frameon=False,
                   bbox_to_anchor=(0.99, 0.995))
        fig.suptitle(title, x=0.01, ha="left", y=0.995, fontsize=14, color=INK,
                     fontweight="bold")
        fig.text(0.01, 0.962, sub + "   ·   norm over each block's parameters "
                 "(whole model = all 49.3M) · bold = running median of %d probes, faint = "
                 "raw · raw probe gradient, before clipping · log scale per panel" % SMOOTH,
                 fontsize=8.5, color=MUTED)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = os.path.join(a.run_dir, "grad_norm_%s_%s.png" % (stem, a.tag))
        fig.savefig(out, facecolor=SURF)
        plt.close(fig)
        print("wrote", out)

    # ---------------- 2. per block: one line per inner layer ----------------
    odir = os.path.join(a.run_dir, "blocks", "grad_norm")
    os.makedirs(odir, exist_ok=True)
    CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]       # fixed order
    DASH = ["-", (0, (5, 2)), (0, (1.5, 1.5)), (0, (6, 2, 1.5, 2)),
            (0, (10, 3)), (0, (3, 1, 1, 1, 1, 1))]
    KINDS = [("cpe", "positional conv (cpe)"), ("norm", "norm"),
             ("attn", "attention"), ("mlp", "mlp"), (None, "other")]

    def split(s):
        """'block3.norm1.0' -> ('norm', 'block3', 'norm1.0')."""
        parts = s.split(".")
        for key, _ in KINDS[:-1]:
            for i, p in enumerate(parts):
                if key in p:
                    if key == "attn":   # group by attention module, vary q/k/v/out
                        return key, ".".join(parts[:i + 1]), ".".join(parts[i + 1:])
                    return key, ".".join(parts[:i]) or "·", ".".join(parts[i:])
        return None, parts[0], ".".join(parts[1:]) or parts[0]

    for k, b in enumerate(order):
        mods = [m for m in modules if block_of(m) == b]
        pre = os.path.commonprefix(mods)
        pre = pre[:pre.rfind(".") + 1] if len(mods) > 1 else ""
        short = [m[len(pre):] or m for m in mods]
        n = len(mods)
        Mj = {dom: layer_norms(rows[dom], mods, "norm_joint") for dom in rows}
        lo = np.nanmin([np.nanpercentile(Mj[x][Mj[x] > 0], 0.5) for x in Mj])
        hi = np.nanmax([np.nanmax(Mj[x]) for x in Mj])

        info = [split(s) for s in short]
        kinds = [(key, lab) for key, lab in KINDS if any(i[0] == key for i in info)]
        ncol = len(kinds)
        fig, axs = plt.subplots(2, ncol, figsize=(max(7.5, 5.2 * ncol), 8.2), dpi=150,
                                sharex=True, sharey=True, squeeze=False)
        for c, (key, klab) in enumerate(kinds):
            idx = [i for i in range(n) if info[i][0] == key]
            subs = list(dict.fromkeys(info[i][1] for i in idx))
            vars_ = list(dict.fromkeys(info[i][2] for i in idx))
            many = len(subs) > len(CAT) or len(vars_) > len(DASH)
            seq = plt.get_cmap("viridis")
            for r_, (dom, dlab) in enumerate((("indoor", "ScanNet on joint"),
                                              ("outdoor", "SemKITTI on joint"))):
                ax = axs[r_, c]
                for j, i in enumerate(idx):
                    if many:
                        col, ls = seq(0.9 * j / max(len(idx) - 1, 1)), "-"
                    else:
                        col = CAT[subs.index(info[i][1])]
                        ls = DASH[vars_.index(info[i][2])]
                    ax.plot(steps, smooth(Mj[dom][i]), color=col, ls=ls, lw=1.5,
                            label=short[i] if many else
                            "%s · %s" % (info[i][1], info[i][2]))
                style(ax)
                ax.set_ylim(lo * 0.8, hi * 1.3)
                if r_ == 0:
                    ax.set_title("%s  (%d)" % (klab, len(idx)), fontsize=11, color=INK,
                                 loc="left", fontweight="bold")
                if c == 0:
                    ax.set_ylabel("%s\n‖∇‖₂ (log)" % dlab, fontsize=9, color=INK)
                if r_ == 1:
                    ax.set_xlabel("training step", fontsize=8, color=INK)
            axs[1, c].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2),
                             ncol=2 if len(idx) > 6 else 1, frameon=False,
                             prop={"family": "monospace", "size": 6.5})
        leg_rows = max(int(np.ceil(sum(1 for i in info if i[0] == key) /
                                   (2 if sum(1 for i in info if i[0] == key) > 6 else 1)))
                       for key, _ in kinds)
        fig.set_figheight(7.0 + 0.14 * leg_rows)
        fig.suptitle("%s — gradient norm per layer, joint model  (%d layers)" % (b, n),
                     x=0.01, ha="left", fontsize=14, color=INK, fontweight="bold")
        fig.text(0.01, 0.945,
                 ("layer prefix %s · " % pre if pre else "")
                 + "colour = sub-block, line style = variant · one log scale for every "
                 "panel · running median of %d probes · raw probe gradient, before "
                 "clipping" % SMOOTH, fontsize=8.5, color=MUTED)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out = os.path.join(odir, "%02d_%s_%s.png" % (
            k, b.replace(".", "_").replace("+", "_"), a.tag))
        fig.savefig(out, facecolor=SURF)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
