#!/usr/bin/env python
"""Fine-grained (per-layer) and normalization-layer figures for the
epoch-conflict runs (17, 18).  CPU only, reads the run's .npz.

  epoch_conflict_full_<tag>.png        every scored layer x epoch, TRAIN pairs
  epoch_conflict_full_val_<tag>.png    the same, 32 frozen val pairs
  blocks/NN_<block>_<tag>.png          one block's layers, TRAIN | VAL side by side
  epoch_conflict_norms_<tag>.png       the 79 normalization layers -- exactly the
                                       modules that become PDNorm when it is on
                                       (bn_layer / ln_layer in ptv3_backbone_domain.py:
                                       norm1, norm2, cpe.2, down.norm, up.proj.1,
                                       up.proj_skip.1, stem.norm) -- heatmap TRAIN |
                                       VAL plus the exact group cosine over those 79
                                       vs the rest of the model.

Layer cell = epoch mean of the per-pair layer cosine cos_m.  Group/block lines
are the EXACT group cosine per pair  sum cos_m|a_m||b_m| / |a||b|  then the
epoch mean (CLAUDE.md 4f).  Train and val share one forced colour scale per
figure pair so they can be read side by side.

    python experiments/_lib/epoch_conflict_layer_figures.py --run-dir experiments/18_epoch_conflict_ptv3head
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_timeline_figures import CMAP, GRID, INK, MUTED, block_of, draw
from epoch_conflict_figures import load

NORM_RE = re.compile(r"(\.norm1\.0|\.norm2\.0|\.cpe\.2|\.down\.norm\.0|"
                     r"\.up\.proj\.1|\.up\.proj_skip\.1|stem\.norm)$")
BLUE, DARK, RED, GREY = "#2a78d6", "#0d366b", "#e34948", "#7a8591"


def norm_kind(m):
    for key, lab in (("norm1.0", "norm1 (LN, attn)"), ("norm2.0", "norm2 (LN, mlp)"),
                     ("cpe.2", "cpe.2 (LN)"), ("down.norm.0", "down.norm (BN)"),
                     ("proj_skip.1", "up.proj_skip (BN)"), ("proj.1", "up.proj (BN)"),
                     ("stem.norm", "stem.norm (BN)")):
        if m.endswith(key):
            return lab
    return "?"


def per_layer(z, prefix=""):
    ep = np.asarray(z[prefix + "epoch"], int)
    C = np.asarray(z[prefix + "cos"], float)
    eps = sorted(set(ep.tolist()))
    M = np.stack([np.nanmean(C[ep == e], axis=0) for e in eps], axis=1)
    return M, np.asarray(eps, float)


def group_cos(z, col, prefix=""):
    """Exact group cosine per pair -> epoch mean and SE."""
    ep = np.asarray(z[prefix + "epoch"], int)
    C = np.asarray(z[prefix + "cos"], float)[:, col]
    A = np.asarray(z[prefix + "norm_indoor"], float)[:, col]
    B = np.asarray(z[prefix + "norm_outdoor"], float)[:, col]
    num = np.nansum(C * A * B, axis=1)
    den = np.sqrt(np.nansum(A ** 2, axis=1) * np.nansum(B ** 2, axis=1))
    pp = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    eps = sorted(set(ep.tolist()))
    mean = np.array([np.nanmean(pp[ep == e]) for e in eps])
    se = np.array([np.nanstd(pp[ep == e]) / np.sqrt(max((ep == e).sum(), 1))
                   for e in eps])
    return mean, se


def p99(*Ms):
    f = np.concatenate([np.abs(M[np.isfinite(M)]) for M in Ms])
    return float(np.clip(np.percentile(f, 99), 0.02, 1.0)) if f.size else 0.05


def two_panel(title, sub, rows, labels, panels, eps, vmax, out, seps=None):
    """panels: [(name, M, line, line_se)] -- same rows in both."""
    n = len(rows)
    row_h = 0.16 if n > 40 else 0.3
    hm_h = max(n * row_h, 1.8)
    fig_h = 3.6 + hm_h
    fig = plt.figure(figsize=(18, fig_h), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.7, hm_h],
                          width_ratios=[1, 1, 0.03], hspace=0.05, wspace=0.05,
                          left=0.2, right=0.95, top=1 - 1.25 / fig_h,
                          bottom=0.5 / fig_h)
    ext = (eps[0] - 0.5, eps[-1] + 0.5, n - 0.5, -0.5)
    lim = max(0.01, max(np.nanmax(np.abs(l) + s) for _, _, l, s in panels) * 1.15)
    for k, (name, M, line, se) in enumerate(panels):
        at = fig.add_subplot(gs[0, k])
        ah = fig.add_subplot(gs[1, k], sharex=at)
        at.axhline(0, color=MUTED, lw=0.8)
        at.errorbar(eps, line, yerr=se, color=DARK, lw=1.8, marker="o", ms=4,
                    capsize=3)
        at.set_ylim(-lim, lim)
        at.grid(axis="y", color=GRID, lw=0.6)
        at.tick_params(labelbottom=False, labelsize=7, colors=MUTED,
                       labelleft=(k == 0))
        for s in ("top", "right"):
            at.spines[s].set_visible(False)
        at.set_title(name, fontsize=10.5, color=INK, fontweight="bold", loc="left")
        at.annotate("group cos  ep0 %+.4f · last %+.4f · mean %+.4f"
                    % (line[0], line[-1], np.nanmean(line)),
                    xy=(0.99, 0.95), xycoords="axes fraction", ha="right",
                    va="top", fontsize=7.5, color=INK)
        if k == 0:
            at.set_ylabel("exact group\ncos ±1 SE", fontsize=8, color=INK)
        im = ah.imshow(M, aspect="auto", cmap=CMAP, vmin=-vmax, vmax=vmax,
                       interpolation="nearest", extent=ext)
        ah.set_yticks(range(n))
        if k == 0:
            ah.set_yticklabels(labels, fontsize=6.3 if n > 40 else 7.5,
                               color=INK, family="monospace")
        else:
            ah.tick_params(labelleft=False)
        ah.tick_params(axis="y", length=0, pad=2)
        ah.tick_params(axis="x", labelsize=7, colors=MUTED)
        ah.set_xticks(eps)
        ah.set_xlabel("epoch", fontsize=8, color=INK)
        for i in (seps or []):
            ah.axhline(i - 0.5, color=INK, lw=0.5)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 2]), extend="both")
    cb.set_label("epoch-mean layer cosine, clipped ±%.3f (shared by both panels)"
                 % vmax, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(title, x=0.2, ha="left", y=1 - 0.28 / fig_h, fontsize=13.5,
                 color=INK, fontweight="bold")
    fig.text(0.2, 1 - 0.62 / fig_h, sub, ha="left", va="top", fontsize=8.5,
             color=MUTED, linespacing=1.45)
    fig.savefig(out, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", out)


def norms_lines(z, norm_col, rest_col, all_col, has_val, out, title):
    fig, axs = plt.subplots(1, 2 if has_val else 1, figsize=(14, 4.8),
                            sharey=True, squeeze=False)
    for ax, pre, name in zip(axs[0], ("", "val_"), ("TRAIN pairs", "VAL pairs")):
        ep = np.asarray(sorted(set(np.asarray(z[pre + "epoch"]).tolist())), float)
        for col, c, lab in ((all_col, GREY, "whole model (under the blue line: "
                             "norms are ~0.3% of the gradient norm²)"),
                            (rest_col, BLUE, "everything except the norms"),
                            (norm_col, RED, "the 79 PDNorm-position norms")):
            m, s = group_cos(z, col, pre)
            ax.errorbar(ep, m, yerr=s, color=c, lw=2 if c != GREY else 4.5,
                        marker="o", ms=4.5, capsize=3, label=lab,
                        alpha=0.5 if c == GREY else 1, zorder=1 if c == GREY else 3)
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_title(name, fontsize=11, color=INK, loc="left")
        ax.set_xticks(ep)
        ax.set_xlabel("epoch", color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    axs[0][0].set_ylabel("exact group cosine, ±1 SE", color=INK)
    axs[0][0].legend(fontsize=8.5, frameon=True, edgecolor=GRID)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    run = os.path.abspath(a.run_dir)
    d, z, partial = load(run)
    tag, rn = d["tag"], os.path.basename(run)
    mods = [str(m) for m in np.asarray(z["modules"]).tolist()]
    has_val = "val_cos" in z.files and len(z["val_cos"])
    all_col = list(range(len(mods)))

    M, eps = per_layer(z)
    VM = per_layer(z, "val_")[0] if has_val else None
    vmax = p99(M, VM) if has_val else p99(M)

    # ---- 1. full per-layer heatmaps (train, val), shared scale --------------
    wt = group_cos(z, all_col)[0]
    draw(M, wt, eps, mods, "Per-layer conflict, TRAIN pairs — %s" % rn,
         "cos(∇L(scene_i, θ_t), ∇L(frame_i, θ_t+1)) per layer, epoch mean of %d "
         "pairs  ·  top = exact whole-model cosine  ·  scale shared with the VAL "
         "figure%s" % (d["n_pairs"], " · PARTIAL" if partial else ""),
         os.path.join(run, "epoch_conflict_full_%s.png" % tag), vmax=vmax,
         xlabel="epoch")
    if has_val:
        draw(VM, group_cos(z, all_col, "val_")[0], eps, mods,
             "Per-layer conflict, FROZEN VAL pairs — %s" % rn,
             "both gradients at one θ, seeds pinned, 32 val32 pairs per epoch  ·  "
             "scale shared with the TRAIN figure",
             os.path.join(run, "epoch_conflict_full_val_%s.png" % tag),
             vmax=vmax, xlabel="epoch")

    # ---- 2. per-block, train | val ------------------------------------------
    bdir = os.path.join(run, "blocks")
    os.makedirs(bdir, exist_ok=True)
    blocks = []
    for m in mods:
        if block_of(m) not in blocks:
            blocks.append(block_of(m))
    _bord = ["input_encoder", "enc0", "enc1", "enc2", "enc3", "enc4", "dec3",
             "dec2", "dec1", "dec0", "ups", "proj_layers", "heads"]
    blocks.sort(key=lambda b: next((k for k, o in enumerate(_bord) if o in b), 99))
    for bi, b in enumerate(blocks):
        col = [i for i, m in enumerate(mods) if block_of(m) == b]
        rows = [mods[i] for i in col]
        pre = os.path.commonprefix(rows)
        pre = pre[:pre.rfind(".") + 1] if len(rows) > 1 else ""
        short = [r[len(pre):] or r for r in rows]
        sub0 = [s.split(".")[0] for s in short]
        seps = [i for i in range(1, len(rows)) if sub0[i] != sub0[i - 1]]
        panels = [("TRAIN pairs", M[col], *group_cos(z, col))]
        if has_val:
            panels.append(("VAL pairs", VM[col], *group_cos(z, col, "val_")))
        bv = p99(*[p[1] for p in panels])
        two_panel("%s — %d layers" % (b, len(rows)),
                  "%s · layer prefix %s · red = opposed, blue = aligned"
                  % (rn, pre or "–"), rows, short, panels, eps, bv,
                  os.path.join(bdir, "%02d_%s_%s.png"
                               % (bi, b.replace(".", "_"), tag)), seps)

    # ---- 3. the 79 normalization layers (= PDNorm positions) ---------------
    ncol = [i for i, m in enumerate(mods) if NORM_RE.search(m)]
    # network order: stem, enc0..enc4, then decoder deepest-first, then ups
    _ord = ["embedding", "enc.enc0", "enc.enc1", "enc.enc2", "enc.enc3",
            "enc.enc4", "dec3", "dec2", "dec1", "dec0", "ups.", "ups1", "ups2"]
    ncol.sort(key=lambda i: (next((k for k, o in enumerate(_ord)
                                   if o in mods[i]), 99), mods[i]))
    rest = [i for i in all_col if i not in ncol]
    assert len(ncol) == 79, "expected the 79 PDNorm positions, got %d" % len(ncol)
    labels = [m.replace("backbone.", "").replace("enc.enc", "enc")
              .replace("dec0.dec0", "dec0").replace("dec1.dec1", "dec1")
              .replace("dec2.dec2", "dec2").replace("dec3.dec3", "dec3")
              for m in (mods[i] for i in ncol)]
    stage = [block_of(mods[i]) for i in ncol]
    seps = [i for i in range(1, len(ncol)) if stage[i] != stage[i - 1]]
    panels = [("TRAIN pairs", M[ncol], *group_cos(z, ncol))]
    if has_val:
        panels.append(("VAL pairs", VM[ncol], *group_cos(z, ncol, "val_")))
    nv = p99(*[p[1] for p in panels])
    two_panel("Conflict in the 79 normalization layers that PDNorm would replace",
              "%s (PDNorm OFF: one shared BN/LN per position)  ·  rows = norm1/norm2/"
              "cpe.2 (LayerNorm), down.norm/up.proj/stem.norm (BatchNorm)\ntop = "
              "exact cosine over all 79 norms together, per pair then epoch mean"
              % rn, ncol, labels, panels, eps, nv,
              os.path.join(run, "epoch_conflict_norms_%s.png" % tag), seps)
    norms_lines(z, ncol, rest, all_col, has_val,
                os.path.join(run, "epoch_conflict_norms_lines_%s.png" % tag),
                "%s — norm layers (PDNorm positions) vs the rest of the model"
                % rn)

    # ---- printed summary ----------------------------------------------------
    nA = np.asarray(z["norm_indoor"], float)
    nB = np.asarray(z["norm_outdoor"], float)
    wA = (nA[:, ncol] ** 2).sum(1) / (nA ** 2).sum(1)
    wB = (nB[:, ncol] ** 2).sum(1) / (nB ** 2).sum(1)
    print("norm share of squared grad norm: indoor %.4f  outdoor %.4f"
          % (np.nanmean(wA), np.nanmean(wB)))
    for pre in ("", "val_") if has_val else ("",):
        for nm, col in (("norms", ncol), ("rest", rest), ("whole", all_col)):
            m, s = group_cos(z, col, pre)
            print("%-5s %-6s " % (pre or "train", nm)
                  + " ".join("%+.4f" % v for v in m))
    kinds = {}
    for i in ncol:
        kinds.setdefault(norm_kind(mods[i]), []).append(i)
    for k, col in kinds.items():
        m, _ = group_cos(z, col)
        print("  %-20s n=%2d  train ep0 %+.4f  ep1-9 mean %+.4f"
              % (k, len(col), m[0], np.nanmean(m[1:])))


if __name__ == "__main__":
    main()
