#!/usr/bin/env python
"""Figures for run 16: the runs 04-13 conflict probe over 32 FROZEN VAL PAIRS.

Reads val_conflict_<tag>.{json,npz} from a run dir and draws

  val_conflict_whole_<tag>.png     THE headline: whole-model cosine vs step --
                                   all 32 pairs faint, the 32-pair mean bold
                                   with a +/-1 sd band and a +/-1 SE band, pair 0
                                   (the legacy series of runs 04-13) picked out,
                                   and run 14-step's own 1-pair probe dashed.
  val_conflict_spread_<tag>.png    the distribution the single pair was drawn
                                   from: per-pair last-20-probe mean, sorted,
                                   plus init-vs-end histograms.
  conflict_full_valmean_<tag>.png  244 modules x 151 probes, mean over pairs
  conflict_blocks_valmean_<tag>.png  15 blocks x 151 probes, mean over pairs

CAVEAT on the two heatmaps: this run stored per-module COSINES but only
whole-model gradient norms, so a block row here is the unweighted mean of its
module cosines, NOT the exact norm-weighted block cosine that
drift_timeline_figures.whole_model() computes for runs 10-15.  The top line on
both figures IS exact -- it is the recorded per-pair whole_cos, averaged over
pairs.  Rows and top line therefore answer slightly different questions; see
CLAUDE.md 4f "What the plotted numbers are".

    python experiments/_lib/val_conflict_figures.py --run-dir experiments/16_val_conflict_probe
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drift_timeline_figures import CMAP, GRID, INK, MUTED, block_of, draw

TITLE = "Joint model: ScanNet vs SemanticKITTI gradient conflict"
SUB = ("cos( ∇L_ScanNet(θ(t)),  ∇L_SemKITTI(θ(t)) )  over 32 FROZEN "
       "val pairs, eval mode, fixed serialization seed")
LEGACY = "#b4452f"


def load(run_dir):
    js = sorted(glob.glob(os.path.join(run_dir, "val_conflict_*.json")))
    js = [p for p in js if not p.endswith("_partial.json")] or js
    if not js:
        raise SystemExit("no val_conflict_*.json in %s" % run_dir)
    d = json.load(open(js[0]))
    z = np.load(js[0][:-len(".json")] + ".npz", allow_pickle=False)
    return d, z, js[0].endswith("_partial.json")


def legacy_series(ref_dir):
    """run 14-step's 1-fixed-pair probe, for the dashed overlay."""
    p = os.path.join(ref_dir, "step_conflict_step_conflict.json")
    if not os.path.exists(p):
        return None, None
    k = json.load(open(p))
    w = [r["cos"] if isinstance(r, dict) else r for r in k["joint_vs_joint_whole"]]
    return np.asarray(k["probe_steps"], float), np.asarray(w, float)


def runmed(y, k=9):
    """Running median of k probes, house style for the bold line."""
    y = np.asarray(y, float)
    h, out = k // 2, np.empty_like(y)
    for i in range(len(y)):
        out[i] = np.nanmedian(y[max(0, i - h):i + h + 1])
    return out


def headline(d, z, out, ref_dir, last=20):
    st = np.asarray(z["probe_steps"], float)
    W = np.asarray(z["whole_cos"], float)              # (P, 32)
    n = W.shape[1]
    mean, sd = np.nanmean(W, 1), np.nanstd(W, 1)
    se = sd / np.sqrt(np.sum(np.isfinite(W), 1))

    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    ax.axhline(0, color=INK, lw=1.0, zorder=2)
    for j in range(n):                                  # every pair, faint
        ax.plot(st, W[:, j], color="#9aa7b4", lw=0.65, alpha=0.5, zorder=3)
    ax.fill_between(st, mean - sd, mean + sd, color="#2a78d6", alpha=0.16,
                    lw=0, zorder=4, label="±1 sd over the 32 pairs")
    ax.fill_between(st, mean - se, mean + se, color="#2a78d6", alpha=0.42,
                    lw=0, zorder=5, label="±1 SE of the mean")
    ax.plot(st, W[:, 0], color=LEGACY, lw=0.9, alpha=0.38, zorder=6)
    ax.plot(st, runmed(W[:, 0]), color=LEGACY, lw=2.1, alpha=0.95, zorder=6,
            label="pair 0 = scene0568_00 / 08_000058 (the runs 04–13 probe)")
    ax.plot(st, mean, color="#0d366b", lw=1.0, alpha=0.38, zorder=7)
    ax.plot(st, runmed(mean), color="#0d366b", lw=3.1, zorder=7,
            label="mean over 32 val pairs")

    rs, rw = legacy_series(ref_dir)
    if rs is not None:
        ax.plot(rs, runmed(rw), color=LEGACY, lw=1.6, ls=(0, (5, 3)), alpha=0.85, zorder=6,
                label="same pair, run 14-step (independent trajectory)")

    e_m, e_p0 = mean[-last:].mean(), W[-last:, 0].mean()
    ax.annotate("mean of 32: %+.3f" % e_m, xy=(st[-1], mean[-1]),
                xytext=(-6, 26), textcoords="offset points", ha="right",
                fontsize=9.5, color="#0d366b", fontweight="bold")
    ax.annotate("pair 0: %+.3f" % e_p0, xy=(st[-1], W[-1, 0]),
                xytext=(-6, -22), textcoords="offset points", ha="right",
                fontsize=9.5, color=LEGACY, fontweight="bold")

    ax.set_xlabel("training step", fontsize=10.5, color=INK)
    ax.set_ylabel("whole-model cosine", fontsize=10.5, color=INK)
    ax.set_xlim(st[0], st[-1])
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7, zorder=0)
    ax.legend(loc="upper right", fontsize=9, frameon=True, framealpha=0.94,
              edgecolor=GRID)
    note = ("%d probes every %d steps · bold = running median of 9 · "
            "%d/%d pairs scored at every probe · "
            "244 modules / 17.09M params (eval-mode subset)"
            % (len(st), d["val_probe_every"], d["probes"][-1]["n_pairs_ok"], n))
    ax.set_title(TITLE + "\n" + SUB + "\n" + note, fontsize=11.5, color=INK,
                 loc="left", pad=14)
    fig.tight_layout()
    fig.savefig(out, dpi=165, facecolor="white")
    plt.close(fig)


def spread(d, z, out, last=20):
    st = np.asarray(z["probe_steps"], float)
    W = np.asarray(z["whole_cos"], float)
    items = [str(x) for x in np.asarray(z["pair_items"]).tolist()]
    end = np.nanmean(W[-last:], 0)
    order = np.argsort(end)
    mean_all, se_all = end.mean(), end.std(ddof=1) / np.sqrt(len(end))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.8, 6.2),
                                 gridspec_kw=dict(width_ratios=[1.75, 1]))
    cols = ["#2a78d6" if v >= 0 else "#e34948" for v in end[order]]
    ypos = np.arange(len(end))
    ax.barh(ypos, end[order], color=cols, height=0.74, zorder=3)
    for r, j in enumerate(order):
        if j == 0:
            ax.barh(r, end[j], color=LEGACY, height=0.74, zorder=4)
            ax.annotate(" pair 0 (the runs 04–13 probe)", xy=(end[j], r),
                        xytext=(6 if end[j] >= 0 else -6, 0),
                        textcoords="offset points", va="center",
                        ha="left" if end[j] >= 0 else "right",
                        fontsize=9, color=LEGACY, fontweight="bold")
    ax.axvline(0, color=INK, lw=1.0, zorder=5)
    ax.axvline(mean_all, color="#0d366b", lw=2.0, zorder=5)
    ax.axvspan(mean_all - se_all, mean_all + se_all, color="#0d366b", alpha=0.17,
               lw=0, zorder=2)
    ax.annotate("mean %+.4f ± %.4f SE" % (mean_all, se_all),
                xy=(mean_all, len(end) - 0.4), xytext=(6, 0),
                textcoords="offset points", fontsize=9.5, color="#0d366b",
                fontweight="bold", va="top")
    ax.set_yticks(ypos)
    ax.set_yticklabels(["pair %s" % items[j] for j in order], fontsize=7.4,
                       color=MUTED)
    ax.set_xlabel("whole-model cosine, mean of the last %d probes" % last,
                  fontsize=10.5, color=INK)
    ax.set_title("Each frozen val pair, end of training", fontsize=11,
                 color=INK, loc="left")
    ax.set_ylim(-0.8, len(end) - 0.2)

    bx.axvline(0, color=INK, lw=1.0, zorder=5)
    bins = np.linspace(-0.75, 0.85, 33)
    bx.hist(W[0], bins=bins, color=MUTED, alpha=0.55, label="step 0", zorder=3)
    bx.hist(end, bins=bins, color="#2a78d6", alpha=0.72,
            label="end (last %d probes)" % last, zorder=4)
    for v, c, lab in ((W[0, 0], LEGACY, "pair 0 @ init %+.3f" % W[0, 0]),
                      (end[0], LEGACY, "pair 0 @ end %+.3f" % end[0])):
        bx.axvline(v, color=c, lw=1.6, ls="--", zorder=6)
    bx.annotate("pair 0\ninit %+.3f" % W[0, 0], xy=(W[0, 0], bx.get_ylim()[1]),
                xytext=(4, -12), textcoords="offset points", fontsize=8.5,
                color=LEGACY, va="top")
    bx.set_xlabel("whole-model cosine", fontsize=10.5, color=INK)
    bx.set_ylabel("pairs", fontsize=10.5, color=INK)
    bx.set_title("The distribution the single pair was drawn from",
                 fontsize=11, color=INK, loc="left")
    bx.legend(fontsize=9, frameon=True, framealpha=0.94, edgecolor=GRID)

    for a in (ax, bx):
        a.tick_params(colors=MUTED, labelsize=9)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.grid(True, axis="x", color=GRID, lw=0.6, alpha=0.7, zorder=0)
    fig.suptitle(TITLE + " — spread over val pairs", fontsize=12.5,
                 color=INK, x=0.012, ha="left", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--last", type=int, default=20)
    ap.add_argument("--ref-dir", default=None,
                    help="run dir holding the 1-pair probe to overlay "
                         "(default: ../14_joint_step_conflict)")
    a = ap.parse_args()
    run_dir = os.path.abspath(a.run_dir)
    ref = a.ref_dir or os.path.join(os.path.dirname(run_dir), "14_joint_step_conflict")
    d, z, partial = load(run_dir)
    tag = d["tag"]
    st = np.asarray(z["probe_steps"], float)
    W = np.asarray(z["whole_cos"], float)
    MC = np.asarray(z["module_cos"], float)            # (P, 32, 244)
    modules = [str(m) for m in np.asarray(z["modules"]).tolist()]

    print("%s: tag %s, %d probes (%d..%d), %d pairs, %d modules%s"
          % (os.path.basename(run_dir), tag, len(st), st[0], st[-1],
             W.shape[1], len(modules), "  PARTIAL" if partial else ""))

    headline(d, z, os.path.join(run_dir, "val_conflict_whole_%s.png" % tag), ref)
    print("  val_conflict_whole_%s.png" % tag)
    spread(d, z, os.path.join(run_dir, "val_conflict_spread_%s.png" % tag), a.last)
    print("  val_conflict_spread_%s.png" % tag)

    # per-module mean over pairs; drop rows never scored
    with np.errstate(invalid="ignore"):
        Mm = np.nanmean(MC, axis=1).T                  # (244, P)
    alive = np.isfinite(Mm).any(axis=1)
    if (~alive).sum():
        print("  %d modules never scored, dropped" % (~alive).sum())
    mods = [m for m, k in zip(modules, alive) if k]
    Mm = Mm[alive]
    whole = np.nanmean(W, 1)
    note = ("%d probes every %d steps · mean over %d frozen val pairs%s"
            % (len(st), d["val_probe_every"], W.shape[1],
               " · PARTIAL" if partial else ""))
    sub = "%s\n%s   ·   %s" % (SUB, os.path.basename(run_dir), note)
    draw(Mm, whole, st, mods,
         TITLE + " — per module, mean over 32 val pairs", sub,
         os.path.join(run_dir, "conflict_full_valmean_%s.png" % tag))

    blocks, idx = [], {}
    for i, m in enumerate(mods):
        b = block_of(m)
        if b not in idx:
            idx[b] = []
            blocks.append(b)
        idx[b].append(i)
    B = np.vstack([np.nanmean(Mm[idx[b]], axis=0) for b in blocks])
    draw(B, whole, st, blocks,
         TITLE + " — per block, mean over 32 val pairs",
         sub + "\nrows = unweighted mean of the block's module cosines (this run "
               "stored no per-module norms); the top line IS the exact whole-model cosine",
         os.path.join(run_dir, "conflict_blocks_valmean_%s.png" % tag))
    print("  conflict_{full,blocks}_valmean_%s.png" % tag)


if __name__ == "__main__":
    main()
