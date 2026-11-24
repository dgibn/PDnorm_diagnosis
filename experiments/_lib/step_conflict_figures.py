#!/usr/bin/env python
"""Figures for run 14: the training-sample conflict, averaged over step bins.

Reads step_conflict_<tag>.{json,npz} from a run dir and draws

  step_conflict_whole_<tag>.png        THE headline: whole-model cosine over
                                       training steps -- every measurement
                                       faint, the bin mean bold with a +/-1 sd
                                       band, and the old fixed-val-cloud probe
                                       on top of it for contrast.
  conflict_full_trainbins_<tag>.png    266 modules x bins, per-module bin means
  conflict_blocks_trainbins_<tag>.png  15 blocks x bins, EXACT block cosine per
                                       measurement, then averaged over the bin
  conflict_{full,blocks}_probe_<tag>.png   the same two for the fixed-cloud
                                       probe, drawn here so the two
                                       measurements can be put side by side
  blocks/NN_<block>_<tag>.png          inner layers, training bins vs probe

Why the block rows are computed from the .npz and not from the JSON bin means:
a block cosine is  sum_m cos_m |a_m||b_m| / |a||b| , so averaging it over a bin
needs each measurement's own norms.  Feeding bin-mean cosines and bin-mean
norms into that formula gives a different (and wrong) number.  The per-module
norms are in the .npz for exactly this reason.

    python experiments/_lib/step_conflict_figures.py --run-dir experiments/14_joint_step_conflict
"""
import argparse
import glob
import json
import os

import numpy as np

from drift_timeline_figures import (CMAP, GRID, INK, MUTED, block_of, draw,
                                    draw_block, matrix, whole_model)

TITLE = "Joint model: ScanNet vs SemanticKITTI gradient conflict"
SUB_TRAIN = ("cos( g(x_a, θ(t)),  g(x_b, θ(t+1)) )  between the REAL training "
             "gradients of consecutive steps")
SUB_PROBE = "cos( ∇L_ScanNet(θ(t)),  ∇L_SemKITTI(θ(t)) )  on ONE fixed val cloud per domain"


def load(run_dir):
    js = sorted(glob.glob(os.path.join(run_dir, "step_conflict_*.json")))
    js = [p for p in js if not p.endswith("_partial.json")] or js
    if not js:
        raise SystemExit("no step_conflict_*.json in %s" % run_dir)
    d = json.load(open(js[0]))
    npz = js[0][:-len(".json")] + ".npz"
    z = np.load(npz, allow_pickle=False) if os.path.exists(npz) else None
    return d, z, js[0].endswith("_partial.json")


def bin_rows_json(d, modules):
    """One {module: {cos, norm_indoor, norm_outdoor}} per bin, from the JSON."""
    rows, centres = [], []
    for b in d["bins"]:
        if not b["n_measurements"]:
            continue
        rows.append({m: dict(cos=b["per_module"].get(m),
                             norm_indoor=b["per_module_norm_indoor"].get(m),
                             norm_outdoor=b["per_module_norm_outdoor"].get(m))
                     for m in modules})
        centres.append((b["step_lo"] + b["step_hi"]) / 2.0)
    return rows, np.array(centres)


def bin_rows_npz(z, modules, width):
    """Same, re-binned from the raw per-measurement arrays at ANY width.

    This is what the .npz is for: the trainer's --bin-width is only the default,
    and nothing has to be re-run to look at the series 250 or 500 steps wide.
    """
    idx = {m: i for i, m in enumerate(z["modules"].tolist())}
    cols = [idx[m] for m in modules]
    cos, ni, no = z["cos"][:, cols], z["module_norm_indoor"][:, cols], z["module_norm_outdoor"][:, cols]
    keys = z["steps"] // width
    rows, centres = [], []
    for k in sorted(set(keys.tolist())):
        sel = keys == k
        with np.errstate(invalid="ignore"):
            mc = np.nanmean(np.where(np.isfinite(cos[sel]), cos[sel], np.nan), axis=0)
            ma = np.nanmean(ni[sel], axis=0)
            mb = np.nanmean(no[sel], axis=0)
        rows.append({m: dict(cos=(None if not np.isfinite(mc[j]) else float(mc[j])),
                             norm_indoor=(None if not np.isfinite(ma[j]) else float(ma[j])),
                             norm_outdoor=(None if not np.isfinite(mb[j]) else float(mb[j])))
                     for j, m in enumerate(modules)})
        centres.append((k + 0.5) * width)
    return rows, np.array(centres, dtype=float)


def exact_block_bins(z, d, modules, blocks, width):
    """Per-measurement block cosine from the raw arrays, averaged per bin."""
    cos = z["cos"]
    ni, no = z["module_norm_indoor"], z["module_norm_outdoor"]
    steps = z["steps"]
    # the raw arrays carry every module layer_order() listed, in THAT order --
    # index by the stored names, not by the filtered figure rows.
    idx = {m: i for i, m in enumerate(z["modules"].tolist())}
    B = np.full((len(blocks), len(cos)), np.nan)
    for bi, blk in enumerate(blocks):
        cols = [idx[m] for m in modules if block_of(m) == blk]
        c, a, b = cos[:, cols], ni[:, cols], no[:, cols]
        ok = np.isfinite(c) & np.isfinite(a) & np.isfinite(b)
        dot = np.nansum(np.where(ok, c * a * b, 0.0), axis=1)
        na = np.sqrt(np.nansum(np.where(ok, a * a, 0.0), axis=1))
        nb = np.sqrt(np.nansum(np.where(ok, b * b, 0.0), axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            B[bi] = np.where((na > 0) & (nb > 0), dot / (na * nb), np.nan)
    keys = steps // width
    out, centres = [], []
    for k in sorted(set(keys.tolist())):
        sel = keys == k
        out.append(np.nanmean(B[:, sel], axis=1))
        centres.append((k + 0.5) * width)
    return np.array(out).T, np.array(centres, dtype=float)


def whole_line(z, d, width):
    """Per-measurement whole-model cos, and its per-bin mean / sd / n."""
    steps, whole = z["steps"], z["whole_cos"]
    keys = steps // width
    c, m, s, n = [], [], [], []
    for k in sorted(set(keys.tolist())):
        v = whole[keys == k]
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        c.append((k + 0.5) * width)
        m.append(float(v.mean()))
        s.append(float(v.std()))
        n.append(int(v.size))
    return steps, whole, np.array(c), np.array(m), np.array(s), np.array(n)


def headline(d, z, out, w):
    import matplotlib.pyplot as plt
    steps, raw, c, mean, sd, n = whole_line(z, d, w)
    pst = np.array(d["probe_steps"], dtype=float)
    pco = np.array([np.nan if r["cos"] is None else r["cos"]
                    for r in d["joint_vs_joint_whole"]])

    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.plot(steps, raw, color="#9fc3ea", lw=0.7, alpha=0.75,
            label="every consecutive pair of training steps")
    ax.plot(pst, pco, color="#c98b2e", lw=0.9, alpha=0.9, ls="--",
            label="fixed val cloud, every %d steps (the old probe)"
                  % d["config"].get("conflict_every", 50))
    ax.fill_between(c, mean - sd, mean + sd, color="#2a78d6", alpha=0.18, lw=0,
                    label="±1 sd within the bin")
    ax.plot(c, mean, color="#13417a", lw=2.2,
            label="mean per %d-step bin (%d pairs each)" % (w, int(np.median(n))))
    # The same pairs measured the old way: two eval-mode passes at ONE θ.  The
    # gap to the bin mean is the cost of the two shortcuts -- θ(t) vs θ(t+1),
    # and train-mode drop_path on both sides -- measured instead of argued.
    cs = np.asarray(d.get("calibration", {}).get("steps", []), dtype=float)
    cw = np.asarray(d.get("calibration", {}).get("whole_cos", []), dtype=float)
    if cs.size:
        ax.plot(cs, cw, "o", ms=4.5, color="#1f7a4d", mew=0,
                label="same θ, eval mode, same pair (calibration)")
    ax.set_xlabel("training step", color=INK)
    ax.set_ylabel("whole-model cosine", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors=MUTED)
    fin = mean[np.isfinite(mean)]
    last = fin[-max(1, len(fin) // 10):]
    # The same cosine restricted to the 244 modules an eval()-mode pass can
    # score, i.e. the parameter set every probe in runs 04-13 used.  Reported so
    # the train-vs-eval gap cannot be mistaken for a parameter-set difference.
    sub = ""
    cpe = set(d.get("startup_checks", {}).get("cpe_excluded_in_eval", []))
    if cpe:
        mods = list(np.asarray(z["modules"]).tolist())
        keep = np.array([m not in cpe for m in mods])
        c_, a_, b_ = z["cos"][:, keep], z["module_norm_indoor"][:, keep], z["module_norm_outdoor"][:, keep]
        ok = np.isfinite(c_) & np.isfinite(a_) & np.isfinite(b_)
        dot = np.nansum(np.where(ok, c_ * a_ * b_, 0.0), axis=1)
        na = np.sqrt(np.nansum(np.where(ok, a_ * a_, 0.0), axis=1))
        nb = np.sqrt(np.nansum(np.where(ok, b_ * b_, 0.0), axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            wsub = np.where((na > 0) & (nb > 0), dot / (na * nb), np.nan)
        sub = ("   ·   same cosine over the 244 eval-scorable modules: %+.3f"
               % np.nanmean(wsub))
    ax.set_title("%s\n%s" % (TITLE, SUB_TRAIN), color=INK, fontsize=11, loc="left",
                 pad=60)
    ax.annotate("bin means: start %+.3f · end %+.3f · run mean %+.3f · last 10%% %+.3f · "
                "%d of %d bins negative"
                % (fin[0], fin[-1], fin.mean(), last.mean(), int((fin < 0).sum()), len(fin))
                + sub,
                xy=(0.5, -0.16), xycoords="axes fraction", ha="center", fontsize=9, color=INK)
    # above the axes, never over the data: at 150 bins the curve fills the frame
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2,
              bbox_to_anchor=(0.0, 1.005), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bin-width", type=int, default=0,
                    help="override the run's bin width; re-binned from the .npz, "
                         "so any width works without re-running anything")
    a = ap.parse_args()
    run = os.path.basename(os.path.normpath(a.run_dir))
    d, z, partial = load(a.run_dir)
    tag = d["tag"]
    w = a.bin_width or d["bin_width"]
    if a.bin_width and z is None:
        raise SystemExit("--bin-width needs the .npz, which is missing")
    modules = list(d["modules"])
    if z is not None:
        alive_raw = set(np.asarray(z["modules"])[np.isfinite(z["cos"]).any(axis=0)].tolist())
    # layer_order() lists every module that owns a trainable parameter; a couple
    # of dozen never receive a gradient (runs 10/11 recorded 244 of them).  Drop
    # the rows that are empty in every bin rather than drawing blank stripes.
    alive = set()
    if z is not None:
        alive = set(alive_raw)
    else:
        for b in d["bins"]:
            for m, v in b["per_module"].items():
                if v is not None:
                    alive.add(m)
    dropped = [m for m in modules if m not in alive]
    modules = [m for m in modules if m in alive]
    if dropped:
        print("  %d modules never scored, dropped from the figures (e.g. %s)"
              % (len(dropped), ", ".join(dropped[:3])))
    blocks = []
    for m in modules:
        if block_of(m) not in blocks:
            blocks.append(block_of(m))
    note = "%d measurements, every %d steps, averaged per %d steps%s" % (
        d["n_measurements"], d["measure_every"], w, " · PARTIAL" if partial else "")
    n_bins = len(set((np.asarray(z["steps"]) // w).tolist())) if z is not None \
        else len([b for b in d["bins"] if b["n_measurements"]])
    print("%s: tag %s, %d modules, %d blocks, %d bins of %d steps, %d probes (%s)"
          % (run, tag, len(modules), len(blocks), n_bins, w,
             len(d["probe_steps"]), note))

    if z is not None and len(z["steps"]):
        headline(d, z, os.path.join(a.run_dir, "step_conflict_whole_%s.png" % tag), w)
        print("  step_conflict_whole_%s.png" % tag)

    if z is not None and len(z["steps"]):
        rows, centres = bin_rows_npz(z, modules, w)
        _, _, _, whole_bins, _, _ = whole_line(z, d, w)
    else:
        rows, centres = bin_rows_json(d, modules)
        whole_bins = np.array([b["whole_cos"] for b in d["bins"] if b["n_measurements"]],
                              dtype=float)
    if len(centres) < 2:
        print("  only %d bin(s) at width %d -- heatmaps need at least 2, skipping "
              "(pass --bin-width to re-bin)" % (len(centres), w))
        return
    sub = "%s\n%s   ·   %s" % (SUB_TRAIN, run, note)
    M = matrix(rows, modules)
    draw(M, whole_bins, centres, modules, TITLE + " — per module, %d-step means" % w,
         sub, os.path.join(a.run_dir, "conflict_full_trainbins_%s.png" % tag))
    if z is not None and len(z["steps"]):
        B, bc = exact_block_bins(z, d, modules, blocks, w)
        draw(B, whole_bins, bc, blocks, TITLE + " — per block, %d-step means" % w,
             sub, os.path.join(a.run_dir, "conflict_blocks_trainbins_%s.png" % tag))
    print("  conflict_{full,blocks}_trainbins_%s.png" % tag)

    # the old quantity, same conventions, so the two can be compared directly
    psteps = np.array(d["probe_steps"])
    prows = d["joint_vs_joint"]
    if len(psteps) > 1:
        pwhole = whole_model(prows, modules, "norm_indoor", "norm_outdoor")
        psub = "%s\n%s   ·   one cloud per domain, every %d steps" % (
            SUB_PROBE, run, d["config"].get("conflict_every", 50))
        draw(matrix(prows, modules), pwhole, psteps, modules,
             TITLE + " — fixed val cloud, per module", psub,
             os.path.join(a.run_dir, "conflict_full_probe_%s.png" % tag))
        PB = np.array([whole_model(prows, [m for m in modules if block_of(m) == b],
                                   "norm_indoor", "norm_outdoor") for b in blocks])
        draw(PB, pwhole, psteps, blocks, TITLE + " — fixed val cloud, per block",
             psub, os.path.join(a.run_dir, "conflict_blocks_probe_%s.png" % tag))
        print("  conflict_{full,blocks}_probe_%s.png" % tag)

    if len(modules) > 50 and z is not None and len(z["steps"]):
        bdir = os.path.join(a.run_dir, "blocks")
        os.makedirs(bdir, exist_ok=True)
        for i, b in enumerate(blocks):
            bm = [m for m in modules if block_of(m) == b]
            Bm, _bc = exact_block_bins(z, d, modules, [b], w)
            # Bm is (1 block, n_bins): take the ROW, which is this block's exact
            # cosine per bin, not a column (one bin over every block).
            panels = [("training samples, %d-step means" % w,
                       matrix(rows, bm), np.asarray(Bm)[0])]
            draw_block(b, bm, panels, centres,
                       os.path.join(bdir, "%02d_%s_%s.png"
                                    % (i, b.replace(".", "_").replace("+", "_"), tag)))
        print("  blocks/: %d per-block figures" % len(blocks))


if __name__ == "__main__":
    main()
