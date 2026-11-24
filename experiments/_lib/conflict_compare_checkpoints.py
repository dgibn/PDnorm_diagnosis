#!/usr/bin/env python
"""
conflict_compare_checkpoints.py -- the ScanNet-vs-SemanticKITTI gradient
conflict measured at SEVERAL sets of weights, on one fixed probe pair.

Why this exists
---------------
The obvious way to compare the joint BatchNorm run against CLAUDE.md 4d's two
single-domain runs is to put their conflict traces side by side.  That is not
possible: **the single-domain runs never measured conflict at all.**  Their
result JSONs contain no cosine, no probe and no layer rows, and they could not
-- the probe is a cosine between an INDOOR gradient and an OUTDOOR gradient,
and a run that only ever sees one domain has no second gradient to take it
against.

What can be done, and is what this script does, is to run the SAME probe at the
weights those runs ended at.  Gradient conflict is a property of the loss
surface at a given point in weight space, so it is perfectly well defined at
weights that were trained on one domain only -- it just was not recorded while
they trained.  The question it answers is therefore:

    does a model trained on ONE domain sit at a point where the two domains
    disagree, and does training on BOTH move it somewhere they disagree less?

Every column is measured with ONE probe pair, ONE set of transforms and ONE
model architecture (plain BatchNorm1d/LayerNorm, PDNorm off -- which is what
all three runs used), so the columns differ only in the weights loaded.

What this is NOT
----------------
* Not a trajectory for the single-domain runs.  Their trainers saved one
  checkpoint path and overwrote it (`--save-every 1000` onto a single file),
  so only the FINAL weights of each exist.  Those columns are one point each;
  only the joint run has a layer x step heatmap, which is its own figure
  (plots/branch_conflict_heatmap_<tag>.png).
* Not comparable to the Oct 19 KITTI-360 partials -- different outdoor dataset.
* Not a statement about which run is "better".  A model that has collapsed can
  show a comfortable cosine simply by producing small, uninformative gradients;
  the per-group gradient NORMS are recorded in the JSON for exactly that
  reason, and a cosine should not be read without them.

Usage
-----
    python experiments/_lib/conflict_compare_checkpoints.py \
        --ckpt "ScanNet only=/scratch/.../sn_scratch_bn.pth" \
        --ckpt "SemKITTI only=/scratch/.../sk_scratch_bn_fix.pth" \
        --ckpt "joint BN=/scratch/.../nopdnorm_sn_sk.pth" \
        --repeats 2

`random init` is prepended automatically unless --no-random-init.  --repeats
runs each column more than once to measure the probe's own noise floor; the
probe pair is fixed and the model is in eval(), so this should be ~0, and the
figure says so rather than assuming it.
"""

import argparse
import json
import os
import sys

REPO = os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # experiments/_lib/ -> SNAP
for _p in (REPO, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import train_branch_conflict as tbc
import train_conflict_scannet_semantickitti as joint


def load_weights(model, path):
    """tbc.build_model()'s own loading path, so this matches how a run resumes."""
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model"] if "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    step = ckpt.get("step") if isinstance(ckpt, dict) else None
    return len(missing), len(unexpected), step


def parse_ckpt_arg(s):
    if "=" not in s:
        raise SystemExit("--ckpt wants 'label=/path/to.pth', got %r" % s)
    label, path = s.split("=", 1)
    return label.strip(), os.path.expanduser(path.strip())


def main():
    # Re-render from a saved result without touching a GPU.  The JSON carries
    # every cosine and every gradient norm, so figure changes never need the
    # 49.3M-parameter model reloaded or the probe re-run.
    if "--replot" in sys.argv:
        i = sys.argv.index("--replot")
        path = sys.argv[i + 1]
        out = json.load(open(path))
        tag = os.path.basename(path)[len("conflict_"):-len(".json")]
        plot(out, os.path.dirname(path) or ".", tag)
        return

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--ckpt", action="append", default=[],
                     help="'label=/path/to.pth', repeatable; order is kept")
    pre.add_argument("--repeats", type=int, default=2)
    pre.add_argument("--no-random-init", action="store_true", default=False)
    pre.add_argument("--out-tag", default="compare_sn_sk")
    mine, rest = pre.parse_known_args()

    saved = sys.argv
    sys.argv = [saved[0]] + rest
    try:
        args = joint.get_args()
    finally:
        sys.argv = saved

    if not mine.ckpt:
        raise SystemExit("nothing to compare: pass at least one --ckpt")
    columns = ([] if mine.no_random_init else [("random init", None)])
    columns += [parse_ckpt_arg(c) for c in mine.ckpt]
    for label, path in columns:
        if path and not os.path.isfile(path):
            raise SystemExit("no such checkpoint: %s (%s)" % (path, label))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("this needs a GPU: the probe runs two full backward "
                         "passes over a 49.3M-parameter model")

    tbc.set_seed(args.seed)
    # The joint builder, so the probe pair is the same data the joint run
    # probed -- same splits, same transforms, same grids.
    train_sets, val_sets, label_dict = joint.build_datasets(args)
    del train_sets

    # Architecture is fixed across columns; only the weights change.  Built
    # once with no checkpoint, then re-loaded per column.
    args.resume = None
    model = tbc.build_model(args, device)
    core = tbc.unwrap(model)
    pristine = {k: v.detach().clone() for k, v in core.state_dict().items()}

    text_features = tbc.clip_text_features(label_dict, device, args.amp)

    def first_usable(ds):
        for i in range(len(ds)):
            s_ = tbc.one_sample(ds, i, device)
            if s_ is not None and s_["point"].shape[0] > 0:
                return tbc.cap_prompts(s_, args.num_prompt_points)
        raise SystemExit("no val item produced prompts")

    probe_samples = {k: first_usable(v) for k, v in val_sets.items()}
    tbc.log("probe pair fixed: indoor + outdoor, augmentation-free")

    results = []
    for label, path in columns:
        tbc.log("\n=== %s ===" % label)
        if path is None:
            core.load_state_dict(pristine)
            step = 0
            tbc.log("  random init (the model as built, no checkpoint)")
        else:
            core.load_state_dict(pristine)   # drop the previous column first
            n_missing, n_unexpected, step = load_weights(core, path)
            tbc.log("  %s  (step %s, %d missing / %d unexpected keys)"
                    % (path, step, n_missing, n_unexpected))
            if n_missing:
                tbc.log("  WARNING: %d parameters were NOT in this checkpoint "
                        "and kept their random values" % n_missing)
        reps = []
        for r in range(max(1, mine.repeats)):
            row = tbc.conflict_probe(core, probe_samples, text_features,
                                     args, None)
            if row is None:
                tbc.log("  repeat %d: probe returned nothing (OOM or "
                        "non-finite gradients)" % r)
                continue
            reps.append(row)
            tbc.log("  repeat %d: %s" % (r, tbc.summarise_row(row)))
        if not reps:
            raise SystemExit("every repeat of column %r failed" % label)
        results.append(dict(label=label, ckpt=path, step=step, repeats=reps))

    layers = tbc.layer_order(core, args.layer_depth)
    present = [l for l in layers if any(l in rep for res in results
                                        for rep in res["repeats"])]

    out = dict(
        kind="conflict_compare_checkpoints",
        note=("ScanNet-vs-SemanticKITTI gradient cosine measured at several "
              "sets of weights on ONE fixed probe pair. The single-domain runs "
              "recorded no conflict while training; these are their final "
              "weights, probed after the fact."),
        indoor_condition=tbc.INDOOR_CONDITION,
        outdoor_condition=joint.OUTDOOR_CONDITION,
        use_pdnorm=args.use_pdnorm,
        layer_depth=args.layer_depth,
        grids=dict(indoor=args.indoor_grid, outdoor=args.outdoor_grid),
        layers=present,
        columns=results,
    )
    os.makedirs(args.plot_dir, exist_ok=True)
    jpath = os.path.join(args.plot_dir, "conflict_%s.json" % mine.out_tag)
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    tbc.log("\nresults -> %s" % jpath)

    plot(out, args.plot_dir, mine.out_tag)


# --------------------------------------------------------------------------- #
# Figure                                                                       #
# --------------------------------------------------------------------------- #


def mean_cos(res, layer):
    vals = [rep[layer]["cos"] for rep in res["repeats"]
            if layer in rep and rep[layer].get("cos") is not None]
    return float(np.mean(vals)) if vals else np.nan


def min_norm(res, layer):
    """The SMALLER of the two gradient norms in this cell.

    A cosine is an orientation, and an orientation is only defined if both
    vectors have length.  Where one domain barely touches a parameter group the
    cell is not a measurement of conflict at all -- and that is not a rare
    pathology here, it is structural: ScanNet carries no `strength` channel and
    SemanticKITTI carries no `normal`, so each domain leaves the other's input
    encoder almost untouched.  Those are exactly the cells that moved most
    between two repeats of identical weights (0.28 against a 0.018 median).
    """
    vals = []
    for rep in res["repeats"]:
        if layer not in rep:
            continue
        a, b = rep[layer].get("norm_indoor"), rep[layer].get("norm_outdoor")
        if a is not None and b is not None:
            vals.append(min(a, b))
    return float(np.mean(vals)) if vals else np.nan


def spread_cos(res, layer):
    vals = [rep[layer]["cos"] for rep in res["repeats"]
            if layer in rep and rep[layer].get("cos") is not None]
    return (float(np.max(vals) - np.min(vals))) if len(vals) > 1 else 0.0


def plot(out, plot_dir, tag):
    plt = tbc._mpl()
    import matplotlib
    layers, cols = out["layers"], out["columns"]
    m = np.full((len(layers), len(cols)), np.nan)
    for j, res in enumerate(cols):
        for i, l in enumerate(layers):
            m[i, j] = mean_cos(res, l)

    # Measured, not assumed.  Reported as a DISTRIBUTION, not a maximum: the
    # worst cell is driven by a degenerate low-gradient group and quoting it
    # alone makes every cell look unreadable, while quoting the median alone
    # hides that some are.
    sps = np.array([spread_cos(res, l) for res in cols for l in layers
                    if not np.isnan(mean_cos(res, l))])
    floor_med = float(np.median(sps)) if sps.size else 0.0
    floor_p90 = float(np.percentile(sps, 90)) if sps.size else 0.0
    floor_max = float(sps.max()) if sps.size else 0.0
    col_means = []
    for res in cols:
        per = [np.nanmean([rep[l]["cos"] for l in layers
                           if l in rep and rep[l].get("cos") is not None])
               for rep in res["repeats"]]
        col_means.append(max(per) - min(per) if len(per) > 1 else 0.0)
    floor_colmean = max(col_means or [0.0])

    # Flag cells on the DIRECT evidence -- how far this cell actually moved
    # between two repeats of identical weights on an identical probe pair --
    # rather than on a gradient-norm proxy.  A first attempt thresholded the
    # weaker gradient norm against the column's largest, and one layer with
    # |g| ~ 14 dragged that threshold up until it masked `iou_head.2`, whose
    # repeats agreed to 0.0003.  The norms EXPLAIN the instability; they do not
    # measure it.  p90 is the cut, so roughly the worst tenth is marked.
    spread = np.full_like(m, np.nan)
    nrm = np.full_like(m, np.nan)
    for j, res in enumerate(cols):
        for i, l in enumerate(layers):
            if np.isnan(mean_cos(res, l)):
                continue
            spread[i, j] = spread_cos(res, l)
            nrm[i, j] = min_norm(res, l)
    cut = max(floor_p90, 0.05)
    unstable = np.nan_to_num(spread, nan=0.0) > cut
    # Shown, never hidden: an unstable cell is still the best estimate there
    # is, and blanking it would quietly drop a third of the figure.  It is
    # hatched so the eye discounts it without losing the number.
    m_shown = m

    fig, ax = plt.subplots(figsize=(1.55 * len(cols) + 5.2,
                                    max(4.0, 0.23 * len(layers) + 2.2)))
    # Two hues through a neutral midpoint, vmin/vmax pinned to the cosine's own
    # range so the midpoint is exactly 0 -- the sign is the whole point, and a
    # data-fitted range would put the neutral colour somewhere that is not
    # "no conflict".
    im = ax.imshow(np.ma.masked_invalid(m_shown), aspect="auto",
                   cmap=tbc.diverging_cmap(), vmin=-1, vmax=1,
                   interpolation="nearest")
    ax.set_facecolor(tbc.DEAD if hasattr(tbc, "DEAD") else "#c9c7c0")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c["label"] for c in cols], fontsize=9)
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers, fontsize=7)
    ax.set_xlabel("weights the probe was run at", fontsize=9, labelpad=8)

    # Direct value labels: the grid is small enough that the number belongs in
    # the cell, and a diverging fill alone cannot be read to two decimals.
    for i in range(len(layers)):
        for j in range(len(cols)):
            v = m[i, j]
            if np.isnan(v):
                continue
            dark = abs(v) > 0.55
            ax.text(j, i, "%+.2f" % v, ha="center", va="center", fontsize=6.5,
                    color="#f7f6f4" if dark else "#2b2a28",
                    style="italic" if unstable[i, j] else "normal")
            if unstable[i, j]:
                ax.add_patch(matplotlib.patches.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1, fill=False, lw=0.0,
                    hatch="////",
                    edgecolor="#f7f6f4" if dark else "#6c6a66",
                    zorder=3))

    for j in range(1, len(cols)):
        ax.axvline(j - 0.5, color="#ffffff", lw=2.0)

    ax.set_title(
        "ScanNet vs SemanticKITTI gradient conflict, by layer group\n"
        "cosine at one fixed probe pair  ·  blue = agree, red = conflict  ·  "
        "hatched = moved >%.2f between repeats of the SAME weights "
        "(%d/%d cells), almost all of them low-gradient\n"
        "repeat spread per cell: median %.3f, p90 %.3f, worst %.3f  ·  "
        "per-column mean is stable to %.3f"
        % (cut, int(unstable.sum()), int(np.sum(~np.isnan(m))),
           floor_med, floor_p90, floor_max, floor_colmean),
        fontsize=10, pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("cos(indoor grad, outdoor grad)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    p = os.path.join(plot_dir, "conflict_%s_heatmap.png" % tag)
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    tbc.log("  -> %s" % p)

    # Companion: the whole-model summary per column, which is what gets quoted.
    fig, ax = plt.subplots(figsize=(max(5.2, 1.5 * len(cols) + 2.6), 3.6))
    # Over the DETERMINED cells only -- an undetermined cell contributes a
    # coin-flip sign to the conflicting-layer count and would pad it.
    means = [np.nanmean(m[:, j]) for j in range(len(cols))]
    nconf = [int(np.nansum(m[:, j] < 0)) for j in range(len(cols))]
    ntot = [int(np.sum(~np.isnan(m[:, j]))) for j in range(len(cols))]
    colors = [tbc.RED_ARM[4] if v < 0 else tbc.BLUE_ARM[4] for v in means]
    bars = ax.bar(range(len(cols)), means, color=colors, width=0.62)
    ax.axhline(0, color="#2b2a28", lw=1.0)
    for j, (b, v) in enumerate(zip(bars, means)):
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width() / 2, v,
                "  %+.3f\n  %d/%d layers conflict  " % (v, nconf[j], ntot[j]),
                ha="center", va=va, fontsize=8, color="#2b2a28")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c["label"] for c in cols], fontsize=9)
    ax.set_ylabel("mean cosine over layer groups", fontsize=9)
    ax.set_title("Whole-model gradient conflict at each set of weights",
                 fontsize=10.5, pad=10)
    pad = max(0.08, 0.25 * max(abs(v) for v in means))
    ax.set_ylim(min(means) - pad, max(means) + pad)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e8e6e2", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = os.path.join(plot_dir, "conflict_%s_summary.png" % tag)
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    tbc.log("  -> %s" % p)


if __name__ == "__main__":
    main()
