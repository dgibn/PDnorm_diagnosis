"""specialist_drift.py -- how far joint training moved each domain's gradient
away from what that domain's own specialist wants.

This is NOT the run-04 conflict measure.  Run 04 asks "do the two domains
disagree with each other?" and takes both gradients at the SAME weights:

    cos( grad(ScanNet, theta_joint), grad(SemKITTI, theta_joint) )

This asks a different question, one per domain: the joint model and that
domain's specialist are two different sets of weights; shown the SAME scene,
do they want to move in the same direction?

    indoor  row:  cos( grad(ScanNet,  theta_joint), grad(ScanNet,  theta_scannet) )
    outdoor row:  cos( grad(SemKITTI, theta_joint), grad(SemKITTI, theta_semkitti) )

cos = +1  the joint model wants exactly what the specialist wants here.
cos =  0  joint training has left this layer's update unrelated to the
          specialist's.
cos < 0   the joint model would move this layer the opposite way.

So a LOW value marks a layer where sharing the network with the other domain
has distorted what this domain would do on its own.  Read it as "which parts of
the net did the compromise land on", per domain.

Two things make it a fair comparison and both matter:

  * The SAME sample tensor drives both backward passes.  It is built once and
    reused, so GridSample's random point-per-voxel cannot differ between the
    two.  The only thing that changes between the two gradients is the weights.
  * Both passes run in eval(), so BatchNorm uses running statistics and is not
    updated by the measurement, and dropout is off.

Granularity.  tbc's probe groups parameters at --layer-depth 3, which gives 38
coarse prefixes like `backbone.enc.enc1` -- a whole stage, norms and attention
and MLP folded together.  Here grouping is per MODULE (the parameter name minus
its trailing .weight/.bias), so a single BatchNorm1d or a single Linear is its
own row, and every row is tagged with its nn.Module class.  The depth-3 view is
computed as well, from the same gradients, so the two can be lined up.

Averaging.  tbc's in-training probe uses ONE fixed sample pair, which is cheap
enough to run every 50 steps but noisy (CLAUDE.md: repeats of the same
measurement differ by ~0.02).  This runs over --n-samples held-out items per
domain and reports mean with min/max, so a layer-to-layer difference can be
read against the spread instead of guessed at.

    python experiments/_lib/specialist_drift.py \
        --joint-ckpt   /scratch/$USER/snap_conflict_sn_sk/nopdnorm_sn_sk.pth \
        --indoor-ckpt  /scratch/$USER/snap_scannet_scratch/sn_scratch_bn.pth \
        --outdoor-ckpt /scratch/$USER/snap_semantickitti_scratch/sk_scratch_bn_fix.pth \
        --n-samples 16 --no-pdnorm

Writes <plot-dir>/specialist_drift_<tag>.json and two figures, one per domain.
--replot <json> re-renders from a saved result with no GPU and no model.
"""

import argparse
import json
import os
import sys

REPO = os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8884"
GRID = "#e6e5e1"
# The project's diverging pair (branch_conflict_figures.py): cool = agreement,
# warm = the joint model pulling the other way, neutral gray at zero.
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
RED = ["#fbd6d5", "#f4a9a7", "#ec7d7a", "#e34948", "#c23434", "#9e2424", "#7a1818"]

DOMAIN_TITLE = {"indoor": "ScanNet", "outdoor": "SemanticKITTI"}
NORM_CLASSES = ("BatchNorm1d", "LayerNorm", "PDNorm", "GroupNorm", "BatchNorm")


# --------------------------------------------------------------------------- #
# measurement                                                                  #
# --------------------------------------------------------------------------- #

def module_key(param_name):
    """Parameter name minus its trailing .weight / .bias -> the module path."""
    parts = param_name.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else param_name


def depth_key(param_name, depth=3):
    parts = param_name.split(".")
    if len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts[:depth])


def flat_grads(model, sample, text_features, args):
    """{param_name: cpu grad vector} for one backward, or None if non-finite."""
    import train_branch_conflict as tbc
    groups = tbc.backward_grads(model, sample, text_features, args, None)
    if groups is None:
        return None
    out = {}
    for params in groups.values():
        out.update(params)
    return out


def whole_cosine(ga, gb):
    """Whole-model cosine without materialising two 49.3M-element vectors."""
    import torch
    dot = aa = bb = 0.0
    for name, a in ga.items():
        b = gb.get(name)
        if b is None:
            continue
        a = a.double().reshape(-1)
        b = b.double().reshape(-1)
        dot += float(torch.dot(a, b))
        aa += float(a.pow(2).sum())
        bb += float(b.pow(2).sum())
    if aa <= 0.0 or bb <= 0.0:
        return None
    return dot / (aa ** 0.5 * bb ** 0.5)


def cosines(ga, gb, keyfn):
    """Group both gradient dicts by keyfn and cosine them group by group."""
    import torch
    buckets = {}
    for name in ga:
        if name in gb:
            buckets.setdefault(keyfn(name), []).append(name)
    row = {}
    for key, names in buckets.items():
        va = torch.cat([ga[n].double().reshape(-1) for n in names])
        vb = torch.cat([gb[n].double().reshape(-1) for n in names])
        na, nb = float(va.norm()), float(vb.norm())
        row[key] = dict(cos=None, norm_joint=na, norm_specialist=nb,
                        n_params=int(va.numel()))
        if na > 0.0 and nb > 0.0:
            row[key]["cos"] = float(torch.dot(va, vb) / (na * nb))
    return row


def aggregate(rows):
    """List of per-sample {key: {...}} -> {key: mean/min/max/n}."""
    out = {}
    keys = sorted({k for r in rows for k in r})
    for k in keys:
        vals = [r[k]["cos"] for r in rows if k in r and r[k]["cos"] is not None]
        nj = [r[k]["norm_joint"] for r in rows if k in r]
        ns = [r[k]["norm_specialist"] for r in rows if k in r]
        npar = next((r[k]["n_params"] for r in rows if k in r), 0)
        sem = (float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
               if len(vals) > 1 else None)
        mean = float(np.mean(vals)) if vals else None
        out[k] = dict(
            cos=mean,
            cos_min=(float(np.min(vals)) if vals else None),
            cos_max=(float(np.max(vals)) if vals else None),
            cos_std=(float(np.std(vals, ddof=1)) if len(vals) > 1 else None),
            cos_sem=sem,
            ci95=(1.96 * sem if sem is not None else None),
            # does the 95% interval clear zero?
            significant=(bool(abs(mean) > 1.96 * sem)
                         if (sem and mean is not None) else False),
            values=[float(v) for v in vals],
            n=len(vals), n_params=npar,
            norm_joint=(float(np.mean(nj)) if nj else None),
            norm_specialist=(float(np.mean(ns)) if ns else None),
        )
    return out


def measure(args, mine):
    import torch
    import train_branch_conflict as tbc
    import train_conflict_scannet_semantickitti as joint

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("this needs a GPU: two full backward passes over a "
                         "49.3M-parameter model, per sample, per domain")

    tbc.set_seed(args.seed)
    # The joint builder, so the samples are the same data, splits, transforms
    # and grids the joint run saw.
    train_sets, val_sets, label_dict = joint.build_datasets(args)
    del train_sets

    args.resume = None
    # Per-module grouping, and no synthetic pdnorm rows: the grouping is done
    # here, from the parameter names.
    args.layer_depth = 99
    args.pdnorm_rows = False

    model = tbc.build_model(args, device)
    core = tbc.unwrap(model)
    text_features = tbc.clip_text_features(label_dict, device, args.amp)

    mod_class = {n: type(m).__name__ for n, m in core.named_modules()}

    def load(path):
        ck = torch.load(path, map_location="cpu")
        return ck["model"] if isinstance(ck, dict) and "model" in ck else ck

    states = {"joint": load(mine.joint_ckpt),
              "indoor": load(mine.indoor_ckpt),
              "outdoor": load(mine.outdoor_ckpt)}
    for k, sd in states.items():
        missing, unexpected = core.load_state_dict(sd, strict=False)
        tbc.log("%-8s %s  (%d missing, %d unexpected keys)"
                % (k, getattr(mine, "%s_ckpt" % k), len(missing), len(unexpected)))
        if missing:
            tbc.log("  WARNING: %d parameters absent from this checkpoint kept "
                    "their random values" % len(missing))

    results = {}
    was = core.training
    core.eval()
    try:
        for dom in ("indoor", "outdoor"):
            ds = val_sets[dom]
            tbc.log("\n=== %s: %s specialist vs joint, %d val items available ==="
                    % (dom, DOMAIN_TITLE[dom], len(ds)))
            per_module, per_depth3, used, wholes = [], [], [], []
            i = 0
            while len(used) < mine.n_samples and i < len(ds):
                idx = i
                i += 1
                sample = tbc.one_sample(ds, idx, device)
                if sample is None or sample["point"].shape[0] == 0:
                    continue
                sample = tbc.cap_prompts(sample, args.num_prompt_points)
                try:
                    # SAME sample tensor for both passes; only the weights move.
                    core.load_state_dict(states["joint"], strict=False)
                    gj = flat_grads(core, sample, text_features, args)
                    core.load_state_dict(states[dom], strict=False)
                    gs = flat_grads(core, sample, text_features, args)
                except torch.cuda.OutOfMemoryError:
                    tbc.log("  item %d: OOM, skipped" % idx)
                    core.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                if gj is None or gs is None:
                    tbc.log("  item %d: non-finite gradients, skipped" % idx)
                    continue
                per_module.append(cosines(gj, gs, module_key))
                per_depth3.append(cosines(gj, gs, lambda n: depth_key(n, 3)))
                used.append(idx)
                whole = whole_cosine(gj, gs)
                wholes.append(whole)
                tbc.log("  item %-4d whole-model cos %+.4f" % (idx, whole))
                del gj, gs, sample
                torch.cuda.empty_cache()

            if not used:
                raise SystemExit("no usable val item for domain %r" % dom)
            results[dom] = dict(
                specialist=DOMAIN_TITLE[dom],
                ckpt=getattr(mine, "%s_ckpt" % dom),
                n_samples=len(used), items=used,
                whole_model_cos=float(np.mean(wholes)),
                whole_model_cos_min=float(np.min(wholes)),
                whole_model_cos_max=float(np.max(wholes)),
                modules=aggregate(per_module),
                depth3=aggregate(per_depth3),
            )
            tbc.log("  %d samples averaged, %d modules"
                    % (len(used), len(results[dom]["modules"])))
    finally:
        core.train(was)
        core.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    return dict(
        kind="specialist_drift",
        note=("Per-domain cosine between the gradient the JOINT model wants and "
              "the gradient that domain's OWN specialist wants, on the same "
              "held-out sample. Low = joint training distorted this layer for "
              "this domain. NOT the same measure as branch_conflict_*, which "
              "compares the two DOMAINS at one set of weights."),
        joint_ckpt=mine.joint_ckpt,
        use_pdnorm=args.use_pdnorm,
        grids=dict(indoor=args.indoor_grid, outdoor=args.outdoor_grid),
        num_prompt_points=args.num_prompt_points,
        module_class=mod_class,
        domains=results,
    )


# --------------------------------------------------------------------------- #
# figures -- one per domain                                                    #
# --------------------------------------------------------------------------- #

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRID, "font.size": 9,
    })
    return plt


def shade(v, lim):
    """Diverging: warm below zero, cool above, stepped by |v| relative to lim."""
    ramp = RED if v < 0 else BLUE
    frac = min(1.0, abs(v) / lim) if lim > 0 else 0.0
    return ramp[min(len(ramp) - 1, 1 + int(frac * (len(ramp) - 2)))]


def bars(ax, names, vals, lo, hi, lim, title, sig=None):
    y = range(len(vals))
    sig = [True] * len(vals) if sig is None else sig
    ax.barh(y, vals, color=[shade(v, lim) for v in vals], height=0.62,
            alpha=1.0, zorder=3)
    # a bar whose 95% interval straddles zero is not evidence of anything;
    # fade it rather than letting the ranking imply it is real
    for bar, ok in zip(ax.patches, sig):
        if not ok:
            bar.set_alpha(0.30)
    # measured spread across samples, drawn as a whisker, not a hidden mean
    for i, (a, b) in enumerate(zip(lo, hi)):
        ax.plot([max(a, -lim), min(b, lim)], [i, i], color=INK_MUTED, lw=0.9,
                zorder=4, solid_capstyle="butt")
        for edge, end in ((-lim, a), (lim, b)):
            if (end < -lim) if edge < 0 else (end > lim):
                ax.plot([edge], [i], marker=("<" if edge < 0 else ">"),
                        ms=3.0, color=INK_MUTED, zorder=4)
    ax.axvline(0, color=INK_MUTED, lw=1, zorder=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=5.6)
    ax.invert_yaxis()                      # most-drifted at the top
    ax.set_xlim(-lim, lim)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    # label only the rows whose interval clears zero -- labelling every bar on
    # a 160-row panel is unreadable, and the faded ones carry no claim anyway
    mark = [i for i, ok in enumerate(sig) if ok]
    if not mark:
        mark = [0, len(vals) - 1]
    for i in mark:
        v = vals[i]
        ax.text(v + (0.02 * lim if v >= 0 else -0.02 * lim), i, "%+.2f" % v,
                va="center", ha="left" if v >= 0 else "right",
                fontsize=6.4, color=INK_2, zorder=5)
    ax.set_title(title, loc="left", fontsize=9.2, color=INK, pad=7)


def plot_domain(out, dom, plot_dir, tag, top_n):
    plt = _mpl()
    res = out["domains"][dom]
    cls = out["module_class"]
    mods = {k: v for k, v in res["modules"].items() if v["cos"] is not None}

    # Every measured module appears exactly once: the norm layers in their own
    # panel, the rest split across the remaining panels.  No truncation -- an
    # earlier version drew only the 28 lowest, which hid every POSITIVE result
    # (text_head.2 among them) off the figure entirely.
    norm_keys = sorted([k for k in mods if cls.get(k, "") in NORM_CLASSES],
                       key=lambda k: mods[k]["cos"])
    other_keys = sorted([k for k in mods if cls.get(k, "") not in NORM_CLASSES],
                        key=lambda k: mods[k]["cos"])
    if top_n:                                   # optional compact view
        norm_keys = norm_keys[:top_n]
        other_keys = other_keys[:top_n]

    def series(ks):
        ci = [mods[k].get("ci95") or 0.0 for k in ks]
        mu = [mods[k]["cos"] for k in ks]
        return (mu,
                [m - c for m, c in zip(mu, ci)],
                [m + c for m, c in zip(mu, ci)],
                [bool(mods[k].get("significant")) for k in ks])

    def type_tag(k):
        short = {"BatchNorm1d": "BN", "LayerNorm": "LN", "Linear": "Linear",
                 "Conv1d": "Conv", "SubMConv3d": "SpConv",
                 "Embedding": "Embed"}.get(cls.get(k, ""), cls.get(k, "")[:10])
        base = k.replace("backbone.", "bb.")
        return "%s  \u00b7 %s" % (base, short) if short else base

    # split the non-norm modules into two equal columns so the figure stays a
    # readable shape instead of one 160-row strip
    half = (len(other_keys) + 1) // 2
    panels = [
        (norm_keys, [k.replace("backbone.", "bb.") for k in norm_keys],
         "Normalisation layers  \u2014  all %d, ranked" % len(norm_keys)),
        (other_keys[:half], [type_tag(k) for k in other_keys[:half]],
         "Other modules, ranked  \u2014  %d of %d" % (half, len(other_keys))),
        (other_keys[half:], [type_tag(k) for k in other_keys[half:]],
         "Other modules, ranked  \u2014  %d of %d" % (len(other_keys) - half,
                                                     len(other_keys))),
    ]
    panels = [p for p in panels if p[0]]

    allmu = [mods[k]["cos"] for k in mods]
    allci = [mods[k].get("ci95") or 0.0 for k in mods]
    bar_span = max([abs(x) for x in allmu] + [0.02])
    whisk = [abs(m) + c for m, c in zip(allmu, allci)]
    lim = min(1.0, max(bar_span * 1.12,
                       float(np.percentile(whisk, 85)) if whisk else 0.0, 0.05))

    rows = max(len(p[0]) for p in panels)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.4 * len(panels), max(3.4, 0.158 * rows + 3.0)))
    if len(panels) == 1:
        axes = [axes]

    for ax, (ks, labels, title) in zip(axes, panels):
        mu, lo, hi, sig = series(ks)
        bars(ax, labels, mu, lo, hi, lim, title, sig)
    for ax in axes:
        ax.set_xlabel("cos( joint gradient , %s-specialist gradient )"
                      % res["specialist"], fontsize=8)

    fig.suptitle(
        "%s: joint model's gradient vs the %s specialist's, same scene"
        % (DOMAIN_TITLE[dom], res["specialist"]),
        x=0.006, y=0.988, ha="left", fontsize=11.5, color=INK)
    caption = (
        "+1 = joint wants what the specialist wants  ·  0 = unrelated  ·  "
        "below 0 = opposite direction.   Whole model: %+.3f\n"
        "%d held-out %s items.  Whisker = 95%% CI;  FADED = interval "
        "straddles zero, i.e. not distinguishable from no drift.\n"
        "Same sample in both passes, only the weights differ.  Shared "
        "x-scale; whiskers past the axis clipped.  The two weight sets were "
        "trained independently, so near-zero is the baseline — read the "
        "departures, not the rank."
        % (res["whole_model_cos"], res["n_samples"], res["specialist"]))
    fig.text(0.006, 0.952, caption, fontsize=7.2, color=INK_MUTED,
             ha="left", va="top", linespacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.872))
    p = os.path.join(plot_dir, "specialist_drift_%s_%s.png" % (tag, dom))
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)
    return p


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--replot", default=None)
    pre.add_argument("--joint-ckpt")
    pre.add_argument("--indoor-ckpt")
    pre.add_argument("--outdoor-ckpt")
    pre.add_argument("--n-samples", type=int, default=16)
    pre.add_argument("--top-n", type=int, default=0,
                     help="0 = every module (default); N = only the N "
                          "lowest in each panel, a compact view")
    pre.add_argument("--out-tag", default="sn_sk")
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        print(__doc__)
        print(pre.format_help())
        print("All other options are train_branch_conflict.py's; pass --help to "
              "that script to list them.")
        return
    mine, rest = pre.parse_known_args()

    if mine.replot:
        out = json.load(open(mine.replot))
        d = os.path.dirname(os.path.abspath(mine.replot)) or "."
        tag = os.path.basename(mine.replot)[len("specialist_drift_"):-len(".json")]
        for dom in out["domains"]:
            plot_domain(out, dom, d, tag, mine.top_n)
        return

    for f in ("joint_ckpt", "indoor_ckpt", "outdoor_ckpt"):
        p = getattr(mine, f)
        if not p:
            raise SystemExit("--%s is required" % f.replace("_", "-"))
        if not os.path.isfile(p):
            raise SystemExit("no such checkpoint: %s" % p)

    import train_conflict_scannet_semantickitti as joint
    saved = sys.argv
    sys.argv = [saved[0]] + rest
    try:
        args = joint.get_args()
    finally:
        sys.argv = saved

    out = measure(args, mine)

    os.makedirs(args.plot_dir, exist_ok=True)
    jp = os.path.join(args.plot_dir, "specialist_drift_%s.json" % mine.out_tag)
    with open(jp, "w") as fh:
        json.dump(out, fh)
    print("\nresults -> %s" % jp)
    for dom in out["domains"]:
        plot_domain(out, dom, args.plot_dir, mine.out_tag, mine.top_n)


if __name__ == "__main__":
    main()
