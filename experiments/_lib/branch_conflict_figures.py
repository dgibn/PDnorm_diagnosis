#!/usr/bin/env python
"""
branch_conflict_figures.py -- re-render the gradient-conflict heatmaps so they
can actually be read.

train_branch_conflict.py's own heatmap gives every probe step its own column at
0.38 in, so a 15,000-step run probed every 50 steps is 301 columns and the PNG
comes out 21,344 px wide.  Nothing on it is legible without zooming, which
defeats the point of a heatmap.  Two changes here:

  * columns are BINNED (--bins, default 60): consecutive probes are averaged,
    so the figure is a readable width and the per-probe jitter -- the probe is
    two single samples, so it is noisy -- is averaged out instead of drawn.
  * the colour scale is CLIPPED to the data (--vmax, default auto).  The
    cosines in these runs live inside +/-0.25, and stretching that over a
    -1..+1 ramp renders the entire figure as off-white.  The clip is stated in
    the colourbar label so the figure cannot be misread as full-scale.

Also fixes a legibility trap in the original: "not co-active" cells were drawn
in MID (#f0efec), which is also what the diverging ramp puts at cos = 0, so a
layer only one domain touches looked identical to a layer the two domains
agree-to-differ on.  Here they get a distinctly darker grey.

It also renders the two mIoU figures, which the trainer's --summarize draws
only as before/after bars across every run at once:

  * branch_conflict_miou.png -- final mIoU per run, one panel per eval domain,
    with the native-routing control drawn as a reference line and the spread
    across the 32 held-out scenes as a whisker.  The "before" bars are dropped:
    every run starts from the SAME random init (0.013 indoor / 0.002 outdoor),
    so five copies of that bar only compress the axis.  It is stated in the
    footnote instead.
  * branch_conflict_miou_delta.png -- the same 32 scenes are evaluated in every
    run, so each forced run can be differenced against native scene by scene.
    The gaps between the bars above are 0.03-0.06 mIoU; this panel is what says
    whether that survives the per-scene spread.

Runs whose JSON is a <tag>_partial.json checkpoint are skipped -- they are the
trainer's mid-run dumps, carry no force_domain, and would otherwise be drawn
twice.

Reads the same branch_conflict_<tag>.json files the trainer writes; computes
nothing, touches no GPU, imports no torch.

    python experiments/_lib/branch_conflict_figures.py
    python experiments/_lib/branch_conflict_figures.py --bins 30 --vmax 0.25
"""

import argparse
import glob
import json
import os
import warnings

import numpy as np

REPO = os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # experiments/_lib/ -> SNAP
PLOT_DIR = os.path.join(REPO, "plots")

# Palette copied from train_branch_conflict.py:1656 so the two sets of figures
# sit together without a visible seam.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8a84"
GRID = "#e6e5e1"
MID = "#f0efec"
DEAD = "#c9c7c0"          # "not co-active" -- deliberately NOT MID
# Categorical slots 1-3 of the same documented palette; this triple is the one
# validated for all-pairs use, and every bar carries a direct value label
# because slot 3 sits under 3:1 on this surface.
ARM_COLOR = {
    # No-PDNorm is drawn in neutral ink rather than a fourth hue: it is the
    # absence of the mechanism, not another series, and the palette's fourth
    # categorical slot (yellow) sits beside orange, which fails the all-pairs
    # separation gate.
    "nopdnorm": "#52514e",
    "native": "#2a78d6",
    "forced": "#eb6834",
    "forced+grid": "#1baf7a",
    "forced+coords": "#1baf7a",
}
# The two geometry arms share a hue and separate by texture: a fourth
# categorical slot would put yellow beside orange, which fails the all-pairs
# gate, and these two ARE the same intervention bar the grid.
ARM_HATCH = {"forced+coords": "////"}
ARM_LABEL = {
    "nopdnorm": "no PDNorm (plain BatchNorm / LayerNorm)",
    "native": "native routing (control)",
    "forced": "branch forced",
    "forced+grid": "branch forced + coords & grid scaled",
    "forced+coords": "branch forced + coords scaled, grid left native",
}
ARM_ORDER = ["native", "nopdnorm", "forced", "forced+grid", "forced+coords"]
BLUE_ARM = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
RED_ARM = ["#fbd6d5", "#f4a9a7", "#ec7d7a", "#e34948", "#c23434", "#9e2424", "#7a1818"]


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.edgecolor": GRID,
        "font.size": 9,
    })
    return plt


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    stops = list(reversed(RED_ARM)) + [MID] + BLUE_ARM
    return LinearSegmentedColormap.from_list("conflict", stops, N=256)


def load_runs(plot_dir):
    """Every finished run under plot_dir, in a fixed reading order.

    <tag>_partial.json is the trainer's mid-run dump: it has no force_domain
    and duplicates a run that also has a final file, so it is skipped.
    """
    runs = []
    for p in sorted(glob.glob(os.path.join(plot_dir, "branch_conflict_*.json"))):
        if p.endswith("_partial.json"):
            continue
        with open(p) as f:
            r = json.load(f)
        if "force_domain" not in r:
            print("  skipping %s: no force_domain" % os.path.basename(p))
            continue
        r["_path"] = p
        runs.append(r)
    runs.sort(key=lambda r: (ARM_ORDER.index(arm_of(r)), r["force_domain"]))
    return runs


def arm_of(r):
    """native | forced | forced+grid | forced+coords.

    Runs written before --geom-coords-only existed carry no geometry["mode"];
    for those, a geometry block at all means --geom-to-forced.
    """
    if not (r.get("config") or {}).get("use_pdnorm", True):
        return "nopdnorm"
    if r["force_domain"] == "native":
        return "native"
    g = r.get("geometry")
    if not g:
        return "forced"
    return "forced+coords" if g.get("mode") == "coords" else "forced+grid"


def geometry_line(r):
    """One-line statement of the grid/coord-scale the run was trained under."""
    if arm_of(r) == "nopdnorm":
        return ("PDNorm removed  ·  plain BatchNorm1d / LayerNorm, one set of "
                "statistics and one affine for both domains")
    g = r.get("geometry")
    if not g:
        return "native geometry  ·  each domain keeps its own grid and coordinate scale"
    grids, scales = g.get("grids", {}), g.get("coord_scales", {})
    head = ("coordinates scaled, grid left native:  "
            if g.get("mode") == "coords"
            else "geometry matched to the forced branch:  ")
    doms = [d for d in ("indoor", "outdoor") if d in grids or d in scales]
    parts = []
    for d in doms:
        parts.append("%s grid %.3g · coords x%.3g"
                     % (d, grids.get(d, float("nan")), scales.get(d, 1.0)))
    return head + "   |   ".join(parts)


ARM_SUFFIX = {"forced+grid": "+ coords & grid", "forced+coords": "+ coords only"}
# Forcing a branch mis-routes the OTHER domain: everything goes through the
# named branch, so --force-domain Indoor is the run in which the KITTI-360
# samples are the ones on the wrong branch.
MISROUTED = {"Indoor": "KITTI-360 mis-routed", "Outdoor": "ScanNet mis-routed"}


def outdoor_name(result):
    """Which dataset actually supplied the outdoor gradient in THIS run.

    The outdoor stream is not always KITTI-360.  branch_conflict's original
    arms (Oct 19) read KITTI-360 raw sweeps; the Nov 3 joint run reads
    SemanticKITTI, because KITTI-360 no longer exists on /scratch.  The two
    are NOT comparable -- different sensor, different label recovery, different
    grid -- so the figure has to say which one it drew rather than assume.
    Read it off the config the trainer wrote, not off the tag.
    """
    cfg = result.get("config") or {}
    if cfg.get("semantickitti_root"):
        return "SemanticKITTI"
    if cfg.get("kitti360_root"):
        return "KITTI-360"
    return "the outdoor domain"



def column_label(r):
    """Full identification of an arm, for figures where columns sit together.

    "Indoor" alone is ambiguous once there are three arms forced to the Indoor
    branch -- plain, coords+grid, and coords-only all read "Indoor".
    """
    if arm_of(r) == "nopdnorm":
        return "no PDNorm\nplain BN / LN\nno branches at all"
    if r["force_domain"] == "native":
        return "native\nown branch each\n(control)"
    tail = ARM_SUFFIX.get(arm_of(r), "native geometry")
    return "forced %s\n%s\n%s" % (r["force_domain"],
                                   MISROUTED[r["force_domain"]], tail)


def run_label(r, sep="\n"):
    if arm_of(r) == "nopdnorm":
        return "no PDNorm" + sep + "(plain BN)"
    if r["force_domain"] == "native":
        return "native" + sep + "(control)"
    tail = ARM_SUFFIX.get(arm_of(r))
    return "forced %s" % r["force_domain"] + (sep + tail if tail else "")


def layer_group(name):
    """Coarse block a layer belongs to, for the heatmap's separator rules.

    39 unbroken rows is a wall; the eye needs the model's own divisions to find
    "the input encoders flip red late" without counting labels.
    """
    if name.startswith("input_encoder"):
        return "input encoder"
    if name.startswith("backbone"):
        return "backbone"
    if name.endswith("_token"):
        return "tokens"
    if name.startswith("merge"):
        return "merge"
    if "_head" in name:
        return "heads"
    if name.startswith("pdnorm"):
        return "PDNorm"
    return "other"


def group_bounds(layers):
    """[(first_row, last_row, group_name)] over consecutive runs of a group."""
    out = []
    start = 0
    for i in range(1, len(layers) + 1):
        if i == len(layers) or layer_group(layers[i]) != layer_group(layers[start]):
            out.append((start, i - 1, layer_group(layers[start])))
            start = i
    return out


def conflict_matrix(result):
    """layers x probe_steps array of cosine, NaN where not co-active."""
    layers = result["layers"]
    rows = result["conflict"]
    m = np.full((len(layers), len(rows)), np.nan)
    for j, row in enumerate(rows):
        for i, name in enumerate(layers):
            cell = row.get(name)
            if cell is not None and cell.get("cos") is not None:
                m[i, j] = cell["cos"]
    return m


def bin_columns(m, steps, nbins):
    """Average consecutive probe columns into at most nbins columns.

    A bin that is NaN in every probe stays NaN: a layer that is never
    co-active must not be averaged into looking like a zero.
    """
    n = m.shape[1]
    if n <= nbins:
        return m, [str(s) for s in steps]
    edges = np.linspace(0, n, nbins + 1).astype(int)
    out = np.full((m.shape[0], nbins), np.nan)
    labels = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(nbins):
            lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
            out[:, b] = np.nanmean(m[:, lo:hi], axis=1)
            labels.append(str(steps[min(hi - 1, n - 1)]))
    return out, labels


def auto_vmax(mats, pct=90.0, floor=0.05):
    """Symmetric clip at the given percentile of |cos| across every run.

    Pass the BINNED matrices, not the raw ones.  Averaging five consecutive
    probes into a column pulls the per-probe tails in hard -- over these five
    runs the 90th percentile of |cos| is 0.43 raw but 0.28 binned -- so a clip
    taken from the raw values stretches the ramp about 1.7x wider than anything
    the figure actually draws, which is the washed-out look this script exists
    to remove.

    NOT a near-max percentile.  The per-probe cosine is taken over two single
    samples and its tails reach +/-0.95, while its MEDIAN is 0.07-0.10; clipping
    at the 99.5th percentile therefore puts the whole distribution inside two
    shades of off-white, which is the problem this script exists to fix.  The
    90th percentile saturates the outer decile and spends the ramp on the body
    of the data.  The clip is printed on the colourbar, so saturation is
    visible rather than silent.
    """
    vals = np.concatenate([m[~np.isnan(m)].ravel() for m in mats if m.size])
    if vals.size == 0:
        return 1.0
    v = float(np.percentile(np.abs(vals), pct))
    return max(floor, min(1.0, round(v + 0.049, 2)))


def faint_rows(result, frac=0.05):
    """Rows whose two gradients are both structurally tiny -- cos is noise there.

    A cosine is scale-free: two gradients of norm 1e-3 give just as confident a
    -0.9 as two of norm 10.  In a ScanNet-vs-SemanticKITTI probe three input
    channels are DOMAIN-EXCLUSIVE -- ScanNet has no intensity, SemanticKITTI
    has neither RGB nor normals -- so each domain barely touches the other's
    encoder and those rows draw as the darkest red band on the figure while
    carrying almost no gradient.  Reading them as "the strongest conflict in
    the model" is exactly backwards.

    The cut is on the MEASURED weaker-of-the-two norm, median over probes,
    against the across-row median of the same quantity.  On the Nov 3 joint run
    it separates cleanly: normals 0.013x, intensity 0.015x, rgb 0.033x, then
    the next row up is 0.071x.  Marked, never hidden -- the value stays on the
    figure and the reader is told not to weight it.
    """
    layers = result["layers"]
    w = []
    for L in layers:
        v = [min(r[L]["norm_indoor"], r[L]["norm_outdoor"])
             for r in result["conflict"]
             if L in r and r[L].get("norm_indoor") is not None]
        w.append(np.median(v) if v else np.nan)
    w = np.array(w, dtype=float)
    med = np.nanmedian(w)
    if not np.isfinite(med) or med <= 0:
        return np.zeros(len(layers), dtype=bool), w, med
    return np.nan_to_num(w, nan=med) < frac * med, w, med


def heatmap(result, plot_dir, nbins, vmax, suffix="_readable"):
    plt = _mpl()
    layers = result["layers"]
    m = conflict_matrix(result)
    if m.size == 0:
        print("  %s: no conflict data" % result["tag"])
        return
    m, labels = bin_columns(m, result["probe_steps"], nbins)

    fig, ax = plt.subplots(figsize=(max(7.0, 0.17 * m.shape[1] + 6.4),
                                    max(3.2, 0.21 * len(layers) + 1.8)))
    cmap = diverging_cmap()
    cmap.set_bad(DEAD)
    im = ax.imshow(np.ma.masked_invalid(m), aspect="auto", cmap=cmap,
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_yticks(range(len(layers)))
    faint, wnorm, wmed = faint_rows(result)
    ax.set_yticklabels([("\u2021 " if f else "") + L
                        for L, f in zip(layers, faint)], fontsize=7.5)
    for yi in np.flatnonzero(faint):
        ax.add_patch(plt.Rectangle((-0.5, yi - 0.5), m.shape[1], 1.0,
                                   fill=False, hatch="////", linewidth=0,
                                   edgecolor=SURFACE, zorder=4))
    blocks = group_bounds(layers)
    for lo_i, hi_i, gname in blocks:
        if lo_i:
            ax.axhline(lo_i - 0.5, color=SURFACE, lw=2.2, zorder=3)
        ax.text(m.shape[1] - 0.4, (lo_i + hi_i) / 2.0, "  " + gname,
                va="center", ha="left", fontsize=8, color=INK_2,
                clip_on=False)
    # One label every few bins; 60 step numbers side by side is its own mess.
    stride = max(1, len(labels) // 12)
    ticks = list(range(0, len(labels), stride))
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[t] for t in ticks], fontsize=7.5)
    ax.set_xlabel("training step  (each column = mean over %d consecutive probes)"
                  % max(1, len(result["probe_steps"]) // m.shape[1]))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    routing = ("no domain branches at all" if arm_of(result) == "nopdnorm"
               else "branch forced to %s" % result["force_domain"])
    ax.set_title("Gradient conflict between ScanNet and %s, by layer\n"
                 % outdoor_name(result) +
                 "%s  ·  cosine of the two gradients  ·  "
                 "red = opposing, blue = agreeing\n%s"
                 % (routing, geometry_line(result)),
                 loc="left", fontsize=10, color=INK, pad=10)
    # pad has to clear the group labels written just outside the right edge.
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.062)
    cb.set_label("cos(g_indoor, g_outdoor)  ·  scale clipped to ±%.2f" % vmax,
                 color=INK_2, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7)
    note = ("grey = layer not co-active (only one domain produced a gradient "
            "there) — distinct from cos = 0, which is near-white")
    if faint.any():
        note += ("\n\u2021 hatched = both gradients structurally tiny "
                 "(weaker |g| under %d%% of the across-layer median %.2f): "
                 "%s. A cosine is scale-free, so these cells are the most "
                 "saturated on the figure while carrying the least gradient "
                 "— do not read them as the model's strongest conflict."
                 % (5, wmed,
                    ", ".join("%s %.3f" % (layers[i], wnorm[i])
                              for i in np.flatnonzero(faint))))
    # Wrap by hand: fig.text does not, and the hatch note is ~330 characters,
    # which ran off the right edge of the canvas the first time it was drawn.
    import textwrap
    note = "\n".join(w for line in note.split("\n")
                     for w in (textwrap.wrap(line, 150) or [""]))
    nlines = note.count("\n") + 1
    fig.text(0.012, 0.012, note, fontsize=7.5, color=INK_MUTED, va="bottom")
    fig.tight_layout(rect=(0, min(0.14, 0.016 + 0.016 * nlines), 1, 1))
    p = os.path.join(plot_dir, "branch_conflict_heatmap_%s%s.png"
                     % (result["tag"], suffix))
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("  -> %s" % p)


def compare(runs, plot_dir, vmax=None, skip_arms=("forced+coords",)):
    """The arms side by side, on the clipped scale.

    The coords-only arms are left out by default.  Every other column holds the
    voxelisation fixed and moves only the routing (and, for +coords & grid, the
    coordinate magnitude), so a column-to-column read is a read of that one
    intervention.  --geom-coords-only also re-voxelises the mis-routed domain
    -- -49% voxels on KITTI, +43% on ScanNet -- so its per-layer means are not
    the same quantity, and side by side they invite exactly the comparison the
    numbers do not support.  Their own heatmaps are still written, and
    --compare-all-arms puts them back.
    """
    plt = _mpl()
    dropped = [r for r in runs if arm_of(r) in skip_arms]
    runs = [r for r in runs if arm_of(r) not in skip_arms]
    for r in dropped:
        print("  compare: leaving out %s (%s)" % (r["tag"], arm_of(r)))
    if not runs:
        print("  compare: nothing left to draw")
        return
    all_layers = []
    for r in runs:
        for l in r["layers"]:
            if l not in all_layers:
                all_layers.append(l)
    cols = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for r in runs:
            m = conflict_matrix(r)
            mean = np.nanmean(m, axis=1) if m.size else np.zeros(0)
            lut = dict(zip(r["layers"], mean))
            cols.append([lut.get(l, np.nan) for l in all_layers])
    M = np.array(cols).T
    if vmax is None:
        finite = M[~np.isnan(M)]
        vmax = max(0.05, round(float(np.abs(finite).max()) + 0.049, 2)) if finite.size else 1.0

    fig, ax = plt.subplots(figsize=(max(5.6, 2.4 * len(runs) + 3.4),
                                    max(3.2, 0.21 * len(all_layers) + 2.4)))
    cmap = diverging_cmap()
    cmap.set_bad(DEAD)
    im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap,
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    # The cell values matter more than the shade at three columns wide.
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5,
                        color=INK_2)
            else:
                ax.text(j, i, "%+.2f" % v, ha="center", va="center", fontsize=6.5,
                        color=INK if abs(v) < 0.7 * vmax else SURFACE)
    ax.set_yticks(range(len(all_layers)))
    ax.set_yticklabels(all_layers, fontsize=7.5)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([column_label(r) for r in runs], fontsize=8)
    ax.set_xlabel("arm  ·  the named branch is the one EVERY sample is routed "
                  "through, so the other domain is the mis-routed one")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Mean gradient conflict per layer, forced branches side by side",
                 loc="left", fontsize=10, color=INK, pad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean cos(g_indoor, g_outdoor)  ·  scale clipped to ±%.2f" % vmax,
                 color=INK_2, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7)
    fig.text(0.012, 0.012,
             "n/a = never co-active; under native routing each PDNorm branch is "
             "reached by one domain only, which is the control this run provides",
             fontsize=7.5, color=INK_MUTED)
    # Gloss only the suffixes that actually appear as columns.
    gloss = []
    if any(arm_of(r) == "forced+grid" for r in runs):
        gloss.append("'+ coords & grid' = --geom-to-forced, the mis-routed "
                     "domain rescaled AND its grid rescaled so the "
                     "voxelisation is unchanged")
    if any(arm_of(r) == "forced+coords" for r in runs):
        gloss.append("'+ coords only' = --geom-coords-only, same rescale with "
                     "the grid left native, so the voxelisation moves too")
    if dropped:
        gloss.append("the --geom-coords-only arm%s (%s) %s left out: "
                     "re-voxelising the mis-routed domain makes the per-layer "
                     "mean a different quantity"
                     % ("s" if len(dropped) > 1 else "",
                        ", ".join(r["force_domain"] for r in dropped),
                        "are" if len(dropped) > 1 else "is"))
    if gloss:
        fig.text(0.012, 0.032, "geometry:  " + ";  ".join(gloss),
                 fontsize=7.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p = os.path.join(plot_dir, "branch_conflict_compare_tight.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("  -> %s" % p)


DOMAIN_TITLE = {
    "indoor": "Indoor eval  ·  ScanNet, 32 held-out scenes",
    "outdoor": "Outdoor eval  ·  %s, 32 held-out frames",
}


def domain_title(dom, runs):
    """Panel title, with the outdoor dataset taken from the runs being drawn.

    If a future figure ever mixes a KITTI-360 arm with a SemanticKITTI one,
    say so on the axis instead of picking one name silently -- the two are not
    the same measurement and the bars would not be comparable.
    """
    t = DOMAIN_TITLE[dom]
    if "%s" not in t:
        return t
    names = sorted({outdoor_name(r) for r in runs})
    return t % (" + ".join(names) if names else "the outdoor domain")


def _per_scene(r, dom, phase="miou_after"):
    """{scene name: mIoU} for one run and eval domain."""
    block = (r.get(phase) or {}).get(dom) or {}
    return {s["name"]: s["miou"] for s in block.get("per_scene", [])}


def miou_bars(runs, plot_dir):
    """Final mIoU per run, one panel per eval domain.

    Only the AFTER value is drawn.  Every run starts from the same random init,
    so the before bars are one number per domain repeated five times, and
    plotting them squashes the part that differs into the top fifth of the axis.
    The init is in the footnote instead.
    """
    plt = _mpl()
    doms = [d for d in ("indoor", "outdoor")
            if any((r.get("miou_after") or {}).get(d) for r in runs)]
    if not runs or not doms:
        print("  no mIoU in these runs")
        return

    fig, axes = plt.subplots(1, len(doms), figsize=(6.2 * len(doms), 4.3),
                             sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(runs))[::-1]          # first run at the top

    for ax, dom in zip(axes, doms):
        vals, lo, hi, med = [], [], [], []
        for r in runs:
            vals.append((r["miou_after"][dom] or {}).get("miou", np.nan))
            ps = np.array(sorted(_per_scene(r, dom).values()))
            if ps.size:
                lo.append(np.percentile(ps, 25))
                hi.append(np.percentile(ps, 75))
                med.append(np.median(ps))
            else:
                lo.append(np.nan); hi.append(np.nan); med.append(np.nan)
        vals = np.array(vals)

        ctrl = next((v for v, r in zip(vals, runs)
                     if r["force_domain"] == "native"), None)
        if ctrl is not None:
            ax.axvline(ctrl, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
            ax.text(ctrl, len(runs) - 0.35, " native %.3f" % ctrl, fontsize=7.5,
                    color=INK_MUTED, va="bottom", ha="left")

        for yi, (v, r) in zip(y, zip(vals, runs)):
            a = arm_of(r)
            ax.barh(yi, v, height=0.56, color=ARM_COLOR[a], zorder=2,
                    hatch=ARM_HATCH.get(a), edgecolor=SURFACE, linewidth=0)
        # Per-scene IQR: the bar is instance-weighted over all ~950 instances,
        # this line is the scene-to-scene spread behind it.
        for yi, a, b, m in zip(y, lo, hi, med):
            if np.isnan(a):
                continue
            ax.plot([a, b], [yi, yi], color=SURFACE, lw=3.4, zorder=3)
            ax.plot([a, b], [yi, yi], color=INK_2, lw=1.3, zorder=4)
            ax.plot([m], [yi], marker="|", ms=7, color=INK_2, mew=1.4, zorder=5)
        # Place the number past whichever is further right, the bar end or the
        # whisker, so the two never sit on top of each other.
        for yi, v, h in zip(y, vals, hi):
            edge = v if np.isnan(h) else max(v, h)
            ax.text(edge + 0.014, yi, "%.3f" % v, va="center", ha="left",
                    fontsize=8.5, color=INK, zorder=6)

        ax.set_yticks(y)
        ax.set_yticklabels([run_label(r, sep="  ") for r in runs], fontsize=8.5)
        # One x-scale for both panels: different limits would make two bars of
        # the same length mean different numbers.
        ax.set_xlim(0, max(float(np.nanmax(vals)),
                           float(np.nanmax(hi))) * 1.24)
        ax.set_xlabel("prompted mask mIoU after training")
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(domain_title(dom, runs), loc="left", fontsize=9.5,
                     color=INK_2, pad=8)

    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(facecolor=ARM_COLOR[a], label=ARM_LABEL[a],
                              hatch=ARM_HATCH.get(a), edgecolor=SURFACE)
               for a in ARM_ORDER if any(arm_of(r) == a for r in runs)]
    handles.append(plt.Line2D([], [], color=INK_2, lw=1.3,
                              label="interquartile range over the 32 scenes "
                                    "(tick = median scene)"))
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=2,
               loc="lower left", bbox_to_anchor=(0.008, 0.005))
    fig.suptitle("Prompted mIoU after 15k steps, by forced branch and matched geometry",
                 x=0.008, ha="left", fontsize=11, color=INK)

    before = []
    for dom in doms:
        b = ((runs[0].get("miou_before") or {}).get(dom) or {}).get("miou")
        if b is not None:
            before.append("%s %.3f" % (dom, b))
    fig.text(0.008, 0.115,
             "all runs start from the same random init (%s) and see the same "
             "scenes; the bar is instance-weighted over every instance, so it is "
             "not the mean of the per-scene values"
             % ", ".join(before), fontsize=7.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.16, 1, 0.94))
    p = os.path.join(plot_dir, "branch_conflict_miou.png")
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)


def miou_deltas(runs, plot_dir):
    """Paired per-scene difference against the native-routing control.

    The same 32 scenes are evaluated in every run, so this is a paired
    comparison and the scene-to-scene variance -- which is much larger than the
    gaps between runs -- cancels out.  Dots are scenes; the bar is the mean of
    the paired differences with a 95% t-interval.
    """
    plt = _mpl()
    ctrl = next((r for r in runs if r["force_domain"] == "native"), None)
    others = [r for r in runs if r is not ctrl]
    if ctrl is None or not others:
        print("  no native control to difference against; skipping delta figure")
        return
    doms = [d for d in ("indoor", "outdoor")
            if any((r.get("miou_after") or {}).get(d) for r in runs)]

    fig, axes = plt.subplots(1, len(doms), figsize=(6.2 * len(doms), 3.9),
                             sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(others))[::-1]
    rng = np.random.default_rng(0)          # jitter only, so it is reproducible
    span = 0.0

    for ax, dom in zip(axes, doms):
        base = _per_scene(ctrl, dom)
        for yi, r in zip(y, others):
            cur = _per_scene(r, dom)
            scenes = [s for s in base if s in cur]
            d = np.array([cur[s] - base[s] for s in scenes])
            if d.size == 0:
                continue
            span = max(span, float(np.abs(d).max()))
            ax.scatter(d, yi + rng.uniform(-0.13, 0.13, d.size), s=9,
                       color=INK_MUTED, alpha=0.45, linewidths=0, zorder=2)
            m = float(d.mean())
            half = 1.96 * float(d.std(ddof=1)) / np.sqrt(d.size) if d.size > 1 else 0.0
            col = BLUE_ARM[4] if m > 0 else RED_ARM[4]
            ax.plot([m - half, m + half], [yi, yi], color=col, lw=3.0,
                    solid_capstyle="round", zorder=3)
            ax.plot([m], [yi], marker="D", ms=5.5, color=col,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=4)
            beats = "" if (m - half) * (m + half) > 0 else "  (spans 0)"
            ax.text(m, yi + 0.3, "%+.3f%s" % (m, beats), ha="center",
                    va="bottom", fontsize=7.5, color=INK)
        ax.axvline(0, color=INK_2, lw=1.0, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([run_label(r, sep="  ") for r in others], fontsize=8.5)
        ax.set_xlabel("per-scene mIoU  −  native routing")
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_ylim(-0.6, len(others) - 0.3)
        ax.set_title(domain_title(dom, runs), loc="left", fontsize=9.5,
                     color=INK_2, pad=8)
    for ax in axes:
        ax.set_xlim(-span * 1.15, span * 1.15)

    fig.suptitle("Paired per-scene difference against native routing  ·  "
                 "left of 0 = the intervention cost mIoU",
                 x=0.008, ha="left", fontsize=11, color=INK)
    fig.text(0.008, 0.015,
             "grey dot = one of the 32 scenes, evaluated under both runs · "
             "bar = mean paired difference, 95% t-interval · blue above 0, red "
             "below · a bar that spans 0 is not separable from the scene noise",
             fontsize=7.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.075, 1, 0.93))
    p = os.path.join(plot_dir, "branch_conflict_miou_delta.png")
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot-dir", default=PLOT_DIR)
    ap.add_argument("--bins", type=int, default=60,
                    help="max heatmap columns; probes are averaged into them")
    ap.add_argument("--vmax", default="auto",
                    help="symmetric colour clip, or 'auto' (99.5th pct of |cos|)")
    ap.add_argument("--compare-all-arms", action="store_true", default=False,
                    help="include the --geom-coords-only arms in the side-by-"
                         "side compare figure; they are left out by default "
                         "because they re-voxelise the mis-routed domain")
    args = ap.parse_args()

    runs = load_runs(args.plot_dir)
    if not runs:
        print("no branch_conflict_*.json under %s" % args.plot_dir)
        return

    mats = [bin_columns(conflict_matrix(r), r["probe_steps"], args.bins)[0]
            for r in runs]
    vmax = auto_vmax(mats) if args.vmax == "auto" else float(args.vmax)
    print("%d run(s); colour clip ±%.2f" % (len(runs), vmax))
    for r in runs:
        heatmap(r, args.plot_dir, args.bins, vmax)
    compare(runs, args.plot_dir, None if args.vmax == "auto" else vmax,
            skip_arms=() if args.compare_all_arms else ("forced+coords",))
    miou_bars(runs, args.plot_dir)
    miou_deltas(runs, args.plot_dir)


if __name__ == "__main__":
    main()
