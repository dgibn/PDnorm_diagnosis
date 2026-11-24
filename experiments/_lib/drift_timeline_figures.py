#!/usr/bin/env python
"""Three full-granularity gradient-cosine heatmaps from run 10 (drift_tl).

    1. SemanticKITTI : joint vs SemKITTI specialist   cos(g(SK, θ_joint(t)), g(SK, θ_sk))
    2. ScanNet       : joint vs ScanNet specialist    cos(g(SN, θ_joint(t)), g(SN, θ_sn))
    3. joint vs joint: ScanNet vs SemKITTI on θ_joint cos(g(SN, θ_joint(t)), g(SK, θ_joint(t)))

Each: 244 modules (the finest grouping the probe stored, network order) x 301
probes (every 50 steps, 0..15000).  One fixed val cloud per domain, the same at
every probe.  CPU only; reads drift_<tag>.json + branch_conflict_<tag>.json.

    python drift_timeline_figures.py --run-dir ../10_joint_specialist_drift --tag drift_tl
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Diverging: red = opposed (cos<0), gray = unrelated, blue = aligned.
CMAP = LinearSegmentedColormap.from_list(
    "conflict", ["#8f1f1e", "#e34948", "#f0efec", "#2a78d6", "#0d366b"])
CMAP.set_bad("#bdbcb8")
INK, MUTED, GRID = "#1f1f1d", "#6b6a66", "#d9d8d4"


def group_of(name):
    p = name.split(".")
    if p[0] == "backbone" and len(p) > 2 and p[1] in ("enc", "dec"):
        return "backbone." + p[2]
    if p[0] == "backbone" and len(p) > 1:
        return "backbone." + p[1]
    return p[0]


def matrix(rows, modules, key="cos"):
    M = np.full((len(modules), len(rows)), np.nan)
    for j, r in enumerate(rows):
        for i, m in enumerate(modules):
            v = r.get(m)
            if v is not None and v.get(key) is not None:
                M[i, j] = v[key]
    return M


def whole_model(rows, modules, na_key, nb_key):
    """Exact whole-model cosine: modules partition the parameters, so
    dot = Σ cos_m·|a_m|·|b_m| and |a|² = Σ |a_m|²."""
    out = []
    for r in rows:
        dot = na2 = nb2 = 0.0
        for m in modules:
            v = r.get(m)
            if not v or v.get("cos") is None:
                continue
            a, b = v[na_key], v[nb_key]
            dot += v["cos"] * a * b
            na2 += a * a
            nb2 += b * b
        out.append(dot / np.sqrt(na2 * nb2) if na2 > 0 and nb2 > 0 else np.nan)
    return np.array(out)


def draw(M, whole, steps, modules, title, subtitle, out, vmax=None,
         xlabel=None):
    """vmax=None keeps the per-figure 99th-percentile scale (CLAUDE.md 4f).
    Pass a float to FORCE a shared scale across figures that are meant to be
    read side by side -- the caller is then responsible for saying so."""
    n_mod, n_probe = M.shape
    finite = np.abs(M[np.isfinite(M)])
    if vmax is None:
        vmax = float(np.clip(np.percentile(finite, 99), 0.05, 1.0))
        vmax_src = "99th pct |cos|"
    else:
        vmax_src = "forced, shared across figures"
    vmax = float(vmax)

    # row height / label size adapt: 244 rows stay compact, 15-38 rows readable
    row_h = 0.105 if n_mod > 100 else (0.22 if n_mod > 25 else 0.34)
    lab_fs = 4.6 if n_mod > 100 else (6.5 if n_mod > 25 else 8.5)
    fig_h = 4.3 + n_mod * row_h
    fig = plt.figure(figsize=(17, fig_h), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[2.2, n_mod * row_h],
                          width_ratios=[1, 0.09, 0.018],
                          hspace=0.02, wspace=0.03,
                          left=0.24, right=0.94, top=1 - 1.7 / fig_h,
                          bottom=0.5 / fig_h)
    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_bar = fig.add_subplot(gs[1, 1], sharey=ax)
    ax_cb = fig.add_subplot(gs[1, 2])

    # --- whole-model trace --------------------------------------------------
    ax_top.axhline(0, color=MUTED, lw=0.8)
    ax_top.plot(steps, whole, color="#2a78d6", lw=2)
    ax_top.set_ylabel("whole-model\ncos", color=INK, fontsize=9)
    ax_top.grid(axis="y", color=GRID, lw=0.6)
    ax_top.tick_params(labelbottom=False, labelsize=8, colors=MUTED)
    for s in ("top", "right"):
        ax_top.spines[s].set_visible(False)
    lim = max(0.1, np.nanmax(np.abs(whole)) * 1.1)
    ax_top.set_ylim(-lim, lim)
    ax_top.annotate("start %+.3f  ·  end %+.3f  ·  mean %+.3f"
                    % (whole[0], whole[-1], np.nanmean(whole)),
                    xy=(0.995, 0.92), xycoords="axes fraction", ha="right",
                    va="top", fontsize=9, color=INK)

    # --- heatmap ------------------------------------------------------------
    half = (steps[1] - steps[0]) / 2
    im = ax.imshow(M, aspect="auto", cmap=CMAP, vmin=-vmax, vmax=vmax,
                   interpolation="nearest",
                   extent=(steps[0] - half, steps[-1] + half, n_mod - 0.5, -0.5))
    ax.set_yticks(range(n_mod))
    ax.set_yticklabels(modules, fontsize=lab_fs, color=INK, family="monospace")
    ax.set_xlabel(xlabel if xlabel is not None
                  else "training step (probe every %d)" % (steps[1] - steps[0]),
                  fontsize=9, color=INK)
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    ax.tick_params(axis="y", length=0, pad=1)

    groups = [group_of(m) for m in modules]
    starts = [0] + [i for i in range(1, n_mod) if groups[i] != groups[i - 1]]
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else n_mod
        if s:
            ax.axhline(s - 0.5, color=INK, lw=0.7)
            ax_bar.axhline(s - 0.5, color=INK, lw=0.7)
        if e - s < 3:          # tick label already names it; avoid overlap
            continue
        ax.text(-0.235, (s + e - 1) / 2, groups[s], transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=7.5, color=INK, fontweight="bold")

    # --- per-module run mean -----------------------------------------------
    rm = np.nanmean(M, axis=1)
    ax_bar.barh(range(n_mod), rm, height=0.8,
                color=[CMAP(0.5 + 0.5 * np.clip(v / vmax, -1, 1)) for v in rm])
    ax_bar.axvline(0, color=MUTED, lw=0.8)
    ax_bar.set_xlim(-vmax, vmax)
    ax_bar.tick_params(axis="y", labelleft=False, length=0)
    ax_bar.tick_params(axis="x", labelsize=6, colors=MUTED)
    ax_bar.set_title("run\nmean", fontsize=8, color=INK)
    for s in ("top", "right", "left"):
        ax_bar.spines[s].set_visible(False)

    cb = fig.colorbar(im, cax=ax_cb, extend="both")
    cb.set_label("cosine  (red = opposed · gray = unrelated · blue = aligned)"
                 "\ncolour clipped at ±%.3f (%s)" % (vmax, vmax_src),
                 fontsize=8)
    cb.ax.tick_params(labelsize=7)

    neg_end = int((M[:, -1] < 0).sum())
    fig.suptitle(title, x=0.24, ha="left", y=1 - 0.25 / fig_h, fontsize=14,
                 color=INK, fontweight="bold")
    fig.text(0.24, 1 - 0.58 / fig_h,
             subtitle + "\n%d rows × %d probes   ·   %d/%d rows negative at the last probe"
             % (n_mod, n_probe, neg_end, n_mod),
             fontsize=9, color=MUTED, ha="left", va="top", linespacing=1.5)
    fig.savefig(out, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", out, "  vmax", round(vmax, 3))


def block_of(name):
    """Coarser than group_of: tiny groups are folded into their neighbours."""
    g = group_of(name)
    if g in ("input_encoder", "backbone.embedding"):
        return "input_encoder+embedding"
    if g.startswith("backbone.ups"):
        return "backbone.ups"
    if g.startswith("backbone.proj_layers"):
        return "backbone.proj_layers"
    if g.endswith("_token"):
        return "tokens"
    if g.endswith("_head"):
        return "heads"
    return g


def draw_block(block, mods, panels, steps, out):
    """panels: [(title, M_block, whole_block)] -- same rows in every panel."""
    n = len(mods)
    allv = np.concatenate([np.abs(M[np.isfinite(M)]) for _, M, _ in panels])
    vmax = float(np.clip(np.percentile(allv, 99), 0.05, 1.0)) if allv.size else 1.0
    row_h = 0.16
    hm_h = max(n * row_h, 1.6)
    fig_h = 3.2 + hm_h
    fig = plt.figure(figsize=(22, fig_h), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.6, hm_h],
                          width_ratios=[1, 1, 1, 0.03], hspace=0.04, wspace=0.05,
                          left=0.17, right=0.96, top=1 - 0.95 / fig_h,
                          bottom=0.55 / fig_h)
    half = (steps[1] - steps[0]) / 2
    ext = (steps[0] - half, steps[-1] + half, n - 0.5, -0.5)
    # strip the shared path prefix (e.g. "backbone.enc.enc0.") from the labels
    pre = os.path.commonprefix(mods)
    pre = pre[:pre.rfind(".") + 1] if len(mods) > 1 else ""
    short = [m[len(pre):] or m for m in mods]
    lim = max(0.1, max(np.nanmax(np.abs(w)) for _, _, w in panels) * 1.1)
    for k, (title, M, whole) in enumerate(panels):
        at = fig.add_subplot(gs[0, k])
        ah = fig.add_subplot(gs[1, k], sharex=at)
        at.axhline(0, color=MUTED, lw=0.8)
        at.plot(steps, whole, color="#2a78d6", lw=1.6)
        at.set_ylim(-lim, lim)
        at.grid(axis="y", color=GRID, lw=0.6)
        at.tick_params(labelbottom=False, labelsize=7, colors=MUTED,
                       labelleft=(k == 0))
        for s in ("top", "right"):
            at.spines[s].set_visible(False)
        at.set_title(title, fontsize=10.5, color=INK, fontweight="bold", loc="left")
        at.annotate("block cos  start %+.3f · end %+.3f · mean %+.3f"
                    % (whole[0], whole[-1], np.nanmean(whole)),
                    xy=(0.99, 0.95), xycoords="axes fraction", ha="right",
                    va="top", fontsize=7.5, color=INK)
        if k == 0:
            at.set_ylabel("block\ncos", fontsize=8, color=INK)
        im = ah.imshow(M, aspect="auto", cmap=CMAP, vmin=-vmax, vmax=vmax,
                       interpolation="nearest", extent=ext)
        ah.set_yticks(range(n))
        if k == 0:
            ah.set_yticklabels(short, fontsize=6.5, color=INK, family="monospace")
        else:
            ah.tick_params(labelleft=False)
        ah.tick_params(axis="y", length=0, pad=2)
        ah.tick_params(axis="x", labelsize=7, colors=MUTED)
        ah.set_xlabel("training step", fontsize=8, color=INK)
        # light separators between sub-blocks (block0 / block1 / ...)
        sub = [".".join(s.split(".")[:1]) for s in short]
        for i in range(1, n):
            if sub[i] != sub[i - 1]:
                ah.axhline(i - 0.5, color=INK, lw=0.5)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 3]), extend="both")
    cb.set_label("cosine, clipped ±%.2f" % vmax, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("%s  —  %d layers" % (block, n), x=0.17, ha="left",
                 y=1 - 0.3 / fig_h, fontsize=14, color=INK, fontweight="bold")
    fig.text(0.96, 1 - 0.42 / fig_h,
             ("layer prefix %s  ·  " % pre if pre else "")
             + "red = opposed · gray = unrelated · blue = aligned · one colour scale for all 3 panels",
             ha="right", fontsize=8.5, color=MUTED)
    fig.savefig(out, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", default="drift_tl")
    ap.add_argument("--blocks-only", action="store_true",
                    help="skip the three full-model heatmaps")
    a = ap.parse_args()

    d = json.load(open(os.path.join(a.run_dir, "drift_%s.json" % a.tag)))
    bc = json.load(open(os.path.join(a.run_dir, "branch_conflict_%s.json" % a.tag)))
    steps = np.array(bc["probe_steps"])
    assert len(steps) == d["n_probes"] == len(d["drift"]) == len(d["domain_conflict_full"])

    present = set(d["domain_conflict_full"][0])
    for r in d["drift"]:
        present |= set(r["indoor"]["modules"]) | set(r["outdoor"]["modules"])
    modules = [m for m in d["module_class"] if m in present]   # network order
    assert len(modules) == len(present), "modules missing from module_class"

    jobs = [
        ("outdoor", "SemanticKITTI: joint vs SemKITTI specialist",
         "cos( ∇L_SemKITTI(θ_joint(t)),  ∇L_SemKITTI(θ_SemKITTI-only) )", "semkitti_joint_vs_specialist"),
        ("indoor", "ScanNet: joint vs ScanNet specialist",
         "cos( ∇L_ScanNet(θ_joint(t)),  ∇L_ScanNet(θ_ScanNet-only) )", "scannet_joint_vs_specialist"),
    ]
    for dom, title, sub, stem in jobs:
        rows = [r[dom]["modules"] for r in d["drift"]]
        M = matrix(rows, modules)
        whole = whole_model(rows, modules, "norm_joint", "norm_specialist")
        stored = np.array([r[dom]["whole_model_cos"] if r[dom]["whole_model_cos"] is not None
                           else np.nan for r in d["drift"]])
        err = np.nanmax(np.abs(whole - stored))
        print("%s whole-model reconstruction vs stored: max |Δ| = %.2e" % (dom, err))
        if not a.blocks_only:
            draw(M, stored, steps, modules, title, sub,
             os.path.join(a.run_dir, "conflict_full_%s_%s.png" % (stem, a.tag)))

    rows = d["domain_conflict_full"]
    M = matrix(rows, modules)
    whole = whole_model(rows, modules, "norm_indoor", "norm_outdoor")
    if not a.blocks_only:
        draw(M, whole, steps, modules, "Joint vs joint: ScanNet vs SemanticKITTI",
             "cos( ∇L_ScanNet(θ_joint(t)),  ∇L_SemKITTI(θ_joint(t)) )",
             os.path.join(a.run_dir, "conflict_full_joint_vs_joint_%s.png" % a.tag))

    # --- per-block figures: 3 comparisons side by side, inner layers as rows
    sources = [
        ("SemKITTI: joint vs specialist",
         [r["outdoor"]["modules"] for r in d["drift"]], "norm_joint", "norm_specialist"),
        ("ScanNet: joint vs specialist",
         [r["indoor"]["modules"] for r in d["drift"]], "norm_joint", "norm_specialist"),
        ("Joint vs joint: ScanNet vs SemKITTI",
         d["domain_conflict_full"], "norm_indoor", "norm_outdoor"),
    ]
    bdir = os.path.join(a.run_dir, "blocks")
    os.makedirs(bdir, exist_ok=True)
    order = []
    for m in modules:
        b = block_of(m)
        if b not in order:
            order.append(b)
    for idx, b in enumerate(order):
        mods = [m for m in modules if block_of(m) == b]
        panels = [(t, matrix(rows_, mods), whole_model(rows_, mods, na, nb))
                  for t, rows_, na, nb in sources]
        out = os.path.join(bdir, "%02d_%s_%s.png" % (idx, b.replace(".", "_").replace("+", "_"), a.tag))
        draw_block(b, mods, panels, steps, out)
        print("wrote", out, "(%d layers)" % len(mods))


if __name__ == "__main__":
    main()
