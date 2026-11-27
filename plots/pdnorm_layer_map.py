"""Where PDNorm sits in SNAP's PTv3 backbone: one tile per PDNorm module.

Reads pdnorm_modules_SNAP_C.csv (the 79 PDNorm modules found in the SNAP_C.pth
state dict: a module is PDNorm if it has `.norm.{0..3}.weight`; BatchNorm if its
branch has running_mean, else LayerNorm).  CPU / Agg, a second or two.

    python pdnorm_layer_map.py   ->  pdnorm_layer_map.png
"""
import csv, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
LN_C, BN_C = "#2a78d6", "#eb6834"          # categorical slots 1, 2 (validated pair)
INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb"

rows = list(csv.DictReader(open(f"{HERE}/pdnorm_modules_SNAP_C.csv")))
assert len(rows) == 79, len(rows)


def stage_of(m):
    m = m.replace("backbone.", "")
    if m.startswith("embedding"):
        return "stem"
    g = re.match(r"enc\.(enc\d)", m)
    if g:
        return g.group(1)
    g = re.match(r"(dec\d)", m)
    if g:
        return g.group(1)
    return {"ups2": "dec2", "ups1": "dec1", "ups": "dec0"}[m.split(".")[0]]


def slot_of(m):
    """(order key, short label) inside a stage."""
    if "stem" in m:
        return (0, 0, "stem")
    if ".down." in m:
        return (0, 0, "pool")
    if "proj_skip" in m:
        return (0, 1, "unpool·skip")
    if ".up.proj" in m:
        return (0, 0, "unpool")
    b = int(re.search(r"block(\d+)", m).group(1))
    k = {"cpe": 0, "norm1": 1, "norm2": 2}[re.search(r"(cpe|norm1|norm2)", m).group(1)]
    return (1 + b, k, ["cpe", "norm1", "norm2"][k])


ORDER = ["stem", "enc0", "enc1", "enc2", "enc3", "enc4", "dec3", "dec2", "dec1", "dec0"]
by = {s: [] for s in ORDER}
for r in rows:
    by[stage_of(r["module"])].append((slot_of(r["module"]), r["norm_type"], int(r["channels"])))
for s in ORDER:
    by[s].sort()

# ---------------------------------------------------------------- figure ----
TW, TH, GAP, BGAP = 0.30, 0.56, 0.05, 0.20        # tile w/h, tile gap, block gap
fig = plt.figure(figsize=(16, 8.6), facecolor=SURF)
ax = fig.add_axes([0.02, 0.10, 0.60, 0.80]); ax.set_facecolor(SURF)
tx = fig.add_axes([0.645, 0.10, 0.345, 0.80]); tx.set_facecolor(SURF); tx.axis("off")

X0 = 2.3
for yi, s in enumerate(ORDER):
    y = -yi * 1.0
    items = by[s]
    ch = items[0][2]
    ax.text(0, y, s, ha="left", va="center", fontsize=12, color=INK, weight="bold")
    ax.text(0.95, y, f"{ch} ch", ha="left", va="center", fontsize=9.5, color=INK2)
    x, prev_blk = X0, None
    for (blk, k, lab), typ, _ in items:
        if prev_blk is not None and blk != prev_blk:
            x += BGAP
        prev_blk = blk
        hi = s == "enc3" and lab in ("norm1", "norm2")
        ax.add_patch(FancyBboxPatch((x, y - TH / 2), TW, TH,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=LN_C if typ == "LN" else BN_C,
                                    ec=INK if hi else SURF, lw=1.8 if hi else 2))
        x += TW + GAP
    nb = sum(t == "BN" for _, t, _ in items); nl = len(items) - nb
    nblk = len({b for (b, _, _), t, _ in items if t == "LN"})
    ax.text(x + 0.15, y, f"{nblk} block{'s' * (nblk != 1)}" if nblk else "",
            ha="left", va="center", fontsize=9, color=MUTED)
    if s == "enc4":
        ax.plot([-0.1, 11.3], [y - 0.5, y - 0.5], color="#d6d5d0", lw=1, ls=(0, (3, 3)))
        ax.text(11.3, y - 0.5, "encoder ↑  decoder ↓", ha="right", va="center",
                fontsize=8.5, color=MUTED, backgroundcolor=SURF)

# one decoded block as a key
ky = -len(ORDER) * 1.0 + 0.1
ax.text(0, ky, "inside one Block:", ha="left", va="center", fontsize=9.5, color=INK2)
for k, lab in enumerate(["cpe", "norm1", "norm2"]):
    xx = X0 + 0.6 + k * 0.75
    ax.add_patch(FancyBboxPatch((xx, ky - TH / 2), TW, TH, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=LN_C, ec=SURF, lw=2))
    ax.text(xx + TW / 2, ky - TH / 2 - 0.12, lab, ha="center", va="top", fontsize=8, color=INK2)
ax.text(X0 + 0.6 + 3 * 0.75, ky,
        "LN after the sparse-conv CPE  ·  pre-attention LN  ·  pre-MLP LN",
        ha="left", va="center", fontsize=8.5, color=MUTED)


ax.set_xlim(-0.1, 11.4); ax.set_ylim(ky - 0.75, 1.05); ax.axis("off")
h = [plt.Line2D([], [], ls="", marker="s", ms=11, color=LN_C, label="PDNorm(LayerNorm) — 66"),
     plt.Line2D([], [], ls="", marker="s", ms=11, color=BN_C, label="PDNorm(BatchNorm1d) — 13"),
     plt.Line2D([], [], ls="", marker="s", ms=11, mfc=LN_C, mec=INK, mew=1.8,
                label="enc3 norm1/norm2 — where §4f found the conflict strongest")]
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1.06), ncol=3, frameon=False, fontsize=10)

# ---------------------------------------------------------------- table -----
hdr = ["stage", "ch", "BN", "LN", "affine / branch"]
cx = [0.00, 0.20, 0.36, 0.50, 0.97]
ty = 0.985
for c, t in zip(cx, hdr):
    tx.text(c, ty, t, ha="left" if c < 0.1 else "right", va="top", fontsize=10, color=INK2, weight="bold",
            transform=tx.transAxes)
tx.plot([0, 0.97], [ty - 0.045, ty - 0.045], color=INK2, lw=0.8, transform=tx.transAxes)
step, y = 0.058, ty - 0.065
TB = TL = TP = 0
for s in ORDER:
    it = by[s]; nb = sum(t == "BN" for _, t, _ in it); nl = len(it) - nb
    p = sum(2 * c for _, _, c in it); TB += nb; TL += nl; TP += p
    vals = [s, str(it[0][2]), str(nb), str(nl), f"{p:,}"]
    for c, v in zip(cx, vals):
        tx.text(c, y, v, ha="left" if c < 0.1 else "right", va="top", fontsize=10, color=INK,
                transform=tx.transAxes, family="monospace" if c > 0.1 else None)
    y -= step
tx.plot([0, 0.97], [y + 0.012, y + 0.012], color=INK2, lw=0.8, transform=tx.transAxes)
for c, v in zip(cx, ["total", "", str(TB), str(TL), f"{TP:,}"]):
    tx.text(c, y - 0.004, v, ha="left" if c < 0.1 else "right", va="top", fontsize=10, color=INK,
            weight="bold", transform=tx.transAxes, family="monospace" if c > 0.1 else None)
assert (TB, TL) == (13, 66)

note = (f"Each PDNorm holds 4 copies of its norm — Outdoor, Indoor, Part, Aerial —\n"
        f"so {TP:,} × 4 = {4 * TP:,} affine params in total (of ~49.4M).\n"
        "decouple=True, adaptive=False: pick the copy by point.domain,\n"
        "no CLIP modulation. ScanNet → Indoor, SemKITTI → Outdoor;\n"
        "Part and Aerial are never trained in runs 12–13.\n\n"
        "Both kinds switch together: src/snap.py:83 passes\n"
        "pdnorm_bn = pdnorm_ln = use_pdnorm.\n\n"
        "NO PDNorm: backbone.proj_layers{,1,2} (plain Linear), and everything outside\n"
        "the backbone — input encoder, prompt encoder, tokens,\n"
        "merge, heads.")
tx.text(0.0, y - 0.075, note, ha="left", va="top", fontsize=8.8, color=INK2, transform=tx.transAxes,
        linespacing=1.45)

fig.suptitle("Where PDNorm sits in SNAP's PTv3 backbone — one tile per PDNorm module (79)",
             x=0.02, ha="left", y=0.975, fontsize=14, color=INK)
fig.text(0.02, 0.035, "Source: SNAP_C.pth state dict (79 modules with .norm.{0..3}); "
         "BN identified by running_mean. Build order: src/ptv3_backbone_domain.py:842–1130.",
         fontsize=8, color=MUTED)
out = f"{HERE}/pdnorm_layer_map.png"
fig.savefig(out, dpi=140, facecolor=SURF)
print(out, "per-branch affine", TP, "total", 4 * TP)
