"""
Downscale the large clouds to ScanNet's scale and see what happens.

ONE checkpoint, ONE fixed PDNorm branch, three clouds, two conditions:

  native   every cloud as it comes off disk
  scaled   KITTI and STPLS3D have their COORDINATES multiplied by a factor < 1
           so they end up roughly room-sized. ScanNet is the reference and is
           left alone (factor 1.0).

grid_size is NOT touched. Scaling coord alone still changes the voxel grid --
grid_coord is (coord - min) / grid_size, so shrinking the numerator means
fewer voxels -- and it additionally changes what InputEncoder.xyz_encoder (a
bare nn.Linear(3, 10) on raw coordinates) and PositionEmbeddingCoordsSine
receive. Both effects move together here; that is the intended behaviour.

SCALE FACTORS
  Set them explicitly in SCALE below, or leave a domain as None to have it
  derived from the ratio of scene diagonals against the reference. Explicit
  values are easier to report and to keep identical across runs.

NOTE ON THE AERIAL CLOUD
  PointCloudData.load_point_cloud already multiplies .pth coordinates by 0.1:

      scale_mat = np.diag([0.1, 0.1, 0.1])
      coord = coord @ scale_mat

  That applies to STPLS3D and to nothing else. So the Aerial cloud arrives
  pre-shrunk by 10x before anything here runs. The printout reports the raw
  extent, the post-load extent and the total factor so this stays visible.

CAVEAT
  The model was trained at each domain's native scale. Downscaling at
  inference is off-distribution: the CPE kernels and the PDNorm statistics
  were fitted to particular voxel neighbourhoods. Read the scaled run as a
  controlled contrast, not as how the model normally behaves.
"""

import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from src.ptv3_backbone_domain import PDNorm, SerializedPooling
from ipython_demo_support.utils import PointCloudData, SegmentationModel


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

CKPT_NAME = "Aerial"
SNAP_CKPT_PATH = f"checkpoints/SNAP_{CKPT_NAME}.pth"
BRANCH_DOMAIN = "Aerial"

PROBE_FILE = {
    "Aerial":  "data_examples/STPLS3D/example_1.pth",
    "Indoor":  "data_examples/ScanNet/scene0046_02",
    "Outdoor": "data_examples/KITTI/000000.bin",
}

DOMAINS = ["Aerial", "Indoor", "Outdoor"]
DOMAIN_COLOR = {"Aerial": "tab:blue", "Indoor": "tab:green", "Outdoor": "tab:red"}

REFERENCE_DOMAIN = "Indoor"        # ScanNet: never scaled

# Multiplied into coord under the 'scaled' condition.
# None  -> derive from the ratio of scene diagonals against the reference
# 1.0   -> leave untouched
SCALE = {
    "Aerial":  0.865,   # or 1.0, since the loader already applies 0.1
    "Indoor":  1.0,
    "Outdoor": 0.052,
}

CONDITIONS = ["native", "scaled"]

# PDNorm layer to read features at. 7 / 14 / 21 / 40 are the pooling norms.
LAYER_INDEX = 7

N_POINTS = 3000
RANDOM_SEED = 0
TSNE_PERPLEXITY = 30
NN_SAMPLE = 3000

OUT_FIG = f"downscale_joint_SNAP_{CKPT_NAME}_branch{BRANCH_DOMAIN}_layer{LAYER_INDEX}.png"

assert os.path.isfile(SNAP_CKPT_PATH), (
    f"checkpoint not found: {os.path.abspath(SNAP_CKPT_PATH)}\n(cwd {os.getcwd()})")


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def get(d, key):
    """Works for dicts and for addict/Point objects."""
    try:
        if key in d.keys():
            return d[key]
    except Exception:
        pass
    return getattr(d, key, None)


def as_t(x):
    if x is None:
        return None
    return x.detach().cpu() if torch.is_tensor(x) else torch.as_tensor(np.asarray(x))


def median_nn(coord, n_sample=NN_SAMPLE, seed=0):
    n = coord.shape[0]
    if n < 2:
        return float("nan")
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)[:min(n_sample, n)]
    sub = coord[idx].float()
    d = torch.cdist(sub, sub)
    d.fill_diagonal_(float("inf"))
    return d.min(dim=1).values.median().item()


def extent_of(coord):
    c = as_t(coord).float()
    return (c.max(0).values - c.min(0).values).numpy()


def clear_derived(pcd):
    """
    Point.serialization and Point.sparsify reuse grid_coord and the serialized
    fields if they already exist. Scaling coord without clearing them would be
    silently ignored.
    """
    for stale in ("grid_coord", "serialized_code", "serialized_order",
                  "serialized_inverse", "serialized_depth",
                  "sparse_shape", "sparse_conv_feat"):
        try:
            if stale in pcd.keys():
                del pcd[stale]
        except Exception:
            pass
    return pcd


# ---------------------------------------------------------------------------
# HOOKS
# ---------------------------------------------------------------------------

def pdnorm_names(backbone):
    return [n for n, m in backbone.named_modules() if isinstance(m, PDNorm)]


class Capture:
    """Pre/post features at one PDNorm layer, plus every pooling stage's stats."""

    def __init__(self, backbone, layer_name, rng):
        self.rng = rng
        self.pre, self.post, self.pools = [], [], []
        self.handles = []
        self._pending = {}

        found = False
        for name, mod in backbone.named_modules():
            if isinstance(mod, PDNorm) and name == layer_name:
                self.handles.append(
                    mod.register_forward_pre_hook(self._pre_hook, with_kwargs=True))
                self.handles.append(mod.register_forward_hook(self._post_hook))
                found = True
            elif isinstance(mod, SerializedPooling):
                self.handles.append(
                    mod.register_forward_pre_hook(self._mk_pool_pre(name)))
                self.handles.append(
                    mod.register_forward_hook(self._mk_pool_post(name)))
        if not found:
            raise ValueError(f"PDNorm layer '{layer_name}' not found")

    @staticmethod
    def _feat(x):
        if torch.is_tensor(x):
            return x
        if hasattr(x, "feat"):
            return x.feat
        raise TypeError(type(x))

    def _sub(self, f):
        if f.shape[0] > N_POINTS:
            idx = torch.from_numpy(
                self.rng.choice(f.shape[0], size=N_POINTS, replace=False))
            f = f[idx]
        return f

    def _pre_hook(self, mod, args, kwargs):
        f = self._feat(args[0] if args else next(iter(kwargs.values())))
        self.pre.append(self._sub(f.detach().cpu()))

    def _post_hook(self, mod, args, out):
        self.post.append(self._sub(self._feat(out).detach().cpu()))

    def _mk_pool_pre(self, name):
        def fn(mod, args):
            p = args[0]
            self._pending[id(mod)] = {
                "N": p.coord.shape[0],
                "spacing": median_nn(p.coord.detach().cpu()),
            }
        return fn

    def _mk_pool_post(self, name):
        def fn(mod, args, out):
            rec = {"name": name, "in": self._pending.pop(id(mod), None),
                   "N_out": out.coord.shape[0],
                   "spacing_out": median_nn(out.coord.detach().cpu())}
            if "pooling_inverse" in out.keys():
                c = torch.bincount(out.pooling_inverse.detach().cpu()).numpy()
                rec["mean_merge"] = float(c.mean())
                rec["singletons"] = float((c == 1).mean())
            self.pools.append(rec)
        return fn

    def reset(self):
        self.pre, self.post, self.pools = [], [], []
        self._pending = {}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def finalize(chunks, rng):
    f = torch.cat(chunks, dim=0)
    if f.shape[0] > N_POINTS:
        f = f[rng.choice(f.shape[0], size=N_POINTS, replace=False)]
    return f


# ---------------------------------------------------------------------------
# SETUP
# ---------------------------------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)
point_cloud = PointCloudData()
model = SegmentationModel(checkpoint_path=SNAP_CKPT_PATH, domain=BRANCH_DOMAIN)
backbone = model.model.backbone

names = pdnorm_names(backbone)
assert LAYER_INDEX < len(names), f"only {len(names)} PDNorm layers"
layer_name = names[LAYER_INDEX]

print(f"checkpoint {SNAP_CKPT_PATH}   branch {BRANCH_DOMAIN}")
print(f"layer[{LAYER_INDEX}] = {layer_name}")
print(f"reference domain {REFERENCE_DOMAIN} (never scaled)\n")


# -- pass 1: native geometry, and the scale factors ------------------------

native = {}
for d in DOMAINS:
    pcd = point_cloud.load_point_cloud(PROBE_FILE[d])
    coord = as_t(get(pcd, "coord")).float()
    ext = extent_of(coord)
    native[d] = {
        "N": coord.shape[0],
        "extent": ext,
        "diag": float(np.linalg.norm(ext)),
        "spacing": median_nn(coord),
        # PointCloudData applies 0.1 to .pth coords and to nothing else.
        "builtin": 0.1 if PROBE_FILE[d].lower().endswith(".pth") else 1.0,
    }
    del pcd

ref_diag = native[REFERENCE_DOMAIN]["diag"]
scale = {}
for d in DOMAINS:
    s = SCALE.get(d)
    if s is None:
        s = ref_diag / native[d]["diag"]
        s = min(s, 1.0)        # downscale only; never enlarge a cloud
    scale[d] = float(s)

print(f"{'domain':<9} {'N':>10} {'builtin':>8} {'extent (as loaded)':>28} "
      f"{'diag':>9} {'spacing':>9} {'scale':>8} {'total':>8}")
print("-" * 98)
for d in DOMAINS:
    n = native[d]
    e = n["extent"]
    tag = " *" if d == REFERENCE_DOMAIN else "  "
    print(f"{d:<7}{tag} {n['N']:>10,} {n['builtin']:>8.2f} "
          f"{e[0]:>8.2f} x{e[1]:>8.2f} x{e[2]:>7.2f} "
          f"{n['diag']:>9.2f} {n['spacing']:>9.4f} "
          f"{scale[d]:>8.4f} {n['builtin']*scale[d]:>8.4f}")
print("  * reference, left at 1.0")
print("  'builtin' is the 0.1 that load_point_cloud applies to .pth files only;")
print("  'extent' is measured AFTER that, 'total' is builtin x scale.\n")


# -- pass 2: forward under each condition ----------------------------------

capture = Capture(backbone, layer_name, rng)
results = {}        # (condition, domain) -> dict

for cond in CONDITIONS:
    for d in DOMAINS:
        capture.reset()
        pcd = point_cloud.load_point_cloud(PROBE_FILE[d])

        s = scale[d] if cond == "scaled" else 1.0
        if abs(s - 1.0) > 1e-9:
            pcd["coord"] = as_t(get(pcd, "coord")).float() * s
            clear_derived(pcd)

        try:
            with torch.no_grad():
                pcd = model.initialize_pointcloud(pcd)
                model.extract_backbone_features(pcd)
        except AssertionError as e:
            print(f"[{cond}/{d}] FAILED in forward: {e}")
            continue

        if not capture.pre or not capture.post:
            print(f"[{cond}/{d}] layer never fired")
            continue

        results[(cond, d)] = {
            "pre": finalize(capture.pre, rng),
            "post": finalize(capture.post, rng),
            "pools": list(capture.pools),
            "scale": s,
        }

        p = capture.pools
        msg = f"[{cond:<6}/{d:<8}] x{s:<7.4f} "
        if p:
            msg += (f"N {p[0]['in']['N']:>8,} -> {p[-1]['N_out']:>7,}   "
                    f"spacing {p[0]['in']['spacing']:.4f} -> "
                    f"{p[-1]['spacing_out']:.4f}   "
                    f"singles@0 {100*p[0].get('singletons', float('nan')):.0f}%")
        print(msg)

capture.remove()


# ---------------------------------------------------------------------------
# POOLING TABLE
# ---------------------------------------------------------------------------

print("\n" + "=" * 86)
print("POOLING BEHAVIOUR")
print("=" * 86)
print("grid_size is unchanged, so shrinking coord shrinks the voxel grid:")
print("fewer voxels, more points per voxel, harder merging at every stage.\n")

for cond in CONDITIONS:
    print(f"--- {cond}")
    print(f"{'':<9} {'scale':>8} {'N in':>10} {'N final':>9} {'total x':>9} "
          f"{'merge@0':>9} {'singles@0':>10} {'spacing in':>11}")
    print("-" * 86)
    for d in DOMAINS:
        r = results.get((cond, d))
        if not r or not r["pools"]:
            print(f"{d:<9} (missing)")
            continue
        p = r["pools"]
        n0, nl = p[0]["in"]["N"], p[-1]["N_out"]
        print(f"{d:<9} {r['scale']:>8.4f} {n0:>10,} {nl:>9,} "
              f"{n0/max(nl,1):>8.1f}x {p[0].get('mean_merge', float('nan')):>9.2f} "
              f"{100*p[0].get('singletons', float('nan')):>9.0f}% "
              f"{p[0]['in']['spacing']:>11.4f}")
    print()

# What actually changed, per domain.
print("change from native to scaled:")
for d in DOMAINS:
    a = results.get(("native", d))
    b = results.get(("scaled", d))
    if not a or not b or not a["pools"] or not b["pools"]:
        continue
    na, nb = a["pools"][0]["in"]["N"], b["pools"][0]["in"]["N"]
    fa, fb = a["pools"][-1]["N_out"], b["pools"][-1]["N_out"]
    sa = 100 * a["pools"][0].get("singletons", float("nan"))
    sb = 100 * b["pools"][0].get("singletons", float("nan"))
    print(f"  {d:<9} input N {na:>8,} -> {nb:>8,}   "
          f"final N {fa:>7,} -> {fb:>7,}   "
          f"singletons@0 {sa:>5.0f}% -> {sb:>5.0f}%")
print()


# ---------------------------------------------------------------------------
# FEATURE SEPARATION
# ---------------------------------------------------------------------------

def tsne(X):
    perp = min(TSNE_PERPLEXITY, max(5, X.shape[0] // 20))
    return TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=perp,
                init="pca", learning_rate="auto").fit_transform(X), perp


# One figure, four panels: rows are the conditions, columns the stages.
#
#   native  pre | native  post
#   scaled  pre | scaled  post
#
# The t-SNE is still fitted ONCE per stage over native and scaled together, and
# only then split across the two rows. Two separate embeddings would each carry
# their own arbitrary rotation and spacing, so a point landing in the same place
# in both rows would mean nothing; with one embedding per column the two rows
# share axes and a cluster that moves between them really moved.
if not results:
    raise SystemExit("no condition produced features; nothing to plot")

fig, axes = plt.subplots(len(CONDITIONS), 2,
                         figsize=(15, 6.8 * len(CONDITIONS)), squeeze=False)

for c_i, stage in enumerate(["pre", "post"]):
    feats, labels = [], []
    for cond in CONDITIONS:
        for d in DOMAINS:
            res = results.get((cond, d))
            if not res:
                continue
            feats.append(res[stage].numpy())
            labels.extend([(cond, d)] * res[stage].shape[0])

    if not feats:
        for r_i in range(len(CONDITIONS)):
            axes[r_i, c_i].axis("off")
        continue

    X = np.concatenate(feats, axis=0)
    cond_lab = np.array([c for c, _ in labels])
    dom_lab = np.array([d for _, d in labels])
    coords, perp = tsne(X)

    # Shared limits so the two rows are read on the same scale.
    pad = 0.05 * (coords.max(0) - coords.min(0))
    lo, hi = coords.min(0) - pad, coords.max(0) + pad

    for r_i, cond in enumerate(CONDITIONS):
        ax = axes[r_i, c_i]
        for d in DOMAINS:
            m = (cond_lab == cond) & (dom_lab == d)
            if not m.any():
                continue
            s = results[(cond, d)]["scale"]
            lab = d if cond == "native" else f"{d} (x{s:.3f})"
            ax.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.5,
                       color=DOMAIN_COLOR[d], label=lab, linewidths=0)

        stage_name = "Pre-norm" if stage == "pre" else "Post-norm"
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_title(f"{stage_name} t-SNE  --  {cond}\n"
                     f"layer[{LAYER_INDEX}]: {layer_name}  (perplexity={perp})",
                     fontsize=10)
        ax.set_xlabel("dim 1")
        ax.set_ylabel("dim 2")
        ax.legend(fontsize=9, title="domain")
        ax.grid(True, alpha=0.3)

fig.suptitle(
    f"Downscaling the large clouds to {REFERENCE_DOMAIN} scale  --  "
    f"SNAP_{CKPT_NAME}, branch={BRANCH_DOMAIN}\n"
    f"one t-SNE per column over native + scaled, split by row; "
    f"coordinates scaled, grid_size untouched",
    fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUT_FIG, dpi=150)
plt.close(fig)
print(f"saved: {OUT_FIG}")

print("\nHOW TO READ IT")
print("  clusters merge when scaled  -> the separation was geometric: either")
print("                                 coordinate magnitude reaching the xyz")
print("                                 encoder, or voxel-resolution mismatch")
print("  clusters stay apart         -> the separation is semantic, which is")
print("                                 the interesting answer\n")