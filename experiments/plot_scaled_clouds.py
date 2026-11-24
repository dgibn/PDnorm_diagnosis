"""
Plot the three probe clouds together after the 'scaled' condition of
gamma_beta.py, so their sizes can be compared directly.

Loading mirrors PointCloudData.load_point_cloud (including the built-in 0.1 on
.pth coords), and SCALE is copied from gamma_beta.py -- keep them in sync.
Each cloud is centred on its own centroid and drawn in one shared frame with
equal axes.
"""

import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROBE_FILE = {
    "Aerial":  "data_examples/STPLS3D/example_1.pth",
    "Indoor":  "data_examples/ScanNet/scene0046_02",
    "Outdoor": "data_examples/KITTI/000000.bin",
}
DOMAINS = ["Aerial", "Indoor", "Outdoor"]
DOMAIN_COLOR = {"Aerial": "tab:blue", "Indoor": "tab:green", "Outdoor": "tab:red"}

SCALE = {
    "Aerial":  0.865,
    "Indoor":  1.0,
    "Outdoor": 0.052,
}

N_POINTS = 20000        # per cloud, for drawing only
RANDOM_SEED = 0
OUT_FIG = "scaled_point_clouds.png"


def load_coord(path):
    """Coordinates exactly as PointCloudData.load_point_cloud returns them."""
    if path.lower().endswith(".pth"):
        return np.asarray(torch.load(path, weights_only=False)[0],
                          dtype=np.float64) * 0.1
    if path.lower().endswith(".bin"):
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    if os.path.isdir(path):
        return np.load(os.path.join(path, "coord.npy")).astype(np.float64)
    raise ValueError(f"unsupported file: {path}")


rng = np.random.default_rng(RANDOM_SEED)
clouds = {}
for d in DOMAINS:
    c = load_coord(PROBE_FILE[d]) * SCALE[d]
    ext = c.max(0) - c.min(0)
    print(f"{d:<8} x{SCALE[d]:<6} extent {ext[0]:7.2f} x {ext[1]:7.2f} x {ext[2]:6.2f}"
          f"   diag {np.linalg.norm(ext):6.2f}")
    if c.shape[0] > N_POINTS:
        c = c[rng.choice(c.shape[0], size=N_POINTS, replace=False)]
    clouds[d] = c - c.mean(0)

allc = np.concatenate(list(clouds.values()))
lo, hi = allc.min(0), allc.max(0)


def label(d):
    ext = np.ptp(clouds[d], axis=0)
    return f"{d} (x{SCALE[d]:.3f})  {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f}"


fig = plt.figure(figsize=(22, 7))

ax = fig.add_subplot(1, 3, 1, projection="3d")
for d in DOMAINS:
    c = clouds[d]
    ax.scatter(c[:, 0], c[:, 1], c[:, 2], s=0.5, alpha=0.4,
               color=DOMAIN_COLOR[d], linewidths=0, label=label(d))
ax.set_xlim(lo[0], hi[0])
ax.set_ylim(lo[1], hi[1])
ax.set_zlim(lo[2], hi[2])
ax.set_box_aspect(hi - lo)
ax.view_init(elev=30, azim=-60)
ax.set_title("3D view")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.legend(fontsize=8, markerscale=10, loc="upper left")

for i, (a, b, name) in enumerate([(0, 1, "Top view (x-y)"),
                                  (0, 2, "Side view (x-z)")]):
    ax = fig.add_subplot(1, 3, i + 2)
    for d in DOMAINS:
        c = clouds[d]
        ax.scatter(c[:, a], c[:, b], s=0.5, alpha=0.4,
                   color=DOMAIN_COLOR[d], linewidths=0, label=label(d))
    ax.set_aspect("equal")
    ax.set_title(name)
    ax.set_xlabel("xyz"[a])
    ax.set_ylabel("xyz"[b])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, markerscale=10)

fig.suptitle("Probe clouds after scaling (as fed to the model), centred, shared axes",
             fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUT_FIG, dpi=150)
print(f"saved: {OUT_FIG}")
