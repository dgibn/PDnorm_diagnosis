#!/usr/bin/env python
"""
train_branch_conflict.py -- a small SNAP training experiment on a deliberately
mis-routed PDNorm branch.

What it does
------------
Trains SNAP on an alternating stream of indoor (ScanNet) and outdoor (KITTI-360)
samples while forcing *every* sample through a single PDNorm domain branch, so
the two domains are made to share conditioning parameters the architecture was
designed to keep apart.  Two runs are intended:

    --force-domain Indoor     outdoor samples are mis-routed through Indoor
    --force-domain Outdoor    indoor samples are mis-routed through Outdoor

A third mode, --force-domain native, lets each dataset use its own branch.  It
is the control the two forced runs are read against; nothing else differs.

--geom-to-forced additionally matches the GEOMETRY to the forced branch: both
domains are voxelised on that branch's grid, and the mis-routed domain's
coordinates are multiplied by grid_forced/grid_native so the voxelisation comes
out bit-identical to the native run.  Without it, a forced run mismatches the
branch on conditioning AND leaves the cloud at its own scale; with it, the only
thing that moves is the magnitude of `coord`.  See geometry_for() for the
measured voxel counts and for why matching the DIAGONAL instead was rejected.

--geom-coords-only applies the SAME coordinate scale and leaves each domain on
its own grid.  coord/grid_size therefore moves by the same factor, so this arm
re-voxelises the mis-routed domain where --geom-to-forced held it fixed.  It is
the complement of that run, not a substitute: --geom-to-forced moves coordinate
magnitude alone, this moves coordinate magnitude AND points-per-voxel, and the
difference between the two arms is what the grid was worth.

Two things are measured:

1. Gradient conflict.  Every --conflict-every steps the weights are held fixed
   and two backward passes are run over a *fixed* pair of probe samples (one
   indoor, one outdoor, no augmentation).  For every layer group the cosine
   similarity between the two gradient vectors is recorded.  cos < 0 means the
   two domains pull that layer in opposite directions.  Rendered as a
   layer x step heatmap, plus a ranked bar chart of the per-layer mean.

2. mIoU.  Prompted mask mIoU on a held-out scene from each domain, measured
   before and after training under the same forced branch.

Outdoor data: one drive at a time
---------------------------------
The outdoor loader does not take a frame list.  KITTI360Sequences enumerates
the sequence folders under <kitti360-root>/data_3d_raw, keeps those that have
recovered labels, and exposes exactly ONE of them at a time -- len() and every
index refer to the active drive alone.  Training advances through a shuffled
permutation of the eligible drives, so each is used once before any repeats,
and the order changes with --seed.  --sequence-every sets how many outdoor
samples come from a drive before the handover; 0, the default, uses the drive's
frames up once and then moves on, which keeps short and long drives even.

Why this is "small"
-------------------
Only the examples shipped in the repo plus the KITTI-360 frames whose labels
were recovered locally are reachable on this machine: every conf_input/*.py
data_root points at /projects/nufr/... or /work/vig/..., neither readable here.
On the indoor side that is 4 training scenes.

The outdoor side is limited by label recovery, not by data.  data_3d_raw holds
9 drives and 76,715 sweeps; KITTI-360 ships no per-sweep labels, but the
accumulated tiles in data_3d_semantics cover 68,895 of those frames, and 64,640
of them also have a raw sweep and a pose -- so 64,640 frames are recoverable by
tools/kitti360_recover_frame_labels.py.  Only 5 have actually been recovered so
far, which is why the rotation currently has 2 positions and not 9.  Growing it
needs no change here: the loader rediscovers the sequences on every
construction, and a drive joins the rotation as soon as it has one labelled
frame.

Recoverable frames per drive (measured), with instance density sampled from one
median-sized static tile each:

    drive  sweeps  recoverable  cover  classes  inst/Mpt  thing points
    0000   11,518      10,483     91%       19      33.9         29.6%
    0002   14,849      11,227     76%       19      21.8          8.9%
    0003    1,031         988     96%       10      11.4          0.2%
    0004   11,587       8,137     70%       22      41.0         12.1%
    0005    6,743       6,131     91%       22      39.1         16.3%
    0006    9,699       9,057     93%       21      32.1         12.9%
    0007    3,396       2,664     78%        8      38.7          0.5%
    0009   14,056      13,164     94%       19      34.4         17.0%
    0010    3,836       2,789     73%       24     101.8         14.7%

drive_0009 is the best single drive to train on (most recoverable frames, 94%
coverage, solid instance density); drive_0010 is the densest in objects per
point; drive_0003 and drive_0007 are nearly stuff-only (0.2% / 0.5% thing
points) and make poor prompting material.

Per-layer gradient conflict is a property of the loss surface at the current
weights and is meaningful at this size; the mIoU numbers are a direction of
travel, not a benchmark.

Why not main.py
---------------
SNAP's released train loop cannot run: train_epoch calls compute_loss() with 12
positional arguments against an 8-argument definition (src/snap.py:367) and
references an undefined name `loss_weight_dict` (main.py:241).  This script
drives model.forward() / model.compute_loss() directly.

Usage
-----
    export PYTHONPATH=/projects/vig/divs/PDnorm_diagnosis
    python experiments/_lib/train_branch_conflict.py --force-domain Indoor  --tag indoor_forced
    python experiments/_lib/train_branch_conflict.py --force-domain Outdoor --tag outdoor_forced
    python experiments/_lib/train_branch_conflict.py --force-domain Outdoor --geom-to-forced \
        --tag geomgrid_forced_outdoor
    python experiments/_lib/train_branch_conflict.py --force-domain Outdoor --geom-coords-only \
        --tag coordonly_forced_outdoor
    python experiments/_lib/train_branch_conflict.py --summarize          # cross-run figures

Outputs (all under SNAP/plots/ unless --plot-dir says otherwise):
    branch_conflict_<tag>.json              every number this run produced
    branch_conflict_heatmap_<tag>.png       layer x step cosine heatmap
    branch_conflict_layers_<tag>.png        per-layer mean cosine, ranked
    branch_conflict_loss_<tag>.png          per-domain training loss
    branch_conflict_miou.png                --summarize: mIoU across runs
    branch_conflict_compare.png             --summarize: mean conflict across runs
"""

import argparse
import copy
import warnings
import importlib
import glob
import json
import os
import random
import re
import sys
import time
from collections import OrderedDict
from datetime import timedelta

import numpy as np

REPO = os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # experiments/_lib/ -> SNAP
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast

from datasets import collate_utils
from datasets.transforms import register_module as register_transform
from datasets.scannet import ScanNetDataset
from datasets.semantic_kitti import SemanticKITTIDataset
from datasets.kitti360 import KITTI360Dataset
from src.ptv3_backbone_domain import PDNorm
from src.snap import SNAP
from utils.torch_helpers import all_to_device


# --------------------------------------------------------------------------- #
# Where the data lives                                                         #
# --------------------------------------------------------------------------- #

SCANNET_DIR = os.path.join(REPO, "data_examples", "ScanNet")
# The preprocessed ScanNet, in the released <root>/{train,val}/<scene> layout
# the stock ScanNetDataset already reads.  data_examples/ScanNet is the flat
# five-scene fallback and is still accepted -- see is_split_foldered().
SCANNET_ROOT = "/scratch/gupta.divyam/scannet_pointcept/scannet"
KITTI360_ROOT = "/scratch/gupta.divyam/KITTI-360"

# 4 train / 1 val per domain.  The two held-out items are exactly the probe
# clouds mIOUS.ipynb evaluates on, so the numbers here sit next to that work.
INDOOR_TRAIN = ["scene0011_00", "scene0025_00", "scene0064_00", "scene0203_02"]
INDOOR_VAL = ["scene0046_02"]
# Outdoor training no longer takes a frame list: KITTI360Sequences discovers
# the drives under data_3d_raw and trains on one at a time.  Only the held-out
# frames are named, and they are excluded from that rotation.
OUTDOOR_VAL = ["2013_05_28_drive_0000_sync/2337"]

# PDNorm's own domain list, src/ptv3_backbone_domain.py:816.  Order is the
# index order of the per-domain norm ModuleList.
PDNORM_DOMAINS = ("Outdoor", "Indoor", "Part", "Aerial")

INDOOR_DOMAIN = "Indoor"
OUTDOOR_DOMAIN = "Outdoor"
INDOOR_CONDITION = "ScanNet"
OUTDOOR_CONDITION = "KITTI-360"


# --------------------------------------------------------------------------- #
# Transform pipelines                                                          #
# --------------------------------------------------------------------------- #
# Taken from the configs main.py trains on, not re-typed here: get_config()
# maps a --stage name to a module under conf_input/, and build_dataset_single_mask()
# hands that module's data[split]["transform"] straight to the Dataset.  These
# builders import the same modules and deep-copy the same lists, so the
# augmentation stack is upstream's by construction and cannot drift from it.
#
#   indoor   conf_input/scannet.py         ScanNetDataset, grid 0.02
#   outdoor  conf_input/semantic_kitti.py  SemanticKITTIDataset, grid 0.05
#
# Why semantic_kitti and not kitti360, when the data IS KITTI-360: conf_input/
# kitti360.py configures KITTI360Dataset, which reads the ACCUMULATED tiles and
# emits coord/color/instance/segment.  The outdoor stream here is raw single
# sweeps through _KITTI360Base(SemanticKITTIDataset), which emits
# coord/strength/segment/panoptic -- the semantic_kitti key set.  Handing it the
# kitti360 transform would KeyError in GridSample on "color".  Also note
# conf_input/kitti360.py's TRAIN transform sets domain="Indoor" while its val
# transform sets "Outdoor"; that looks like an upstream slip, and inheriting it
# would silently pre-empt the very routing this experiment manipulates.
#
# Every departure from the config goes through one of the patch helpers below
# and is recorded in transform_patches(), which lands in the result JSON -- so
# the run can always say exactly how far it sat from upstream.
#
# Compose() pops "type" out of the dicts it is handed, so every list must be
# deep-copied before it reaches a Dataset.  These builders return fresh lists.

INDOOR_CONFIG = "scannet"
OUTDOOR_CONFIG = "semantic_kitti"


def config_transform(module_name, split):
    """conf_input/<module_name>.py -> a fresh copy of its data[split] transform."""
    mod = importlib.import_module("conf_input.%s" % module_name)
    return copy.deepcopy(mod.data[split]["transform"])


def _find(transform, type_name):
    return [i for i, t in enumerate(transform) if t.get("type") == type_name]


def _set_add(transform, key, value, patches):
    """Rewrite the Add step that carries `key`, or append one if absent."""
    for t in transform:
        if t.get("type") == "Add" and key in t.get("keys_dict", {}):
            if t["keys_dict"][key] != value:
                patches.append("Add[%s] %s -> %s" % (key, t["keys_dict"][key], value))
            t["keys_dict"][key] = value
            return
    patches.append("Add[%s] = %s (absent upstream)" % (key, value))
    transform.insert(_find(transform, "ToTensor")[0],
                     dict(type="Add", keys_dict={key: value}))


def _set_grid(transform, grid_size, patches):
    for i in _find(transform, "GridSample"):
        if transform[i]["grid_size"] != grid_size:
            patches.append("GridSample.grid_size %s -> %s"
                           % (transform[i]["grid_size"], grid_size))
        transform[i]["grid_size"] = grid_size


@register_transform
class ScaleCoord(object):
    """coord *= scale, deterministically and WITHOUT drawing from np.random.

    The obvious way to write this is RandomScale(scale=[s, s]), which is
    exactly s -- but it gets there through np.random.uniform(s, s), and that
    one draw advances the global numpy RNG.  Everything sampled afterwards then
    lands differently: SphereCrop(mode="random") picks its crop centre with
    np.random.randint, so a --geom-to-forced run would crop a DIFFERENT 102,400
    points out of the scene than the run it is meant to be compared against.
    Measured on scene0011_00: same voxel count either way, but grid_coord not
    equal and coord off the expected s*native by up to 12.6 m.

    Consuming no randomness keeps the stream aligned, so geomgrid_forced_<X>
    and forced_<X> see the same augmentation draws and the same crop, and the
    only thing that differs between them is the magnitude of coord.
    """

    def __init__(self, scale=1.0):
        self.scale = float(scale)

    def __call__(self, data_dict):
        if "coord" in data_dict:
            data_dict["coord"] = data_dict["coord"] * self.scale
        return data_dict


def _set_coord_scale(transform, scale, patches):
    """Multiply coord by `scale` immediately before voxelisation.

    Placed after every geometric augmentation and before GridSample on
    purpose.  RandomScale/RandomJitter/ElasticDistortion are all specified in
    metres against the native cloud -- ElasticDistortion's granularity and
    RandomJitter's sigma are absolute -- so they have to run at native scale or
    --geom-to-forced would silently change how hard the augmentation hits.
    GridSample is the first step that reads an absolute size, so this sits
    directly in front of it.

    ScaleCoord draws no randomness, so the RNG stream stays aligned with the
    unscaled run -- see its docstring.  Nothing downstream needs patching:
    prompt points are sampled from the
    already-transformed coord, because DefaultDataset_new.prepare_train_data
    runs transform1 -> process_data -> transform2 (datasets/defaults.py:231)
    and process_data is what creates "point".  SphereCrop orders by squared
    distance from a sampled centre and keeps point_max of them, which a uniform
    scale leaves unchanged.
    """
    if scale == 1.0:
        return
    i = _find(transform, "GridSample")[0]
    transform.insert(i, dict(type="ScaleCoord", scale=scale))
    patches.append("ScaleCoord(%g) inserted before GridSample "
                   "(--geom-to-forced)" % scale)


def _set_spherecrop(transform, point_max, patches):
    """Bound the decoder's prompt x point attention.

    Present in conf_input/scannet.py's train transform, commented out in
    semantic_kitti.py, absent from both val transforms.  It is forced on
    everywhere here because val runs every instance of a scene in one go and is
    the OOM case, and because an unbounded KITTI-360 sweep would make the step
    time depend on how much of the scene the sensor happened to see.
    """
    found = _find(transform, "SphereCrop")
    if found:
        for i in found:
            if transform[i].get("point_max") != point_max:
                patches.append("SphereCrop.point_max %s -> %s"
                               % (transform[i].get("point_max"), point_max))
            transform[i] = dict(type="SphereCrop", point_max=point_max, mode="random")
        return
    patches.append("SphereCrop(point_max=%d) inserted (absent upstream)" % point_max)
    transform.insert(_find(transform, "GridSample")[0] + 1,
                     dict(type="SphereCrop", point_max=point_max, mode="random"))


def _set_collect(transform, keys, patches):
    i = _find(transform, "Collect")[0]
    before = tuple(transform[i]["keys"])
    removed = sorted(set(before) - set(keys))
    added = sorted(set(keys) - set(before))
    if removed:
        patches.append("Collect.keys dropped %s" % ",".join(removed))
    if added:
        patches.append("Collect.keys added %s" % ",".join(added))
    transform[i]["keys"] = tuple(keys)


def _remove(transform, type_name, patches, why):
    found = _find(transform, type_name)
    if found:
        patches.append("%s removed (%s)" % (type_name, why))
    return [t for t in transform if t.get("type") != type_name]


def _drop_feature_drops(transform, patches):
    keys = [t["key"] for t in transform if t.get("type") == "DropDataKey"]
    if keys:
        patches.append("DropDataKey removed for %s (--keep-features)" % ",".join(keys))
    return [t for t in transform if t.get("type") != "DropDataKey"]


def geometry_for(args):
    """(grid, coord scale) per domain, honouring --geom-to-forced.

    Default -- and every run before 2026-10-19 -- is each domain on its own
    grid at scale 1.0.

    With --geom-to-forced, BOTH domains are voxelised on the forced branch's
    grid and the mis-routed domain's coordinates are multiplied by
    grid_forced / grid_native, so that coord/grid_size -- the quantity
    GridSample buckets on -- is unchanged and the voxelisation is bit-identical
    to the native run.  Measured on scene0011_00: 164,833 voxels native vs
    164,832 at s=2.5 on the 0.05 grid, 33 GT instances either way; on a KITTI
    sweep 68,183 either way at s=0.4 on the 0.02 grid.

    The alternative -- scaling to match the forced domain's DIAGONAL (s=18.3 /
    s=0.055) -- was measured and rejected: it drives the indoor side to roughly
    one point per voxel and then SphereCrop discards 57% of the scene, and it
    merges away 78% of an outdoor sweep.  That is the failure §4b of CLAUDE.md
    hit, and it would confound branch conflict with a different cloud.

    So the only thing that reaches the model differently here is the magnitude
    of `coord` -- `grid_coord` and `feat` are identical.  Verified end to end
    on scene0011_00's TRAIN pipeline: grid_coord bit-identical and coord exactly
    s * native to 1.8e-15.

    One measured caveat.  floor(2.5*c / 0.05) and floor(c / 0.02) are equal in
    exact arithmetic but not in float32: on that scene's val pipeline exactly 1
    coordinate of 712,080 falls in a different bucket, which makes 164,773
    voxels instead of 164,772.  GridSample draws one random point per voxel, so
    one extra voxel is one extra draw, and SphereCrop(mode="random") then picks
    a different crop centre -- which moves the retained 102,400 points by up to
    12.6 m.  The geometry is right to one point in 712k; the large divergence is
    the RNG stream amplifying it, and it only bites where SphereCrop actually
    fires.  Treat a geom-matched run as a different augmentation draw from the
    run it is compared with, not as the identical input at a different scale.  That magnitude is a
    live input: nothing in either pipeline normalises coordinates, and
    PositionEmbeddingCoordsSine multiplies xyz by 2*pi against a fixed
    wavelength ladder (src/prompt_encoder.py:41).

    --geom-coords-only takes the same scales and leaves grids alone.  Because
    GridSample buckets on coord/grid_size, scaling only the numerator moves the
    EFFECTIVE grid by 1/s: forcing Indoor puts the outdoor sweep at s=0.4 on a
    0.05 grid, which voxelises it like a 0.125 grid; forcing Outdoor puts an
    indoor scene at s=2.5 on 0.02, i.e. like 0.008.  So this arm deliberately
    does NOT hold the voxelisation fixed -- it is the ablation that says whether
    --geom-to-forced's result needed the matched grid or only the coordinates.

    Measured over the two frozen 32-sample val sets, NOT over a handful of
    scenes -- the three smallest ScanNet scenes say +1.8% and are badly
    unrepresentative, because a small room is already near one point per voxel
    at 0.02 while a large one is not:

        outdoor, s=0.4  (effective 0.125)  median 82,743 -> 41,654 voxels, -49%
        indoor,  s=2.5  (effective 0.008)  median 119,935 -> 172,192, +43%

    The indoor side then runs into SphereCrop(102,400), which fires on 25 of
    the 32 val scenes instead of 20 and keeps 57% of the voxels instead of 76%.
    That is a SMALLER piece of each room, and it shows up directly in the
    evaluation: the before-training eval of scratch_coordonly_forced_outdoor
    covers 785 indoor instances against 967 in every other run.  So a
    coords-only arm's mIoU is measured over a different instance pool and is
    not directly comparable to the others -- read the gradient conflict, which
    is a property of the loss surface at the weights, not the mIoU bars.
    """
    grids = {"indoor": args.indoor_grid, "outdoor": args.outdoor_grid}
    scales = {"indoor": 1.0, "outdoor": 1.0}
    forced = None if args.force_domain == "native" else args.force_domain
    mode = geometry_mode(args)
    if mode == "measured":
        # Scales measured from the data by experiments/_lib/domain_diagonals.py
        # rather than derived from the grid pair.  Needs no --force-domain:
        # this matches the two domains to each other, it does not route either
        # through the other's branch.
        scales = {"indoor": float(getattr(args, "coord_scale_indoor", 1.0) or 1.0),
                  "outdoor": float(getattr(args, "coord_scale_outdoor", 1.0) or 1.0)}
        if getattr(args, "scale_grid_with_coords", False):
            # coord/grid_size is then unchanged, so GridSample buckets
            # identically and the ONLY thing that moves is the absolute
            # coordinate magnitude reaching xyz_encoder and
            # PositionEmbeddingCoordsSine.  See CLAUDE.md 4c.
            grids = {d: grids[d] * scales[d] for d in grids}
        return grids, scales
    if mode != "native":
        if forced is None:
            raise SystemExit("--geom-to-forced/--geom-coords-only need "
                             "--force-domain Indoor or Outdoor; there is no "
                             "branch to match under native")
        target = "indoor" if forced == INDOOR_DOMAIN else "outdoor"
        g = grids[target]
        scales = {d: g / grids[d] for d in grids}
        if mode == "grid+coords":
            grids = {d: g for d in grids}
    return grids, scales


def geometry_mode(args):
    """'native' | 'grid+coords' (--geom-to-forced) | 'coords' (--geom-coords-only).

    Recorded in the run JSON so the figures can tell the two geometry arms
    apart without re-deriving it from the grids.
    """
    si = getattr(args, "coord_scale_indoor", None)
    so = getattr(args, "coord_scale_outdoor", None)
    if (si is not None and si != 1.0) or (so is not None and so != 1.0):
        if getattr(args, "geom_to_forced", False) or \
                getattr(args, "geom_coords_only", False):
            raise SystemExit("--coord-scale-* are measured scales and replace "
                             "--geom-to-forced/--geom-coords-only; pass one or "
                             "the other, not both")
        return "measured"
    grid = bool(getattr(args, "geom_to_forced", False))
    coord = bool(getattr(args, "geom_coords_only", False))
    if grid and coord:
        raise SystemExit("--geom-to-forced and --geom-coords-only are "
                         "alternatives; pass at most one")
    if grid:
        return "grid+coords"
    if coord:
        return "coords"
    return "native"


def indoor_transform(split, domain, grid_size, point_max, keep_features,
                     elastic=True, coord_scale=1.0):
    """conf_input/scannet.py's transform for `split`, with the patches below.

    Note what upstream's DropDataKey steps mean: they write zeros into `color`
    and `normal` rather than deleting the keys, so as released the indoor branch
    trains on geometry alone and the colour augmentations above them are
    applied and then discarded.  That is upstream's choice and it is kept;
    --keep-features removes the two steps so the channels survive.
    """
    patches = []
    t = config_transform(INDOOR_CONFIG, split)
    if keep_features:
        t = _drop_feature_drops(t, patches)
    if not elastic:
        t = _remove(t, "ElasticDistortion", patches, "--no-elastic")
    _set_coord_scale(t, coord_scale, patches)
    _set_grid(t, grid_size, patches)
    _set_spherecrop(t, point_max, patches)
    _set_add(t, "condition", INDOOR_CONDITION, patches)
    _set_add(t, "domain", domain, patches)
    # scannet.py's val transform also collects "segment"; the train one does
    # not.  Both are pinned to the train key set so a sample is shaped the same
    # whichever split it came from -- prompted_miou() and conflict_probe() feed
    # val samples through the identical forward pass the train step uses.
    _set_collect(t, ("coord", "grid_coord", "color", "normal", "point",
                     "masks", "condition", "domain", "mask_labels"), patches)
    return t, patches


def outdoor_transform(split, domain, grid_size, point_max, keep_features,
                      coord_scale=1.0):
    """conf_input/semantic_kitti.py's transform for `split`, with the patches below."""
    patches = []
    t = config_transform(OUTDOOR_CONFIG, split)
    if keep_features:
        t = _drop_feature_drops(t, patches)
    _set_coord_scale(t, coord_scale, patches)
    _set_grid(t, grid_size, patches)
    _set_spherecrop(t, point_max, patches)
    _set_add(t, "condition", OUTDOOR_CONDITION, patches)
    _set_add(t, "domain", domain, patches)
    # "weights" and "mask" are in semantic_kitti.py's Collect but nothing in the
    # transform chain produces them, and Collect indexes its keys directly --
    # leaving them in is a KeyError before the first sample is read.
    _set_collect(t, ("coord", "grid_coord", "strength", "segment", "point",
                     "masks", "mask_labels", "condition", "domain"), patches)
    return t, patches


def transform_patches(args):
    """Every departure from conf_input/, per (domain, split), for the record."""
    forced = None if args.force_domain == "native" else args.force_domain
    grids, scales = geometry_for(args)
    out = OrderedDict()
    for split in ("train", "val"):
        _, p = indoor_transform(split, forced or INDOOR_DOMAIN, grids["indoor"],
                                args.point_max, args.keep_features,
                                elastic=not args.no_elastic,
                                coord_scale=scales["indoor"])
        out["indoor/%s" % split] = p
        _, p = outdoor_transform(split, forced or OUTDOOR_DOMAIN, grids["outdoor"],
                                 args.point_max, args.keep_features,
                                 coord_scale=scales["outdoor"])
        out["outdoor/%s" % split] = p
    return out

# --------------------------------------------------------------------------- #
# Datasets                                                                     #
# --------------------------------------------------------------------------- #


class ScanNetExamples(ScanNetDataset):
    """The scenes under data_examples/ScanNet, addressed by name.

    data_examples/ScanNet/<scene>/ already has the exact ScanNetDataset layout
    (coord/color/normal/instance/segment200.npy), so only the file listing has
    to change -- get_data() and process_data() are inherited untouched.
    """

    def __init__(self, scenes, root=SCANNET_DIR, **kwargs):
        self._scenes = list(scenes)
        self._root = root
        super().__init__(data_root=root, **kwargs)

    def get_data_list(self):
        return list(self._scenes)

    def get_data(self, idx):
        scene = self.data_list[idx % len(self.data_list)]
        d = os.path.join(self._root, scene)
        return dict(
            coord=np.load(os.path.join(d, "coord.npy")),
            color=np.load(os.path.join(d, "color.npy")),
            normal=np.load(os.path.join(d, "normal.npy")),
            instance=np.load(os.path.join(d, "instance.npy")),
            segment=np.load(os.path.join(d, "segment200.npy")),
        )

    def get_data_name(self, idx):
        return self.data_list[idx % len(self.data_list)]


class ScanNetSplit(ScanNetDataset):
    """ScanNet in its released, split-foldered layout, restricted to a list.

    The preprocessed ScanNet under /scratch/gupta.divyam/scannet_pointcept is
    already laid out the way the stock ScanNetDataset expects --
    <root>/{train,val}/<scene>/{coord,color,normal,instance,segment200}.npy --
    so get_data() is inherited untouched and only the listing changes.

    Two reasons the listing has to change.  get_data_list() is os.listdir(), so
    it returns every scene in the folder in arbitrary filesystem order: the
    official 1,201/312 split is not applied, and the order is not reproducible
    across machines.  Passing the split file fixes both, and the order of the
    file becomes the order training visits scenes in.
    """

    def __init__(self, scenes, root, split, **kwargs):
        self._scenes = list(scenes)
        super().__init__(data_root=root, split=split, **kwargs)

    def get_data_list(self):
        return list(self._scenes)


def is_split_foldered(root):
    """True for the released <root>/{train,val}/<scene> layout.

    False for the flat data_examples/ScanNet/<scene> layout, which has no split
    folders at all.  The two take different Dataset classes, and getting it
    wrong fails with a confusing FileNotFoundError deep inside get_data(), so
    it is decided once here and announced in the run log.
    """
    return all(os.path.isdir(os.path.join(root, s)) for s in ("train", "val"))


def build_indoor(scenes, root, split, **kwargs):
    if is_split_foldered(root):
        return ScanNetSplit(scenes, root=root, split=split, **kwargs)
    return ScanNetExamples(scenes, root=root, split=split, **kwargs)


def parse_frame(frame):
    """'<sequence>/<frame>' or (sequence, frame) -> (sequence, int frame)."""
    if isinstance(frame, (tuple, list)):
        return str(frame[0]), int(frame[1])
    seq, num = str(frame).rsplit("/", 1)
    return seq, int(num)


def read_scene_list(path):
    """A ScanNet split file -> scene ids. One per line, '#' comments allowed."""
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def read_kitti_frame_list(path):
    """A KITTI-360 split file -> ['<sequence>/<frame>', ...].

    Accepts the velodyne paths the splits under SNAP/splits/kitti360 use
    (`data_3d_raw/<seq>/velodyne_points/data/<frame>.bin`) and also bare
    '<seq>/<frame>' or '<seq> <frame>' lines, so a hand-written list works too.
    """
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.endswith(".bin"):
                parts = line.split("/")
                out.append("%s/%d" % (parts[-4], int(os.path.splitext(parts[-1])[0])))
            elif " " in line:
                seq, num = line.split()
                out.append("%s/%d" % (seq, int(num)))
            else:
                out.append(line)
    return out


def discover_sequences(root, only=None):
    """Sequence folders under <root>/data_3d_raw, with their labelled frames.

    The sequence list comes from data_3d_raw -- that is the authoritative set
    of drives on disk.  A frame is only usable for training if
    tools/kitti360_recover_frame_labels.py has written a matching .npz under
    data_3d_recovered: KITTI-360 distributes no per-sweep labels of its own,
    so an unrecovered sweep has no instances to prompt and nothing to score.

    Returns {sequence: [frame, ...]} over every raw sequence, including the
    ones whose list is empty -- the caller reports those rather than hiding
    them, since "this drive has no labels yet" is the thing worth knowing.
    """
    raw_root = os.path.join(root, "data_3d_raw")
    rec_root = os.path.join(root, "data_3d_recovered")
    if not os.path.isdir(raw_root):
        raise RuntimeError("no data_3d_raw under %s" % root)

    out = OrderedDict()
    for name in sorted(os.listdir(raw_root)):
        if not os.path.isdir(os.path.join(raw_root, name)):
            continue
        if only and name not in only:
            continue
        frames = []
        for path in sorted(glob.glob(os.path.join(rec_root, name, "*.npz"))):
            num = int(os.path.splitext(os.path.basename(path))[0])
            bin_path = os.path.join(raw_root, name, "velodyne_points", "data",
                                    "%010d.bin" % num)
            if os.path.exists(bin_path):
                frames.append(num)
        out[name] = frames

    if only:
        missing = [s for s in only if s not in out]
        if missing:
            raise RuntimeError("no such sequence under %s: %s"
                               % (raw_root, ", ".join(missing)))
    return out


class _KITTI360Base(SemanticKITTIDataset):
    """Raw KITTI-360 sweeps carrying labels recovered by
    tools/kitti360_recover_frame_labels.py.

    The .npz that tool writes is row-aligned with the .bin: `semantic` and
    `instance` are -1 where no labelled tile point fell within max_dist.
    KITTI-360 encodes instance = semantic * 1000 + localId, and localId == 0
    means "stuff" -- about 80% of the points.  Stuff is mapped to panoptic 0,
    which SemanticKITTIDataset.process_data() already skips, so only things
    become prompted instances.

    Subclasses decide what goes in data_list; entries are (sequence, frame).
    Everything else (prompt sampling, mask construction) is inherited.
    """

    def __init__(self, root=KITTI360_ROOT, **kwargs):
        self._root = root
        # semantic id -> contiguous index, in the key order of
        # KITTI360Dataset.class_labels(), which is what mask_labels must index.
        raw = KITTI360Dataset.class_labels(None, return_id_mapping=False)
        self._sem_to_idx = {sid: i for i, sid in enumerate(raw.keys())}
        self._labels = KITTI360Dataset.class_labels(None, return_id_mapping=True)
        super().__init__(data_root=root, **kwargs)

    def get_data_name(self, idx):
        seq, num = self.data_list[idx % len(self.data_list)]
        return "%s_%010d" % (seq, num)

    def get_data(self, idx):
        seq, num = self.data_list[idx % len(self.data_list)]
        bin_path = os.path.join(
            self._root, "data_3d_raw", seq, "velodyne_points", "data", "%010d.bin" % num
        )
        npz_path = os.path.join(self._root, "data_3d_recovered", seq, "%010d.npz" % num)
        scan = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
        rec = np.load(npz_path)
        semantic = rec["semantic"].astype(np.int64)
        instance = rec["instance"].astype(np.int64)
        if len(semantic) != len(scan):
            raise RuntimeError(
                "%s: %d recovered labels against %d raw points -- the .npz was "
                "written for a different sweep" % (npz_path, len(semantic), len(scan))
            )

        # Contiguous class index, ignore_index where unlabelled or out-of-map.
        segment = np.full(len(semantic), self.ignore_index, dtype=np.int32)
        for sid, i in self._sem_to_idx.items():
            segment[semantic == sid] = i

        # Stuff (localId == 0) and unlabelled points get panoptic 0, which
        # process_data() skips.
        panoptic = np.where((instance > 0) & (instance % 1000 != 0), instance, 0)
        panoptic = panoptic.astype(np.int64)
        segment[panoptic == 0] = self.ignore_index

        return dict(
            coord=scan[:, :3].astype(np.float32),
            strength=scan[:, 3].reshape(-1, 1).astype(np.float32),
            segment=segment,
            panoptic=panoptic,
        )

    def class_labels(self):
        return self._labels

    def get_class_weights(self, idx):
        # The inherited version is a 19-entry SemanticKITTI table and would
        # KeyError on KITTI-360's 37 classes.  Nothing downstream reads these.
        return 1.0


class KITTI360Frames(_KITTI360Base):
    """A fixed list of frames, given as '<sequence>/<frame>'.

    Used for the held-out evaluation set, which must not move between runs.
    """

    def __init__(self, frames, root=KITTI360_ROOT, **kwargs):
        self._frames = [parse_frame(f) for f in frames]
        super().__init__(root=root, **kwargs)

    def get_data_list(self):
        return list(self._frames)


class KITTI360Sequences(_KITTI360Base):
    """One drive at a time.

    Enumerates the sequence folders under data_3d_raw, keeps the ones that have
    recovered labels, and exposes exactly one of them: len() and every index
    refer only to the active sequence.  next_sequence() advances through a
    shuffled permutation, so every eligible sequence is trained on once before
    any of them comes round again, and the order changes with --seed.

    The training loop calls next_sequence() every --sequence-every outdoor
    samples (or, at 0, once the active drive's frames have been used up).
    """

    def __init__(self, root=KITTI360_ROOT, sequences=None, exclude=(), seed=42,
                 **kwargs):
        found = discover_sequences(root, sequences)
        self.unlabelled_sequences = [s for s, f in found.items() if not f]

        held_out = {parse_frame(f) for f in exclude}
        self._by_seq = OrderedDict()
        for seq, frames in found.items():
            keep = [f for f in frames if (seq, f) not in held_out]
            if keep:
                self._by_seq[seq] = keep

        if not self._by_seq:
            raise RuntimeError(
                "no trainable KITTI-360 frames under %s.\n"
                "data_3d_raw holds %d sequence(s), but a sweep is only usable "
                "once tools/kitti360_recover_frame_labels.py has written its "
                ".npz under data_3d_recovered:\n"
                "    python tools/kitti360_recover_frame_labels.py \\\n"
                "        --root %s --sequence <drive> --frame <n>"
                % (root, len(found), root))

        self._rng = random.Random(seed)
        self._order = []
        self._active = None
        self._advance()
        super().__init__(root=root, **kwargs)

    # -- sequence rotation ------------------------------------------------
    def _advance(self):
        if not self._order:                       # permutation exhausted
            self._order = list(self._by_seq)
            self._rng.shuffle(self._order)
        self._active = self._order.pop(0)

    def next_sequence(self):
        """Move to the next drive in the permutation. Returns (previous, new)."""
        previous = self._active
        self._advance()
        self.data_list = self.get_data_list()
        return previous, self._active

    @property
    def active_sequence(self):
        return self._active

    @property
    def sequence_sizes(self):
        return OrderedDict((s, len(f)) for s, f in self._by_seq.items())

    def get_data_list(self):
        return [(self._active, f) for f in self._by_seq[self._active]]


def build_datasets(args):
    """Returns (train_sets, val_sets, label_dict) keyed by 'indoor'/'outdoor'."""
    forced = None if args.force_domain == "native" else args.force_domain
    in_domain = forced or INDOOR_DOMAIN
    out_domain = forced or OUTDOOR_DOMAIN
    grids, scales = geometry_for(args)
    if geometry_mode(args) != "native":
        log("geometry matched to the %s branch (%s): indoor grid %.3f x%.4g, "
            "outdoor grid %.3f x%.4g"
            % (forced, geometry_mode(args), grids["indoor"], scales["indoor"],
               grids["outdoor"], scales["outdoor"]))

    common = dict(
        num_prompt_points=args.num_prompt_points,
        num_object_points=args.num_object_points,
        test_mode=False,
        test_cfg=None,
    )

    train = OrderedDict()
    val = OrderedDict()

    indoor_train = (read_scene_list(args.indoor_train_list)
                    if args.indoor_train_list else args.indoor_train)
    indoor_val = (read_scene_list(args.indoor_val_list)
                  if args.indoor_val_list else args.indoor_val)

    # prompted_miou() walks the WHOLE val set, once before training and once
    # after, with a forward pass per ground-truth instance, so the official
    # 312 indoor scenes / 285 usable outdoor frames cost more than the training
    # they are measuring.  The evaluation set is therefore a FIXED subset
    # written to disk by experiments/_lib/make_val_subsets.py and passed in with
    # --indoor-val-list / --outdoor-val-list: every arm then scores the same
    # scans, and which scans those were is a file that can be diffed, not an
    # argument that has to be remembered.
    #
    # --val-limit still truncates, for a quick smoke test.  It is a cap on top
    # of the list, not a way to define the set -- taking the first N of a
    # drive-ordered KITTI-360 split draws every frame from one drive.
    outdoor_val = (read_kitti_frame_list(args.outdoor_val_list)
                   if args.outdoor_val_list else args.outdoor_val)
    if args.val_limit:
        indoor_val = indoor_val[:args.val_limit]
        outdoor_val = outdoor_val[:args.val_limit]

    indoor_train_transform, _ = indoor_transform(
        "train", in_domain, grids["indoor"], args.point_max,
        args.keep_features, elastic=not args.no_elastic,
        coord_scale=scales["indoor"])
    indoor_val_transform, _ = indoor_transform(
        "val", in_domain, grids["indoor"], args.point_max, args.keep_features,
        coord_scale=scales["indoor"])

    layout = ("released <root>/{train,val}/<scene>"
              if is_split_foldered(args.scannet_root) else "flat <root>/<scene>")
    log("ScanNet: %d train / %d val scenes from %s (%s)"
        % (len(indoor_train), len(indoor_val), args.scannet_root, layout))

    train["indoor"] = build_indoor(
        indoor_train,
        root=args.scannet_root,
        split="train",
        transform=indoor_train_transform,
        use_random_clicks=False,
        **common,
    )
    val["indoor"] = build_indoor(
        indoor_val,
        root=args.scannet_root,
        split="val",
        transform=indoor_val_transform,
        use_random_clicks=False,
        use_centroid=True,
        **common,
    )
    # With a split file the outdoor stream is a flat frame list, like the indoor
    # one, and the drive rotation is not used at all: the split already spreads
    # frames across every sequence, so rotating would only re-impose an ordering
    # on top of it. Without one, the original one-drive-at-a-time behaviour
    # stands, which is what makes this additive.
    outdoor_train_transform, _ = outdoor_transform(
        "train", out_domain, grids["outdoor"], args.point_max,
        args.keep_features, coord_scale=scales["outdoor"])
    if args.outdoor_train_list:
        frames = read_kitti_frame_list(args.outdoor_train_list)
        held_out = {parse_frame(f) for f in outdoor_val}
        frames = [f for f in frames if parse_frame(f) not in held_out]
        train["outdoor"] = KITTI360Frames(
            frames,
            root=args.kitti360_root,
            split="train",
            transform=outdoor_train_transform,
            use_random_clicks=False,
            **common,
        )
    else:
        train["outdoor"] = KITTI360Sequences(
            root=args.kitti360_root,
            sequences=args.outdoor_sequences,
            exclude=args.outdoor_val,
            seed=args.seed,
            split="train",
            transform=outdoor_train_transform,
            use_random_clicks=False,
            **common,
        )
    val["outdoor"] = KITTI360Frames(
        outdoor_val,
        root=args.kitti360_root,
        split="val",
        transform=outdoor_transform("val", out_domain, grids["outdoor"],
                                    args.point_max, args.keep_features,
                                    coord_scale=scales["outdoor"])[0],
        use_random_clicks=False,
        use_centroid=True,
        **common,
    )

    label_dict = {
        INDOOR_CONDITION: val["indoor"].class_labels(),
        OUTDOOR_CONDITION: val["outdoor"].class_labels(),
    }

    # Say out loud what the outdoor rotation has to work with.  A drive with no
    # recovered labels is silently unusable otherwise, and right now most of
    # them are.
    seq = train["outdoor"]
    if not isinstance(seq, KITTI360Sequences):
        print("KITTI-360 outdoor stream: %d frames from %s"
              % (len(seq.get_data_list()), args.outdoor_train_list))
        rec_dir = os.path.join(args.kitti360_root, "data_3d_recovered")

        # Two different things look identical on disk -- a frame nobody has run
        # recovery for yet, and a frame recovery can never produce. The second kind
        # exists because data_poses/<seq>/poses.txt is sparse (drive_0000: 10,514
        # poses over an 11,501-frame range), and without a pose the sweep cannot be
        # put into world coordinates at all. kitti360_recover_batch.py records those
        # in unrecoverable.json; they are dropped here, loudly and with a count,
        # while anything else missing still stops the run.
        impossible = {}
        manifest = os.path.join(rec_dir, "unrecoverable.json")
        if os.path.exists(manifest):
            with open(manifest) as f:
                impossible = json.load(f)

        frames = seq.get_data_list()
        missing = [f for f in frames
                   if not os.path.exists(os.path.join(rec_dir, f[0], "%010d.npz" % f[1]))]
        blocked = [f for f in missing if "%s/%d" % f not in impossible]
        if blocked:
            raise SystemExit(
                "%d frame(s) in the split have no recovered labels and are not listed "
                "as unrecoverable, e.g. %s\n"
                "run recover_kitti360_splits.sh -- training on the split is not "
                "possible until every frame in it either has a .npz or is accounted "
                "for in %s" % (len(blocked), ["%s/%d" % m for m in blocked[:3]], manifest))

        if missing:
            reasons = {}
            for f in missing:
                reasons[impossible["%s/%d" % f]] = reasons.get(impossible["%s/%d" % f], 0) + 1
            keep = {tuple(f) for f in frames} - {tuple(f) for f in missing}
            seq.data_list = [f for f in frames if tuple(f) in keep]
            print("  %d of %d frames are unrecoverable and were DROPPED "
                  "(%.1f%% of the split):" % (len(missing), len(frames),
                                              100.0 * len(missing) / len(frames)))
            for reason, n in sorted(reasons.items(), key=lambda x: -x[1]):
                print("      %4d  %s" % (n, reason))
            print("  training on %d frames" % len(seq.data_list))
        else:
            print("  all %d frames have recovered labels" % len(frames))
        return train, val, label_dict

    print("KITTI-360 sequences eligible for the rotation (one drive at a time):")
    for name, n in seq.sequence_sizes.items():
        print("    %-30s %3d labelled frame(s)" % (name, n))
    if seq.unlabelled_sequences:
        print("  no recovered labels, so excluded: %s"
              % ", ".join(seq.unlabelled_sequences))
        print("  (recover them with tools/kitti360_recover_frame_labels.py "
              "and they join the rotation automatically)")
    print("  starting drive: %s" % seq.active_sequence)

    return train, val, label_dict


def cap_prompts(sample, n):
    """Trim a collated sample to its first n instances.

    The val pipeline emits every instance in the scene (50+ on ScanNet); the
    decoder materialises an M x N x D tensor, so the probe has to be held to
    the same M the training steps use or it alone would OOM.
    """
    masks = sample["masks"][0]
    if masks.shape[0] <= n:
        return sample
    sample["masks"] = [masks[:n]]
    sample["mask_labels"] = [sample["mask_labels"][0][:n]]
    sample["point"] = sample["point"][:n]
    sample["point_offset"] = [n]
    return sample


def one_sample(dataset, idx, device):
    """Collate a single item into the batch shape the model expects.

    Returns None for a sample that cannot produce prompts, instead of raising.
    SemanticKITTIDataset.process_data() builds its prompt indices by looping
    over the unique panoptic labels and skipping label 0, then does

        random_indices = np.array(random_indices)   # semantic_kitti.py:149
        random_coord = coord[random_indices]        # semantic_kitti.py:184

    When a scan has no *thing* instances left, that list is empty, np.array([])
    comes back as float64, and the indexing raises
    "arrays used as indices must be of integer (or boolean) type".

    KITTI-360 reaches that state easily: ~80% of a sweep is stuff
    (localId == 0, mapped to panoptic 0 and skipped), and RandomDropout and
    SphereCrop can take out whatever things were left.  It is a sweep that
    carries no supervision, so there is nothing to train on either way -- the
    caller drops the step on every rank.
    """
    try:
        item = dataset[idx % len(dataset)]
    except IndexError:
        return None
    batch = collate_utils.collate_fn([item])
    offs, total = [], 0
    for m in batch["masks"]:
        total += m.shape[0]
        offs.append(total)
    batch["point_offset"] = offs
    return all_to_device(batch, device)


# --------------------------------------------------------------------------- #
# Model                                                                        #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Distributed                                                                  #
# --------------------------------------------------------------------------- #
# torchrun conventions, copied from main.py:1041-1046 -- nccl, LOCAL_RANK from
# the environment, a 20 minute timeout.  WORLD == 1 leaves every call below a
# no-op, so the single-GPU path is unchanged and still runs with plain python.

WORLD = 1
RANK = 0
LOCAL_RANK = 0


def ddp_setup():
    global WORLD, RANK, LOCAL_RANK
    WORLD = int(os.environ.get("WORLD_SIZE", 1))
    RANK = int(os.environ.get("RANK", 0))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    if WORLD > 1:
        # Touch CUDA and bind this rank's device BEFORE init_process_group.
        # main.py:1044-1046 does it the other way round, and at 8 ranks that
        # order fails: every rank came up with
        #   ValueError: ProcessGroupNCCL is only supported with GPUs,
        #               no GPUs found!
        # seconds after the launcher had confirmed all 8 ranks could see all 8
        # cards.  ProcessGroupNCCL's constructor was making the process's first
        # CUDA call, and torch caches that device count -- a zero there is
        # permanent.  Calling device_count()/set_device() first initialises CUDA
        # on a known-good path, which is also what the NCCL docs ask for.
        n = torch.cuda.device_count()
        if n == 0:
            raise SystemExit(
                "rank %d on %s sees no CUDA devices (CUDA_VISIBLE_DEVICES=%s). "
                "NCCL cannot start." % (RANK, os.uname()[1],
                                        os.environ.get("CUDA_VISIBLE_DEVICES", "unset")))
        torch.cuda.set_device(LOCAL_RANK % n)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=20))
    return WORLD, RANK, LOCAL_RANK


def is_main():
    return RANK == 0


def log(*a, **k):
    """print, but only once -- eight ranks echoing the same line is unreadable."""
    if is_main():
        print(*a, **k)
        sys.stdout.flush()


def barrier():
    if WORLD > 1:
        dist.barrier()


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_model(args, device):
    """SNAP, randomly initialised unless --resume names a checkpoint.

    SNAP.__init__ takes pretrained_weights_path=None and nothing is passed, so
    --scratch really is random init: the only weights that come from anywhere
    else are CLIP's text encoder, which is frozen, never updated, and used to
    produce the text targets rather than to segment anything.
    """
    model = SNAP(
        num_points=args.num_prompt_points,
        num_merge_blocks=1,
        use_pdnorm=args.use_pdnorm,
        use_aux_loss=args.use_aux_loss,
        use_localized_loss=args.use_localized_loss,
    ).to(device)
    if not args.use_pdnorm:
        # SNAP passes use_pdnorm straight through as pdnorm_bn/pdnorm_ln
        # (src/snap.py:83), so this is the released backbone with plain
        # BatchNorm1d and LayerNorm in place of the domain-conditioned pair --
        # one set of norm statistics and one affine for both domains, and
        # point.domain left unread.
        n_pd = sum(1 for m in model.modules() if isinstance(m, PDNorm))
        log("PDNorm DISABLED: plain BatchNorm1d / LayerNorm, %d PDNorm modules "
            "in the model" % n_pd)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        state = ckpt["model"] if "model" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        log("loaded %s: %d missing, %d unexpected keys"
            % (args.resume, len(missing), len(unexpected)))
    else:
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log("FROM SCRATCH: no checkpoint loaded, %.1fM trainable parameters "
            "randomly initialised" % (n / 1e6))

    if WORLD > 1:
        # NOT wrapped in DistributedDataParallel, deliberately.
        #
        # PDNorm selects one norm branch per step by domain
        # (ptv3_backbone_domain.py:283), so the set of parameters carrying a
        # gradient changes from step to step.  DDP's reducer cannot express
        # that: with find_unused_parameters=True -- what main.py:1068 uses --
        # it still marks parameters ready that then come back with an
        # undefined gradient, and aborts the backward with
        #   "Encountered gradient which is undefined, but still allreduced by
        #    DDP reducer"
        # static_graph is not the fix either; it asserts the opposite, that the
        # used-parameter set never changes.
        #
        # allreduce_grads() below does the same averaging explicitly after the
        # backward.  It is exact here because every rank runs the SAME domain
        # in a given step, so every rank drives the same branch and ends up
        # with the same parameters populated.  It also leaves the module
        # unwrapped, which is what the probe and prompted_miou() need anyway.
        for t in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t.detach(), src=0)
        log("DDP: %d ranks, weights broadcast from rank 0, "
            "gradients averaged explicitly after each backward" % WORLD)
    return model


def clip_text_features(label_dict, device, enable_amp):
    import clip

    clip_model, _ = clip.load("ViT-B/32", device=device)
    for p in clip_model.parameters():
        p.requires_grad = False
    feats = {}
    with torch.no_grad():
        for name, classes in label_dict.items():
            toks = torch.cat([clip.tokenize("segment %s" % classes[c]) for c in classes]).to(device)
            f = clip_model.encode_text(toks)
            feats[name] = f if enable_amp else f.float()
    del clip_model
    torch.cuda.empty_cache()
    return feats


def forward_loss(model, sample, text_features, args):
    """One forward + loss.  Mirrors main.py's train step, minus the broken call."""
    # The forward goes through the DDP wrapper -- that is what installs the
    # autograd hooks that all-reduce the gradients.  compute_loss is a plain
    # SNAP method the wrapper does not forward, so it is called on the module
    # itself; it only consumes the tensors the forward already produced, so
    # nothing about the gradient path changes.
    seg_logits, text_out, iou_out, aux_logits, loss_weights, _, _ = model(
        sample, iterative=args.iterative, clicks=args.clicks
    )
    loss, loss_dict = unwrap(model).compute_loss(
        seg_logits,
        text_out,
        iou_out,
        sample["masks"],
        text_features[sample["condition"][0]],
        sample["mask_labels"],
        aux_logits,
        loss_weights,
    )
    return loss, loss_dict, seg_logits


# --------------------------------------------------------------------------- #
# Gradient conflict                                                            #
# --------------------------------------------------------------------------- #

PDNORM_RE = re.compile(r"(?:^|\.)norm\.(\d+)\.")


def layer_order(model, depth):
    """Layer group keys in parameter-definition order, which tracks depth."""
    keys, seen = [], set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        k = group_key(name, depth)
        if k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


def group_key(name, depth):
    parts = name.split(".")
    if len(parts) > 1:
        parts = parts[:-1]          # drop the trailing .weight / .bias
    return ".".join(parts[:depth])


def pdnorm_param_domains(model):
    """{parameter name -> domain name} for the per-domain PDNorm branches.

    Replaces matching on the name.  PDNorm builds self.norm as a ModuleList
    indexed by domain (ptv3_backbone_domain.py:266), so the parameters read
    "<module>.norm.<domain index>.<weight|bias>" -- but so do plenty of
    parameters that have nothing to do with PDNorm, and a regex on that shape
    cannot tell them apart.  It counted 182 parameters at index 0 against 150
    at each of 1, 2 and 3: 32 always-active parameters were being folded into
    the pdnorm[Outdoor] row on every pass, in both the indoor and the outdoor
    gradient, which is precisely the row the forced arms are read from.

    Walking named_modules() for actual PDNorm instances and reading each one's
    own .domains tuple attributes them by identity instead, and picks up the
    domain names the module was really constructed with rather than assuming
    the global PDNORM_DOMAINS order.
    """
    cached = getattr(model, "_pdnorm_param_domains", None)
    if cached is not None:
        return cached
    out = {}
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, PDNorm) or not getattr(mod, "decouple", False):
            continue
        for i, sub in enumerate(mod.norm):
            if i >= len(mod.domains):
                continue
            for pn, _ in sub.named_parameters():
                out["%s.norm.%d.%s" % (mod_name, i, pn)] = mod.domains[i]
    model._pdnorm_param_domains = out
    return out


def grad_groups(model, depth, pdnorm_rows):
    """Per layer group, the gradient of each parameter that HAS one, by name.

    Returns {group: {param_name: flat grad}} rather than one concatenated
    vector per group, because which parameters carry a gradient is not the same
    on both sides of the probe.  PDNorm holds one norm branch per domain and a
    pass touches exactly one of them, so under `native` routing -- indoor
    through the Indoor branch, outdoor through the Outdoor branch -- a group
    that spans a block's shared weights AND its per-domain norms comes out a
    different length in the two passes.  Concatenating first and comparing
    after made that a size mismatch inside torch.dot; keeping the names lets
    conflict_probe() line the two sides up on the parameters they share.

    A forced arm never sees this: both passes drive the same branch, so both
    sides have identical parameter sets.  That is why it took the control arm
    to surface it.
    """
    buckets = OrderedDict()
    pdmap = pdnorm_param_domains(model) if pdnorm_rows else {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().reshape(-1)
        buckets.setdefault(group_key(name, depth), OrderedDict())[name] = g
        if pdnorm_rows:
            dom = pdmap.get(name)
            if dom is not None:
                buckets.setdefault("pdnorm[%s]" % dom, OrderedDict())[name] = g
    return buckets


def backward_grads(model, sample, text_features, args, scaler):
    """Zero grads, run one backward, hand back the per-group gradient vectors.

    Returns None if anything came back non-finite (an amp underflow), so the
    probe is skipped rather than recorded as a bogus cosine.
    """
    model.zero_grad(set_to_none=True)
    with autocast(enabled=args.amp):
        loss, _, _ = forward_loss(model, sample, text_features, args)
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()

    groups = grad_groups(model, args.layer_depth, args.pdnorm_rows)
    for params in groups.values():
        for v in params.values():
            if not torch.isfinite(v).all():
                model.zero_grad(set_to_none=True)
                return None
    # Off the card: two full gradient copies would otherwise sit next to the
    # activations. Cosines are computed on the CPU in float64.
    out = OrderedDict((k, OrderedDict((n, v.to("cpu", copy=True))
                                      for n, v in params.items()))
                      for k, params in groups.items())
    model.zero_grad(set_to_none=True)
    return out


def conflict_probe(model, probe_samples, text_features, args, scaler):
    """Per-layer cosine between the indoor and the outdoor gradient.

    The probe runs in eval() so BatchNorm running statistics are not moved by a
    measurement, and so the two passes see identical module behaviour.  Dropout
    is off for the same reason.
    """
    was_training = model.training
    model.eval()
    try:
        gi = backward_grads(model, probe_samples["indoor"], text_features, args, scaler)
        go = backward_grads(model, probe_samples["outdoor"], text_features, args, scaler)
    except torch.cuda.OutOfMemoryError:
        # The probe holds TWO full gradient copies of a 49M-parameter model plus
        # a scene's activations, so it peaks higher than a training step and is
        # the first thing to run out of memory on a smaller card.  A missing
        # probe costs one point on the trace; a raised OutOfMemoryError costs
        # the whole run, and on 24 GB that is what happened at step 0.
        log("  probe skipped at this step: out of memory")
        gi = go = None
    finally:
        model.train(was_training)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    if gi is None or go is None:
        return None

    def total_norm(params):
        if not params:
            return None
        return float(torch.cat(list(params.values())).norm())

    row = {}
    for key in set(gi) | set(go):
        a = gi.get(key) or OrderedDict()
        b = go.get(key) or OrderedDict()
        # The cosine is taken over the parameters BOTH passes put a gradient
        # into.  A parameter only one domain reaches -- a PDNorm branch under
        # native routing -- carries no information about whether the two
        # domains disagree, and including it as a zero on one side would only
        # dilute the cosine by inflating one norm.  The counts below say how
        # much of the group that was.
        shared = [n for n in a if n in b]
        row[key] = dict(
            cos=None,
            norm_indoor=total_norm(a),
            norm_outdoor=total_norm(b),
            n_shared=len(shared),
            n_indoor_only=len(a) - len(shared),
            n_outdoor_only=len(b) - len(shared),
        )
        if not shared:
            # One domain never touches this group -- under `native` this is the
            # expected state of every PDNorm branch.  Not a conflict, and not
            # an agreement: recorded as "not co-active".
            continue
        va = torch.cat([a[n] for n in shared])
        vb = torch.cat([b[n] for n in shared])
        na, nb = float(va.norm()), float(vb.norm())
        if na > 0.0 and nb > 0.0:
            row[key]["cos"] = float(
                torch.dot(va.double(), vb.double()) / (na * nb))
    return row


# --------------------------------------------------------------------------- #
# Evaluation                                                                   #
# --------------------------------------------------------------------------- #


@torch.no_grad()
def prompted_miou(model, dataset, device, args):
    """Mean IoU of the predicted mask against its own GT instance.

    One prompt group per ground-truth instance (centroid plus
    num_object_points-1 points on the same instance, the --use_centroid eval
    protocol), mask taken at sigmoid > mask_threshold.  This is NOT the
    segment-everything mIoU that mIOUS.ipynb reports -- that one has to find the
    instances as well as segment them, and scores far lower.  The two are not
    comparable; only before-vs-after within this script is.
    """
    model.eval()
    per_scene, all_ious = [], []
    for i in range(len(dataset)):
        sample = one_sample(dataset, i, device)
        if sample["point"].shape[0] == 0:
            per_scene.append(dict(name=dataset.get_data_name(i), miou=None, n=0))
            continue

        with autocast(enabled=args.amp):
            sample = model.run_input_encoder(sample)
            point = model.run_backbone(sample)

        gt = sample["masks"][0]
        prompts = sample["point"]
        n_obj = prompts.shape[0]
        ious = []
        for s in range(0, n_obj, args.eval_chunk):
            e = min(s + args.eval_chunk, n_obj)
            chunk = dict(sample)
            chunk["point"] = prompts[s:e]
            chunk["point_offset"] = [e - s]
            with autocast(enabled=args.amp):
                seg_logits, _, _, _, _, _, _ = model.run_mask_decoder(point, chunk)
            pred = (seg_logits[0].float().sigmoid() > args.mask_threshold)
            tgt = gt[s:e].bool()
            inter = (pred & tgt).sum(dim=1).float()
            union = (pred | tgt).sum(dim=1).float()
            ious.append((inter / union.clamp(min=1.0)).cpu())
        ious = torch.cat(ious).numpy() if ious else np.zeros(0)
        all_ious.append(ious)
        per_scene.append(dict(name=dataset.get_data_name(i),
                              miou=float(ious.mean()) if len(ious) else None,
                              n=int(len(ious))))
        del point
        torch.cuda.empty_cache()

    flat = np.concatenate(all_ious) if all_ious else np.zeros(0)
    return dict(miou=float(flat.mean()) if len(flat) else None,
                n_instances=int(len(flat)),
                per_scene=per_scene)


# --------------------------------------------------------------------------- #
# Training                                                                     #
# --------------------------------------------------------------------------- #


def any_rank(flag):
    """True on every rank if `flag` is true on any rank.

    DDP steps in lockstep: one rank skipping a backward the others run is a
    hang, not an error, and it surfaces 20 minutes later as an nccl timeout
    with no clue which rank dropped out.  Every reason to skip a step -- an
    empty prompt set, an OOM -- is agreed across ranks through here first.
    """
    if WORLD == 1:
        return bool(flag)
    t = torch.tensor([1.0 if flag else 0.0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


def mean_rank(value):
    """Mean of a scalar across ranks, for logging."""
    if WORLD == 1:
        return float(value)
    t = torch.tensor([float(value)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item() / WORLD)


def allreduce_grads(model):
    """Average every gradient across ranks, in place.

    Parameters with no gradient on ANY rank are left alone, so the optimizer
    skips them exactly as it does single-GPU.  A parameter populated on some
    ranks but not others would be a bug -- all ranks run the same domain in a
    step, so they drive the same PDNorm branch -- but it is checked rather than
    assumed, because the failure mode is a silently wrong gradient scale
    (summing N ranks and dividing by N when only some contributed) rather than
    a crash.
    """
    if WORLD == 1:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    have = torch.tensor([1.0 if p.grad is not None else 0.0 for p in params],
                        device="cuda")
    counts = have.clone()
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    partial = ((counts > 0) & (counts < WORLD)).nonzero().flatten()
    if partial.numel():
        # Fill in the zeros so the all-reduce below is at least well defined,
        # and say so -- this means the ranks disagreed about which branch ran.
        for i in partial.tolist():
            if params[i].grad is None:
                params[i].grad = torch.zeros_like(params[i])
        log("  WARNING: %d parameter(s) had a gradient on some ranks but not "
            "all -- the ranks took different code paths this step" % partial.numel())

    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= WORLD
    for g, merged in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
        g.copy_(merged)


def save_checkpoint(core, optimizer, scheduler, step, args, path):
    if not is_main():
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"model": core.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "tag": args.tag,
                "force_domain": args.force_domain}, tmp)
    os.replace(tmp, path)


def train(args):
    device = torch.device("cuda:%d" % LOCAL_RANK if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        log("WARNING: no GPU visible -- this will be unusably slow.")
    # Same seed on every rank, so every rank builds the same random weights and
    # DDP's broadcast at construction is a no-op rather than a silent fixup.
    set_seed(args.seed)

    train_sets, val_sets, label_dict = build_datasets(args)
    for k, d in train_sets.items():
        log("train/%-8s %d samples" % (k, len(d)))
    for k, d in val_sets.items():
        log("val/%-8s   %d samples  (fixed evaluation set)" % (k, len(d)))

    model = build_model(args, device)
    core = unwrap(model)
    # Data augmentation draws from numpy/random, which must differ per rank or
    # all WORLD samples in a step get the same jitter, rotation and dropout.
    # The model is already built, so this cannot move the initial weights.
    if WORLD > 1:
        set_seed(args.seed + 1000 * RANK)

    if args.no_text_loss:
        log("text loss disabled: CLIP is not loaded")
        zero = torch.zeros((), device=device)
        core.text_loss = lambda *a, **k: zero
        text_features = {c: None for c in label_dict}
    else:
        text_features = clip_text_features(label_dict, device, args.amp)

    # Evaluation and the conflict probe both run on rank 0 only, against the
    # unwrapped module.  Neither is data-parallel work: the probe measures the
    # cosine between one indoor and one outdoor gradient and has to stay
    # comparable across runs and world sizes, and prompted_miou() is a fixed
    # scan list that would need its own collective to shard.  The other ranks
    # wait at the barrier.
    def evaluate(when):
        log("\nmIoU %s training" % when)
        out = {}
        if is_main():
            out = {k: prompted_miou(core, v, device, args) for k, v in val_sets.items()}
            for k, v in out.items():
                log("  %-8s %s over %d instances" % (k, fmt(v["miou"]), v["n_instances"]))
        barrier()
        return out

    miou_before = evaluate("before")

    # Fixed probe pair: augmentation-free, so movement in the heatmap is
    # movement in the weights and nothing else.
    def first_usable(ds):
        """The first val item that yields prompts -- see one_sample()."""
        for i in range(len(ds)):
            s_ = one_sample(ds, i, device)
            if s_ is not None and s_["point"].shape[0] > 0:
                if i:
                    log("  probe sample: val item %d (items 0..%d yield no prompts)"
                        % (i, i - 1))
                return cap_prompts(s_, args.num_prompt_points)
        raise SystemExit("no val item produced prompts -- the probe has nothing "
                         "to measure against")

    probe_samples = None
    if is_main():
        probe_samples = {k: first_usable(v) for k, v in val_sets.items()}

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    # main.py:1085 uses pct_start=0.0 -- no warmup at all -- which is safe when
    # resuming from SNAP_C but not from random weights at batch WORLD: the
    # first steps land on an untrained mask decoder and a OneCycle peak applied
    # cold has put this model into a loss plateau.  --warmup-pct is the only
    # schedule departure from main.py and it is recorded in the result JSON.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, pct_start=args.warmup_pct,
        total_steps=max(args.steps, 1),
        anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0)
    scaler = GradScaler() if args.amp else None

    start_step = 0
    if args.auto_resume and args.save_ckpt and os.path.exists(args.save_ckpt):
        ck = torch.load(args.save_ckpt, map_location="cpu")
        if "optimizer" in ck:
            core.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            start_step = int(ck.get("step", 0))
            log("auto-resumed %s at step %d" % (args.save_ckpt, start_step))

    rows, probe_steps = [], []
    loss_hist = {"indoor": [], "outdoor": []}
    order = ["indoor", "outdoor"]
    counters = {"indoor": 0, "outdoor": 0}
    skipped = {"empty": 0, "oom": 0}
    outdoor_ds = train_sets["outdoor"]
    rotates = hasattr(outdoor_ds, "next_sequence")
    drawn = 0
    schedule = [(0, outdoor_ds.active_sequence)] if rotates else []
    t0 = time.perf_counter()

    log("\n%d optimizer steps, %d rank(s) x 1 sample = effective batch %d, "
        "lr %g (warmup %.0f%%)%s"
        % (args.steps, WORLD, WORLD, args.lr, 100 * args.warmup_pct,
           "" if args.resume else ", FROM SCRATCH"))

    model.train()
    for step in range(start_step, args.steps):
        if step % args.conflict_every == 0:
            row = None
            if is_main():
                row = conflict_probe(core, probe_samples, text_features, args, scaler)
            barrier()
            if row is not None:
                rows.append(row)
                probe_steps.append(step)
                log("  [probe @ step %d] %s" % (step, summarise_row(row)))

        which = order[step % len(order)]
        ds = train_sets[which]

        if which == "outdoor" and rotates:
            period = args.sequence_every if args.sequence_every > 0 else len(ds)
            if drawn >= period:
                previous, active = ds.next_sequence()
                drawn = 0
                schedule.append((step, active))
                log("  step %d: outdoor drive %s -> %s (%d frames)"
                    % (step, previous, active, len(ds)))
            idx = (drawn * WORLD + RANK) % len(ds)
            drawn += 1
        else:
            # Each rank takes a different sample of the SAME domain.  Both ranks
            # on the same domain is what keeps the experiment intact: the step
            # is still "one domain's gradient", just averaged over WORLD scenes
            # instead of one.  Splitting domains across ranks would have DDP
            # average indoor with outdoor inside every step and there would be
            # no alternation left to measure conflict between.
            idx = (counters[which] * WORLD + RANK) % len(ds)
        counters[which] += 1

        sample = one_sample(ds, idx, device)
        if any_rank(sample is None or sample["point"].shape[0] == 0):
            skipped["empty"] += 1
            if skipped["empty"] <= 5 or skipped["empty"] % 100 == 0:
                log("  step %d: %s produced no prompts on some rank, skipped "
                    "(%d so far)" % (step, which, skipped["empty"]))
            del sample
            continue

        model.zero_grad(set_to_none=True)
        oom = False
        oom_msg = ""
        try:
            with autocast(enabled=args.amp):
                loss, loss_dict, seg_logits = forward_loss(
                    model, sample, text_features, args)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_value = float(loss.detach())
        except torch.cuda.OutOfMemoryError as exc:
            oom = True
            loss_value = float("nan")
            # Keep the real CUDA string.  A bare `except` here discarded
            # "tried to allocate X; Y free; Z reserved" 13,832 times on Oct 29
            # and is why that failure could not be diagnosed from its log.
            oom_msg = str(exc).split("\n")[0][:300]
        # THE SAME FIX AS experiments/_lib/train_semantickitti_scratch.py (see CLAUDE.md
        # 4e).  `loss` and `loss_dict` are function-scope locals that outlive
        # the iteration unless cleared.  On a successful step that is merely
        # wasteful; on an OOM it is fatal, because a forward that RAISES never
        # rebinds them, so the previous step's autograd graph stays pinned,
        # leaving less memory for the next forward, which also OOMs and also
        # fails to rebind -- a state that cannot be left.  That is exactly how
        # the Oct 29 SemanticKITTI run went from fine-at-295 to 14,704
        # consecutive OOMs.  empty_cache() cannot help: the memory is
        # referenced, not cached.  Clearing them costs nothing on a good step.
        # ALL THREE, not just the first two.  forward_loss() returns
        # (loss, loss_dict, seg_logits) and the third was bound to `_` here --
        # a real local like any other, holding the segmentation logits AND the
        # autograd graph of the entire forward.  Clearing only loss/loss_dict
        # left that graph pinned, which measured as 42.95 GiB still ALLOCATED
        # immediately after zero_grad + del sample + empty_cache, climbing to
        # 46.16 GiB, and dropped 989 of the first 1400 steps of job 11582208.
        # An underscore is not a discard; it is a name.
        loss = loss_dict = seg_logits = None
        # An OOM on one rank leaves its gradients half-reduced, so the step is
        # dropped on every rank rather than applied from a partial all-reduce.
        if any_rank(oom):
            skipped["oom"] += 1
            model.zero_grad(set_to_none=True)
            del sample
            torch.cuda.empty_cache()
            # Measured AFTER the clear, so `allocated` is what is still
            # REFERENCED by live tensors -- the decisive diagnostic:
            #   allocated high / climbing -> something of ours still holds it
            #   allocated low but free low -> another process owns the card
            if torch.cuda.is_available():
                log("  step %d: OOM on some rank, step dropped "
                    "(alloc %.2f GiB, resv %.2f GiB, free %.2f GiB) %s"
                    % (step,
                       torch.cuda.memory_allocated() / 2 ** 30,
                       torch.cuda.memory_reserved() / 2 ** 30,
                       torch.cuda.mem_get_info()[0] / 2 ** 30,
                       oom_msg))
            else:
                log("  step %d: OOM on some rank, step dropped %s"
                    % (step, oom_msg))
            continue

        allreduce_grads(model)

        if args.clip_grad > 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

        if scaler is not None:
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scale_before <= scaler.get_scale():
                scheduler.step()
        else:
            optimizer.step()
            scheduler.step()

        mean_loss = mean_rank(loss_value)
        loss_hist[which].append((step, mean_loss))
        if step % args.log_every == 0:
            # `alloc` here is memory still REFERENCED after the step, so a
            # retained-graph leak shows up as a rising floor on every log line
            # instead of only in an OOM message 500 steps later.
            log("step %5d/%d  %-8s  loss %.4f  lr %.2e  (%.1fs)%s"
                % (step, args.steps, which, mean_loss,
                   scheduler.get_last_lr()[0], time.perf_counter() - t0,
                   ("  alloc %.1f GiB" % (torch.cuda.memory_allocated() / 2 ** 30))
                   if torch.cuda.is_available() else ""))
        if args.save_ckpt and args.save_every > 0 and step > start_step \
                and step % args.save_every == 0:
            save_checkpoint(core, optimizer, scheduler, step, args, args.save_ckpt)
            log("  checkpoint @ step %d -> %s" % (step, args.save_ckpt))
            # The probe trace is what the run is for; write it out with every
            # checkpoint so a job that dies at hour 5 still leaves a usable
            # record instead of only the weights.
            if is_main():
                partial = os.path.join(args.plot_dir,
                                       "branch_conflict_%s_partial.json" % args.tag)
                os.makedirs(args.plot_dir, exist_ok=True)
                with open(partial, "w") as f:
                    json.dump(dict(tag=args.tag, step=step, probe_steps=probe_steps,
                                   conflict=rows, loss=loss_hist), f, default=str)
        del sample

    row = None
    if is_main():
        row = conflict_probe(core, probe_samples, text_features, args, scaler)
    barrier()
    if row is not None:
        rows.append(row)
        probe_steps.append(args.steps)

    miou_after = evaluate("after")

    if args.save_ckpt:
        save_checkpoint(core, optimizer, scheduler, args.steps, args, args.save_ckpt)
        log("checkpoint -> %s" % args.save_ckpt)

    if not is_main():
        barrier()
        return None

    layers = layer_order(core, args.layer_depth)
    if args.pdnorm_rows:
        layers += ["pdnorm[%s]" % d for d in PDNORM_DOMAINS]
    layers = [l for l in layers if any(l in r for r in rows)]

    result = dict(
        tag=args.tag,
        force_domain=args.force_domain,
        steps=args.steps,
        world_size=WORLD,
        from_scratch=not bool(args.resume),
        elapsed_s=round(time.perf_counter() - t0, 1),
        config={k: v for k, v in sorted(vars(args).items())
                if k not in ("summarize",)},
        transform_source=dict(indoor="conf_input/%s.py" % INDOOR_CONFIG,
                              outdoor="conf_input/%s.py" % OUTDOOR_CONFIG),
        # The EFFECTIVE geometry, not the CLI defaults.  config["indoor_grid"]
        # is what was asked for; under --geom-to-forced what actually reached
        # GridSample is this.
        geometry=dict(zip(("grids", "coord_scales"), geometry_for(args)),
                      mode=geometry_mode(args)),
        transform_patches=transform_patches(args),
        skipped=skipped,
        layers=layers,
        probe_steps=probe_steps,
        conflict=rows,
        loss=loss_hist,
        sequence_schedule=schedule,
        sequence_sizes=(dict(outdoor_ds.sequence_sizes) if rotates else {}),
        unlabelled_sequences=(list(outdoor_ds.unlabelled_sequences)
                              if rotates else []),
        miou_before=miou_before,
        miou_after=miou_after,
    )
    os.makedirs(args.plot_dir, exist_ok=True)
    out = os.path.join(args.plot_dir, "branch_conflict_%s.json" % args.tag)
    with open(out, "w") as f:
        json.dump(result, f, indent=2, default=str)
    log("results -> %s" % out)
    if skipped["empty"] or skipped["oom"]:
        log("skipped steps: %d empty-prompt, %d OOM" % (skipped["empty"], skipped["oom"]))

    plot_run(result, args.plot_dir)
    barrier()
    return result


def fmt(x):
    return "n/a" if x is None else "%.4f" % x


def summarise_row(row):
    cos = [v["cos"] for v in row.values() if v["cos"] is not None]
    if not cos:
        return "no co-active layers"
    cos = np.array(cos)
    return ("mean cos %+.3f, %d/%d layers conflicting"
            % (cos.mean(), int((cos < 0).sum()), len(cos)))


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
# Palette: the data-viz reference instance.  Diverging blue<->red with a neutral
# gray midpoint for the signed cosine; categorical slots 1 and 2 (the validated
# adjacent pair) wherever two series share an axis.

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8a84"
GRID = "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834"]
MID = "#f0efec"
# Diverging arms: blue steps are the documented sequential ramp; the red arm is
# stepped to mirror their lightness.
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


def nanmean_rows(m):
    """Row means ignoring NaN; an all-NaN row (never co-active) stays NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m, axis=1)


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


def plot_run(result, plot_dir):
    plt = _mpl()
    tag = result["tag"]
    layers = result["layers"]
    m = conflict_matrix(result)
    if m.size == 0:
        print("no conflict data to plot")
        return

    # --- heatmap: layer x step, signed cosine -----------------------------
    h = max(3.2, 0.19 * len(layers) + 1.6)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.38 * m.shape[1] + 4.2), h))
    cmap = diverging_cmap()
    cmap.set_bad(MID)
    im = ax.imshow(np.ma.masked_invalid(m), aspect="auto", cmap=cmap,
                   vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers, fontsize=7)
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels(result["probe_steps"], fontsize=7)
    ax.set_xlabel("training step")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Gradient conflict between ScanNet and KITTI-360, by layer\n"
                 "branch forced to %s  ·  cosine of the two gradients  ·  "
                 "red = opposing, blue = agreeing" % result["force_domain"],
                 loc="left", fontsize=10, color=INK, pad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("cos(g_indoor, g_outdoor)", color=INK_2, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7)
    fig.text(0.012, 0.012,
             "flat grey = layer not co-active (only one domain produced a gradient)",
             fontsize=7, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p = os.path.join(plot_dir, "branch_conflict_heatmap_%s.png" % tag)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)

    # --- ranked bars: mean cosine per layer -------------------------------
    mean = nanmean_rows(m)
    keep = ~np.isnan(mean)
    names = [l for l, k in zip(layers, keep) if k]
    vals = mean[keep]
    # barh puts index 0 at the bottom, so sort descending to read
    # most-conflicted-first from the top down.
    o = np.argsort(vals)[::-1]
    names = [names[i] for i in o]
    vals = vals[o]
    fig, ax = plt.subplots(figsize=(7.4, max(3.0, 0.21 * len(names) + 1.4)))
    colors = [RED_ARM[4] if v < 0 else BLUE_ARM[4] for v in vals]
    ax.barh(range(len(vals)), vals, color=colors, height=0.62)
    ax.axvline(0, color=INK_MUTED, lw=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("mean cos(g_indoor, g_outdoor) over the run")
    ax.set_xlim(-1, 1)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for i, v in enumerate(vals):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, "%+.2f" % v,
                va="center", ha="left" if v >= 0 else "right",
                fontsize=6.5, color=INK_2)
    ax.set_title("Most-conflicted layers first  ·  branch forced to %s"
                 % result["force_domain"], loc="left", fontsize=10, color=INK, pad=8)
    fig.tight_layout()
    p = os.path.join(plot_dir, "branch_conflict_layers_%s.png" % tag)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)

    # --- training loss, one line per domain -------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for (name, pts), c in zip(result["loss"].items(), SERIES):
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=c, lw=2, label=name)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(4, 0),
                    textcoords="offset points", color=c, fontsize=8, va="center")
    # Mark where the outdoor rotation handed over to the next drive, so a jump
    # in the orange line can be read against the drive it came from.  With only
    # a few labelled frames per drive the handovers come every few steps, so
    # every one gets a guide line but a name is only printed where there is
    # room for it.
    schedule = result.get("sequence_schedule", [])
    if schedule:
        span = max(1, result.get("steps", schedule[-1][0]) or 1)
        last_named = -span
        for k, (step, seq) in enumerate(schedule):
            if k:
                ax.axvline(step, color=GRID, lw=1, zorder=0)
            if step - last_named >= 0.12 * span:
                short = seq.replace("2013_05_28_", "").replace("_sync", "")
                ax.annotate(short, (step, 1.0), xycoords=("data", "axes fraction"),
                            xytext=(3, -9), textcoords="offset points",
                            fontsize=6.5, color=INK_MUTED)
                last_named = step
        drives = len({seq for _, seq in schedule})
        fig.text(0.012, 0.012,
                 "vertical guides: outdoor drive handover  ·  %d handover(s) "
                 "across %d drive(s)" % (len(schedule) - 1, drives),
                 fontsize=7, color=INK_MUTED)

    ax.set_xlabel("training step")
    ax.set_ylabel("total loss")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Training loss by domain  ·  branch forced to %s"
                 % result["force_domain"], loc="left", fontsize=10, color=INK, pad=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1) if schedule else None)
    p = os.path.join(plot_dir, "branch_conflict_loss_%s.png" % tag)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)


def summarize(plot_dir):
    plt = _mpl()
    paths = sorted(glob.glob(os.path.join(plot_dir, "branch_conflict_*.json")))
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        print("no branch_conflict_*.json under %s" % plot_dir)
        return

    # --- mIoU: before vs after, one group per run x eval domain -----------
    labels, before, after = [], [], []
    for r in runs:
        for dom in ("indoor", "outdoor"):
            b = r["miou_before"].get(dom, {}).get("miou")
            a = r["miou_after"].get(dom, {}).get("miou")
            if b is None and a is None:
                continue
            labels.append("%s\n%s eval" % (r["force_domain"], dom))
            before.append(np.nan if b is None else b)
            after.append(np.nan if a is None else a)

    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(6.0, 1.5 * len(labels) + 1.5), 3.8))
    ax.bar(x - w / 2 - 0.01, before, w, color=SERIES[0], label="before")
    ax.bar(x + w / 2 + 0.01, after, w, color=SERIES[1], label="after")
    for xi, (b, a) in enumerate(zip(before, after)):
        if not np.isnan(b):
            ax.text(xi - w / 2 - 0.01, b, "%.3f" % b, ha="center", va="bottom",
                    fontsize=7, color=INK_2)
        if not np.isnan(a):
            ax.text(xi + w / 2 + 0.01, a, "%.3f" % a, ha="center", va="bottom",
                    fontsize=7, color=INK_2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("prompted mask mIoU")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Prompted mIoU on the held-out scene, by forced branch",
                 loc="left", fontsize=10, color=INK, pad=8)
    fig.tight_layout()
    p = os.path.join(plot_dir, "branch_conflict_miou.png")
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)

    # --- mean conflict per layer, runs side by side -----------------------
    all_layers = []
    for r in runs:
        for l in r["layers"]:
            if l not in all_layers:
                all_layers.append(l)
    cols = []
    for r in runs:
        m = conflict_matrix(r)
        mean = nanmean_rows(m) if m.size else np.zeros(0)
        lut = dict(zip(r["layers"], mean))
        cols.append([lut.get(l, np.nan) for l in all_layers])
    M = np.array(cols).T

    fig, ax = plt.subplots(figsize=(max(5.0, 1.9 * len(runs) + 3.2),
                                    max(3.2, 0.19 * len(all_layers) + 1.6)))
    cmap = diverging_cmap()
    cmap.set_bad(MID)
    im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap,
                   vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(all_layers)))
    ax.set_yticklabels(all_layers, fontsize=7)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([r["force_domain"] for r in runs], fontsize=8)
    ax.set_xlabel("forced branch")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Mean gradient conflict per layer, forced branches side by side",
                 loc="left", fontsize=10, color=INK, pad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean cos(g_indoor, g_outdoor)", color=INK_2, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7)
    fig.tight_layout()
    p = os.path.join(plot_dir, "branch_conflict_compare.png")
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("  -> %s" % p)


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def get_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--force-domain", default="Indoor",
                   choices=["Indoor", "Outdoor", "Aerial", "Part", "native"],
                   help="PDNorm branch every sample is routed through. "
                        "'native' gives each dataset its own branch (the control).")
    p.add_argument("--tag", default=None, help="name for this run's outputs")
    p.add_argument("--summarize", action="store_true",
                   help="draw the cross-run figures from existing JSON and exit")

    p.add_argument("--resume", default=os.path.join(REPO, "checkpoints", "SNAP_C.pth"),
                   help="checkpoint to start from; --scratch clears it")
    p.add_argument("--scratch", action="store_true", default=False,
                   help="train from random initialisation -- no pretrained "
                        "weights of any kind. Also raises the default lr from "
                        "the fine-tuning 1e-5 to main.py's 1e-4 and turns on a "
                        "short warmup, unless --lr/--warmup-pct say otherwise.")
    p.add_argument("--auto-resume", action="store_true", default=False,
                   help="if --save-ckpt already exists, continue from the step "
                        "it stopped at (for requeued jobs)")
    p.add_argument("--save-every", type=int, default=1000,
                   help="write the checkpoint and a partial result JSON every N "
                        "steps; 0 writes only at the end")
    p.add_argument("--save-ckpt", default=None,
                   help="exact path for the trained weights. Prefer --ckpt-dir: "
                        "a path pinned here does NOT follow --tag, so a run "
                        "whose tag is overridden writes over another run's "
                        "checkpoint, and --auto-resume then silently continues "
                        "from it. 'none' skips saving")
    p.add_argument("--ckpt-dir", default=None,
                   help="directory for the checkpoint; the file is named after "
                        "--tag, so overriding the tag can never collide "
                        "(default /scratch/$USER/snap_branch_conflict)")

    p.add_argument("--steps", type=int, default=200,
                   help="optimizer steps; domains alternate, so half each")
    p.add_argument("--lr", type=float, default=None,
                   help="default 1e-5 when fine-tuning, 1e-4 (main.py:69) "
                        "with --scratch")
    p.add_argument("--warmup-pct", type=float, default=None,
                   help="OneCycleLR pct_start. main.py uses 0.0; the default "
                        "here is 0.0 when fine-tuning and 0.03 with --scratch")
    p.add_argument("--clip-grad", type=float, default=0.0,
                   help="max gradient norm, 0 disables. main.py does not clip")
    p.add_argument("--weight-decay", type=float, default=0.005)
    # OFF by default, because ON does not work here at all. Under autocast the
    # backbone's sparse convolutions take spconv's implicit_gemm path, whose
    # algorithm tuner fails outright:
    #   ConvTunerSimple_tune_and_cache.cc(103) !all_profile_res.empty() assert
    #   faild. can't find suitable algorithm for 0
    # Measured on an A6000 (48 GB) and an A5000 (24 GB), on the default
    # data_examples configuration and on the full splits alike -- every amp=True
    # run dies in prompted_miou() before the first training step, and the same
    # runs complete with amp off. It is not memory: the 48 GB card fails too.
    # Left as an opt-in so it can be retried if spconv or torch is upgraded.
    p.add_argument("--amp", action="store_true", default=False,
                   help="enable fp16 autocast (currently broken: spconv's "
                        "implicit_gemm tuner asserts in the backbone)")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-prompt-points", type=int, default=8,
                   help="max instances prompted per sample. The decoder holds a "
                        "M x N x D tensor, so 32 (the main.py default) OOMs a "
                        "24 GB card at 100k points.")
    p.add_argument("--num-object-points", type=int, default=5)
    p.add_argument("--iterative", action="store_true", default=False)
    p.add_argument("--clicks", type=int, default=3)
    p.add_argument("--use-aux-loss", action="store_true", default=True)
    p.add_argument("--no-aux-loss", dest="use_aux_loss", action="store_false")
    p.add_argument("--use-localized-loss", action="store_true", default=True)
    p.add_argument("--no-localized-loss", dest="use_localized_loss",
                   action="store_false")
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument("--no-text-loss", action="store_true", default=False,
                   help="skip CLIP and zero the text loss. Use on a node that\n"
                        "cannot download ViT-B/32; it also removes the one loss\n"
                        "term whose target space differs between the two datasets.")

    p.add_argument("--geom-to-forced", action="store_true", default=False,
                   help="voxelise BOTH domains on the forced branch's grid and "
                        "scale the mis-routed domain's coordinates by "
                        "grid_forced/grid_native, so points-per-voxel is "
                        "unchanged and only coordinate magnitude moves. "
                        "Requires --force-domain Indoor|Outdoor. See "
                        "geometry_for().")
    p.add_argument("--geom-coords-only", action="store_true", default=False,
                   help="scale the mis-routed domain's coordinates by "
                        "grid_forced/grid_native as --geom-to-forced does, but "
                        "leave each domain on its OWN grid, so the "
                        "voxelisation moves with the coordinates. The "
                        "complement of --geom-to-forced; pass at most one.")
    p.add_argument("--indoor-grid", type=float, default=0.02)
    p.add_argument("--outdoor-grid", type=float, default=0.05)
    p.add_argument("--point-max", type=int, default=102400)
    p.add_argument("--no-elastic", action="store_true", default=False,
                   help="drop ElasticDistortion from the indoor train pipeline. "
                        "It is by far the most expensive transform and buys "
                        "little across only four scenes.")
    p.add_argument("--keep-features", action="store_true", default=False,
                   help="do not zero color/normal (indoor) and strength "
                        "(outdoor); the released configs zero them")
    p.add_argument("--indoor-train", nargs="+", default=INDOOR_TRAIN)
    p.add_argument("--indoor-val", nargs="+", default=INDOOR_VAL)
    p.add_argument("--scannet-root", default=SCANNET_ROOT,
                   help="directory of preprocessed ScanNet scenes "
                        "(each holding coord/color/normal/instance/segment200.npy). "
                        "Default is the five scenes in data_examples; point it at "
                        "the output of tools/preprocess_scannet.py to use a split.")
    p.add_argument("--indoor-train-list", default=None,
                   help="file of ScanNet scene ids, one per line; overrides --indoor-train")
    p.add_argument("--indoor-val-list", default=None,
                   help="file of ScanNet scene ids; overrides --indoor-val")
    p.add_argument("--val-limit", type=int, default=0,
                   help="evaluate on at most N held-out items per domain (0 = all). "
                        "prompted_miou() runs over the whole val set twice, so an "
                        "official 312-scene split needs a cap to stay affordable.")
    p.add_argument("--outdoor-train-list", default=None,
                   help="KITTI-360 split file of velodyne .bin paths. Given one, the "
                        "outdoor stream is that flat frame list and the drive rotation "
                        "(--outdoor-sequences / --sequence-every) is not used.")
    p.add_argument("--outdoor-val-list", default=None,
                   help="KITTI-360 frame list for the held-out set. Use the "
                        "frozen subset experiments/_lib/make_val_subsets.py writes, not "
                        "the full val split")
    p.add_argument("--kitti360-root", default=KITTI360_ROOT)
    p.add_argument("--outdoor-sequences", nargs="+", default=None,
                   help="restrict the rotation to these drive folders "
                        "(default: every sequence under data_3d_raw that has "
                        "recovered labels). Outdoor training uses ONE drive at "
                        "a time, switching between them as training runs.")
    p.add_argument("--sequence-every", type=int, default=0,
                   help="outdoor samples to draw from one drive before moving "
                        "to the next. 0 (the default) uses the drive's frames "
                        "up once, then moves on -- which keeps short and long "
                        "drives on even footing.")
    p.add_argument("--outdoor-val", nargs="+", default=OUTDOOR_VAL,
                   help="held-out frames as <sequence>/<frame>. These are "
                        "excluded from the training rotation.")

    p.add_argument("--conflict-every", type=int, default=20)
    p.add_argument("--coord-scale-indoor", type=float, default=None,
                   help="multiply indoor coords by this immediately before "
                        "GridSample. Measured scales from "
                        "experiments/_lib/domain_diagonals.py; replaces "
                        "--geom-to-forced, and needs no --force-domain.")
    p.add_argument("--coord-scale-outdoor", type=float, default=None,
                   help="the same for the outdoor stream")
    p.add_argument("--scale-grid-with-coords", action="store_true",
                   default=False,
                   help="also multiply each domain's grid_size by its coord "
                        "scale, so coord/grid_size and therefore the "
                        "voxelisation are unchanged and only the absolute "
                        "coordinate magnitude moves")
    p.add_argument("--layer-depth", type=int, default=3,
                   help="how many dotted components of a parameter name make a "
                        "layer group; 2 -> 38 rows, 3 -> 53, 4 -> 85")
    p.add_argument("--pdnorm-rows", action="store_true", default=True,
                   help="add one aggregate row per PDNorm domain branch")
    p.add_argument("--no-pdnorm-rows", dest="pdnorm_rows", action="store_false")
    p.add_argument("--no-pdnorm", dest="use_pdnorm", action="store_false",
                   default=True,
                   help="build SNAP with plain BatchNorm1d/LayerNorm instead "
                        "of PDNorm, so the two domains share one set of norm "
                        "statistics and one affine. There is then no branch "
                        "to route, so this requires --force-domain native.")

    p.add_argument("--eval-chunk", type=int, default=8,
                   help="instances decoded at once during evaluation")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--plot-dir", default=os.path.join(REPO, "plots"))

    args = p.parse_args()
    if not args.use_pdnorm and args.force_domain != "native":
        raise SystemExit("--no-pdnorm removes the domain branches entirely, so "
                         "there is nothing for --force-domain %s to force; run "
                         "it with --force-domain native" % args.force_domain)
    if args.scratch:
        args.resume = None
    if args.lr is None:
        args.lr = 1e-4 if args.scratch else 1e-5
    if args.warmup_pct is None:
        args.warmup_pct = 0.03 if args.scratch else 0.0
    if args.tag is None:
        args.tag = ("native" if args.force_domain == "native"
                    else "forced_%s" % args.force_domain.lower())
        if not args.use_pdnorm:
            args.tag = "nopdnorm"
    if args.save_ckpt is None:
        args.save_ckpt = os.path.join(
            args.ckpt_dir or os.path.join("/scratch", os.environ.get("USER", "user"),
                                          "snap_branch_conflict"),
            "%s.pth" % args.tag)
    if args.save_ckpt == "none":
        args.save_ckpt = None
    return args


def main():
    args = get_args()
    if args.summarize:
        summarize(args.plot_dir)
        return
    ddp_setup()
    try:
        train(args)
    finally:
        if WORLD > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
