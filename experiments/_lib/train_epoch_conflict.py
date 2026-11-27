#!/usr/bin/env python
"""Epoch-averaged ScanNet/SemanticKITTI gradient conflict, semantic segmentation.

THE MEASUREMENT
---------------
One epoch is a full sweep over a FIXED set of N (indoor, outdoor) pairs -- pair
i is (ScanNet scene i, SemanticKITTI frame i), the same N pairs in the same
order every epoch.  For each pair, at the SAME weights theta:

    g1 = grad L(scannet_i,  theta_t)      -> optimizer step
    g2 = grad L(semkitti_i, theta_t+1)    -> optimizer step
    cos_i = <g1, g2> / (|g1| |g2|)        over the parameters BOTH touch

TWO optimizer steps per pair, one per sample, batch 1 throughout -- the same
dynamics as runs 04-16, so 10 epochs is 18,320 updates against their 15,000.
The epoch's number is the mean of its N cosines.

The cost of stepping between the two passes is that g2 is taken at theta_t+1
rather than theta_t, and the step between them was along g1, so to first order
eta * g1^T H2 g1 survives in the dot product -- a bias toward MORE apparent
conflict, which alternating the domain order does not cancel.  CLAUDE.md 4i
documents the same term for run 14-step.  It is second order in the learning
rate (1e-4) and that run's calibration could not resolve it against a per-pair
scatter of 0.11, but it is not zero.  Measuring both gradients at one theta
would remove it, at the price of one update per pair instead of two.

Zero extra passes: both gradients are needed for the update anyway, so the
measurement is free.  Runs 04-13 paid two extra probe passes every 50 steps on
top of training, and still only ever saw one fixed pair of clouds.

WHY THIS EXISTS
---------------
Runs 04-13 reported cos( grad L(scene0568_00), grad L(08_000058) ) -- ONE fixed
val pair re-read 301 times -- as -0.15..-0.27.  Run 14-step measured the real
training gradients and got ~0 (CLAUDE.md 4i); run 16 measured 32 val pairs and
got -0.016 +- 0.016.  Both say that number is a property of two clouds.  This
run settles it: every training pair, every epoch, nothing subsampled.

WHAT IS SCORED
--------------
Parameters that receive a gradient on BOTH passes.  Per-domain class tokens do
not: `class_tokens.Indoor` is touched only by the indoor pass and
`class_tokens.Outdoor` only by the outdoor one, so the two are disjoint and sit
outside the cosine -- 4,992 of 48.44M parameters, 0.01%.  Everything else is
scored: the backbone, input_encoder and the shared mask_head.  Contrast the
interactive model, where the prompt decoder carried 58% of the gradient weight
on the training gradients and 86% on the fixed-cloud probe.

Both passes run in train() mode, so all gradient-carrying modules are scored,
including the 22 cpe.0 spconv layers (32.2M params) that every eval-mode probe
in runs 04-13 silently dropped (CLAUDE.md 6).  Each pass carries its own
drop_path mask, which attenuates the cosine toward 0; that is a property of the
update directions actually applied and is documented, not corrected.

HEAD (--head, added 2026-11-23)
-------------------------------
`snap` (default, run 17): SNAPSemSeg -- per-domain class-token banks + shared
mask_head; the two banks are disjoint and excluded from the cosine.
`ptv3` (run 18): PTv3SemSeg -- Pointcept's PTv3 head verbatim, ONE
Linear(128, 39) over the ScanNet-20 U SemanticKITTI-19 union, shared by both
domains, so it IS scored and nothing is excluded.  evaluate() then also reports
the fraction of valid points predicted into the other domain's classes.

BATCH SIZE
----------
Batch 1 per pass, two passes per pair.  A larger per-pass batch is not
available: outdoor already peaks at 43.46 GiB of 47.4 on an a6000, and memory
does not track point count (outdoor has FEWER points than indoor and more than
twice the memory -- a 100 m sweep at grid 0.05 gives spconv a far larger sparse
volume than a room at 0.02).  Concatenating an indoor and an outdoor cloud into
one forward would also be wrong here: PDNorm.forward is norm(point.feat) over
an (N_points, C) tensor, so BatchNorm1d would compute ONE set of statistics
over both domains mixed.  Separate passes keep each domain's statistics to
itself.  Gradient accumulation is the lever if a larger effective batch is
wanted; it costs no memory and leaves the per-pair cosines untouched.

PDNorm is REFUSED, as in train_joint_step_conflict.py: its 79 norms are
per-domain, so they would drop out of the cosine and "whole model" would
silently mean a different parameter set than the plain-norm runs (CLAUDE.md 4g).

    python experiments/_lib/train_epoch_conflict.py --epochs 10 --out-dir <dir>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_branch_conflict as tbc
from semseg_data import (KEYS_INDOOR, KEYS_OUTDOOR, label_stats, one_sample,
                         semantic_only, semseg_transforms)
from train_semantickitti_scratch import SemanticKITTIFrames, read_frame_list
from src.snap_semseg import SNAPSemSeg
from src.ptv3_semseg import PTv3SemSeg
from geometry_norm import insert_geometry_norm

SPLITS = "/scratch/gupta.divyam/SNAP/splits"
SCANNET_ROOT = "/scratch/gupta.divyam/scannet_pointcept/scannet"
SEMKITTI_ROOT = "/scratch/gupta.divyam/SemanticKITTI"
log = tbc.log


# --------------------------------------------------------------------------- #
# gradients                                                                    #
# --------------------------------------------------------------------------- #

def snapshot(model, to_cpu=False):
    """{param name: flat fp32 clone of its grad}, for the params that have one.

    fp32, not fp64: this is held live across the SECOND backward, and outdoor
    already peaks at ~43.5 GiB of 47.4.  48.44M params = 194 MiB here, 387 MiB
    in fp64.  The dot products are still accumulated in float64 below, per
    module, where the tensors are small.
    """
    out = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().reshape(-1)
        out[n] = g.to("cpu", copy=True) if to_cpu else g.clone()
    return out


def pair_stats(model, g1):
    """Per-module and whole-model cosine between `g1` and the live p.grad (g2).

    Builds no second flat copy: each parameter is reduced to three scalars.
    Returns (per_module, whole, only_in_g1, only_in_g2).
    """
    acc, dot, na2, nb2 = {}, 0.0, 0.0, 0.0
    only1, only2 = [], []
    for n, p in model.named_parameters():
        in1, in2 = n in g1, p.grad is not None
        if in1 and not in2:
            only1.append(n)
            continue
        if in2 and not in1:
            only2.append(n)
            continue
        if not in1:
            continue
        b = p.grad.detach().reshape(-1).double()
        a = g1[n].to(b.device, non_blocking=True).double()
        d = float(torch.dot(a, b))
        x = float(torch.dot(a, a))
        y = float(torch.dot(b, b))
        s = acc.setdefault(n.rsplit(".", 1)[0], [0.0, 0.0, 0.0])
        s[0] += d
        s[1] += x
        s[2] += y
        dot += d
        na2 += x
        nb2 += y
    per = {m: (v[0] / math.sqrt(v[1] * v[2]) if v[1] > 0 and v[2] > 0 else float("nan"),
               math.sqrt(v[1]), math.sqrt(v[2]))
           for m, v in acc.items()}
    whole = dot / math.sqrt(na2 * nb2) if na2 > 0 and nb2 > 0 else float("nan")
    return per, whole, only1, only2


def step(model, opt, sch, clip):
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    sch.step()


def val_conflict(model, sets, device, n_pairs, probe_seed, verbose=False):
    """Conflict on the frozen val32 pairs, once per epoch.

    Differs from the training-pair measurement in exactly two ways, both
    deliberate:

      * BOTH gradients are at the SAME theta -- no update is applied, so the
        theta_t/theta_t+1 staleness of the training pairs is absent here.  When
        the two series are compared, that is the one systematic difference.
      * The serialization order is PINNED per pair (torch.manual_seed before
        each pass), so PTv3's shuffle_orders and the drop-path masks repeat.
        CLAUDE.md 6: without this, the same weights on the same cloud give a
        different gradient every time.

    The model stays in train() mode.  eval() would drop the 22 cpe.0 spconv
    layers -- 32.2M of 48.4M parameters take no gradient there -- so an
    eval-mode probe would silently score a different parameter set than the
    training pairs, which is precisely the defect runs 04-13 carried.

    The probe is made SIDE-EFFECT FREE in three ways; without all three the
    training stream diverges, which was caught by the 12-pair smoke (epoch 0
    reproduced bit-for-bit, epoch 1 did not):

      * torch CPU + CUDA RNG saved and restored
      * NUMPY RNG saved and restored -- the transforms augment with
        np.random.choice / np.random.shuffle, not torch, so restoring only
        torch's generator leaves the data stream shifted by however many draws
        the probe's 64 samples consumed
      * BatchNorm BUFFERS saved and restored -- a train()-mode forward updates
        running_mean / running_var (momentum 0.01), so 64 probe passes per
        epoch would fold val statistics into the buffers the mIoU eval reads
    """
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    np_state = np.random.get_state()
    buffers = {n: b.detach().clone() for n, b in model.named_buffers()}
    sig_before = _signature(model)
    was_training = model.training
    model.train()
    rows, oom = [], 0
    model.zero_grad(set_to_none=True)      # the last training step's grads
    torch.cuda.empty_cache()
    for i in range(n_pairs):
        g1 = s = loss = None
        n_in = n_out = -1
        try:
            torch.manual_seed(probe_seed + 2 * i)
            s = one_sample(sets[("indoor", "val")], i, device)
            n_in = int(s["coord"].shape[0])
            loss, _ = model.compute_loss(model(s), s["segment"])
            model.zero_grad(set_to_none=True)
            loss.backward()
            g1 = snapshot(model, to_cpu=True)
            s = loss = None
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

            torch.manual_seed(probe_seed + 2 * i + 1)
            s = one_sample(sets[("outdoor", "val")], i, device)
            n_out = int(s["coord"].shape[0])
            loss, _ = model.compute_loss(model(s), s["segment"])
            loss.backward()
            del s, loss
            per, whole, _, _ = pair_stats(model, g1)
            rows.append((i, whole, per))
            if verbose:
                log("    val pair %2d  cos %+.4f  pts in %d / out %d  "
                    "peak %.1f GiB"
                    % (i, whole, n_in, n_out,
                       torch.cuda.max_memory_allocated() / 2 ** 30))
                torch.cuda.reset_peak_memory_stats()
        except torch.cuda.OutOfMemoryError as exc:
            oom += 1
            log("  val-probe pair %d OOM: %s" % (i, str(exc)[:90]))
        finally:
            # CLAUDE.md 4e: freeing only the INPUT on an OOM is the lock-in.
            # `loss` holds the autograd graph; if it is not rebound the graph
            # stays pinned and every later pair OOMs too.  Job 11981618 lost
            # pairs 2..31 in one unbroken run to exactly this.
            g1 = s = loss = None
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    with torch.no_grad():
        for n, b in model.named_buffers():
            b.copy_(buffers[n])
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state_all(cuda_state)
    np.random.set_state(np_state)
    if not was_training:
        model.eval()
    dp, db = _signature(model)
    assert dp == sig_before[0] and db == sig_before[1], (
        "the val probe changed the model: params %r -> %r, buffers %r -> %r. "
        "It must be observationally pure, or the two series are not measured "
        "on the same trajectory." % (sig_before[0], dp, sig_before[1], db))
    return rows, oom


def _signature(model):
    """(params, buffers) float64 checksums -- a direct test that the probe
    leaves the model untouched, which comparing whole runs cannot give: two
    jobs land on different nodes and kernel selection can differ there."""
    with torch.no_grad():
        p = float(sum(t.detach().sum(dtype=torch.float64)
                      for t in model.parameters()))
        b = float(sum(t.detach().sum(dtype=torch.float64)
                      for t in model.buffers() if t.is_floating_point()))
    return p, b


# --------------------------------------------------------------------------- #
# data                                                                         #
# --------------------------------------------------------------------------- #

def _vox(args, dom):
    """(grid, kwargs for the tbc builder) for `dom`.

    Default: the domain's own grid, no pre-voxel scaling (runs 17-20).
    --common-grid G (runs 21/22): coord is multiplied by the domain's
    --geom-scale-* IMMEDIATELY BEFORE GridSample (tbc ScaleCoord: after every
    metric augmentation, draws no RNG), and BOTH domains are voxelised at G in
    the scaled frame -- so the voxel size is the same for the two domains.  The
    recentring is then done by _geom() after SphereCrop with scale 1.0."""
    native = args.indoor_grid if dom == "indoor" else args.outdoor_grid
    if args.common_grid is None:
        return native, {}
    s = args.geom_scale_indoor if dom == "indoor" else args.geom_scale_outdoor
    return args.common_grid, {"coord_scale": s}


def _geom(args, dom, t, patches, label):
    """Per-cloud recentre + per-domain rescale of `coord`, AFTER GridSample and
    SphereCrop (experiments/_lib/geometry_norm.py, runs 14/15-geomnorm).  Off
    unless --geom-scale-indoor/--geom-scale-outdoor are given, so runs 17/18
    are unchanged.  grid_coord -- the voxelisation -- never moves."""
    if args.geom_scale_indoor is None:
        return
    scale = args.geom_scale_indoor if dom == "indoor" else args.geom_scale_outdoor
    if args.common_grid is not None:
        scale = 1.0                     # already applied before GridSample (_vox)
    insert_geometry_norm(t, scale, patches, recenter=args.geom_recenter,
                         pct=args.geom_pct, label=label)


def build(args):
    common = dict(num_prompt_points=8, num_object_points=5, test_mode=False,
                  test_cfg=None, use_random_clicks=False)
    sets, lists = {}, {}

    scenes = tbc.read_scene_list(args.indoor_train_list)
    frames = read_frame_list(args.outdoor_train_list)
    n = min(len(scenes), len(frames))
    if args.pairs:
        n = min(n, args.pairs)
    log("pool: %d ScanNet scenes, %d SemanticKITTI frames -> %d pairs/epoch"
        % (len(scenes), len(frames), n))
    for name, lst in (("ScanNet", scenes), ("SemanticKITTI", frames)):
        if len(lst) > n:
            log("  %s truncated to the first %d of %d" % (name, n, len(lst)))
    lists["indoor"], lists["outdoor"] = scenes[:n], frames[:n]

    g, kw = _vox(args, "indoor")
    t, patches = semseg_transforms(tbc.indoor_transform, "train", "Indoor",
                                   g, args.indoor_point_max,
                                   False, keys=KEYS_INDOOR, **kw)
    _geom(args, "indoor", t, patches, "indoor train")
    log("  indoor patches: %s" % "; ".join(patches))
    sets[("indoor", "train")] = semantic_only(tbc.ScanNetSplit)(
        lists["indoor"], root=args.scannet_root, split="train", transform=t,
        is_scannet_20=args.scannet20, **common)

    g, kw = _vox(args, "outdoor")
    t, patches = semseg_transforms(tbc.outdoor_transform, "train", "Outdoor",
                                   g, args.outdoor_point_max,
                                   False, keys=KEYS_OUTDOOR, **kw)
    _geom(args, "outdoor", t, patches, "outdoor train")
    log("  outdoor patches: %s" % "; ".join(patches))
    sets[("outdoor", "train")] = SemanticKITTIFrames(
        lists["outdoor"], root=args.semantickitti_root, split="train",
        transform=t, things_only=not args.include_stuff, **common)

    for dom, path, builder, grid, pmax, keys in (
            ("indoor", args.indoor_val_list, tbc.indoor_transform,
             args.indoor_grid, args.indoor_point_max, KEYS_INDOOR),
            ("outdoor", args.outdoor_val_list, tbc.outdoor_transform,
             args.outdoor_grid, args.outdoor_point_max, KEYS_OUTDOOR)):
        items = (tbc.read_scene_list(path) if dom == "indoor"
                 else read_frame_list(path))
        if args.val_limit:
            items = items[:args.val_limit]
        g, kw = _vox(args, dom)
        t, vpatches = semseg_transforms(builder, "val",
                                        "Indoor" if dom == "indoor" else "Outdoor",
                                        g, pmax, False, keys=keys, **kw)
        _geom(args, dom, t, vpatches, "%s val" % dom)
        if args.geom_scale_indoor is not None:
            log("  %s val patches: %s" % (dom, "; ".join(vpatches)))
        if dom == "indoor":
            sets[(dom, "val")] = semantic_only(tbc.ScanNetSplit)(
                items, root=args.scannet_root, split="val", transform=t,
                is_scannet_20=args.scannet20, use_centroid=True, **common)
        else:
            sets[(dom, "val")] = SemanticKITTIFrames(
                items, root=args.semantickitti_root, split="val", transform=t,
                things_only=not args.include_stuff, use_centroid=True, **common)
        log("  %s val: %d items" % (dom, len(items)))
    return sets, lists


@torch.no_grad()
def evaluate(model, sets, device):
    model.eval()
    out = {}
    for dom, name in (("indoor", "Indoor"), ("outdoor", "Outdoor")):
        ds, acc, skipped = sets[(dom, "val")], None, 0
        for i in range(len(ds)):
            s = None
            try:
                s = one_sample(ds, i, device)
                a = model.compute_metrics(model(s), s["segment"],
                                          domains=[name])[name]
                acc = a if acc is None else {k: acc[k] + a[k] for k in acc}
            except torch.cuda.OutOfMemoryError:
                skipped += 1
            finally:
                s = None
                torch.cuda.empty_cache()
        if acc is None:
            out[dom] = dict(miou=float("nan"), items=0, classes_seen=0,
                            skipped=skipped)
            continue
        out[dom] = dict(miou=SNAPSemSeg.miou(acc), items=len(ds) - skipped,
                        classes_seen=int((acc["target"] > 0).sum()),
                        skipped=skipped)
        if "cross_domain" in acc:
            out[dom]["cross_domain_frac"] = acc["cross_domain"] / max(acc["n_valid"], 1)
        if skipped:
            log("  eval %s: %d/%d items dropped to OOM" % (dom, skipped, len(ds)))
    model.train()
    return out


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=0, help="cap pairs/epoch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.005)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--indoor-grid", type=float, default=0.02)
    ap.add_argument("--outdoor-grid", type=float, default=0.05)
    ap.add_argument("--indoor-point-max", type=int, default=102400)
    ap.add_argument("--outdoor-point-max", type=int, default=96000)
    ap.add_argument("--scannet20", action="store_true", default=True)
    ap.add_argument("--include-stuff", action="store_true", default=True)
    ap.add_argument("--no-include-stuff", dest="include_stuff", action="store_false")
    ap.add_argument("--pdnorm", action="store_true")
    ap.add_argument("--head", choices=("snap", "ptv3"), default="snap",
                    help="snap = SNAPSemSeg class tokens (run 17); ptv3 = "
                         "PTv3SemSeg, one Linear(128, 39) over the class union")
    ap.add_argument("--flash", action="store_true",
                    help="FlashAttention in PTv3 (src/snap.py untouched; the "
                         "flag reaches SNAPSemSeg, not a hardcode -- "
                         "CLAUDE.md 4e item 3). Attention runs in fp16.")
    ap.add_argument("--scannet-root", default=SCANNET_ROOT)
    ap.add_argument("--semantickitti-root", default=SEMKITTI_ROOT)
    ap.add_argument("--indoor-train-list",
                    default=os.path.join(SPLITS, "scannet/scannetv2_train.txt"))
    ap.add_argument("--outdoor-train-list",
                    default=os.path.join(SPLITS, "semantickitti/semantickitti_train_no00.txt"))
    ap.add_argument("--indoor-val-list",
                    default=os.path.join(SPLITS, "scannet/scannetv2_val_fixed32.txt"))
    ap.add_argument("--outdoor-val-list",
                    default=os.path.join(SPLITS, "semantickitti/semantickitti_val_fixed32.txt"))
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="epoch_conflict")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--probe-seed", type=int, default=1234,
                    help="pins PTv3's serialization order and the drop-path "
                         "masks for the val probe, so it repeats (CLAUDE.md 6)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--geom-scale-indoor", type=float, default=None,
                    help="enable geometry normalisation: indoor coord scale "
                         "(runs 14/15-geomnorm: 1.0 or 11.885152)")
    ap.add_argument("--geom-scale-outdoor", type=float, default=None,
                    help="outdoor coord scale (0.084139 or 1.0)")
    ap.add_argument("--geom-pct", type=float, default=1.0,
                    help="robust-box percentile for the recentring")
    ap.add_argument("--geom-no-recenter", dest="geom_recenter",
                    action="store_false", default=True)
    ap.add_argument("--common-grid", type=float, default=None,
                    help="with --geom-scale-*: scale BEFORE GridSample and voxelise "
                         "both domains at this one grid (runs 21/22). Default: "
                         "scale after GridSample, per-domain grids (runs 19/20)")
    args = ap.parse_args()
    if (args.geom_scale_indoor is None) != (args.geom_scale_outdoor is None):
        raise SystemExit("give both --geom-scale-indoor and --geom-scale-outdoor, or neither")
    if args.common_grid is not None and args.geom_scale_indoor is None:
        raise SystemExit("--common-grid needs --geom-scale-indoor/--geom-scale-outdoor")

    if args.pdnorm:
        raise SystemExit(
            "--pdnorm is refused: PDNorm's norms are per-domain, so each gets a "
            "gradient on only one of the two passes and drops out of the cosine. "
            "'Whole model' would then cover a different parameter set than the "
            "plain-norm runs. See CLAUDE.md 4g.")

    os.makedirs(args.out_dir, exist_ok=True)
    assert torch.cuda.is_available(), "no GPU"
    device = torch.device("cuda")
    tbc.set_seed(args.seed)
    log("device %s  %.1f GiB"
        % (torch.cuda.get_device_name(0),
           torch.cuda.get_device_properties(0).total_memory / 2 ** 30))

    sets, lists = build(args)
    n_pairs = len(lists["indoor"])
    for dom in ("indoor", "outdoor"):
        st = label_stats(sets[(dom, "train")], 3)
        log("  %-8s labels [%s, %s], ignore %.1f%%"
            % (dom, st["label_min"], st["label_max"], 100 * st["frac_ignored"]))
        if dom == "indoor" and st["label_max"] >= 20:
            raise SystemExit("indoor label %d >= 20: ScanNet not built with "
                             "is_scannet_20=True" % st["label_max"])
        if dom == "outdoor" and st["frac_ignored"] > 0.5:
            raise SystemExit(
                "outdoor is %.0f%% ignore_index -- things_only is on, so every "
                "stuff point is unlabelled. Pass --include-stuff."
                % (100 * st["frac_ignored"]))

    if args.head == "ptv3":
        model = PTv3SemSeg(use_pdnorm=False, enable_flash=args.flash).to(device)
        log("head: PTv3 %s over %d union classes (shared, scored)"
            % (model.seg_head, len(model.class_names)))
    else:
        model = SNAPSemSeg(num_classes={"Indoor": 20, "Outdoor": 19},
                           use_pdnorm=False,
                           enable_flash=args.flash).to(device)
        log("head: SNAPSemSeg class tokens (per-domain banks excluded)")
    log("attention: %s" % ("FLASH (fp16 attn, varlen qkvpacked)" if args.flash
                           else "dense fp32 (N_pad x H x K per block)"))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    # two optimizer steps per pair, one per sample
    n_steps = args.epochs * n_pairs * 2
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                              total_steps=n_steps,
                                              pct_start=args.warmup)
    log("%s %.3fM params | %d epochs x %d pairs x 2 = %d optimizer "
        "steps (batch 1, one update per sample)"
        % (type(model).__name__, sum(p.numel() for p in model.parameters()) / 1e6,
           args.epochs, n_pairs, n_steps))

    report = dict(kind="epoch_conflict", tag=args.tag, config=vars(args),
                  n_pairs=n_pairs, epochs=[], lists=lists)
    report["miou_before"] = evaluate(model, sets, device)
    log("mIoU before: indoor %.4f  outdoor %.4f"
        % (report["miou_before"]["indoor"]["miou"],
           report["miou_before"]["outdoor"]["miou"]))

    modules = None
    raw = dict(cos=[], na=[], nb=[], whole=[], epoch=[], pair=[])
    vraw = dict(cos=[], na=[], nb=[], whole=[], epoch=[], pair=[])
    oom = {"indoor": 0, "outdoor": 0}
    base = os.path.join(args.out_dir, "epoch_conflict_%s" % args.tag)
    t_start = time.perf_counter()

    for ep in range(args.epochs):
        ep_cos, ep_in, ep_out = [], [], []
        mod_sum, mod_n = {}, {}
        t_ep = time.perf_counter()
        for i in range(n_pairs):
            # ---- indoor pass -------------------------------------------
            try:
                s = one_sample(sets[("indoor", "train")], i, device)
                loss_in, _ = model.compute_loss(model(s), s["segment"])
                model.zero_grad(set_to_none=True)
                loss_in.backward()
                g1 = snapshot(model)
                loss_in = float(loss_in)
                del s
                step(model, opt, sch, args.clip)      # update on g1
            except torch.cuda.OutOfMemoryError as exc:
                oom["indoor"] += 1
                log("  ep %d pair %d indoor OOM: %s" % (ep, i, str(exc)[:100]))
                s = loss_in = None          # CLAUDE.md 4e: free the GRAPH too
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            # ---- outdoor pass, at theta_t+1 ----------------------------
            model.zero_grad(set_to_none=True)
            try:
                s = one_sample(sets[("outdoor", "train")], i, device)
                loss_out, _ = model.compute_loss(model(s), s["segment"])
                loss_out.backward()
                loss_out = float(loss_out)
                del s
            except torch.cuda.OutOfMemoryError as exc:
                oom["outdoor"] += 1
                log("  ep %d pair %d outdoor OOM: %s" % (ep, i, str(exc)[:100]))
                g1 = s = loss_out = None    # CLAUDE.md 4e: free the GRAPH too
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue

            per, whole, only1, only2 = pair_stats(model, g1)
            if modules is None:
                modules = sorted(per)
                log("scored %d modules; indoor-only params: %s; outdoor-only: %s"
                    % (len(modules), ", ".join(only1) or "none",
                       ", ".join(only2) or "none"))
            raw["cos"].append([per[m][0] if m in per else np.nan for m in modules])
            raw["na"].append([per[m][1] if m in per else np.nan for m in modules])
            raw["nb"].append([per[m][2] if m in per else np.nan for m in modules])
            raw["whole"].append(whole)
            raw["epoch"].append(ep)
            raw["pair"].append(i)
            for m in modules:
                if m in per and np.isfinite(per[m][0]):
                    mod_sum[m] = mod_sum.get(m, 0.0) + per[m][0]
                    mod_n[m] = mod_n.get(m, 0) + 1
            ep_cos.append(whole)
            ep_in.append(loss_in)
            ep_out.append(loss_out)

            del g1
            step(model, opt, sch, args.clip)          # update on g2

            if i % args.log_every == 0:
                log("  ep %2d pair %4d/%d  cos %+.4f  loss in %.3f out %.3f  "
                    "lr %.2e  alloc %.1f GiB  (%.0fs)"
                    % (ep, i, n_pairs, whole, loss_in, loss_out,
                       sch.get_last_lr()[0],
                       torch.cuda.memory_allocated() / 2 ** 30,
                       time.perf_counter() - t_start))

        # ---- val-pair conflict, same theta, pinned seeds ----------------
        n_val = min(len(sets[("indoor", "val")]), len(sets[("outdoor", "val")]))
        vrows, voom = val_conflict(model, sets, device, n_val, args.probe_seed,
                                   verbose=(ep == 0))
        vcos = [w for _, w, _ in vrows]
        for i, w, per in vrows:
            vraw["cos"].append([per[m][0] if m in per else np.nan for m in modules])
            vraw["na"].append([per[m][1] if m in per else np.nan for m in modules])
            vraw["nb"].append([per[m][2] if m in per else np.nan for m in modules])
            vraw["whole"].append(w)
            vraw["epoch"].append(ep)
            vraw["pair"].append(i)
        vmod = {}
        for m in modules:
            vals = [per[m][0] for _, _, per in vrows
                    if m in per and np.isfinite(per[m][0])]
            if vals:
                vmod[m] = float(np.mean(vals))

        ev = evaluate(model, sets, device)
        rec = dict(epoch=ep, n=len(ep_cos),
                   val=dict(n=len(vcos), oom=voom,
                            cos_mean=float(np.mean(vcos)) if vcos else None,
                            cos_sd=float(np.std(vcos)) if vcos else None,
                            cos_se=float(np.std(vcos) / math.sqrt(len(vcos))) if vcos else None,
                            frac_negative=float(np.mean(np.asarray(vcos) < 0)) if vcos else None,
                            per_module=vmod),
                   cos_mean=float(np.mean(ep_cos)) if ep_cos else None,
                   cos_sd=float(np.std(ep_cos)) if ep_cos else None,
                   cos_se=float(np.std(ep_cos) / math.sqrt(len(ep_cos))) if ep_cos else None,
                   frac_negative=float(np.mean(np.asarray(ep_cos) < 0)) if ep_cos else None,
                   loss_indoor=float(np.mean(ep_in)) if ep_in else None,
                   loss_outdoor=float(np.mean(ep_out)) if ep_out else None,
                   per_module={m: mod_sum[m] / mod_n[m] for m in mod_sum},
                   miou=ev, seconds=time.perf_counter() - t_ep, oom=dict(oom))
        report["epochs"].append(rec)
        report["modules"] = modules
        log("EPOCH %2d: TRAIN cos %+.4f +- %.4f SE over %d pairs (%.0f%% neg) | "
            "VAL cos %+.4f +- %.4f SE over %d pairs (%.0f%% neg)"
            % (ep, rec["cos_mean"], rec["cos_se"], rec["n"],
               100 * rec["frac_negative"],
               rec["val"]["cos_mean"], rec["val"]["cos_se"], rec["val"]["n"],
               100 * rec["val"]["frac_negative"]))
        log("          loss in %.3f out %.3f | mIoU in %.4f out %.4f | %.1f min"
            % (rec["loss_indoor"], rec["loss_outdoor"],
               ev["indoor"]["miou"], ev["outdoor"]["miou"], rec["seconds"] / 60))
        if "cross_domain_frac" in ev["indoor"]:
            log("          predicted into the OTHER domain's classes: in %.1f%% out %.1f%%"
                % (100 * ev["indoor"]["cross_domain_frac"],
                   100 * ev["outdoor"]["cross_domain_frac"]))
        dump(base + "_partial", report, raw, modules, n_pairs, vraw)
        if args.ckpt:
            torch.save({"state_dict": model.state_dict(), "epoch": ep}, args.ckpt)

    report["miou_after"] = evaluate(model, sets, device)
    report["elapsed_s"] = time.perf_counter() - t_start
    report["oom"] = oom
    dump(base, report, raw, modules, n_pairs, vraw)
    log("\nmIoU after: indoor %.4f  outdoor %.4f"
        % (report["miou_after"]["indoor"]["miou"],
           report["miou_after"]["outdoor"]["miou"]))
    log("epoch cosines: %s"
        % ", ".join("%+.4f" % e["cos_mean"] for e in report["epochs"]))
    log("wrote %s.{json,npz}  (%.2f h, %d indoor / %d outdoor OOM)"
        % (base, report["elapsed_s"] / 3600, oom["indoor"], oom["outdoor"]))


def dump(base, report, raw, modules, n_pairs, vraw=None):
    with open(base + ".json", "w") as f:
        json.dump(report, f, indent=1, default=float)
    np.savez_compressed(
        base + ".npz", modules=np.asarray(modules if modules else []),
        whole_cos=np.asarray(raw["whole"], dtype=np.float64),
        cos=np.asarray(raw["cos"], dtype=np.float32),
        norm_indoor=np.asarray(raw["na"], dtype=np.float32),
        norm_outdoor=np.asarray(raw["nb"], dtype=np.float32),
        epoch=np.asarray(raw["epoch"], dtype=np.int32),
        pair=np.asarray(raw["pair"], dtype=np.int32),
        n_pairs=np.asarray([n_pairs]),
        val_whole_cos=np.asarray((vraw or {}).get("whole", []), dtype=np.float64),
        val_cos=np.asarray((vraw or {}).get("cos", []), dtype=np.float32),
        val_norm_indoor=np.asarray((vraw or {}).get("na", []), dtype=np.float32),
        val_norm_outdoor=np.asarray((vraw or {}).get("nb", []), dtype=np.float32),
        val_epoch=np.asarray((vraw or {}).get("epoch", []), dtype=np.int32),
        val_pair=np.asarray((vraw or {}).get("pair", []), dtype=np.int32))


if __name__ == "__main__":
    main()
