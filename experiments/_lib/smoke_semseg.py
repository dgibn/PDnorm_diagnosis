#!/usr/bin/env python
"""Smoke test: SNAPSemSeg + the semantic data path, on a GPU.

Checks, in order, and loudly:

  1. both streams build and produce aligned (coord, segment) at voxel resolution
  2. the label range matches the head size, and how much of each cloud is
     ignore_index -- the two CLAUDE.md traps (ScanNet-200 vs -20, and
     SemanticKITTI things_only wiping every stuff point)
  3. a forward+backward actually runs on the GPU (spconv's implicit GEMM is
     CUDA-only, so this cannot be checked anywhere else)
  4. the loss moves over a few dozen steps
  5. semantic mIoU evaluates end to end
  6. --head ptv3: the same, with src/ptv3_semseg.PTv3SemSeg -- ONE PTv3 linear
     head over the 39-class union -- instead of SNAPSemSeg's class tokens;
     eval also reports the fraction of points predicted into the OTHER
     domain's classes
  7. OPTIONAL (--compare): the same samples through the interactive SNAP, for
     a like-for-like step time and peak-memory reading

Nothing here is a result.  It is 40 steps from random init.

    python experiments/_lib/smoke_semseg.py --steps 40 --compare
"""
import argparse
import json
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
from src.ptv3_semseg import PTv3SemSeg, NUM_UNION

SPLITS = "/scratch/gupta.divyam/SNAP/splits"
SCANNET_ROOT = "/scratch/gupta.divyam/scannet_pointcept/scannet"
SEMKITTI_ROOT = "/scratch/gupta.divyam/SemanticKITTI"


def gib(x):
    return x / 2 ** 30


def build(args):
    common = dict(num_prompt_points=args.num_prompt_points,
                  num_object_points=5, test_mode=False, test_cfg=None,
                  use_random_clicks=False)
    sets = {}

    # ---- indoor: ScanNet, 20 classes ------------------------------------
    scenes = tbc.read_scene_list(
        os.path.join(SPLITS, "scannet/scannetv2_val_fixed32.txt"))
    for split in ("train", "val"):
        t, patches = semseg_transforms(
            tbc.indoor_transform, split, "Indoor", args.indoor_grid,
            args.indoor_point_max, False, keys=KEYS_INDOOR)
        sets[("indoor", split)] = semantic_only(tbc.ScanNetSplit)(
            scenes, root=SCANNET_ROOT, split="val", transform=t,
            is_scannet_20=True, use_centroid=(split == "val"), **common)
        if split == "train":
            tbc.log("  indoor transform patches: %s" % "; ".join(patches))

    # ---- outdoor: SemanticKITTI, 19 classes, STUFF KEPT -----------------
    frames = read_frame_list(
        os.path.join(SPLITS, "semantickitti/semantickitti_val_fixed32.txt"))
    for split in ("train", "val"):
        t, patches = semseg_transforms(
            tbc.outdoor_transform, split, "Outdoor", args.outdoor_grid,
            args.outdoor_point_max, False, keys=KEYS_OUTDOOR)
        sets[("outdoor", split)] = SemanticKITTIFrames(
            frames, root=SEMKITTI_ROOT, split="val", transform=t,
            things_only=not args.include_stuff,
            use_centroid=(split == "val"), **common)
        if split == "train":
            tbc.log("  outdoor transform patches: %s" % "; ".join(patches))
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--val-items", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-prompt-points", type=int, default=8)
    ap.add_argument("--indoor-grid", type=float, default=0.02)
    ap.add_argument("--outdoor-grid", type=float, default=0.05)
    ap.add_argument("--indoor-point-max", type=int, default=102400)
    ap.add_argument("--outdoor-point-max", type=int, default=96000)
    ap.add_argument("--include-stuff", action="store_true", default=True)
    ap.add_argument("--no-include-stuff", dest="include_stuff",
                    action="store_false")
    ap.add_argument("--pdnorm", action="store_true")
    ap.add_argument("--head", choices=("snap", "ptv3"), default="snap",
                    help="snap = SNAPSemSeg class tokens (per-domain banks); "
                         "ptv3 = PTv3SemSeg, one Linear(128, %d) over the union" % NUM_UNION)
    ap.add_argument("--compare", action="store_true",
                    help="also time the interactive SNAP on the same samples")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "no GPU: run under srun/sbatch"
    dev = torch.device("cuda")
    tbc.log("device: %s  %.1f GiB"
            % (torch.cuda.get_device_name(0),
               gib(torch.cuda.get_device_properties(0).total_memory)))
    tbc.set_seed(args.seed)
    report = {"config": vars(args)}

    # ---------------------------------------------------------- 1. data
    tbc.log("building datasets ...")
    sets = build(args)
    report["label_stats"] = {}
    for dom in ("indoor", "outdoor"):
        st = label_stats(sets[(dom, "train")], 3)
        report["label_stats"][dom] = st
        tbc.log("  %-8s labels [%s, %s]  ignore %.1f%%  over %d points"
                % (dom, st["label_min"], st["label_max"],
                   100 * st["frac_ignored"], st["n_points"]))
    hi_in = report["label_stats"]["indoor"]["label_max"]
    hi_out = report["label_stats"]["outdoor"]["label_max"]
    assert hi_in < 20, ("indoor label %d >= 20: dataset not built with "
                        "is_scannet_20=True" % hi_in)
    assert hi_out < 19, "outdoor label %d >= 19" % hi_out
    if report["label_stats"]["outdoor"]["frac_ignored"] > 0.5:
        tbc.log("  !! outdoor is %.0f%% ignore_index -- things_only is on; "
                "pass --include-stuff"
                % (100 * report["label_stats"]["outdoor"]["frac_ignored"]))

    # --------------------------------------------------------- 2. model
    if args.head == "ptv3":
        model = PTv3SemSeg(use_pdnorm=args.pdnorm).to(dev)
    else:
        model = SNAPSemSeg(num_classes={"Indoor": 20, "Outdoor": 19},
                           use_pdnorm=args.pdnorm).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    tbc.log("%s: %.3fM params, pdnorm=%s" % (type(model).__name__, n_par / 1e6, args.pdnorm))
    if args.head == "ptv3":
        tbc.log("  seg_head %s  (%d params)" % (model.seg_head,
                sum(p.numel() for p in model.seg_head.parameters())))
    report["n_params"] = n_par
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.005)

    # --------------------------------------------------------- 3. train
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses, times, npts, oom = [], [], [], 0
    t_all = time.time()
    for step in range(args.steps):
        dom = "indoor" if step % 2 == 0 else "outdoor"
        t0 = time.time()
        try:
            sample = one_sample(sets[(dom, "train")], step // 2, dev)
            logits = model(sample)
            loss, ld = model.compute_loss(logits, sample["segment"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            losses.append((step, dom, float(loss)))
            npts.append(int(ld["n_points"]))
            times.append(time.time() - t0)
        except torch.cuda.OutOfMemoryError as exc:
            oom += 1
            tbc.log("  step %d (%s) OOM: %s" % (step, dom, str(exc)[:110]))
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        if step < 4 or step % 10 == 0:
            tbc.log("  step %3d  %-8s loss %8.4f  %5.2fs  alloc %.2f GiB"
                    % (step, dom, losses[-1][2] if losses else float("nan"),
                       times[-1] if times else float("nan"),
                       gib(torch.cuda.memory_allocated())))

    peak = torch.cuda.max_memory_allocated()
    first = [l for s, d, l in losses[:6]]
    last = [l for s, d, l in losses[-6:]]
    report["semseg"] = dict(
        steps_ok=len(losses), oom=oom, peak_gib=gib(peak),
        sec_per_step=float(np.mean(times)) if times else None,
        loss_first6=float(np.mean(first)) if first else None,
        loss_last6=float(np.mean(last)) if last else None,
        mean_valid_points=float(np.mean(npts)) if npts else None,
        wall_s=time.time() - t_all, losses=losses)
    tbc.log("train: %d/%d steps, %d OOM, %.2fs/step, peak %.2f GiB"
            % (len(losses), args.steps, oom,
               report["semseg"]["sec_per_step"], gib(peak)))
    tbc.log("  loss first6 %.4f -> last6 %.4f"
            % (report["semseg"]["loss_first6"], report["semseg"]["loss_last6"]))

    # ---------------------------------------------------------- 4. eval
    model.eval()
    report["miou"] = {}
    with torch.no_grad():
        for dom, name in (("indoor", "Indoor"), ("outdoor", "Outdoor")):
            acc = None
            for i in range(args.val_items):
                s = one_sample(sets[(dom, "val")], i, dev)
                lg = model(s)
                a = model.compute_metrics(lg, s["segment"], domains=[name])[name]
                if acc is None:
                    acc = a
                else:
                    for k in acc:
                        acc[k] += a[k]
            m = SNAPSemSeg.miou(acc)
            report["miou"][dom] = dict(
                miou=m, classes_seen=int((acc["target"] > 0).sum()),
                items=args.val_items)
            if "cross_domain" in acc:
                fx = acc["cross_domain"] / max(acc["n_valid"], 1)
                report["miou"][dom]["cross_domain_frac"] = fx
                tbc.log("  %-8s %.1f%% of valid points predicted into the "
                        "OTHER domain's classes" % (dom, 100 * fx))
            tbc.log("eval %-8s mIoU %.4f over %d items, %d classes present "
                    "(random init -- chance is ~1/C)"
                    % (dom, m, args.val_items, int((acc["target"] > 0).sum())))

    # ------------------------------------------- 5. interactive comparison
    if args.compare:
        tbc.log("timing the INTERACTIVE SNAP on the same scenes ...")
        try:
            report["interactive"] = compare(args, dev)
        except Exception as exc:
            tbc.log("  comparison failed (%s: %s)"
                    % (type(exc).__name__, str(exc)[:200]))
            report["interactive"] = {"error": "%s: %s" % (type(exc).__name__,
                                                          str(exc)[:200])}

    out = args.out or os.path.join(
        "/projects/vig/divs/PDnorm_diagnosis/experiments/_throwaway/semseg_smoke",
        "smoke_semseg.json" if args.head == "snap" else "smoke_semseg_ptv3.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1, default=float)
    tbc.log("wrote %s" % out)
    tbc.log("SMOKE OK")


def compare(args, dev):
    """Same clouds, interactive SNAP, for step time and peak memory.

    The text loss is fed a FABRICATED CLIP table: this measures the compute of
    the prompted path, not anything about text accuracy.
    """
    from src.snap import SNAP

    common = dict(num_prompt_points=args.num_prompt_points, num_object_points=5,
                  test_mode=False, test_cfg=None, use_random_clicks=False)
    scenes = tbc.read_scene_list(
        os.path.join(SPLITS, "scannet/scannetv2_val_fixed32.txt"))
    t, _ = tbc.indoor_transform("train", "Indoor", args.indoor_grid,
                                args.indoor_point_max, False)
    ds = tbc.ScanNetSplit(scenes, root=SCANNET_ROOT, split="val",
                          transform=t, **common)

    model = SNAP(num_points=args.num_prompt_points, num_merge_blocks=1,
                 use_pdnorm=args.pdnorm, use_aux_loss=True,
                 use_localized_loss=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.005)
    clip_tab = torch.nn.functional.normalize(torch.randn(200, 512), dim=1).to(dev)

    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times, n_masks, oom = [], [], 0
    n = max(4, args.steps // 4)          # the decoder is slow; a few suffice
    for step in range(n):
        t0 = time.time()
        try:
            sample = tbc.one_sample(ds, step, dev)
            if sample is None:
                continue
            seg_logits, text_out, iou_out, aux, lw, _, _ = model(
                sample, iterative=False, clicks=1)
            loss, _ = model.compute_loss(seg_logits, text_out, iou_out,
                                         sample["masks"], clip_tab,
                                         sample["mask_labels"], aux, lw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            n_masks.append(int(seg_logits[0].shape[0]))
        except torch.cuda.OutOfMemoryError as exc:
            oom += 1
            tbc.log("  interactive step %d OOM: %s" % (step, str(exc)[:110]))
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated()
    out = dict(steps_ok=len(times), oom=oom, peak_gib=gib(peak),
               sec_per_step=float(np.mean(times)) if times else None,
               mean_prompts=float(np.mean(n_masks)) if n_masks else None,
               n_params=sum(p.numel() for p in model.parameters()))
    tbc.log("interactive: %d steps, %d OOM, %.2fs/step, peak %.2f GiB, "
            "%.1f prompts/step"
            % (out["steps_ok"], oom, out["sec_per_step"] or float("nan"),
               gib(peak), out["mean_prompts"] or float("nan")))
    return out


if __name__ == "__main__":
    main()
