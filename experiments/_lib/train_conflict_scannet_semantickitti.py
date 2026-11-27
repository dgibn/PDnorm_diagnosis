#!/usr/bin/env python
"""
train_conflict_scannet_semantickitti.py -- gradient conflict between ScanNet and
SemanticKITTI through ONE SHARED set of plain BatchNorm/LayerNorm parameters.

What this is
------------
The `nopdnorm` arm of the branch-conflict experiment, on the two datasets that
are actually on this machine.  SNAP is trained from random init on an
alternating indoor/outdoor stream with PDNorm switched OFF, so both domains
share every norm layer's statistics and affine -- the maximal-sharing
condition.  Every --conflict-every steps the weights are frozen and two
backward passes are run over a fixed probe pair (one ScanNet scene, one
SemanticKITTI frame); the per-layer cosine between those two gradients is the
measurement.  cos < 0 means the two domains pull that layer in opposite
directions, which is the thing PDNorm exists to avoid.

Why this file exists instead of `train_branch_conflict.py --no-pdnorm`
----------------------------------------------------------------------
That script's outdoor domain is KITTI-360, read from
/scratch/gupta.divyam/KITTI-360 with per-sweep labels recovered locally by
tools/kitti360_recover_frame_labels.py.  **That directory no longer exists.**
/scratch is not backed up, the recovered labels were never distributed with
KITTI-360 in the first place (CLAUDE.md 5), and both the 136 GB data_3d_raw
and all of data_3d_recovered are gone as of 2026-11-03.  So the outdoor half
of the original experiment cannot be built at all right now.

SemanticKITTI *is* present (/scratch/gupta.divyam/SemanticKITTI, the same root
train_semantickitti_scratch.py used for CLAUDE.md 4d), and it is the natural
substitute: train_branch_conflict.py already drives its outdoor stream through
conf_input/semantic_kitti.py (OUTDOOR_CONFIG, :218) because KITTI-360 sweeps
were being made to look like SemanticKITTI ones anyway.  Here the data simply
IS SemanticKITTI, so the transform is used as published and only the
`condition` is set back from "KITTI-360" to "SemanticKITTI" -- exactly the
adjustment train_semantickitti_scratch.build_transform() already makes.

Nothing in train_branch_conflict.py is modified by this file.  The indoor half,
the model, the optimiser, the conflict probe, prompted_miou() and the figures
are all imported and used as they are; only build_datasets() is replaced, by
assignment onto the module, and train() picks the replacement up because it
resolves that name from module globals at call time.

NOT comparable to the Oct 19 partials
-------------------------------------
plots/partials/branch_conflict_scratch_*_partial.json were produced with
KITTI-360 as the outdoor domain.  This run's outdoor domain is a different
dataset with a different sensor, a different class map and a different
instance convention.  Read this against other runs of THIS script, not against
those.

Extra flags beyond train_branch_conflict.py's own
-------------------------------------------------
    --semantickitti-root PATH   default /scratch/gupta.divyam/SemanticKITTI
    --include-stuff             count stuff as instances (default: things only)
    --pdnorm                    put PDNorm BACK ON (default here is OFF, which
                                is the point of the run)

Everything else is forwarded to train_branch_conflict.py's parser untouched.

Usage
-----
    export PYTHONPATH=/projects/vig/divs/PDnorm_diagnosis
    python experiments/_lib/train_conflict_scannet_semantickitti.py \
        --scratch --steps 15000 --lr 1e-4 --clip-grad 1.0 \
        --conflict-every 50 --tag nopdnorm_sn_sk \
        --indoor-train-list  .../scannetv2_train.txt \
        --outdoor-train-list .../semantickitti_train.txt
"""

import argparse
import os
import sys

REPO = os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # experiments/_lib/ -> SNAP
if REPO not in sys.path:
    sys.path.insert(0, REPO)
TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

from collections import OrderedDict

import train_branch_conflict as tbc
# SemanticKITTIFrames and read_frame_list are the loader and split reader that
# produced CLAUDE.md 4d's SemanticKITTI baseline.  Importing them rather than
# re-typing them keeps this run's outdoor stream byte-identical to that one.
from train_semantickitti_scratch import (
    SEMANTICKITTI_ROOT,
    SemanticKITTIFrames,
    read_frame_list,
)

# The condition string keys label_dict and the CLIP text features:
# forward_loss() indexes them with sample["condition"][0], so this must match
# the label_dict key exactly or the first outdoor step dies on a KeyError.
OUTDOOR_CONDITION = "SemanticKITTI"


def build_transform_outdoor(split, domain, grid, args, coord_scale=1.0):
    """tbc.outdoor_transform(), re-labelled SemanticKITTI.

    outdoor_transform() stamps condition="KITTI-360" (tbc:494) because that is
    what ITS outdoor stream is.  The transform chain itself is
    conf_input/semantic_kitti.py either way, so the only thing that has to move
    is the label.

    coord_scale MUST be forwarded.  It was not, until 2026-11-03: this helper
    took the (already co-scaled) grid but defaulted coord_scale to 1.0, so a
    --coord-scale-outdoor run divided NATIVE coordinates by a scaled grid.
    GridSample then produced ~6.7x the grid_coord span, SphereCrop's 102,400
    cap bit on a fraction of the sweep, and every outdoor step OOM'd at ~5.3
    GiB while the indoor steps sailed through -- a silent half-run.  The
    indoor side was always correct because build_datasets passes
    coord_scale=scales["indoor"] to tbc.indoor_transform directly.
    """
    t, patches = tbc.outdoor_transform(
        split, domain, grid, args.point_max, args.keep_features,
        coord_scale=coord_scale)
    tbc._set_add(t, "condition", OUTDOOR_CONDITION, patches)
    return t, patches


def build_datasets(args):
    """(train_sets, val_sets, label_dict) keyed 'indoor'/'outdoor'.

    Mirrors tbc.build_datasets() exactly on the indoor side; the outdoor side
    is SemanticKITTIFrames instead of KITTI360Frames/KITTI360Sequences.
    """
    forced = None if args.force_domain == "native" else args.force_domain
    in_domain = forced or tbc.INDOOR_DOMAIN
    out_domain = forced or tbc.OUTDOOR_DOMAIN
    grids, scales = tbc.geometry_for(args)
    if tbc.geometry_mode(args) != "native":
        tbc.log("geometry matched to the %s branch (%s): indoor grid %.3f x%.4g, "
                "outdoor grid %.3f x%.4g"
                % (forced, tbc.geometry_mode(args), grids["indoor"],
                   scales["indoor"], grids["outdoor"], scales["outdoor"]))
    if tbc.geometry_mode(args) == "measured":
        tbc.log("geometry matched from MEASURED domain diagonals: "
                "indoor x%.4f (grid %.4f), outdoor x%.4f (grid %.4f)%s"
                % (scales["indoor"], grids["indoor"],
                   scales["outdoor"], grids["outdoor"],
                   "  [grid co-scaled: voxelisation unchanged]"
                   if getattr(args, "scale_grid_with_coords", False)
                   else "  [grid NOT co-scaled: voxelisation moves too]"))
    elif scales["outdoor"] != 1.0 or scales["indoor"] != 1.0:
        # geometry_for() derives its coordinate scale from the KITTI-360 /
        # ScanNet grid pair.  Nothing here has measured it for SemanticKITTI,
        # so a geometry arm would be quoting a number that was never checked
        # against this data.  --coord-scale-indoor/--coord-scale-outdoor are
        # the supported route: those ARE measured on SemanticKITTI, by
        # experiments/_lib/domain_diagonals.py.
        raise SystemExit(
            "--geom-to-forced / --geom-coords-only are not supported by this "
            "script: their coordinate scales were derived for KITTI-360, not "
            "SemanticKITTI, and have not been re-measured. Use "
            "--coord-scale-indoor/--coord-scale-outdoor, or the native arm.")

    common = dict(
        num_prompt_points=args.num_prompt_points,
        num_object_points=args.num_object_points,
        test_mode=False,
        test_cfg=None,
    )

    train = OrderedDict()
    val = OrderedDict()

    # ----- indoor: ScanNet, exactly as train_branch_conflict.py builds it ----
    indoor_train = (tbc.read_scene_list(args.indoor_train_list)
                    if args.indoor_train_list else args.indoor_train)
    indoor_val = (tbc.read_scene_list(args.indoor_val_list)
                  if args.indoor_val_list else args.indoor_val)

    # ----- outdoor: SemanticKITTI ------------------------------------------
    # Plain line-per-path lists ("dataset/sequences/00/velodyne/000007.bin").
    # read_kitti_frame_list() is NOT used: it parses the KITTI-360
    # <sequence>/<frame> form and would mangle these.
    if not args.outdoor_train_list or not args.outdoor_val_list:
        raise SystemExit(
            "--outdoor-train-list and --outdoor-val-list are required: this "
            "script has no drive-rotation fallback, because SemanticKITTI is "
            "a flat frame list rather than KITTI-360's per-drive folders.")
    outdoor_train = read_frame_list(args.outdoor_train_list)
    outdoor_val = read_frame_list(args.outdoor_val_list)

    if args.val_limit:
        indoor_val = indoor_val[:args.val_limit]
        outdoor_val = outdoor_val[:args.val_limit]

    # Hold the evaluation frames out of training on BOTH sides.  tbc does this
    # for outdoor only, because its indoor split files are already disjoint;
    # doing it for both here is free and makes the guarantee local.
    held_in = set(indoor_val)
    dropped_in = [s for s in indoor_train if s in held_in]
    indoor_train = [s for s in indoor_train if s not in held_in]
    held_out = set(outdoor_val)
    dropped_out = [f for f in outdoor_train if f in held_out]
    outdoor_train = [f for f in outdoor_train if f not in held_out]
    for n, side in ((len(dropped_in), "indoor"), (len(dropped_out), "outdoor")):
        if n:
            tbc.log("dropped %d %s train items that appear in the val list"
                    % (n, side))

    indoor_train_transform, in_train_patches = tbc.indoor_transform(
        "train", in_domain, grids["indoor"], args.point_max,
        args.keep_features, elastic=not args.no_elastic,
        coord_scale=scales["indoor"])
    indoor_val_transform, _ = tbc.indoor_transform(
        "val", in_domain, grids["indoor"], args.point_max, args.keep_features,
        coord_scale=scales["indoor"])

    layout = ("released <root>/{train,val}/<scene>"
              if tbc.is_split_foldered(args.scannet_root) else "flat <root>/<scene>")
    tbc.log("ScanNet:       %d train / %d val scenes from %s (%s)"
            % (len(indoor_train), len(indoor_val), args.scannet_root, layout))

    train["indoor"] = tbc.build_indoor(
        indoor_train, root=args.scannet_root, split="train",
        transform=indoor_train_transform, use_random_clicks=False, **common)
    val["indoor"] = tbc.build_indoor(
        indoor_val, root=args.scannet_root, split="val",
        transform=indoor_val_transform, use_random_clicks=False,
        use_centroid=True, **common)

    outdoor_train_transform, out_train_patches = build_transform_outdoor(
        "train", out_domain, grids["outdoor"], args,
        coord_scale=scales["outdoor"])
    outdoor_val_transform, _ = build_transform_outdoor(
        "val", out_domain, grids["outdoor"], args,
        coord_scale=scales["outdoor"])

    sk_common = dict(common)
    sk_common.update(root=args.semantickitti_root,
                     things_only=not args.include_stuff)

    train["outdoor"] = SemanticKITTIFrames(
        outdoor_train, split="train", transform=outdoor_train_transform,
        use_random_clicks=False, **sk_common)
    val["outdoor"] = SemanticKITTIFrames(
        outdoor_val, split="val", transform=outdoor_val_transform,
        use_random_clicks=False, use_centroid=True, **sk_common)

    tbc.log("SemanticKITTI: %d train / %d val frames from %s"
            % (len(outdoor_train), len(outdoor_val), args.semantickitti_root))
    tbc.log("  instances: %s"
            % ("things only (stuff -> panoptic 0)" if not args.include_stuff
               else "things AND stuff (--include-stuff)"))
    tbc.log("  grids: indoor %.3f / outdoor %.3f  (each domain on its own, "
            "native geometry)" % (grids["indoor"], grids["outdoor"]))

    label_dict = {
        tbc.INDOOR_CONDITION: val["indoor"].class_labels(),
        OUTDOOR_CONDITION: val["outdoor"].class_labels(),
    }
    tbc.log("conditions: %s" % ", ".join(
        "%s (%d classes)" % (k, len(v)) for k, v in label_dict.items()))
    return train, val, label_dict


def get_args():
    """tbc's parser plus this script's three extra flags.

    The extras are stripped from argv first so tbc's parser never sees them;
    everything else is forwarded verbatim, and tbc's own -h still works.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--semantickitti-root", default=SEMANTICKITTI_ROOT)
    pre.add_argument("--include-stuff", action="store_true", default=False)
    pre.add_argument("--pdnorm", action="store_true", default=False,
                     help="re-enable PDNorm; this script defaults it OFF")
    mine, rest = pre.parse_known_args()

    saved = sys.argv
    sys.argv = [saved[0]] + rest
    try:
        args = tbc.get_args()
    finally:
        sys.argv = saved

    args.semantickitti_root = mine.semantickitti_root
    args.include_stuff = mine.include_stuff
    # The default is inverted relative to tbc on purpose: a file called
    # ..._scannet_semantickitti with PDNorm silently ON would be measuring the
    # opposite of what its name claims.
    args.use_pdnorm = mine.pdnorm
    # tbc.get_args() runs this check against ITS use_pdnorm, which is still the
    # parser default at that point because the flag above is applied after.
    # Re-run it here so the inverted default cannot smuggle a forced arm past
    # it: with no PDNorm there are no branches, so there is nothing to force.
    if not args.use_pdnorm and args.force_domain != "native":
        raise SystemExit(
            "PDNorm is OFF (this script's default; pass --pdnorm to change it), "
            "so there are no domain branches for --force-domain %s to force. "
            "Run it with --force-domain native." % args.force_domain)
    return args


def main():
    args = get_args()
    if args.summarize:
        tbc.summarize(args.plot_dir)
        return
    if not os.path.isdir(args.semantickitti_root):
        raise SystemExit("SemanticKITTI root not found: %s"
                         % args.semantickitti_root)
    if not os.path.isdir(args.scannet_root):
        raise SystemExit("ScanNet root not found: %s" % args.scannet_root)

    # train() resolves build_datasets from module globals at call time, so this
    # assignment is what redirects the outdoor half.  Nothing is edited on disk.
    tbc.build_datasets = build_datasets

    tbc.ddp_setup()
    try:
        tbc.log("=" * 70)
        tbc.log("ScanNet + SemanticKITTI, %s"
                % ("PDNorm ON" if args.use_pdnorm
                   else "PLAIN BatchNorm1d/LayerNorm (PDNorm OFF) -- both "
                        "domains share every norm parameter"))
        tbc.log("=" * 70)
        tbc.train(args)
    finally:
        if tbc.WORLD > 1:
            tbc.dist.destroy_process_group()


if __name__ == "__main__":
    main()
