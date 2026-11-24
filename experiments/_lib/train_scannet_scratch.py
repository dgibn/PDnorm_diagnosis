#!/usr/bin/env python
"""
train_scannet_scratch.py -- SNAP from scratch, plain BatchNorm, one domain.

What this is
------------
The ScanNet twin of experiments/_lib/train_semantickitti_scratch.py: random init, NO
PDNorm (plain BatchNorm1d / LayerNorm, `point.domain` never read), ScanNet
only.  Loss is logged and prompted mask mIoU is measured on a frozen val subset
before and after training.  The protocol -- lr, schedule, clip, batch, steps,
the before/after mIoU definition -- is held identical to the SemanticKITTI run
so the two baselines can be read side by side.

Why it is a separate script
---------------------------
Same reason the SemanticKITTI one is: train_branch_conflict.py's loop exists to
take a cosine between an INDOOR and an OUTDOOR gradient, and with one domain
there is no second gradient to take it against.  This reuses that script's
proven pieces -- build_model(), indoor_transform(), ScanNetSplit, forward_loss(),
prompted_miou(), one_sample(), the checkpoint helpers -- and keeps its own loop.
train_branch_conflict.py is imported, never modified.

Why this is so much shorter than the SemanticKITTI twin
-------------------------------------------------------
That script had to override get_data() twice over: the shipped loader looks for
SemanticKITTI labels at velodyne->labels/.bin->.txt read by np.loadtxt when the
release ships binary .label files, and SemanticKITTI encodes stuff with a zero
upper half-word, which makes the whole road one instance.  Neither applies here.

  * ScanNet under /scratch/gupta.divyam/scannet_pointcept/scannet is already in
    the released <root>/{train,val}/<scene>/*.npy layout that the stock
    ScanNetDataset.get_data() reads, so only the file LISTING changes -- which
    is exactly what ScanNetSplit (train_branch_conflict.py:557) already does,
    and why it exists: get_data_list() is an os.listdir(), so without a split
    file the official 1,201/312 split is not applied and scene order is
    filesystem order, which is not reproducible across machines.

  * ScanNet stores instances as a per-point id with -1 for unannotated, and
    process_data() (datasets/scannet.py:147-175) already drops -1 and masks to
    `segment != -1`.  There is no stuff-as-one-instance trap to work around, so
    there is no --include-stuff flag here: upstream's instance definition is
    used as released.

    One consequence worth stating, since it is NOT the same convention as the
    SemanticKITTI run: ScanNet annotates `wall` and `floor` as instances, and
    upstream only excludes them under run_openvocab_eval.  That is left alone,
    so an "instance" here includes the room shell, while over on SemanticKITTI
    stuff was mapped out.  The two mIoU numbers are each valid against their own
    dataset's instance definition and should not be differenced.

What the mIoU number is
-----------------------
prompted_miou() prompts with one group per GROUND-TRUTH instance (centroid plus
num_object_points-1 points on that instance, the --use_centroid eval protocol),
and scores the predicted mask against that instance.  It is NOT the
segment-everything mIoU of mIOUS.ipynb, which has to find the instances as well
as segment them and scores far lower.  Only before-vs-after within this script
is comparable.

Geometry
--------
--grid defaults to 0.02, which is what conf_input/scannet.py:33 itself uses, the
same way the SemanticKITTI run used that config's own 0.05.  Each dataset runs
at its own upstream geometry rather than at a shared number neither was tuned
for.

Running it
----------
    sbatch train_scannet_scratch.sh
    sbatch train_scannet_scratch.sh --steps 30 --tag sn_smoke --val-limit 2

Single process, one GPU; train_branch_conflict.py's DDP path is not wired up
here, for the reason its twin gives -- WORLD stays 1 and every collective in the
imported module is a no-op.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Imported, never modified.  Everything taken from here is a function this
# script calls; no global of that module is reassigned.
import train_branch_conflict as tbc


SCANNET_ROOT = "/scratch/gupta.divyam/scannet_pointcept/scannet"
SPLIT_DIR = "/scratch/gupta.divyam/SNAP/splits/scannet"
CONDITION = "ScanNet"   # keys label_dict / the CLIP text features
DOMAIN = "Indoor"       # unread when PDNorm is off; set for the record


# --------------------------------------------------------------------------- #
# Transforms and datasets                                                      #
# --------------------------------------------------------------------------- #


def build_transform(split, args):
    """conf_input/scannet.py's transform, patched the way tbc patches it.

    Unlike the SemanticKITTI twin there is no condition re-labelling to do:
    indoor_transform() already sets condition="ScanNet" (INDOOR_CONDITION), and
    the data really is ScanNet.  The condition has to match the label_dict key,
    because forward_loss() indexes the CLIP text features with
    sample["condition"][0].
    """
    return tbc.indoor_transform(
        split, DOMAIN, args.grid, args.point_max, args.keep_features,
        elastic=not args.no_elastic)


def build_datasets(args):
    common = dict(
        num_prompt_points=args.num_prompt_points,
        num_object_points=args.num_object_points,
        test_mode=False,
        test_cfg=None,
    )

    train_scenes = tbc.read_scene_list(args.train_list)
    val_scenes = tbc.read_scene_list(args.val_list)
    # The val list is a frozen subset written at even stride over the official
    # val split; --val-limit is a cap on top of it for a smoke test, not a way
    # to define the set.
    if args.val_limit:
        val_scenes = val_scenes[:args.val_limit]

    # ScanNet's train and val scenes live in different folders and the official
    # lists are disjoint, so this cannot fire the way it can on SemanticKITTI
    # (one sequence, hand-cut).  Checked anyway: a leak here would silently
    # score the model on what it trained on.
    held_out = set(val_scenes)
    dropped = [s for s in train_scenes if s in held_out]
    train_scenes = [s for s in train_scenes if s not in held_out]
    if dropped:
        tbc.log("dropped %d train scenes that appear in the val list" % len(dropped))

    train_t, train_patches = build_transform("train", args)
    val_t, val_patches = build_transform("val", args)

    if not tbc.is_split_foldered(args.root):
        raise SystemExit(
            "%s is not the released <root>/{train,val}/<scene> layout.\n"
            "Point --root at the preprocessed ScanNet (tools/preprocess_scannet.py)."
            % args.root)

    train_set = tbc.build_indoor(
        train_scenes, root=args.root, split="train", transform=train_t,
        use_random_clicks=False, **common)
    val_set = tbc.build_indoor(
        val_scenes, root=args.root, split="val", transform=val_t,
        use_random_clicks=False, use_centroid=True, **common)

    tbc.log("ScanNet: %d train / %d val scenes from %s"
            % (len(train_scenes), len(val_scenes), args.root))
    tbc.log("  instances: upstream definition (instance.npy, -1 dropped, "
            "masked to segment != -1); wall/floor included")

    label_dict = {CONDITION: val_set.class_labels()}
    return train_set, val_set, label_dict, {"train": train_patches, "val": val_patches}


# --------------------------------------------------------------------------- #
# Training                                                                     #
# --------------------------------------------------------------------------- #


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        tbc.log("WARNING: no GPU visible -- this will be unusably slow.")
    tbc.set_seed(args.seed)

    train_set, val_set, label_dict, patches = build_datasets(args)
    model = tbc.build_model(args, device)
    core = tbc.unwrap(model)

    if args.no_text_loss:
        tbc.log("text loss disabled: CLIP is not loaded")
        zero = torch.zeros((), device=device)
        core.text_loss = lambda *a, **k: zero
        text_features = {c: None for c in label_dict}
    else:
        text_features = tbc.clip_text_features(label_dict, device, args.amp)

    def evaluate(when):
        tbc.log("\nmIoU %s training" % when)
        out = tbc.prompted_miou(core, val_set, device, args)
        tbc.log("  %s over %d instances" % (tbc.fmt(out["miou"]), out["n_instances"]))
        model.train()
        return out

    miou_before = evaluate("before")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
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
            tbc.log("auto-resumed %s at step %d" % (args.save_ckpt, start_step))

    loss_hist = []
    skipped = {"empty": 0, "oom": 0}
    # The SemanticKITTI run lost 13,832 of 15,000 steps to a sustained OOM that
    # began at step 285 and never recovered, and nothing in its log said so until
    # the end.  Record where the OOMs fall, so a repeat here is visible from the
    # JSON instead of having to be counted out of the log.
    oom_steps = []
    consecutive_oom = 0
    aborted_at = None
    t0 = time.perf_counter()

    tbc.log("\n%d optimizer steps, batch 1, lr %g (warmup %.0f%%), %s norms, "
            "FROM SCRATCH" % (args.steps, args.lr, 100 * args.warmup_pct,
                              "PDNorm" if args.use_pdnorm else "plain BatchNorm/LayerNorm"))

    model.train()
    for step in range(start_step, args.steps):
        idx = step % len(train_set)

        sample = tbc.one_sample(train_set, idx, device)
        # A scene whose instances were all dropped by the augmentations carries
        # no supervision -- see one_sample()'s docstring.
        if sample is None or sample["point"].shape[0] == 0:
            skipped["empty"] += 1
            if skipped["empty"] <= 5 or skipped["empty"] % 100 == 0:
                tbc.log("  step %d: no prompts, skipped (%d so far)"
                        % (step, skipped["empty"]))
            del sample
            continue

        model.zero_grad(set_to_none=True)
        oom = False
        oom_msg = ""
        # Bound before the try so the cleanup below can clear them even when the
        # forward is what raised.  forward_loss returns
        # (loss, loss_dict, seg_logits); `seg_logits` is a prompts x points
        # tensor carrying the autograd graph, so the throwaway `_` of the
        # original pinned MORE memory than `loss` did.
        loss = loss_dict = seg_logits = None
        try:
            with autocast(enabled=args.amp):
                loss, loss_dict, seg_logits = tbc.forward_loss(
                    model, sample, text_features, args)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_value = float(loss.detach())
        except torch.cuda.OutOfMemoryError as exc:
            oom = True
            loss_value = float("nan")
            oom_msg = str(exc).split("\n")[0][:300]
        # THE FIX (Nov 2).  Unless these are cleared, a forward that OOMs never
        # rebinds them, so the previous step's graph stays pinned and every
        # later forward has less memory -- the lock-in that cost the Oct 29
        # SemanticKITTI run 14,704 consecutive steps.  This run never OOM'd, so
        # the bug was dormant here, not absent.
        loss = loss_dict = seg_logits = None

        if oom:
            skipped["oom"] += 1
            oom_steps.append(step)
            model.zero_grad(set_to_none=True)
            del sample
            torch.cuda.empty_cache()
            alloc = torch.cuda.memory_allocated() / 2**30
            resv = torch.cuda.memory_reserved() / 2**30
            peak = torch.cuda.max_memory_allocated() / 2**30
            free_b, total_b = torch.cuda.mem_get_info()
            consecutive_oom += 1
            # One line per OOM is what made the SemanticKITTI log 13,832 lines
            # long and the failure invisible until it was over.
            if (skipped["oom"] <= 10 or skipped["oom"] % 100 == 0
                    or consecutive_oom in (50, 100, 500)):
                tbc.log("  step %d: OOM (%d total, %d consecutive) | "
                        "alloc %.2f GiB  reserved %.2f GiB  peak %.2f GiB | "
                        "free %.2f / %.2f GiB | %s"
                        % (step, skipped["oom"], consecutive_oom,
                           alloc, resv, peak,
                           free_b / 2**30, total_b / 2**30, oom_msg))
            torch.cuda.reset_peak_memory_stats()
            if args.abort_after_oom and consecutive_oom >= args.abort_after_oom:
                tbc.log("\nABORTING: %d consecutive OOM steps." % consecutive_oom)
                aborted_at = step
                break
            continue
        consecutive_oom = 0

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

        loss_hist.append((step, loss_value))
        if step % args.log_every == 0:
            tbc.log("step %5d/%d  loss %.4f  lr %.2e  (%.1fs)  [%d done, %d oom]"
                    % (step, args.steps, loss_value,
                       scheduler.get_last_lr()[0], time.perf_counter() - t0,
                       len(loss_hist), skipped["oom"]))
        if args.save_ckpt and args.save_every > 0 and step > start_step \
                and step % args.save_every == 0:
            tbc.save_checkpoint(core, optimizer, scheduler, step, args, args.save_ckpt)
            tbc.log("  checkpoint @ step %d -> %s" % (step, args.save_ckpt))
            # A job that dies at hour 5 should still leave a usable loss trace.
            os.makedirs(args.plot_dir, exist_ok=True)
            with open(os.path.join(args.plot_dir,
                                   "scannet_%s_partial.json" % args.tag), "w") as f:
                json.dump(dict(tag=args.tag, step=step, loss=loss_hist,
                               skipped=skipped, miou_before=miou_before),
                          f, default=str)
        del sample

    miou_after = evaluate("after")

    if args.save_ckpt:
        tbc.save_checkpoint(core, optimizer, scheduler, args.steps, args, args.save_ckpt)
        tbc.log("checkpoint -> %s" % args.save_ckpt)

    result = dict(
        tag=args.tag,
        dataset="ScanNet",
        condition=CONDITION,
        domain=DOMAIN,
        use_pdnorm=args.use_pdnorm,
        norms=("PDNorm (4 branches)" if args.use_pdnorm
               else "plain BatchNorm1d / LayerNorm"),
        from_scratch=True,
        steps=args.steps,
        # Steps that actually updated the weights, which is NOT args.steps when
        # anything was dropped -- the figure that the SemanticKITTI JSON made
        # you compute by hand.
        steps_taken=len(loss_hist),
        elapsed_s=round(time.perf_counter() - t0, 1),
        config={k: v for k, v in sorted(vars(args).items())},
        transform_source="conf_input/%s.py" % tbc.INDOOR_CONFIG,
        transform_patches=patches,
        n_train=len(train_set.get_data_list()),
        n_val=len(val_set.get_data_list()),
        skipped=skipped,
        first_oom_step=(oom_steps[0] if oom_steps else None),
        oom_steps=oom_steps[:2000],
        aborted_at=aborted_at,
        loss=loss_hist,
        miou_before=miou_before,
        miou_after=miou_after,
    )
    os.makedirs(args.plot_dir, exist_ok=True)
    out = os.path.join(args.plot_dir, "scannet_%s.json" % args.tag)
    with open(out, "w") as f:
        json.dump(result, f, indent=2, default=str)
    tbc.log("results -> %s" % out)
    if skipped["empty"] or skipped["oom"]:
        tbc.log("skipped steps: %d empty-prompt, %d OOM (first OOM at step %s); "
                "%d of %d steps actually updated the weights"
                % (skipped["empty"], skipped["oom"],
                   oom_steps[0] if oom_steps else "-",
                   len(loss_hist), args.steps - start_step))

    plot_run(result, args.plot_dir)
    return result


# --------------------------------------------------------------------------- #
# Figure                                                                       #
# --------------------------------------------------------------------------- #

INK = "#1f2328"
INK_2 = "#57606a"
ACCENT = "#2f6f9f"


def plot_run(result, plot_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loss = result["loss"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2),
                                 gridspec_kw=dict(width_ratios=[2.4, 1]))

    if loss:
        steps = [s for s, _ in loss]
        vals = [v for _, v in loss]
        ax.plot(steps, vals, lw=0.6, color=ACCENT, alpha=0.3)
        # Running mean over 50 steps: the per-step loss is one scene, and the
        # scene-to-scene spread is wider than anything the schedule does.
        w = max(1, min(50, len(vals) // 10))
        if w > 1:
            kern = np.ones(w) / w
            smooth = np.convolve(vals, kern, mode="valid")
            ax.plot(steps[w - 1:], smooth, lw=1.6, color=ACCENT,
                    label="running mean (%d steps)" % w)
            ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    # The x axis is the step counter, so a run that dropped steps shows as a
    # trace that stops short of args.steps.  Say so rather than letting the gap
    # read as "training finished".
    if result["steps_taken"] < result["steps"]:
        ax.axvspan(result["first_oom_step"] or 0, result["steps"],
                   color="#d1242f", alpha=0.06)
        ax.set_xlim(0, result["steps"])
        ax.text(0.98, 0.95,
                "%d/%d steps updated weights\n%d dropped to OOM from step %s"
                % (result["steps_taken"], result["steps"],
                   result["skipped"]["oom"], result["first_oom_step"]),
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                color="#d1242f")
    ax.set_xlabel("step", color=INK_2, fontsize=9)
    ax.set_ylabel("training loss", color=INK_2, fontsize=9)
    ax.set_title("ScanNet from scratch  ·  %s" % result["norms"],
                 loc="left", fontsize=10, color=INK, pad=8)

    before = result["miou_before"]["miou"]
    after = result["miou_after"]["miou"]
    vals = [0.0 if before is None else before, 0.0 if after is None else after]
    bars = bx.bar(["before", "after"], vals,
                  color=["#c7d7e3", ACCENT], width=0.55)
    for b, v, d in zip(bars, vals, (result["miou_before"], result["miou_after"])):
        bx.text(b.get_x() + b.get_width() / 2, v,
                "%s\n%d inst." % (tbc.fmt(d["miou"]), d["n_instances"]),
                ha="center", va="bottom", fontsize=8, color=INK)
    bx.set_ylabel("prompted mask mIoU", color=INK_2, fontsize=9)
    bx.set_ylim(0, max(vals + [0.05]) * 1.35)
    bx.set_title("val mIoU, %d scenes" % result["n_val"],
                 loc="left", fontsize=10, color=INK, pad=8)

    for a in (ax, bx):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK_2, labelsize=8)

    fig.tight_layout()
    path = os.path.join(plot_dir, "scannet_%s.png" % result["tag"])
    fig.savefig(path, dpi=160)
    plt.close(fig)
    tbc.log("figure -> %s" % path)


# --------------------------------------------------------------------------- #
# Arguments                                                                    #
# --------------------------------------------------------------------------- #


def get_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--tag", default="sn_scratch_bn", help="name for this run's outputs")

    # Data
    p.add_argument("--root", default=SCANNET_ROOT)
    p.add_argument("--train-list",
                   default=os.path.join(SPLIT_DIR, "scannetv2_train.txt"))
    p.add_argument("--val-list",
                   default=os.path.join(SPLIT_DIR, "scannetv2_val_fixed32.txt"))
    p.add_argument("--val-limit", type=int, default=0,
                   help="cap the val set on top of the list, for a smoke test")
    p.add_argument("--grid", type=float, default=0.02,
                   help="conf_input/scannet.py's own value")
    p.add_argument("--point-max", type=int, default=102400)
    p.add_argument("--keep-features", action="store_true", default=False,
                   help="drop the DropDataKey steps so `color`/`normal` survive; "
                        "upstream zeroes them (see indoor_transform's docstring)")
    p.add_argument("--no-elastic", action="store_true", default=False,
                   help="remove ElasticDistortion from the train transform")

    # Norms.  Default is the point of this script.
    p.add_argument("--no-pdnorm", dest="use_pdnorm", action="store_false",
                   default=False, help=argparse.SUPPRESS)
    p.add_argument("--pdnorm", dest="use_pdnorm", action="store_true",
                   help="use PDNorm instead of plain BatchNorm/LayerNorm")

    # Optimisation.  Held identical to the SemanticKITTI run.
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-pct", type=float, default=0.03)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", default=False)
    p.add_argument("--no-amp", dest="amp", action="store_false")

    # Prompts / loss
    p.add_argument("--num-prompt-points", type=int, default=8)
    p.add_argument("--num-object-points", type=int, default=5)
    p.add_argument("--clicks", type=int, default=3)
    p.add_argument("--iterative", action="store_true", default=False)
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument("--eval-chunk", type=int, default=8)
    p.add_argument("--no-text-loss", action="store_true", default=False)
    p.add_argument("--use-aux-loss", action="store_true", default=True)
    p.add_argument("--no-aux-loss", dest="use_aux_loss", action="store_false")
    p.add_argument("--use-localized-loss", action="store_true", default=True)
    p.add_argument("--no-localized-loss", dest="use_localized_loss",
                   action="store_false")

    # Bookkeeping
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--abort-after-oom", type=int, default=500,
                   help="stop after this many CONSECUTIVE OOM steps; 0 disables.")
    p.add_argument("--save-ckpt", default=None)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--auto-resume", action="store_true", default=False)
    p.add_argument("--plot-dir", default=os.path.join(tbc.REPO, "plots"))

    args = p.parse_args()
    # build_model() and save_checkpoint() read these; this script never
    # routes by domain, so they are fixed rather than exposed.
    args.resume = None          # from scratch, always
    args.scratch = True
    args.force_domain = "none (single-domain)"
    return args


def main():
    args = get_args()
    tbc.log("ScanNet from scratch, %s"
            % ("PDNorm" if args.use_pdnorm else "plain BatchNorm/LayerNorm"))
    train(args)


if __name__ == "__main__":
    main()
