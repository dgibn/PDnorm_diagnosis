#!/usr/bin/env python
"""
train_semantickitti_scratch.py -- SNAP from scratch, plain BatchNorm, one domain.

What this is
------------
A single-domain training baseline: random init, NO PDNorm (plain BatchNorm1d /
LayerNorm, `point.domain` never read), SemanticKITTI only.  Loss is logged and
prompted mask mIoU is measured on a frozen val subset before and after training.

Why it is a separate script rather than a flag on train_branch_conflict.py
--------------------------------------------------------------------------
That script's entire instrumentation is a cosine between an INDOOR gradient and
an OUTDOOR gradient, taken every --conflict-every steps.  With one domain there
is no second gradient, so the probe, its heatmap, its ranked bar chart and the
pdnorm[...] rows all have nothing to measure.  Rather than thread a
single-domain special case through a loop whose every branch assumes two, this
reuses that script's proven pieces -- the model builder, the transform patchers,
forward_loss(), prompted_miou(), the collate and checkpoint helpers -- and
keeps its own loop.  train_branch_conflict.py is imported, never modified, so
the existing runs and their result JSONs are untouched.

What "only BatchNorm" means here
--------------------------------
--no-pdnorm is the default below.  SNAP passes use_pdnorm straight through as
pdnorm_bn/pdnorm_ln (src/snap.py:83), so the backbone is built with plain
nn.BatchNorm1d(eps=1e-3, momentum=0.01) and nn.LayerNorm instead of the
domain-conditioned pair -- one set of norm statistics, one affine, and the
4-way per-domain ModuleList gone entirely.

Note this is a distinction without a difference for a single-domain run: PDNorm
with every sample on one branch IS a plain norm layer, because PDNorm's inner
layers are constructed with exactly those arguments
(src/ptv3_backbone_domain.py:841-863) and `adaptive=False` leaves the modulation
path off.  --pdnorm is kept as an option only so the two can be compared
directly; it should reproduce this run up to the RNG shift that building four
norm branches instead of one causes at init.

Two decisions about the data, both forced by what is on disk
------------------------------------------------------------
1. LABEL FORMAT.  datasets/semantic_kitti.py:99 looks for labels at
   velodyne->labels, .bin->.txt and reads them with np.loadtxt.  The official
   release -- and what is at /scratch/gupta.divyam/SemanticKITTI -- ships
   binary `.label` files of uint32, one per point.  The shipped path would not
   only fail to find them, it would then leave `panoptic_label` unassigned and
   raise UnboundLocalError rather than reporting a missing file.  get_data() is
   overridden below to read the binary form: `label & 0xFFFF` is the semantic
   id, `label >> 16` the instance id.

2. STUFF.  SemanticKITTI sets the upper 16 bits to 0 for stuff, so the full
   label of every road point is the same small nonzero number.  Handed to
   SemanticKITTIDataset.process_data() unfiltered, which groups by unique
   panoptic value and skips only 0, the whole road becomes one instance -- the
   same trap CLAUDE.md records for KITTI-360, and the reason _KITTI360Base maps
   stuff to panoptic 0 (train_branch_conflict.py:676-740).  This does the same,
   so "instance" means the same thing in both and the mIoU numbers sit on the
   same footing.  --include-stuff turns it off.

   Measured on the first split frame (sequence 00, frame 000007): 122,765
   points, 6.2% carrying a nonzero instance id, 15 thing instances, over
   semantic ids 10 (car), 20 (other-vehicle) and 255 (moving-motorcyclist).

What the mIoU number is
-----------------------
prompted_miou() prompts with one group per GROUND-TRUTH instance (centroid plus
num_object_points-1 points on that instance) and scores the predicted mask
against that instance.  It is NOT the segment-everything mIoU of mIOUS.ipynb,
which has to find the instances as well as segment them and scores far lower.
Only before-vs-after within this script is comparable.

Running it
----------
    sbatch train_semantickitti_scratch.sh
    sbatch train_semantickitti_scratch.sh --steps 4000     # args pass through

Single process, one GPU.  train_branch_conflict.py's DDP path is not wired up
here: its allreduce_grads() is exact only because every rank runs the same
domain in a step, which is trivially true with one domain, but the drive
rotation and the probe barriers it interleaves are not, and a baseline is not
worth that surface.  WORLD stays 1 and every collective in the imported module
is a no-op.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # experiments/_lib/ -> SNAP
if REPO not in sys.path:
    sys.path.insert(0, REPO)
TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import torch
from torch.cuda.amp import GradScaler, autocast

# Imported, never modified.  Everything taken from here is a function this
# script calls; no global of that module is reassigned.
import train_branch_conflict as tbc
from datasets.semantic_kitti import SemanticKITTIDataset


SEMANTICKITTI_ROOT = "/scratch/gupta.divyam/SemanticKITTI"
SPLIT_DIR = "/scratch/gupta.divyam/SNAP/splits/semantickitti"
CONDITION = "SemanticKITTI"   # keys label_dict / the CLIP text features
DOMAIN = "Outdoor"            # unread when PDNorm is off; set for the record


# --------------------------------------------------------------------------- #
# Dataset                                                                      #
# --------------------------------------------------------------------------- #


class SemanticKITTIFrames(SemanticKITTIDataset):
    """A fixed list of SemanticKITTI frames, given as paths relative to root.

    The split files hold entries like

        dataset/sequences/00/velodyne/000007.bin

    which is exactly the layout SemanticKITTIDataset.get_data_list() builds for
    itself when it walks whole sequences; only the selection differs, so
    get_data_list() is the single override needed for the listing.  get_data()
    is overridden for the label format -- see the module docstring.
    """

    def __init__(self, frames, root=SEMANTICKITTI_ROOT, things_only=True, **kwargs):
        self._frames = list(frames)
        self._root = root
        self._things_only = things_only
        # learning_map is a plain dict of python ints; vectorising the lookup
        # once here keeps get_data() off np.vectorize, which rebuilds its
        # dispatch table on every call and shows up in the profile on a 120k
        # point sweep.
        self._lut = None
        super().__init__(data_root=root, **kwargs)

    def _lookup(self, sem):
        if self._lut is None:
            hi = max(self.learning_map) + 1
            lut = np.full(hi, self.ignore_index, dtype=np.int32)
            for k, v in self.learning_map.items():
                lut[k] = v
            self._lut = lut
        out = np.full(sem.shape, self.ignore_index, dtype=np.int32)
        inb = sem < len(self._lut)
        out[inb] = self._lut[sem[inb]]
        return out

    def get_data_list(self):
        return [os.path.join(self._root, f) for f in self._frames]

    def get_data_name(self, idx):
        path = self.data_list[idx % len(self.data_list)]
        parts = path.split(os.sep)
        # .../sequences/<seq>/velodyne/<frame>.bin -> "<seq>_<frame>"
        return "%s_%s" % (parts[-3], os.path.splitext(parts[-1])[0])

    def get_data(self, idx):
        path = self.data_list[idx % len(self.data_list)]
        label_path = path.replace("velodyne", "labels").replace(".bin", ".label")

        scan = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        label = np.fromfile(label_path, dtype=np.uint32)
        if len(label) != len(scan):
            raise RuntimeError(
                "%s: %d labels against %d points" % (label_path, len(label), len(scan))
            )

        semantic = (label & 0xFFFF).astype(np.int64)
        instance = (label >> 16).astype(np.int64)
        segment = self._lookup(semantic)

        if self._things_only:
            # Stuff (instance id 0) -> panoptic 0, which process_data() skips.
            panoptic = np.where(instance > 0, label.astype(np.int64), 0)
        else:
            panoptic = label.astype(np.int64)
        # A point with no instance carries no supervision for a prompted mask,
        # so its class label would only widen the semantic head's target
        # without ever being promptable.  _KITTI360Base does the same.
        segment[panoptic == 0] = self.ignore_index

        return dict(
            coord=scan[:, :3].astype(np.float32),
            strength=scan[:, 3].reshape(-1, 1).astype(np.float32),
            segment=segment,
            panoptic=panoptic,
        )


def read_frame_list(path):
    """A split file -> velodyne paths relative to the dataset root.

    '#' comments are skipped, matching read_scene_list() in
    train_branch_conflict.py -- the *_val_fixed32.txt lists carry a header line
    saying how they were drawn, and without this it is read as a frame path.
    """
    with open(path) as f:
        return [ln.strip() for ln in f
                if ln.strip() and not ln.lstrip().startswith("#")]


# --------------------------------------------------------------------------- #
# Transforms and datasets                                                      #
# --------------------------------------------------------------------------- #


def build_transform(split, args):
    """conf_input/semantic_kitti.py's transform, patched the same way
    train_branch_conflict.py patches it, then re-labelled.

    outdoor_transform() sets condition="KITTI-360" because that is what its
    outdoor stream is.  Here the data really is SemanticKITTI -- which is what
    the config itself says upstream (conf_input/semantic_kitti.py:27) -- so the
    condition is set back.  It has to match the label_dict key, because
    forward_loss() indexes the CLIP text features with sample["condition"][0].
    """
    t, patches = tbc.outdoor_transform(
        split, DOMAIN, args.grid, args.point_max, args.keep_features)
    tbc._set_add(t, "condition", CONDITION, patches)
    return t, patches


def build_datasets(args):
    common = dict(
        num_prompt_points=args.num_prompt_points,
        num_object_points=args.num_object_points,
        test_mode=False,
        test_cfg=None,
        things_only=not args.include_stuff,
        root=args.root,
    )

    train_frames = read_frame_list(args.train_list)
    val_frames = read_frame_list(args.val_list)
    # The val list is a frozen subset written at even stride over the official
    # val sequence (08); --val-limit is a cap on top of it for a smoke test,
    # not a way to define the set.
    if args.val_limit:
        val_frames = val_frames[:args.val_limit]

    held_out = set(val_frames)
    dropped = [f for f in train_frames if f in held_out]
    train_frames = [f for f in train_frames if f not in held_out]
    if dropped:
        tbc.log("dropped %d train frames that appear in the val list" % len(dropped))

    train_t, train_patches = build_transform("train", args)
    val_t, val_patches = build_transform("val", args)

    train_set = SemanticKITTIFrames(
        train_frames, split="train", transform=train_t,
        use_random_clicks=False, **common)
    val_set = SemanticKITTIFrames(
        val_frames, split="val", transform=val_t,
        use_random_clicks=False, use_centroid=True, **common)

    tbc.log("SemanticKITTI: %d train / %d val frames from %s"
            % (len(train_frames), len(val_frames), args.root))
    tbc.log("  instances: %s" % ("things only (stuff -> panoptic 0)"
                                 if not args.include_stuff
                                 else "things AND stuff (--include-stuff)"))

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
        # A sweep whose things were all dropped by RandomDropout/SphereCrop
        # carries no supervision -- see one_sample()'s docstring.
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
        # Bound before the try so the cleanup below can clear them unconditionally,
        # even when the forward is what raised.  forward_loss returns
        # (loss, loss_dict, seg_logits) -- `seg_logits` is a prompts x points
        # tensor carrying the whole autograd graph, so the throwaway `_` of the
        # old code pinned MORE memory than `loss` did.  See the cleanup note.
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
            # The Oct 29 run threw this away 13,832 times, which is why its
            # failure could not be diagnosed from the log.
            oom_msg = str(exc).split("\n")[0][:300]
        # THE FIX (Nov 2).  These three locals outlive the iteration unless they
        # are cleared here.  On a successful step that is merely wasteful; on an
        # OOM it is fatal, because a forward that raises never rebinds them, so
        # the PREVIOUS step's graph stays pinned, leaving less memory for the
        # next forward, which then also OOMs and also fails to rebind -- a state
        # that cannot be left.  That is the Oct 29 run: fine to step 295, then
        # 14,704 consecutive OOMs.  empty_cache() cannot help, because the memory
        # is referenced, not cached.
        loss = loss_dict = seg_logits = None

        if oom:
            skipped["oom"] += 1
            oom_steps.append(step)
            model.zero_grad(set_to_none=True)
            del sample
            torch.cuda.empty_cache()
            # Measured AFTER the clear, so `allocated` is what is still
            # referenced by live tensors.  This is the decisive diagnostic:
            #   allocated high / climbing -> something of ours still holds it
            #   allocated low but free low -> another process owns the card
            alloc = torch.cuda.memory_allocated() / 2**30
            resv = torch.cuda.memory_reserved() / 2**30
            peak = torch.cuda.max_memory_allocated() / 2**30
            free_b, total_b = torch.cuda.mem_get_info()
            consecutive_oom += 1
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
                tbc.log("\nABORTING: %d consecutive OOM steps. The Oct 29 run "
                        "burned 57 minutes in this state. Last message: %s"
                        % (consecutive_oom, oom_msg))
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
            tbc.log("step %5d/%d  loss %.4f  lr %.2e  (%.1fs)"
                    % (step, args.steps, loss_value,
                       scheduler.get_last_lr()[0], time.perf_counter() - t0))
        if args.save_ckpt and args.save_every > 0 and step > start_step \
                and step % args.save_every == 0:
            tbc.save_checkpoint(core, optimizer, scheduler, step, args, args.save_ckpt)
            tbc.log("  checkpoint @ step %d -> %s" % (step, args.save_ckpt))
            # A job that dies at hour 5 should still leave a usable loss trace.
            os.makedirs(args.plot_dir, exist_ok=True)
            with open(os.path.join(args.plot_dir,
                                   "semantickitti_%s_partial.json" % args.tag), "w") as f:
                json.dump(dict(tag=args.tag, step=step, loss=loss_hist,
                               miou_before=miou_before), f, default=str)
        del sample

    miou_after = evaluate("after")

    if args.save_ckpt:
        tbc.save_checkpoint(core, optimizer, scheduler, args.steps, args, args.save_ckpt)
        tbc.log("checkpoint -> %s" % args.save_ckpt)

    result = dict(
        tag=args.tag,
        dataset="SemanticKITTI",
        condition=CONDITION,
        domain=DOMAIN,
        use_pdnorm=args.use_pdnorm,
        norms=("PDNorm (4 branches)" if args.use_pdnorm
               else "plain BatchNorm1d / LayerNorm"),
        from_scratch=True,
        steps=args.steps,
        # Steps that actually updated the weights, which is NOT args.steps when
        # anything was dropped -- the figure the Oct 29 JSON made you compute by
        # hand.
        steps_taken=len(loss_hist),
        first_oom_step=(oom_steps[0] if oom_steps else None),
        oom_steps=oom_steps[:2000],
        aborted_at=aborted_at,
        elapsed_s=round(time.perf_counter() - t0, 1),
        config={k: v for k, v in sorted(vars(args).items())},
        transform_source="conf_input/%s.py" % tbc.OUTDOOR_CONFIG,
        transform_patches=patches,
        n_train=len(train_set.get_data_list()),
        n_val=len(val_set.get_data_list()),
        skipped=skipped,
        loss=loss_hist,
        miou_before=miou_before,
        miou_after=miou_after,
    )
    os.makedirs(args.plot_dir, exist_ok=True)
    out = os.path.join(args.plot_dir, "semantickitti_%s.json" % args.tag)
    with open(out, "w") as f:
        json.dump(result, f, indent=2, default=str)
    tbc.log("results -> %s" % out)
    if skipped["empty"] or skipped["oom"]:
        tbc.log("skipped steps: %d empty-prompt, %d OOM"
                % (skipped["empty"], skipped["oom"]))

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
        # Running mean over 50 steps: the per-step loss is one scan, and the
        # scan-to-scan spread is wider than anything the schedule does.
        w = max(1, min(50, len(vals) // 10))
        if w > 1:
            kern = np.ones(w) / w
            smooth = np.convolve(vals, kern, mode="valid")
            ax.plot(steps[w - 1:], smooth, lw=1.6, color=ACCENT,
                    label="running mean (%d steps)" % w)
            ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    ax.set_xlabel("step", color=INK_2, fontsize=9)
    ax.set_ylabel("training loss", color=INK_2, fontsize=9)
    ax.set_title("SemanticKITTI from scratch  ·  %s" % result["norms"],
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
    bx.set_title("val mIoU, %d frames" % result["n_val"],
                 loc="left", fontsize=10, color=INK, pad=8)

    for a in (ax, bx):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK_2, labelsize=8)

    fig.tight_layout()
    path = os.path.join(plot_dir, "semantickitti_%s.png" % result["tag"])
    fig.savefig(path, dpi=160)
    plt.close(fig)
    tbc.log("figure -> %s" % path)


# --------------------------------------------------------------------------- #
# Arguments                                                                    #
# --------------------------------------------------------------------------- #


def get_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--tag", default="sk_scratch_bn", help="name for this run's outputs")

    # Data
    p.add_argument("--root", default=SEMANTICKITTI_ROOT)
    p.add_argument("--train-list",
                   default=os.path.join(SPLIT_DIR, "semantickitti_train.txt"))
    p.add_argument("--val-list",
                   default=os.path.join(SPLIT_DIR, "semantickitti_val_fixed32.txt"))
    p.add_argument("--val-limit", type=int, default=0,
                   help="cap the val set on top of the list, for a smoke test")
    p.add_argument("--include-stuff", action="store_true", default=False,
                   help="treat stuff as instances too -- see the module docstring")
    p.add_argument("--grid", type=float, default=0.05)
    p.add_argument("--point-max", type=int, default=102400)
    p.add_argument("--keep-features", action="store_true", default=False,
                   help="drop the DropDataKey steps so `strength` survives; "
                        "upstream zeroes it (conf_input/semantic_kitti.py:15)")

    # Norms.  Default is the point of this script.
    p.add_argument("--no-pdnorm", dest="use_pdnorm", action="store_false",
                   default=False, help=argparse.SUPPRESS)
    p.add_argument("--pdnorm", dest="use_pdnorm", action="store_true",
                   help="use PDNorm instead of plain BatchNorm/LayerNorm")

    # Optimisation
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-pct", type=float, default=0.03)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.005)
    p.add_argument("--amp", action="store_true", default=False)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--seed", type=int, default=42)

    # Prompting / loss, mirroring train_branch_conflict.py
    p.add_argument("--num-prompt-points", type=int, default=8)
    p.add_argument("--num-object-points", type=int, default=5)
    p.add_argument("--iterative", action="store_true", default=False)
    p.add_argument("--clicks", type=int, default=3)
    p.add_argument("--use-aux-loss", action="store_true", default=True)
    p.add_argument("--no-aux-loss", dest="use_aux_loss", action="store_false")
    p.add_argument("--use-localized-loss", action="store_true", default=True)
    p.add_argument("--no-localized-loss", dest="use_localized_loss",
                   action="store_false")
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument("--no-text-loss", action="store_true", default=False)

    # Checkpointing / output
    p.add_argument("--save-ckpt", default=None)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--auto-resume", action="store_true", default=False)
    p.add_argument("--eval-chunk", type=int, default=8)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--abort-after-oom", type=int, default=500,
                   help="stop after this many CONSECUTIVE OOM steps; 0 disables. "
                        "The Oct 29 run spent 57 minutes dropping 100%% of its "
                        "steps before finishing with nothing.")
    p.add_argument("--plot-dir", default=os.path.join(REPO, "plots"))

    args = p.parse_args()

    # build_model() and save_checkpoint() read these; this script never routes
    # by domain, so they are fixed rather than exposed.
    args.resume = None          # from scratch, always
    args.scratch = True
    args.force_domain = "none (single-domain)"
    return args


def main():
    args = get_args()
    train(args)


if __name__ == "__main__":
    main()
