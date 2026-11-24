#!/usr/bin/env python
"""Joint ScanNet+SemKITTI training that measures the domain conflict between the
REAL TRAINING GRADIENTS of consecutive steps, averaged into --bin-width bins.

Why this exists.  Every conflict number on disk (runs 04/08/09/10/11/12/13) is

    cos( grad L(ONE fixed val cloud, indoor), grad L(ONE fixed val cloud, outdoor) )

at theta(t), every 50 steps, from two EXTRA backward passes.  Two scenes, re-read
301 times: it answers "do the domains disagree at these weights", but each
reading is one draw from the data, which is why CLAUDE.md 4f has to warn that
single probes do not repeat (run 04 vs its replicate 10: +0.008 against -0.042
over the same 5k-11k window).

Here nothing extra is computed.  The joint stream already alternates ScanNet
(even steps) and SemKITTI (odd steps), so every consecutive pair of steps is one
indoor gradient and one outdoor gradient.  Each step's gradient is kept, cosined
against the previous step's, then discarded:

    pair at t:  cos( g(x_a, theta(t)),  g(x_b, theta(t+1)) ),  a,b = the two domains
    bin b    :  mean over the pairs starting in [b*W, (b+1)*W)

per module (244 of them) and whole-model.  At W=100 that is ~99 pairs per bin,
every one a distinct sample pair, for ZERO extra forward/backward passes.

WHAT THIS ESTIMATOR IS, EXACTLY -- two known differences from the old probe,
both measured here rather than argued about (see --calibrate-every):

  1. The two gradients are at theta(t) and theta(t+1), not at one theta, and the
     step between them was taken ALONG g1.  To first order that takes
     eta * g1^T H2 g1 off the dot product, i.e. a bias toward MORE apparent
     conflict.  Alternating the domain order does not cancel it: the second
     gradient is always the one measured after the move.
  2. Both gradients are train()-mode gradients, so each carries its own
     drop_path mask (drop_path=0.3, ptv3_backbone_domain.py:803, never
     overridden by SNAP) and at batch 1 that drops whole residual branches.
     Independent masks on both sides attenuate the cosine toward 0.

Neither is a defect -- this IS the conflict between the update directions the
optimizer actually applied -- but it means the absolute values are not
comparable to runs 04-13's probe numbers.  Within-run trends are.

To size both effects, every --calibrate-every steps the same pair is ALSO
measured the old way: two eval()-mode passes at the same theta(t), under a fixed
serialization seed.  60 extra passes over a 15,000-step run.

Protocol identical to run 11's joint arm: one model, --no-pdnorm (so every
parameter is shared between the two domains and every row scores -- with PDNorm
on the 79 per-domain norms have nothing in common and report n_shared=0,
CLAUDE.md 4g), batch 1, AdamW lr 1e-4, OneCycle 3% warmup, clip 1.0, seed 42.
Gradients are read BEFORE clip_grad_norm_, as in every earlier run.

Outputs in --plot-dir:
    step_conflict_<tag>.json   config, losses, mIoU, the --bin-width means per
                               module + whole model, the calibration series, and
                               the usual 50-step fixed-val-cloud probe.
    step_conflict_<tag>.npz    the RAW per-pair arrays: first step, whole cos,
                               per-module cos and per-module norms, so any other
                               bin width can be recovered without re-running.

Nothing in train_branch_conflict.py or the joint script is edited.

    sbatch experiments/14_joint_step_conflict/run.sh
"""

import argparse
import copy
import json
import os
import sys
import time
from collections import OrderedDict

SELF = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(SELF)), SELF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

import train_branch_conflict as tbc                   # noqa: E402
import train_conflict_scannet_semantickitti as joint  # noqa: E402
from train_joint_drift_timeline import _copy_args, _cos_pair  # noqa: E402
from train_lockstep_triplet import probe_grads, compare       # noqa: E402

ORDER = ("indoor", "outdoor")


class FlatGrads(object):
    """One flat buffer over every parameter that carries a gradient.

    named_parameters() walks modules in registration order, so a module's
    parameters are contiguous in the buffer and a module is one slice.  The
    whole-model cosine then costs one dot over the buffer, and the per-module
    cosines cost one dot per slice -- no per-parameter Python in the inner loop.
    """

    def __init__(self, model, depth=99):
        self.params, self.slices, off = [], OrderedDict(), 0
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            n = p.grad.numel()
            self.params.append((p, off, off + n))
            key = tbc.group_key(name, depth)
            lo, hi = self.slices.get(key, (off, off))
            self.slices[key] = (min(lo, off), max(hi, off + n))
            off += n
        self.total = off
        self.modules = list(self.slices)

    def fill(self, out):
        """Missing gradients are written as ZERO, not skipped.

        An eval()-mode pass leaves the 24 cpe spconv layers with p.grad None
        (see check_cpe_grads.py), so the buffer has to stay the same length and
        the same layout in both modes.  Zeros contribute nothing to a dot or a
        norm, so an eval-mode buffer scores exactly the 244 modules every
        earlier run scored, while a train-mode buffer scores all 268.
        """
        for p, lo, hi in self.params:
            if p.grad is None:
                out[lo:hi].zero_()
            else:
                out[lo:hi].copy_(p.grad.detach().reshape(-1))
        return out

    def cosines(self, a, b):
        """Per-module and whole-model cosine between two filled buffers."""
        per = {}
        for m, (lo, hi) in self.slices.items():
            x, y = a[lo:hi].double(), b[lo:hi].double()
            na, nb = float(x.norm()), float(y.norm())
            per[m] = dict(cos=(float(torch.dot(x, y)) / (na * nb)
                               if na > 0.0 and nb > 0.0 else None),
                          norm_a=na, norm_b=nb, n_shared=hi - lo)
        xa, xb = a.double(), b.double()
        na, nb = float(xa.norm()), float(xb.norm())
        whole = dict(cos=(float(torch.dot(xa, xb)) / (na * nb)
                          if na > 0.0 and nb > 0.0 else None),
                     norm_a=na, norm_b=nb)
        return per, whole


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--bin-width", type=int, default=100,
                     help="steps per reported average")
    pre.add_argument("--calibrate-every", type=int, default=500,
                     help="also measure the pair the OLD way (two eval-mode "
                          "passes at one theta) this often; 0 disables")
    pre.add_argument("--calibrate-seed", type=int, default=7700)
    pre.add_argument("--probe-seed", type=int, default=1234,
                     help="fixed-val-cloud probe, as run 11")
    pre.add_argument("--prev-on-gpu", action="store_true", default=False,
                     help="keep the previous step's gradient on the card instead "
                          "of staging it through host memory.  Saves ~80 ms/step "
                          "and costs 0.2 GiB of headroom during the forward -- "
                          "the SemKITTI seq-01 frames peak near the card, so the "
                          "default stages it")
    pre.add_argument("--dump-every", type=int, default=100,
                     help="pairs between partial dumps")
    pre.add_argument("--ckpt-dir", default="/scratch/gupta.divyam/snap_step_conflict")
    pre.add_argument("--outdoor-point-max", type=int, default=None,
                     help="SphereCrop cap for SemanticKITTI ONLY (train + val + "
                          "probe); ScanNet keeps --point-max")
    mine, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    args = joint.get_args()
    if args.use_pdnorm:
        raise SystemExit(
            "run 14 measures a within-model conflict, so every parameter has to be "
            "shared by both domains.  With PDNorm on, the 79 per-domain norms are "
            "disjoint parameter sets and score n_shared=0 (CLAUDE.md 4g).  Drop "
            "--pdnorm.")
    args.outdoor_point_max = mine.outdoor_point_max or args.point_max
    full_args = _copy_args(args, layer_depth=99, pdnorm_rows=False)

    # SemKITTI-only crop cap, as run 11/13: wrap the builder that build_datasets
    # looks up from module globals.  Nothing edited on disk.
    _orig_outdoor = joint.build_transform_outdoor

    def _outdoor(split, domain, grid, a, coord_scale=1.0):
        a2 = copy.copy(a)
        a2.point_max = args.outdoor_point_max
        t, patches = _orig_outdoor(split, domain, grid, a2, coord_scale=coord_scale)
        patches.append("SemKITTI SphereCrop point_max %d (ScanNet keeps %d)"
                       % (args.outdoor_point_max, args.point_max))
        return t, patches
    joint.build_transform_outdoor = _outdoor

    tbc.build_datasets = joint.build_datasets
    tbc.ddp_setup()
    assert tbc.WORLD == 1, "step-conflict run is single-GPU by design"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = tbc.log

    tbc.set_seed(args.seed)
    train_sets, val_sets, label_dict = tbc.build_datasets(args)
    model = tbc.build_model(args, device)
    log("SphereCrop point_max: ScanNet %d, SemanticKITTI %d"
        % (args.point_max, args.outdoor_point_max))

    if args.no_text_loss:
        zero = torch.zeros((), device=device)
        model.text_loss = lambda *a, **k: zero
        text_features = {c: None for c in label_dict}
    else:
        text_features = tbc.clip_text_features(label_dict, device, args.amp)

    # Same order as tbc.train(): the "before" eval, THEN the probe clouds, so the
    # val transform's GridSample draws land where runs 04/09/10/11 left them.
    log("\nmIoU before training")
    miou_before = {d: tbc.prompted_miou(model, val_sets[d], device, args)
                   for d in ORDER}
    log("  indoor %s  outdoor %s" % (tbc.fmt(miou_before["indoor"]["miou"]),
                                     tbc.fmt(miou_before["outdoor"]["miou"])))

    def first_usable(ds):
        for i in range(len(ds)):
            s_ = tbc.one_sample(ds, i, device)
            if s_ is not None and s_["point"].shape[0] > 0:
                if i:
                    log("  probe sample: val item %d" % i)
                return tbc.cap_prompts(s_, args.num_prompt_points)
        raise SystemExit("no val item produced prompts")

    probe = {k: first_usable(v) for k, v in val_sets.items()}
    log("probe clouds: indoor %d pts, outdoor %d pts"
        % (probe["indoor"]["coord"].shape[0], probe["outdoor"]["coord"].shape[0]))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, pct_start=args.warmup_pct,
        total_steps=max(args.steps, 1), anneal_strategy="cos",
        div_factor=10.0, final_div_factor=100.0)

    counters = {"indoor": 0, "outdoor": 0}
    skipped = {"empty": 0, "oom": 0, "calib_oom": 0, "pair_broken": 0}
    loss_hist = []
    pending = {}
    flat = {"g": None}
    hist = []          # the last successful step: [{step, dom, buf}]
    cur_buf = {"gpu": None}

    raw = dict(steps=[], cos=[], nin=[], nout=[], whole=[], norm_indoor=[],
               norm_outdoor=[], idx_indoor=[], idx_outdoor=[], first_domain=[])
    calib = dict(steps=[], whole=[], cos=[])
    bins = {}
    probe_rows = dict(probe_steps=[], joint_vs_joint=[], joint_vs_joint_whole=[])
    mod_class = {n: type(m).__name__ for n, m in model.named_modules()}
    modules, index = None, None
    out_base = os.path.join(args.plot_dir, "step_conflict_%s" % args.tag)
    os.makedirs(args.plot_dir, exist_ok=True)
    checks = {}

    def binned():
        out = []
        for b in sorted(bins):
            st = bins[b]
            n = np.maximum(st["n"], 1)
            mean = st["sum"] / n
            out.append(dict(
                bin=b, step_lo=b * mine.bin_width, step_hi=(b + 1) * mine.bin_width,
                n_measurements=int(st["n_whole"]),
                whole_cos=(float(np.mean(st["whole"])) if st["whole"] else None),
                whole_cos_std=(float(np.std(st["whole"])) if len(st["whole"]) > 1 else None),
                norm_indoor=(float(np.mean(st["ni"])) if st["ni"] else None),
                norm_outdoor=(float(np.mean(st["no"])) if st["no"] else None),
                per_module={m: (None if st["n"][index[m]] == 0 else float(mean[index[m]]))
                            for m in modules},
                per_module_norm_indoor={
                    m: (None if st["n"][index[m]] == 0
                        else float(st["sum_ni"][index[m]] / n[index[m]]))
                    for m in modules},
                per_module_norm_outdoor={
                    m: (None if st["n"][index[m]] == 0
                        else float(st["sum_no"][index[m]] / n[index[m]]))
                    for m in modules},
                per_module_n={m: int(st["n"][index[m]]) for m in modules}))
        return out

    def dump(partial):
        res = dict(kind="joint_step_conflict", tag=args.tag, steps=args.steps,
                   measure_every=1, bin_width=mine.bin_width,
                   calibrate_every=mine.calibrate_every,
                   calibrate_seed=mine.calibrate_seed, probe_seed=mine.probe_seed,
                   modules=modules or [],
                   modules_eval_scored=checks.get("n_modules_eval_mode"),
                   module_class=mod_class,
                   startup_checks=checks,
                   config={k: v for k, v in sorted(vars(args).items())},
                   skipped=skipped, loss=loss_hist, miou_before=miou_before,
                   n_measurements=len(raw["steps"]),
                   calibration=dict(steps=calib["steps"], whole_cos=calib["whole"]),
                   bins=binned() if modules else [], **probe_rows)
        p = out_base + ("_partial.json" if partial else ".json")
        with open(p + ".tmp", "w") as fh:
            json.dump(res, fh, default=str)
        os.replace(p + ".tmp", p)
        nm = len(modules) if modules else 0
        np.savez_compressed(
            out_base + ("_partial.npz" if partial else ".npz"),
            steps=np.asarray(raw["steps"], dtype=np.int32),
            modules=np.asarray(modules or []),
            cos=np.asarray(raw["cos"], dtype=np.float32).reshape(-1, nm),
            module_norm_indoor=np.asarray(raw["nin"], dtype=np.float32).reshape(-1, nm),
            module_norm_outdoor=np.asarray(raw["nout"], dtype=np.float32).reshape(-1, nm),
            whole_cos=np.asarray(raw["whole"], dtype=np.float64),
            norm_indoor=np.asarray(raw["norm_indoor"], dtype=np.float64),
            norm_outdoor=np.asarray(raw["norm_outdoor"], dtype=np.float64),
            idx_indoor=np.asarray(raw["idx_indoor"], dtype=np.int32),
            idx_outdoor=np.asarray(raw["idx_outdoor"], dtype=np.int32),
            first_domain=np.asarray(raw["first_domain"]),
            calib_steps=np.asarray(calib["steps"], dtype=np.int32),
            calib_whole_cos=np.asarray(calib["whole"], dtype=np.float64),
            calib_cos=np.asarray(calib["cos"], dtype=np.float32).reshape(-1, nm))
        return res

    def record(step, per, whole, first_dom):
        """A pair is keyed by its FIRST step, and bins by that step."""
        nan = float("nan")
        row = np.full(len(modules), nan, dtype=np.float32)
        ni = np.full(len(modules), nan, dtype=np.float32)
        no = np.full(len(modules), nan, dtype=np.float32)
        a_is_indoor = first_dom == "indoor"
        for m, v in per.items():
            if m not in index:
                continue
            if v["cos"] is not None:
                row[index[m]] = v["cos"]
            # Norms are kept per module as well as per pair: a block or
            # whole-model cosine is sum_m cos_m |a_m||b_m| / |a||b|, so averaging
            # it over a bin EXACTLY needs each pair's own norms.
            ni[index[m]] = v["norm_a"] if a_is_indoor else v["norm_b"]
            no[index[m]] = v["norm_b"] if a_is_indoor else v["norm_a"]
        raw["steps"].append(step)
        raw["cos"].append(row)
        raw["nin"].append(ni)
        raw["nout"].append(no)
        raw["whole"].append(nan if whole["cos"] is None else whole["cos"])
        raw["norm_indoor"].append(whole["norm_a"] if a_is_indoor else whole["norm_b"])
        raw["norm_outdoor"].append(whole["norm_b"] if a_is_indoor else whole["norm_a"])
        raw["idx_indoor"].append(counters["indoor"])
        raw["idx_outdoor"].append(counters["outdoor"])
        raw["first_domain"].append(first_dom)
        b = step // mine.bin_width
        st = bins.setdefault(b, dict(sum=np.zeros(len(modules)),
                                     sum_ni=np.zeros(len(modules)),
                                     sum_no=np.zeros(len(modules)),
                                     n=np.zeros(len(modules), dtype=np.int64),
                                     whole=[], ni=[], no=[], n_whole=0))
        ok = ~np.isnan(row)
        st["sum"][ok] += row[ok]
        st["sum_ni"][ok] += np.nan_to_num(ni[ok])
        st["sum_no"][ok] += np.nan_to_num(no[ok])
        st["n"][ok] += 1
        st["n_whole"] += 1
        if whole["cos"] is not None:
            st["whole"].append(whole["cos"])
            st["ni"].append(raw["norm_indoor"][-1])
            st["no"].append(raw["norm_outdoor"][-1])
        if len(raw["steps"]) % mine.dump_every == 0:
            dump(partial=True)

    def take_gradient(step, dom):
        """Flatten this step's RAW gradient, cosine it against the last one.

        Called after backward() and before clip_grad_norm_, so the vectors are
        the same raw gradients every earlier run's probe used.
        """
        if flat["g"] is None:                 # startup already built it
            flat["g"] = FlatGrads(model, 99)
            nonlocal_set(flat["g"])
        g = flat["g"]
        if cur_buf["gpu"] is None:
            cur_buf["gpu"] = torch.empty(g.total, device=device)
        cur = g.fill(cur_buf["gpu"])
        at = {h["step"]: h for h in hist}
        paired = False
        h1 = at.get(step - 1)
        if h1 is not None and h1["dom"] != dom:
            a = h1["buf"] if h1["buf"].device == device else h1["buf"].to(device)
            per, whole = g.cosines(a, cur)
            record(h1["step"], per, whole, h1["dom"])
            paired = True
            del a
        elif hist:
            skipped["pair_broken"] += 1
        hist.append(dict(step=step, dom=dom,
                         buf=(cur.clone() if mine.prev_on_gpu
                              else cur.to("cpu", copy=True))))
        del hist[:-1]
        return paired

    def nonlocal_set(g):
        """Fix the module row order the first time a gradient exists."""
        nonlocal modules, index
        modules = list(g.modules)
        index = {m: i for i, m in enumerate(modules)}
        checks["n_modules_with_grad"] = len(modules)
        checks["n_params_with_grad"] = len(g.params)
        checks["n_entries"] = g.total

    def calibrate(step, samples):
        """The OLD measurement of the SAME pair: two eval passes at one theta."""
        try:
            g = {d: probe_grads(model, samples[d], text_features, full_args,
                                mine.calibrate_seed + step) for d in ORDER}
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            skipped["calib_oom"] += 1
            log("  [calib @ %d] OOM -- skipped" % step)
            return
        if any(v is None for v in g.values()):
            skipped["calib_oom"] += 1
            return
        per, whole = compare(g["indoor"], g["outdoor"], "norm_indoor", "norm_outdoor")
        row = np.full(len(modules) if modules else 0, np.nan, dtype=np.float32)
        if modules:
            for m, v in per.items():
                if m in index and v["cos"] is not None:
                    row[index[m]] = v["cos"]
        calib["steps"].append(step)
        calib["whole"].append(np.nan if whole["cos"] is None else whole["cos"])
        calib["cos"].append(row)
        log("  [calib @ %5d] same-theta eval-mode whole cos %+.4f" % (step, whole["cos"]))
        del g
        model.zero_grad(set_to_none=True)

    def do_probe(step):
        """The run 04/09/10/11 quantity: ONE fixed val cloud per domain."""
        try:
            g = {d: probe_grads(model, probe[d], text_features, full_args,
                                mine.probe_seed + i) for i, d in enumerate(ORDER)}
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log("  [probe @ %d] OOM -- skipped" % step)
            return
        if any(v is None for v in g.values()):
            log("  [probe @ %d] non-finite gradient -- skipped" % step)
            return
        per, whole = compare(g["indoor"], g["outdoor"], "norm_indoor", "norm_outdoor")
        probe_rows["probe_steps"].append(step)
        probe_rows["joint_vs_joint"].append(per)
        probe_rows["joint_vs_joint_whole"].append(whole)
        del g
        model.zero_grad(set_to_none=True)

    def get_sample(dom):
        """The next training sample of `dom`, built once, cursor NOT advanced."""
        if dom in pending:
            return pending[dom]
        s = tbc.one_sample(train_sets[dom], counters[dom] % len(train_sets[dom]), device)
        pending[dom] = s
        return s

    def train_step(dom, step):
        sample = pending.pop(dom, None)
        counters[dom] += 1
        if sample is None or sample["point"].shape[0] == 0:
            skipped["empty"] += 1
            return None
        model.zero_grad(set_to_none=True)
        loss = loss_dict = seg_logits = None
        oom_msg = ""
        try:
            loss, loss_dict, seg_logits = tbc.forward_loss(model, sample, text_features, args)
            loss.backward()
            value = float(loss.detach())
        except torch.cuda.OutOfMemoryError as exc:
            value = None
            oom_msg = str(exc).split("\n")[0][:200]
        loss = loss_dict = seg_logits = None   # CLAUDE.md 4e: never leave the graph pinned
        del sample
        if value is None:
            skipped["oom"] += 1
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log("  step %d: %s OOM, dropped (%s)" % (step, dom, oom_msg))
            return None
        take_gradient(step, dom)
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        opt.step()
        sch.step()
        loss_hist.append((step, value))
        return value

    # ---- startup: fix the module row order, and check the cosine machinery ----
    # One backward per domain on the probe clouds, in eval() under a fixed seed.
    # This (a) populates .grad so FlatGrads can be built before the first pair,
    # which keeps every stored row the same length, (b) checks FlatGrads'
    # whole-model cosine against tbc._cos_pair, the function every earlier run
    # used, and (c) checks that the seed really pins PTv3's serialization order.
    def _manual_grads(sample, seed):
        cpu_state = torch.get_rng_state()
        torch.manual_seed(seed)
        was = model.training
        model.eval()
        model.zero_grad(set_to_none=True)
        try:
            loss, _, _ = tbc.forward_loss(model, sample, text_features, full_args)
            loss.backward()
        finally:
            model.train(was)
            torch.set_rng_state(cpu_state)
        if flat["g"] is None:
            flat["g"] = FlatGrads(model, 99)
            nonlocal_set(flat["g"])
        buf = flat["g"].fill(torch.empty(flat["g"].total, device=device))
        groups = tbc.grad_groups(model, 99, False)
        cpu = OrderedDict((k, OrderedDict((n, v.to("cpu", copy=True))
                                          for n, v in ps.items()))
                          for k, ps in groups.items())
        model.zero_grad(set_to_none=True)
        return buf, cpu

    # The buffer layout is fixed from a TRAIN-mode backward on purpose.  In
    # eval() the 24 cpe spconv layers report no gradient at all -- 32.2M of the
    # model's 49.3M parameters -- so a buffer built from an eval pass would
    # silently exclude them from every pair, exactly as runs 04-13's probes did.
    # BatchNorm's running statistics are snapshotted and restored, so this
    # measurement pass leaves no trace on the training state.
    _bufs = {k: v.detach().clone() for k, v in model.named_buffers()}
    model.train()
    model.zero_grad(set_to_none=True)
    _l, _, _ = tbc.forward_loss(model, probe["indoor"], text_features, full_args)
    _l.backward()
    flat["g"] = FlatGrads(model, 99)
    nonlocal_set(flat["g"])
    _l = None
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for _k, _v in model.named_buffers():
            _v.copy_(_bufs[_k])
    del _bufs
    checks["n_modules_train_mode"] = len(modules)
    checks["n_params_train_mode"] = sum(hi - lo for _, lo, hi in flat["g"].params)

    ba, ca = _manual_grads(probe["indoor"], mine.calibrate_seed)
    bb, cb = _manual_grads(probe["outdoor"], mine.calibrate_seed)
    br, _ = _manual_grads(probe["indoor"], mine.calibrate_seed)
    _per, _whole = flat["g"].cosines(ba, bb)
    _flat = lambda g: {k: v for ps in g.values() for k, v in ps.items()}
    _ref = _cos_pair(_flat(ca), _flat(cb))
    checks["fixed_seed_cos"] = float(flat["g"].cosines(ba, br)[1]["cos"])
    checks["whole_cos_flatgrads"] = _whole["cos"]
    checks["whole_cos_cos_pair"] = _ref[0]
    checks["whole_cos_abs_diff"] = (abs(_whole["cos"] - _ref[0])
                                    if _whole["cos"] is not None and _ref[0] is not None
                                    else None)
    checks["n_modules_unscored"] = sum(1 for v in _per.values() if v["cos"] is None)
    # The modules an eval()-mode pass CAN score: this is the parameter set every
    # probe in runs 04-13 used.  Stored so the training-gradient cosine can be
    # restricted to it afterwards and the two put side by side.
    eval_scored = sorted(m for m, v in _per.items() if v["cos"] is not None)
    checks["n_modules_eval_mode"] = len(eval_scored)
    checks["cpe_excluded_in_eval"] = [m for m in modules if m not in set(eval_scored)]
    log("gradient buffer: %d parameters, %.1fM entries, %d modules"
        % (checks["n_params_with_grad"], checks["n_entries"] / 1e6,
           checks["n_modules_with_grad"]))
    checks["n_params_eval_mode"] = sum(
        flat["g"].slices[m][1] - flat["g"].slices[m][0] for m in eval_scored)
    log("train-mode gradient covers %d modules / %.2fM parameters; an eval-mode "
        "pass covers only %d / %.2fM -- the %d cpe spconv layers take no gradient "
        "in eval, which is what every probe in runs 04-13 silently dropped"
        % (checks["n_modules_train_mode"], checks["n_params_train_mode"] / 1e6,
           checks["n_modules_eval_mode"], checks["n_params_eval_mode"] / 1e6,
           len(checks["cpe_excluded_in_eval"])))
    log("startup checks: fixed-seed cos %.6f | whole cos %.9f vs _cos_pair %.9f "
        "(|d| %s) | %d modules with no cosine"
        % (checks["fixed_seed_cos"], checks["whole_cos_flatgrads"],
           checks["whole_cos_cos_pair"],
           "n/a" if checks["whole_cos_abs_diff"] is None
           else "%.2e" % checks["whole_cos_abs_diff"],
           checks["n_modules_unscored"]))
    del ba, bb, br, ca, cb, _per, _flat
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    log("\n%d steps.  Conflict = cos(this step's gradient, the previous step's), "
        "every consecutive pair, averaged per %d steps.  Calibration every %s, "
        "fixed-cloud probe every %d."
        % (args.steps, mine.bin_width,
           mine.calibrate_every or "never", args.conflict_every))
    t0 = time.perf_counter()
    model.train()
    for step in range(args.steps):
        if args.conflict_every and step % args.conflict_every == 0:
            do_probe(step)
        dom = ORDER[step % 2]
        if mine.calibrate_every and step % mine.calibrate_every == 0 and dom == "indoor":
            samples = {d: get_sample(d) for d in ORDER}
            if all(s is not None and s["point"].shape[0] > 0 for s in samples.values()):
                calibrate(step, samples)
        else:
            get_sample(dom)
        value = train_step(dom, step)
        if step % args.log_every == 0:
            log("step %5d/%d  %-7s loss %s  lr %.2e  (%.0fs)  alloc %.1f GiB  pairs %d"
                % (step, args.steps, dom,
                   "  nan  " if value is None else "%7.4f" % value,
                   sch.get_last_lr()[0], time.perf_counter() - t0,
                   torch.cuda.memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0,
                   len(raw["steps"])))
    if args.conflict_every:
        do_probe(args.steps)

    log("\nmIoU after training")
    miou_after = {d: tbc.prompted_miou(model, val_sets[d], device, args) for d in ORDER}
    log("  indoor %s  outdoor %s" % (tbc.fmt(miou_after["indoor"]["miou"]),
                                     tbc.fmt(miou_after["outdoor"]["miou"])))
    os.makedirs(mine.ckpt_dir, exist_ok=True)
    tbc.save_checkpoint(model, opt, sch, args.steps, args,
                        os.path.join(mine.ckpt_dir, "%s.pth" % args.tag))
    res = dump(partial=False)
    res["miou_after"] = miou_after
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    with open(out_base + ".json", "w") as fh:
        json.dump(res, fh, default=str)
    w = np.asarray(raw["whole"], dtype=np.float64)
    w = w[np.isfinite(w)]
    log("\n%d pairs over %d steps, %d bins, %d pairs broken by a dropped step, "
        "%d OOM, %d empty-prompt, %.1f h"
        % (len(raw["steps"]), args.steps, len(bins), skipped["pair_broken"],
           skipped["oom"], skipped["empty"], (time.perf_counter() - t0) / 3600.0))
    if w.size:
        log("whole-model cos over the training gradients: mean %+.4f, "
            "first bin %+.4f, last bin %+.4f" % (w.mean(), w[:mine.bin_width].mean(),
                                                 w[-mine.bin_width:].mean()))
    if calib["whole"]:
        c = np.asarray(calib["whole"], dtype=np.float64)
        log("calibration (same theta, eval mode, %d points): mean %+.4f  "
            "-- the gap to the line above is the staleness + drop_path cost"
            % (c.size, np.nanmean(c)))
    log("wrote %s{.json,.npz}" % out_base)


if __name__ == "__main__":
    main()
