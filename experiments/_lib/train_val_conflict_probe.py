#!/usr/bin/env python
"""Joint ScanNet+SemKITTI training that probes the domain conflict on a FROZEN
SET OF VAL PAIRS every --val-probe-every steps, and reports the average.

Why this exists.  Every conflict number in CLAUDE.md 4f / 4g is

    cos( grad L(scene0568_00, theta(t)),  grad L(08_000058, theta(t)) )

-- ONE indoor val cloud against ONE outdoor val cloud, re-read every 50 steps.
Run 14-step (4i) then measured the same thing on the real training gradients and
got ~0 for the whole run, with a 22-point calibration showing that a RANDOM
cross-domain pair measured the old way also scatters around zero.  That leaves
the obvious question unanswered: is -0.25 a property of that ONE pair, or is it
what val pairs typically do?

So: keep the probe exactly as it is, and run it on 32 frozen pairs instead of 1.

    pair i  =  (indoor val item i, outdoor val item i),  i = 0 .. N-1
    probe   =  cos(grad L(pair i, theta(t))) for every i, then the mean over i

The pairing is arbitrary but FROZEN for the whole run: the same 32 pairs are
measured at every probe, so the series is comparable across steps for the same
reason the old 1-pair series was.  No cross-product is formed -- pair i is only
ever compared with itself.

Pair 0 is exactly the old probe (first usable val item of each domain), so the
legacy series comes out of this run for free, as one column of the matrix.  If
it disagrees with runs 04-13 at the same step, that is a bug, not a finding.

What each pass is, unchanged from run 11/13/14-step so the numbers are
comparable: eval() mode, a fixed per-item CPU seed so PTv3's shuffle_orders is
pinned (CLAUDE.md 6), the training RNG saved and restored, prompts capped to
--num-prompt-points instances, gradients read raw.

Protocol otherwise = run 11's joint arm and run 14-step: --no-pdnorm (every
parameter shared by both domains, so every row scores -- with PDNorm the 79
per-domain norms are disjoint and report n_shared=0, CLAUDE.md 4g), batch 1,
AdamW lr 1e-4, OneCycle 3% warmup, clip 1.0, seed 42, ScanNet even steps /
SemKITTI odd.  The probe never touches the weights, the optimizer or the
training RNG, so the trajectory is run 14-step's trajectory.

An OOM in one pass costs THAT PAIR at THAT probe (recorded NaN), not the whole
probe -- runs 11 and 13 dropped entire probes this way and lost 18 and 11 of
them in the 9.3k-10.5k window (CLAUDE.md 4f/4g).

Outputs in --plot-dir:
    val_conflict_<tag>.json  config, losses, mIoU, and per probe: the mean / sd
                             / min / max over the frozen pairs, the legacy pair-0
                             value, and the per-module mean over pairs
    val_conflict_<tag>.npz   the RAW arrays: whole cos per (probe, pair), both
                             gradient norms, and the per-module cosines per
                             (probe, pair, module)

Nothing in train_branch_conflict.py or the joint script is edited.

    bash   experiments/16_val_conflict_probe/smoke.sh
    sbatch experiments/16_val_conflict_probe/run.sh
"""

import argparse
import copy
import json
import os
import sys
import time

SELF = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(SELF)), SELF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

import train_branch_conflict as tbc                   # noqa: E402
import train_conflict_scannet_semantickitti as joint  # noqa: E402
from train_joint_drift_timeline import _copy_args     # noqa: E402
from train_joint_step_conflict import FlatGrads       # noqa: E402

ORDER = ("indoor", "outdoor")


def to_device_copy(data, device):
    """all_to_device() mutates its argument; the frozen samples live on the CPU
    and must stay there, so rebuild the containers instead of moving in place."""
    if isinstance(data, dict):
        return {k: to_device_copy(v, device) for k, v in data.items()}
    if isinstance(data, list):
        return [to_device_copy(v, device) for v in data]
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    return data


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--val-probe-every", type=int, default=100,
                     help="steps between probes of the frozen pair set")
    pre.add_argument("--n-val-pairs", type=int, default=32,
                     help="pair i = (indoor val item i, outdoor val item i)")
    pre.add_argument("--probe-seed", type=int, default=1234,
                     help="pair i uses probe_seed + 2i / +2i+1, so every pass is "
                          "reproducible and the two sides of a pair differ")
    pre.add_argument("--ckpt-dir", default="/scratch/gupta.divyam/snap_val_conflict")
    pre.add_argument("--outdoor-point-max", type=int, default=None,
                     help="SphereCrop cap for SemanticKITTI ONLY (train + val + "
                          "probe); ScanNet keeps --point-max")
    pre.add_argument("--dump-every", type=int, default=5,
                     help="probes between partial dumps")
    mine, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    args = joint.get_args()
    if args.use_pdnorm:
        raise SystemExit(
            "this run measures a within-model conflict, so every parameter has to "
            "be shared by both domains.  With PDNorm on the 79 per-domain norms "
            "are disjoint parameter sets and score n_shared=0 (CLAUDE.md 4g).  "
            "Drop --pdnorm.")
    args.outdoor_point_max = mine.outdoor_point_max or args.point_max
    full_args = _copy_args(args, layer_depth=99, pdnorm_rows=False)

    # SemKITTI-only crop cap, as run 11/13/14-step: wrap the builder that
    # build_datasets looks up from module globals.  Nothing edited on disk.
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
    assert tbc.WORLD == 1, "val-conflict run is single-GPU by design"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = torch.device("cpu")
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

    # Same order as tbc.train(): the "before" eval, THEN the probe samples, so
    # the val transform's GridSample draws land where runs 04-14 left them.
    log("\nmIoU before training")
    miou_before = {d: tbc.prompted_miou(model, val_sets[d], device, args)
                   for d in ORDER}
    log("  indoor %s  outdoor %s" % (tbc.fmt(miou_before["indoor"]["miou"]),
                                     tbc.fmt(miou_before["outdoor"]["miou"])))

    # ---- the frozen pair set ------------------------------------------------
    # Built ONCE, kept on the CPU, moved to the card one pass at a time.  A pair
    # survives only if BOTH its items produce prompts, so the set -- and
    # therefore what the average is over -- is identical at every probe.
    n_want = min(mine.n_val_pairs, min(len(val_sets[d]) for d in ORDER))
    pairs, dropped = [], []
    for i in range(n_want):
        got = {}
        for d in ORDER:
            s = tbc.one_sample(val_sets[d], i, cpu)
            got[d] = (tbc.cap_prompts(s, args.num_prompt_points)
                      if s is not None and s["point"].shape[0] > 0 else None)
        if all(v is not None for v in got.values()):
            pairs.append(dict(i=i, indoor=got["indoor"], outdoor=got["outdoor"]))
        else:
            dropped.append(dict(i=i, indoor_ok=got["indoor"] is not None,
                                outdoor_ok=got["outdoor"] is not None))
    if not pairs:
        raise SystemExit("no val pair produced prompts on both sides")
    log("\nfrozen val pairs: %d of %d requested (%d dropped: %s)"
        % (len(pairs), n_want, len(dropped),
           ", ".join(str(d["i"]) for d in dropped) or "none"))
    log("  pair 0 = indoor %d pts / outdoor %d pts   <- the runs 04-14 probe pair"
        % (pairs[0]["indoor"]["coord"].shape[0],
           pairs[0]["outdoor"]["coord"].shape[0]))
    sizes = [(p["indoor"]["coord"].shape[0], p["outdoor"]["coord"].shape[0])
             for p in pairs]
    log("  sizes: indoor %d-%d pts, outdoor %d-%d pts"
        % (min(s[0] for s in sizes), max(s[0] for s in sizes),
           min(s[1] for s in sizes), max(s[1] for s in sizes)))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, pct_start=args.warmup_pct,
        total_steps=max(args.steps, 1), anneal_strategy="cos",
        div_factor=10.0, final_div_factor=100.0)

    counters = {"indoor": 0, "outdoor": 0}
    skipped = {"empty": 0, "oom": 0, "probe_pass_oom": 0, "probe_nonfinite": 0}
    loss_hist = []
    pending = {}
    flat = {"g": None}
    bufs = {"a": None, "b": None}
    modules, index = None, None
    mod_class = {n: type(m).__name__ for n, m in model.named_modules()}
    checks = {}
    rows = dict(steps=[], whole=[], norm_indoor=[], norm_outdoor=[], mod=[])
    out_base = os.path.join(args.plot_dir, "val_conflict_%s" % args.tag)
    os.makedirs(args.plot_dir, exist_ok=True)

    def ensure_flat():
        if flat["g"] is None:
            flat["g"] = FlatGrads(model, 99)
            nonlocal modules, index
            modules = list(flat["g"].modules)
            index = {m: i for i, m in enumerate(modules)}
            checks["n_modules_with_grad"] = len(modules)
            checks["n_params_with_grad"] = len(flat["g"].params)
            checks["n_entries"] = flat["g"].total
            for k in ("a", "b"):
                bufs[k] = torch.empty(flat["g"].total, device=device)
        return flat["g"]

    def grad_into(sample, seed, slot):
        """One eval-mode fwd+bwd under a fixed seed, flattened into bufs[slot].

        Returns False if the pass OOM'd or produced a non-finite gradient; the
        caller records that pair as NaN for this probe and carries on.
        """
        cpu_state = torch.get_rng_state()
        was = model.training
        torch.manual_seed(seed)
        model.eval()
        ok = False
        try:
            model.zero_grad(set_to_none=True)
            s = to_device_copy(sample, device)
            loss, _, _ = tbc.forward_loss(model, s, text_features, full_args)
            loss.backward()
            g = ensure_flat()
            g.fill(bufs[slot])
            ok = bool(torch.isfinite(bufs[slot]).all())
            if not ok:
                skipped["probe_nonfinite"] += 1
        except torch.cuda.OutOfMemoryError:
            skipped["probe_pass_oom"] += 1
            torch.cuda.empty_cache()
        finally:
            loss = s = None
            model.zero_grad(set_to_none=True)
            model.train(was)
            torch.set_rng_state(cpu_state)
        return ok

    def val_probe(step):
        """Every frozen pair, cosined with itself, then averaged."""
        nan = float("nan")
        whole = np.full(len(pairs), nan)
        n_in = np.full(len(pairs), nan)
        n_out = np.full(len(pairs), nan)
        mods = None
        for k, p in enumerate(pairs):
            seed = mine.probe_seed + 2 * p["i"]
            if not grad_into(p["indoor"], seed, "a"):
                continue
            if not grad_into(p["outdoor"], seed + 1, "b"):
                continue
            per, w = flat["g"].cosines(bufs["a"], bufs["b"])
            if mods is None:
                mods = np.full((len(pairs), len(modules)), nan, dtype=np.float32)
            for m, v in per.items():
                if v["cos"] is not None:
                    mods[k, index[m]] = v["cos"]
            whole[k] = nan if w["cos"] is None else w["cos"]
            n_in[k], n_out[k] = w["norm_a"], w["norm_b"]
        if mods is None:
            mods = np.full((len(pairs), len(modules or [1])), nan, dtype=np.float32)
        rows["steps"].append(step)
        rows["whole"].append(whole)
        rows["norm_indoor"].append(n_in)
        rows["norm_outdoor"].append(n_out)
        rows["mod"].append(mods)
        ok = np.isfinite(whole)
        log("  [val probe @ %5d] mean %+0.4f over %d/%d pairs  "
            "(sd %0.4f, min %+0.4f, max %+0.4f)   pair0 %+0.4f"
            % (step, np.nanmean(whole) if ok.any() else float("nan"),
               int(ok.sum()), len(pairs),
               np.nanstd(whole) if ok.sum() > 1 else 0.0,
               np.nanmin(whole) if ok.any() else float("nan"),
               np.nanmax(whole) if ok.any() else float("nan"), whole[0]))
        if len(rows["steps"]) % mine.dump_every == 0:
            dump(partial=True)

    def dump(partial):
        W = np.asarray(rows["whole"], dtype=np.float64)
        M = (np.asarray(rows["mod"], dtype=np.float32) if rows["mod"]
             else np.zeros((0, 0, 0), dtype=np.float32))
        per_probe = []
        for j, st in enumerate(rows["steps"]):
            w = W[j]
            ok = np.isfinite(w)
            per_probe.append(dict(
                step=int(st), n_pairs_ok=int(ok.sum()), n_pairs=int(w.size),
                mean=(float(np.nanmean(w)) if ok.any() else None),
                sd=(float(np.nanstd(w)) if ok.sum() > 1 else None),
                min=(float(np.nanmin(w)) if ok.any() else None),
                max=(float(np.nanmax(w)) if ok.any() else None),
                frac_negative=(float((w[ok] < 0).mean()) if ok.any() else None),
                legacy_pair0=(float(w[0]) if np.isfinite(w[0]) else None),
                per_module_mean=({m: (None if not np.isfinite(M[j, :, index[m]]).any()
                                      else float(np.nanmean(M[j, :, index[m]])))
                                  for m in modules} if modules else {})))
        res = dict(kind="val_conflict_probe", tag=args.tag, steps=args.steps,
                   val_probe_every=mine.val_probe_every,
                   probe_seed=mine.probe_seed,
                   pair_items=[p["i"] for p in pairs],
                   pairs_dropped=dropped,
                   modules=modules or [], module_class=mod_class,
                   startup_checks=checks,
                   config={k: v for k, v in sorted(vars(args).items())},
                   skipped=skipped, loss=loss_hist, miou_before=miou_before,
                   probes=per_probe)
        p = out_base + ("_partial.json" if partial else ".json")
        with open(p + ".tmp", "w") as fh:
            json.dump(res, fh, default=str)
        os.replace(p + ".tmp", p)
        np.savez_compressed(
            out_base + ("_partial.npz" if partial else ".npz"),
            probe_steps=np.asarray(rows["steps"], dtype=np.int32),
            pair_items=np.asarray([p["i"] for p in pairs], dtype=np.int32),
            modules=np.asarray(modules or []),
            whole_cos=W,
            norm_indoor=np.asarray(rows["norm_indoor"], dtype=np.float64),
            norm_outdoor=np.asarray(rows["norm_outdoor"], dtype=np.float64),
            module_cos=M)
        return res

    def get_sample(dom):
        """The next training sample of `dom`, built once, cursor NOT advanced."""
        if dom in pending:
            return pending[dom]
        s = tbc.one_sample(train_sets[dom], counters[dom] % len(train_sets[dom]),
                           device)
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
            loss, loss_dict, seg_logits = tbc.forward_loss(model, sample,
                                                           text_features, args)
            loss.backward()
            value = float(loss.detach())
        except torch.cuda.OutOfMemoryError as exc:
            value = None
            oom_msg = str(exc).split("\n")[0][:200]
        loss = loss_dict = seg_logits = None   # CLAUDE.md 4e: never pin the graph
        del sample
        if value is None:
            skipped["oom"] += 1
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log("  step %d: %s OOM, dropped (%s)" % (step, dom, oom_msg))
            return None
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        opt.step()
        sch.step()
        loss_hist.append((step, value))
        return value

    # ---- startup: build the gradient layout and check the seed pins the order -
    g0 = pairs[0]["indoor"]
    assert grad_into(g0, mine.probe_seed, "a"), "startup pass failed"
    first = bufs["a"].clone()
    assert grad_into(g0, mine.probe_seed, "b"), "startup pass failed"
    d = (first.double() - bufs["b"].double()).norm().item()
    checks["fixed_seed_repeat_l2_diff"] = d
    checks["n_modules_eval_mode"] = len(modules)
    log("gradient buffer: %d parameters, %.1fM entries, %d modules  "
        "(EVAL-mode layout: the cpe spconv layers take no gradient in eval, so "
        "this is the same parameter set runs 04-13 scored -- CLAUDE.md 6)"
        % (checks["n_params_with_grad"], checks["n_entries"] / 1e6, len(modules)))
    log("startup: same cloud + same seed twice -> |g1-g2| = %.3e (0 means the "
        "seed pins PTv3's serialization)" % d)
    del first
    model.zero_grad(set_to_none=True)

    log("\n%d steps.  Frozen-pair val probe every %d steps: %d pairs x 2 "
        "eval fwd+bwd = %d passes per probe."
        % (args.steps, mine.val_probe_every, len(pairs), 2 * len(pairs)))
    t0 = time.perf_counter()
    model.train()
    for step in range(args.steps):
        if step % mine.val_probe_every == 0:
            val_probe(step)
        dom = ORDER[step % 2]
        get_sample(dom)
        value = train_step(dom, step)
        if step % args.log_every == 0:
            log("step %5d/%d  %-7s loss %s  lr %.2e  (%.0fs)  alloc %.1f GiB"
                % (step, args.steps, dom,
                   "  nan  " if value is None else "%7.4f" % value,
                   sch.get_last_lr()[0], time.perf_counter() - t0,
                   torch.cuda.memory_allocated() / 2 ** 30
                   if torch.cuda.is_available() else 0))
    val_probe(args.steps)

    log("\nmIoU after training")
    miou_after = {d: tbc.prompted_miou(model, val_sets[d], device, args)
                  for d in ORDER}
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

    W = np.asarray(rows["whole"], dtype=np.float64)
    log("\n%d probes x %d frozen pairs, %d empty-prompt, %d training OOM, "
        "%d probe passes OOM, %.1f h"
        % (len(rows["steps"]), len(pairs), skipped["empty"], skipped["oom"],
           skipped["probe_pass_oom"], (time.perf_counter() - t0) / 3600.0))
    if W.size:
        log("whole-model cos over the frozen pairs: first probe %+.4f, "
            "last probe %+.4f (mean over pairs); pair-0 alone %+.4f -> %+.4f"
            % (np.nanmean(W[0]), np.nanmean(W[-1]), W[0, 0], W[-1, 0]))
    log("wrote %s{.json,.npz}" % out_base)


if __name__ == "__main__":
    main()
