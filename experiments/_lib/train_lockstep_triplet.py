#!/usr/bin/env python
"""Joint + ScanNet-only + SemKITTI-only, trained IN LOCKSTEP from identical weights.

Why.  Run 10 compared the joint model at step t against the FINISHED
specialists (one fixed checkpoint each), so its joint-vs-specialist plots mix
"step t" with "step 15,000".  Here all three models are trained side by side in
one process and every probe compares them at the SAME step t:

    joint vs joint        cos( g_SN(θ_joint(t)),  g_SK(θ_joint(t)) )
    ScanNet  drift        cos( g_SN(θ_joint(t)),  g_SN(θ_SN-only(t)) )
    SemKITTI drift        cos( g_SK(θ_joint(t)),  g_SK(θ_SK-only(t)) )

plus every gradient's norm, per module (244) and whole-model.

Protocol, per model, identical to runs 01 / 03 / 04 / 10: batch 1, AdamW lr 1e-4,
OneCycle 3% warmup over --steps, clip 1.0, wd 0.005, --no-pdnorm, same grids,
same train/val lists, same transforms.  Each step:
    joint        one sample, alternating ScanNet / SemKITTI (as run 04 / 10)
    ScanNet-only one ScanNet sample   (its own index counter)
    SemKITTI-only one SemKITTI sample (its own index counter)
so after step t every model has taken t optimizer steps on the same LR schedule.

Identical init: one model is built under --seed and deep-copied twice, so all
three start from bit-identical weights (asserted).  This is what makes
joint-vs-specialist cosines interpretable early on -- unit k means the same
thing in all three until the data pulls them apart.

Probe noise: PTv3 shuffles its serialization order on every forward
(shuffle_orders=True, torch.randperm on the CPU generator).  Each probe
backward is run under a FIXED CPU seed per domain (the training RNG state is
saved and restored around it), so joint and specialist see the same point
ordering on the same cloud, and every probe sees the same ordering as the last.

Nothing in train_branch_conflict.py or the joint script is edited.

    sbatch experiments/11_lockstep_triplet/run.sh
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

import torch                                         # noqa: E402
from collections import OrderedDict            # noqa: E402

import train_branch_conflict as tbc                  # noqa: E402
import train_conflict_scannet_semantickitti as joint # noqa: E402
from train_joint_drift_timeline import _copy_args, _cos_pair  # noqa: E402

MODELS = ("joint", "scannet_only", "semkitti_only")
SPEC_FOR = {"indoor": "scannet_only", "outdoor": "semkitti_only"}
DOM_FOR = {"scannet_only": "indoor", "semkitti_only": "outdoor"}
DOMAIN_OF = {"indoor": "Indoor", "outdoor": "Outdoor"}


def probe_grads(model, sample, text_features, args, seed):
    """Full-granularity gradient under a fixed CPU seed; training RNG untouched."""
    cpu_state = torch.get_rng_state()
    torch.manual_seed(seed)
    was = model.training
    model.eval()
    try:
        return tbc.backward_grads(model, sample, text_features, args, None)
    finally:
        model.train(was)
        torch.set_rng_state(cpu_state)


def compare(ga, gb, na, nb):
    per = {}
    for mod in set(ga) | set(gb):
        c, x, y, k = _cos_pair(ga.get(mod) or {}, gb.get(mod) or {})
        per[mod] = {"cos": c, na: x, nb: y, "n_shared": k}
    w, x, y, _ = _cos_pair({k: v for p in ga.values() for k, v in p.items()},
                           {k: v for p in gb.values() for k, v in p.items()})
    return per, {"cos": w, na: x, nb: y}


def pdnorm_prefix_map(model):
    """{"<mod>.norm.<i>.": ("<mod>.", domain)} for every decoupled PDNorm branch.

    Built by walking PDNorm instances and reading each one's own .domains tuple
    -- NOT by matching ".norm.<digit>." on the name, which also hits 32
    always-active parameters that have nothing to do with PDNorm
    (train_branch_conflict.py:1288).  Prefixes cover buffers (running_mean,
    running_var, num_batches_tracked) as well as parameters.
    """
    out = {}
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, tbc.PDNorm) or not getattr(mod, "decouple", False):
            continue
        for i, dom in enumerate(mod.domains):
            if i >= len(mod.norm):
                continue
            out["%s.norm.%d." % (mod_name, i)] = ("%s." % mod_name, dom)
    return out


def to_plain_names(groups, pmap, domain, depth=99):
    """Rename a PDNorm model's gradients onto a plain-norm model's names.

    Keeps the branch for `domain`, drops the other branches (they take no
    gradient anyway), and leaves every shared parameter untouched.  Returns the
    same {group: {param: grad}} shape, regrouped under the new names so the
    drift rows land on the plain module keys run 11 used.
    """
    flat = {}
    for params in groups.values():
        for n, v in params.items():
            hit = None
            for pre, (plain, dom) in pmap.items():
                if n.startswith(pre):
                    hit = (pre, plain, dom)
                    break
            if hit is None:
                flat[n] = v
            elif hit[2] == domain:
                flat[hit[1] + n[len(hit[0]):]] = v
    out = OrderedDict()
    for n, v in flat.items():
        out.setdefault(tbc.group_key(n, depth), OrderedDict())[n] = v
    return out


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--probe-seed", type=int, default=1234)
    pre.add_argument("--dump-every", type=int, default=10, help="probes between partial dumps")
    pre.add_argument("--ckpt-dir", default="/scratch/gupta.divyam/snap_lockstep")
    pre.add_argument("--plain-specialists", action="store_true", default=False,
                     help="build the two specialists WITHOUT PDNorm (a single-domain "
                          "model drives one branch and leaves three dead).  The joint "
                          "model keeps whatever --pdnorm says.  Shared weights are "
                          "copied from the joint init so all three still start equal, "
                          "and the joint's active branch is renamed onto the "
                          "specialists' plain norm names so the drift rows INCLUDE "
                          "the normalization layers.")
    pre.add_argument("--outdoor-point-max", type=int, default=None,
                     help="SphereCrop cap for SemanticKITTI ONLY (train + val + probe); "
                          "ScanNet keeps --point-max.  Default: same as --point-max.")
    mine, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = joint.get_args()
    args.outdoor_point_max = mine.outdoor_point_max or args.point_max
    full_args = _copy_args(args, layer_depth=99, pdnorm_rows=False)

    # SemKITTI-only crop cap: wrap the outdoor transform builder (looked up from
    # module globals by build_datasets at call time); nothing edited on disk.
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
    assert tbc.WORLD == 1, "lockstep triplet is single-GPU by design"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = tbc.log

    tbc.set_seed(args.seed)
    train_sets, val_sets, label_dict = tbc.build_datasets(args)
    base = tbc.build_model(args, device)
    pmap = pdnorm_prefix_map(base) if mine.plain_specialists else {}
    if mine.plain_specialists and not pmap:
        raise SystemExit("--plain-specialists but the joint model has no decoupled "
                         "PDNorm to strip -- pass --pdnorm, or drop the flag.")
    ref = base.state_dict()
    if pmap:
        # Specialists WITHOUT PDNorm: a single-domain model drives one branch and
        # leaves three at random init forever.  Shared weights are copied from the
        # joint's init, and each specialist's plain norm takes the joint's branch
        # for ITS domain, so all three still start as the same function.
        rev = {(plain, dom): pre for pre, (plain, dom) in pmap.items()}
        plain_args = _copy_args(args, use_pdnorm=False)
        models = {"joint": base}
        for name in ("scannet_only", "semkitti_only"):
            dom = DOMAIN_OF[DOM_FOR[name]]
            m = tbc.build_model(plain_args, device)
            sd, new_sd, from_branch = m.state_dict(), {}, 0
            for k in sd:
                if k in ref:
                    new_sd[k] = ref[k]
                    continue
                hit = [pl for (pl, d) in rev if d == dom and k.startswith(pl)]
                if not hit:
                    raise SystemExit("%s: no source for %s" % (name, k))
                pl = max(hit, key=len)
                new_sd[k] = ref[rev[(pl, dom)] + k[len(pl):]]
                from_branch += 1
            m.load_state_dict(new_sd, strict=True)
            models[name] = m
            log("  %-13s plain-norm, %d tensors from the joint init "
                "(%d of them from its %s branch)" % (name, len(new_sd), from_branch, dom))
        log("three models built from ONE init (seed %d): joint PDNorm, "
            "specialists plain-norm" % args.seed)
    else:
        models = {"joint": base,
                  "scannet_only": copy.deepcopy(base),
                  "semkitti_only": copy.deepcopy(base)}
        for name, m in models.items():
            sd = m.state_dict()
            assert all(torch.equal(sd[k], ref[k]) for k in ref), "%s init differs" % name
        log("three models built from ONE init (seed %d), weights asserted identical"
            % args.seed)
    log("SphereCrop point_max: ScanNet %d, SemanticKITTI %d"
        % (args.point_max, args.outdoor_point_max))

    if args.no_text_loss:
        zero = torch.zeros((), device=device)
        for m in models.values():
            m.text_loss = lambda *a, **k: zero
        text_features = {c: None for c in label_dict}
    else:
        text_features = tbc.clip_text_features(label_dict, device, args.amp)

    def evaluate(when):
        log("\nmIoU %s training" % when)
        out = {}
        for name, m in models.items():
            doms = ("indoor", "outdoor")
            out[name] = {d: tbc.prompted_miou(m, val_sets[d], device, args) for d in doms}
            log("  %-14s indoor %s  outdoor %s" % (
                name, tbc.fmt(out[name]["indoor"]["miou"]),
                tbc.fmt(out[name]["outdoor"]["miou"])))
        return out

    def first_usable(ds):
        for i in range(len(ds)):
            s_ = tbc.one_sample(ds, i, device)
            if s_ is not None and s_["point"].shape[0] > 0:
                if i:
                    log("  probe sample: val item %d" % i)
                return tbc.cap_prompts(s_, args.num_prompt_points)
        raise SystemExit("no val item produced prompts")

    # Same order as tbc.train(): one "before" eval, THEN the probe clouds.  The
    # val transform's GridSample draws from the global RNG, so this order is
    # what keeps the probe clouds the ones runs 04/09/10 used.  The three
    # models are bit-identical here, so one eval stands for all three.
    log("\nmIoU before training (one eval -- the three inits are identical)")
    mb = {d: tbc.prompted_miou(base, val_sets[d], device, args) for d in ("indoor", "outdoor")}
    log("  indoor %s  outdoor %s" % (tbc.fmt(mb["indoor"]["miou"]), tbc.fmt(mb["outdoor"]["miou"])))
    miou_before = {n: mb for n in MODELS}
    probe = {k: first_usable(v) for k, v in val_sets.items()}
    log("probe clouds: indoor %d pts, outdoor %d pts" % (
        probe["indoor"]["coord"].shape[0], probe["outdoor"]["coord"].shape[0]))

    # Does the fixed seed actually pin the serialization shuffle?  Same model,
    # same cloud, two passes each way.  Fixed should give cos ~1.0; unfixed
    # shows the shuffle noise every earlier probe carried.
    def _whole(gr):
        return {k: v for p in gr.values() for k, v in p.items()}
    determinism = {}
    for di, dom in enumerate(("indoor", "outdoor")):
        a = probe_grads(base, probe[dom], text_features, full_args, mine.probe_seed + di)
        b = probe_grads(base, probe[dom], text_features, full_args, mine.probe_seed + di)
        base.eval()
        c = tbc.backward_grads(base, probe[dom], text_features, full_args, None)
        d = tbc.backward_grads(base, probe[dom], text_features, full_args, None)
        base.train()
        fx = _cos_pair(_whole(a), _whole(b))
        uf = _cos_pair(_whole(c), _whole(d))
        determinism[dom] = dict(fixed_cos=fx[0], fixed_norms=[fx[1], fx[2]],
                                unfixed_cos=uf[0], unfixed_norms=[uf[1], uf[2]])
        log("  determinism %-7s fixed seed: cos %.6f norms %.4f / %.4f   |   "
            "unfixed: cos %.6f norms %.4f / %.4f"
            % (dom, fx[0], fx[1], fx[2], uf[0], uf[1], uf[2]))
        del a, b, c, d

    opt, sch = {}, {}
    for name, m in models.items():
        opt[name] = torch.optim.AdamW(m.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        sch[name] = torch.optim.lr_scheduler.OneCycleLR(
            opt[name], max_lr=args.lr, pct_start=args.warmup_pct,
            total_steps=max(args.steps, 1), anneal_strategy="cos",
            div_factor=10.0, final_div_factor=100.0)

    counters = {"joint/indoor": 0, "joint/outdoor": 0, "scannet_only": 0, "semkitti_only": 0}
    skipped = {n: {"empty": 0, "oom": 0} for n in MODELS}
    loss_hist = {n: [] for n in MODELS}
    rows = dict(probe_steps=[], drift={"indoor": [], "outdoor": []},
                drift_whole={"indoor": [], "outdoor": []},
                joint_vs_joint=[], joint_vs_joint_whole=[])
    # Row order and naming for the figures.  With plain specialists the drift rows
    # are keyed by the PLAIN module names, so module_class has to describe that
    # namespace or the norm rows get filtered out at draw time.
    mod_class = {n: type(m).__name__
                 for n, m in (models["scannet_only"] if pmap else base).named_modules()}
    out_json = os.path.join(args.plot_dir, "lockstep_%s" % args.tag)
    os.makedirs(args.plot_dir, exist_ok=True)

    def dump(partial):
        res = dict(kind="lockstep_triplet", tag=args.tag, steps=args.steps,
                   probe_seed=mine.probe_seed, determinism=determinism,
                   module_class=mod_class,
                   config={k: v for k, v in sorted(vars(args).items())},
                   skipped=skipped, loss=loss_hist, miou_before=miou_before, **rows)
        p = out_json + ("_partial.json" if partial else ".json")
        with open(p + ".tmp", "w") as fh:
            json.dump(res, fh, default=str)
        os.replace(p + ".tmp", p)
        return res

    def do_probe(step):
        g = {}
        try:
            for di, dom in enumerate(("indoor", "outdoor")):
                seed = mine.probe_seed + di
                g[("joint", dom)] = probe_grads(models["joint"], probe[dom],
                                                text_features, full_args, seed)
                g[(SPEC_FOR[dom], dom)] = probe_grads(models[SPEC_FOR[dom]], probe[dom],
                                                      text_features, full_args, seed)
        except torch.cuda.OutOfMemoryError:
            for m in models.values():
                m.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log("  [probe @ %d] OOM -- skipped" % step)
            return
        if any(v is None for v in g.values()):
            log("  [probe @ %d] non-finite gradient -- skipped" % step)
            return
        rows["probe_steps"].append(step)
        for dom in ("indoor", "outdoor"):
            gj = (to_plain_names(g[("joint", dom)], pmap, DOMAIN_OF[dom], 99)
                  if pmap else g[("joint", dom)])
            per, whole = compare(gj, g[(SPEC_FOR[dom], dom)],
                                 "norm_joint", "norm_specialist")
            rows["drift"][dom].append(per)
            rows["drift_whole"][dom].append(whole)
        per, whole = compare(g[("joint", "indoor")], g[("joint", "outdoor")],
                             "norm_indoor", "norm_outdoor")
        rows["joint_vs_joint"].append(per)
        rows["joint_vs_joint_whole"].append(whole)
        log("  [probe @ %5d] whole cos: JvJ %+.3f  SN drift %+.3f  SK drift %+.3f"
            % (step, whole["cos"] or float("nan"),
               rows["drift_whole"]["indoor"][-1]["cos"] or float("nan"),
               rows["drift_whole"]["outdoor"][-1]["cos"] or float("nan")))
        if len(rows["probe_steps"]) % mine.dump_every == 0:
            dump(partial=True)

    def train_one(name, ds, idx, step):
        m = models[name]
        sample = tbc.one_sample(ds, idx, device)
        if sample is None or sample["point"].shape[0] == 0:
            skipped[name]["empty"] += 1
            return None
        m.zero_grad(set_to_none=True)
        loss = loss_dict = seg_logits = None
        oom_msg = ""
        try:
            loss, loss_dict, seg_logits = tbc.forward_loss(m, sample, text_features, args)
            loss.backward()
            value = float(loss.detach())
        except torch.cuda.OutOfMemoryError as exc:
            value = None
            oom_msg = str(exc).split("\n")[0][:200]
        loss = loss_dict = seg_logits = None      # CLAUDE.md 4e: never leave the graph pinned
        del sample
        if value is None:
            skipped[name]["oom"] += 1
            m.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log("  step %d: %s OOM, dropped (%s)" % (step, name, oom_msg))
            return None
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), args.clip_grad)
        opt[name].step()
        sch[name].step()
        loss_hist[name].append((step, value))
        return value

    order = ("indoor", "outdoor")
    t0 = time.perf_counter()
    for m in models.values():
        m.train()
    log("\n%d lockstep steps x 3 models, probe every %d" % (args.steps, args.conflict_every))
    for step in range(args.steps):
        if step % args.conflict_every == 0:
            do_probe(step)
        which = order[step % 2]
        key = "joint/" + which
        lj = train_one("joint", train_sets[which], counters[key] % len(train_sets[which]), step)
        counters[key] += 1
        ln = train_one("scannet_only", train_sets["indoor"],
                       counters["scannet_only"] % len(train_sets["indoor"]), step)
        counters["scannet_only"] += 1
        lk = train_one("semkitti_only", train_sets["outdoor"],
                       counters["semkitti_only"] % len(train_sets["outdoor"]), step)
        counters["semkitti_only"] += 1
        if step % args.log_every == 0:
            f = lambda v: "  nan  " if v is None else "%7.4f" % v
            log("step %5d/%d  joint(%-7s) %s  SN-only %s  SK-only %s  lr %.2e  (%.0fs)  alloc %.1f GiB"
                % (step, args.steps, which, f(lj), f(ln), f(lk),
                   sch["joint"].get_last_lr()[0], time.perf_counter() - t0,
                   torch.cuda.memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0))
    do_probe(args.steps)

    miou_after = evaluate("after")
    os.makedirs(mine.ckpt_dir, exist_ok=True)
    for name, m in models.items():
        p = os.path.join(mine.ckpt_dir, "%s_%s.pth" % (args.tag, name))
        torch.save({"model": m.state_dict(), "step": args.steps, "tag": args.tag}, p + ".tmp")
        os.replace(p + ".tmp", p)
        log("checkpoint -> %s" % p)
    res = dump(partial=False)
    res["miou_after"] = miou_after
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    with open(out_json + ".json", "w") as fh:
        json.dump(res, fh, default=str)
    log("results -> %s.json  (%d probes, %.0fs)" % (out_json, len(rows["probe_steps"]),
                                                     res["elapsed_s"]))
    log("skipped: %s" % json.dumps(skipped))


if __name__ == "__main__":
    main()
