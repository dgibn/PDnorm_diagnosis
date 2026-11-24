#!/usr/bin/env python
"""Run 12's PDNorm joint model vs run 11's two specialists, ALL layers, at step 15,000.

WHY THIS IS ONE TIME POINT, NOT A TIMELINE
------------------------------------------
cos( grad L(theta_joint(t)), grad L(theta_specialist(t)) ) needs both models'
weights at every probe step.  Every training script here saves one overwritten
path per model (`--save-every 1000`), so only step-15,000 weights survive, and
run 12 never built specialists at all.  So this measures the END STATE.  A
trajectory needs a PDNorm lockstep triplet (run 13).

WHAT IT COMPARES
----------------
Four columns, all from final checkpoints, all on the SAME probe clouds under the
SAME fixed probe seeds, so they are directly comparable to each other:

    ScanNet   : PDNorm joint (run 12) vs ScanNet-only   (run 11)
    ScanNet   : plain  joint (run 11) vs ScanNet-only   (run 11)
    SemKITTI  : PDNorm joint (run 12) vs SemKITTI-only  (run 11)
    SemKITTI  : plain  joint (run 11) vs SemKITTI-only  (run 11)

Run 11's stored drift rows are NOT reused: recomputing its two columns here puts
all four on identical clouds and removes every cross-run difference except the
one under test (PDNorm on vs off in the joint model).

THE NORMALIZATION LAYERS
------------------------
The specialists are plain-norm: `...norm1.0.weight`.  Run 12's joint is PDNorm:
`...norm1.0.norm.<i>.weight`, a 4-way ModuleList over ("Outdoor","Indoor",
"Part","Aerial").  Intersecting raw names would drop every norm -- the opposite
of what is wanted here -- so the joint's branch for the domain being probed is
renamed onto the specialist's plain name:

    indoor  pass : joint's Indoor  branch  <->  ScanNet-only's   norm
    outdoor pass : joint's Outdoor branch  <->  SemanticKITTI-only's norm

The branch is identified by walking PDNorm instances and reading each one's own
.domains tuple (the method `pdnorm_param_domains` uses), NOT by matching
".norm.<digit>." on the name -- that shape also occurs on 32 always-active
parameters that have nothing to do with PDNorm (train_branch_conflict.py:1288).
Part and Aerial never take gradient and are dropped.

CAVEAT TO READ WITH IT
----------------------
Run 12's joint and run 11's models were trained in separate jobs.  They share an
init (PDNorm's branches initialise to constants and draw no RNG, so step 0
computes the same function -- verified: whole-model cos at step 0 is +0.451 vs
+0.461 over the shared layers), the same no-00 SemKITTI list, the same seed,
schedule and crop caps.  But this is still not run 11's guarantee that its three
models came from one bit-identical init inside one process.
"""
import argparse
import copy
import json
import os
import sys

import torch

SELF = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(SELF)
LIB = os.path.join(EXP, "_lib")
for _p in (os.path.dirname(EXP), LIB):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_branch_conflict as tbc                       # noqa: E402
import train_conflict_scannet_semantickitti as joint      # noqa: E402
from train_joint_drift_timeline import _copy_args, _cos_pair  # noqa: E402
from train_branch_conflict import PDNorm, group_key       # noqa: E402

CKPT = {
    "pdnorm_joint":  "/scratch/gupta.divyam/snap_pdnorm_joint/pdnorm_joint.pth",
    "plain_joint":   "/scratch/gupta.divyam/snap_lockstep/lockstep_joint.pth",
    "scannet_only":  "/scratch/gupta.divyam/snap_lockstep/lockstep_scannet_only.pth",
    "semkitti_only": "/scratch/gupta.divyam/snap_lockstep/lockstep_semkitti_only.pth",
}
SPEC_FOR = {"indoor": "scannet_only", "outdoor": "semkitti_only"}
DOMAIN_OF = {"indoor": "Indoor", "outdoor": "Outdoor"}


def pdnorm_rename(model):
    """{pdnorm param name -> (plain param name, domain)} by module identity."""
    out = {}
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, PDNorm) or not getattr(mod, "decouple", False):
            continue
        for i, sub in enumerate(mod.norm):
            if i >= len(mod.domains):
                continue
            for pn, _ in sub.named_parameters():
                out["%s.norm.%d.%s" % (mod_name, i, pn)] = \
                    ("%s.%s" % (mod_name, pn), mod.domains[i])
    return out


def flat(groups):
    return {n: v for params in groups.values() for n, v in params.items()}


def regroup(params, depth):
    out = {}
    for n, v in params.items():
        out.setdefault(group_key(n, depth), {})[n] = v
    return out


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--probe-seed", type=int, default=1234)
    pre.add_argument("--outdoor-point-max", type=int, default=96000)
    pre.add_argument("--out", default=os.path.join(SELF, "final_drift_vs_specialists.json"))
    mine, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = joint.get_args()
    args.outdoor_point_max = mine.outdoor_point_max
    full_args = _copy_args(args, layer_depth=99, pdnorm_rows=False)

    _orig_outdoor = joint.build_transform_outdoor

    def _outdoor(split, domain, grid, a, coord_scale=1.0):
        a2 = copy.copy(a)
        a2.point_max = mine.outdoor_point_max
        return _orig_outdoor(split, domain, grid, a2, coord_scale=coord_scale)
    joint.build_transform_outdoor = _outdoor

    tbc.build_datasets = joint.build_datasets
    tbc.ddp_setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = tbc.log

    tbc.set_seed(args.seed)
    _, val_sets, label_dict = tbc.build_datasets(args)

    # one model instance per norm flavour, reloaded with each checkpoint in turn
    def build(use_pdnorm):
        a = _copy_args(args, use_pdnorm=use_pdnorm)
        return tbc.build_model(a, device)

    plain = build(False)
    text_features = ({c: None for c in label_dict} if args.no_text_loss
                     else tbc.clip_text_features(label_dict, device, args.amp))

    def first_usable(ds):
        for i in range(len(ds)):
            s_ = tbc.one_sample(ds, i, device)
            if s_ is not None and s_["point"].shape[0] > 0:
                return tbc.cap_prompts(s_, args.num_prompt_points)
        raise SystemExit("no val item produced prompts")

    probe = {k: first_usable(v) for k, v in val_sets.items()}
    log("probe clouds: indoor %d pts, outdoor %d pts"
        % (probe["indoor"]["coord"].shape[0], probe["outdoor"]["coord"].shape[0]))

    def load(model, name):
        ck = torch.load(CKPT[name], map_location="cpu")
        model.load_state_dict(ck["model"], strict=True)
        model.zero_grad(set_to_none=True)
        log("  loaded %-14s step %s" % (name, ck.get("step")))
        return model

    def grads_for(model, dom, seed):
        cpu_state = torch.get_rng_state()
        torch.manual_seed(seed)
        was = model.training
        model.eval()
        try:
            g = tbc.backward_grads(model, probe[dom], text_features, full_args, None)
        finally:
            model.train(was)
            torch.set_rng_state(cpu_state)
        if g is None:
            raise SystemExit("non-finite gradient on %s" % dom)
        model.zero_grad(set_to_none=True)
        return flat(g)

    seeds = {"indoor": mine.probe_seed, "outdoor": mine.probe_seed + 1}
    G = {}

    log("\nplain-norm models (run 11)")
    for name in ("plain_joint", "scannet_only", "semkitti_only"):
        load(plain, name)
        doms = ("indoor", "outdoor") if name == "plain_joint" else \
               ("indoor",) if name == "scannet_only" else ("outdoor",)
        for dom in doms:
            G[(name, dom)] = grads_for(plain, dom, seeds[dom])
            log("    %s / %s: %d params with grad" % (name, dom, len(G[(name, dom)])))
    del plain
    torch.cuda.empty_cache()

    log("\nPDNorm model (run 12)")
    pdn = build(True)
    load(pdn, "pdnorm_joint")
    rename = pdnorm_rename(pdn)
    log("  %d PDNorm branch parameters over %d branches"
        % (len(rename), len({d for _, d in rename.values()})))
    for dom in ("indoor", "outdoor"):
        raw = grads_for(pdn, dom, seeds[dom])
        keep, dropped = {}, 0
        for n, v in raw.items():
            if n in rename:
                plain_name, d = rename[n]
                if d != DOMAIN_OF[dom]:
                    dropped += 1
                    continue
                keep[plain_name] = v
            else:
                keep[n] = v
        G[("pdnorm_joint", dom)] = keep
        log("    pdnorm_joint / %s: %d params with grad -> %d after branch remap "
            "(%d from other branches dropped)" % (dom, len(raw), len(keep), dropped))
    del pdn
    torch.cuda.empty_cache()

    # every column must line up on the same parameter set as the plain models
    ref = set(G[("plain_joint", "indoor")])
    for dom in ("indoor", "outdoor"):
        a, b = set(G[("pdnorm_joint", dom)]), set(G[("plain_joint", dom)])
        log("  %s: pdnorm-remapped vs plain -> shared %d, pdnorm-only %d, plain-only %d"
            % (dom, len(a & b), len(a - b), len(b - a)))

    def column(ga, gb):
        per = {}
        ra, rb = regroup(ga, 99), regroup(gb, 99)
        for mod in sorted(set(ra) | set(rb)):
            c, x, y, k = _cos_pair(ra.get(mod) or {}, rb.get(mod) or {})
            per[mod] = {"cos": c, "norm_joint": x, "norm_specialist": y, "n_shared": k}
        w, x, y, k = _cos_pair(ga, gb)
        return per, {"cos": w, "norm_joint": x, "norm_specialist": y, "n_shared": k}

    cols, whole = {}, {}
    for dom in ("indoor", "outdoor"):
        spec = SPEC_FOR[dom]
        for arm, jname in (("pdnorm", "pdnorm_joint"), ("plain", "plain_joint")):
            key = "%s_%s" % (dom, arm)
            cols[key], whole[key] = column(G[(jname, dom)], G[(spec, dom)])
            log("  %-16s whole-model cos %+.4f over %d params"
                % (key, whole[key]["cos"], whole[key]["n_shared"]))

    # joint vs joint at the final step, free from the same gradients
    for arm, jname in (("pdnorm", "pdnorm_joint"), ("plain", "plain_joint")):
        key = "jvj_%s" % arm
        per, w = column(G[(jname, "indoor")], G[(jname, "outdoor")])
        cols[key], whole[key] = per, w
        log("  %-16s whole-model cos %+.4f over %d params" % (key, w["cos"], w["n_shared"]))

    res = {"kind": "final_drift_vs_specialists", "step": 15000,
           "probe_seed": mine.probe_seed, "checkpoints": CKPT,
           "probe_points": {d: int(probe[d]["coord"].shape[0]) for d in probe},
           "columns": cols, "whole": whole,
           "config": {k: v for k, v in sorted(vars(args).items())}}
    with open(mine.out + ".tmp", "w") as fh:
        json.dump(res, fh, default=str)
    os.replace(mine.out + ".tmp", mine.out)
    log("\nwrote %s" % mine.out)


if __name__ == "__main__":
    main()
