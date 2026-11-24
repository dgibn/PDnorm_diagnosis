"""Joint training that ALSO measures drift from each specialist, every probe.

The gap this closes.  Run 04 gives 301 probes x 38 layer groups, but the two
gradients are taken at the SAME weights -- it is domain-vs-domain.  Run 06 is
joint-vs-specialist at 244 modules, but at the FINAL weights only, because
train_branch_conflict.save_checkpoint() overwrites one path and no
intermediate joint weights survive.  Neither gives joint-vs-specialist over
time, and no artefact on disk can.

So this re-runs the joint training and measures it inline:

    indoor  cos( grad(ScanNet,  theta_joint(t)), grad(ScanNet,  theta_scannet) )
    outdoor cos( grad(SemKITTI, theta_joint(t)), grad(SemKITTI, theta_semkitti) )

at every probe step, per MODULE (244 of them, not the 38 depth-3 groups).

Nothing in train_branch_conflict.py is edited.  tbc.conflict_probe is wrapped
the same way the joint script already swaps tbc.build_datasets: the wrapper
does the four backward passes, hands the depth-3 row back to the trainer so
the normal result JSON is unchanged, and keeps the full-granularity rows in
its own file.

Four backwards per probe, not six: the two JOINT gradients are computed once at
full granularity and reused for both the drift rows and the depth-3 row the
trainer stores.  The depth-3 aggregation is exact -- group_key() over the same
parameter set reproduces the identical concatenated vector.

A second model holds the specialist weights; the two specialist state dicts
stay on CPU and are copied in per domain, so only two models are ever resident.

    sbatch experiments/10_joint_specialist_drift/run.sh
"""

import argparse
import json
import os
import sys
from collections import OrderedDict

SELF = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(SELF)), SELF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STATE = dict(spec=None, states=None, rows=[], dom_rows=[], steps=[],
             n=0, path=None, mod_class=None, dump_every=10)


def _copy_args(args, **over):
    import copy
    a = copy.copy(args)
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _cos_pair(a, b):
    """(cos, norm_a, norm_b, n_shared) over the parameters BOTH sides touched."""
    import torch
    shared = [n for n in a if n in b]
    if not shared:
        return None, None, None, 0
    va = torch.cat([a[n] for n in shared])
    vb = torch.cat([b[n] for n in shared])
    na, nb = float(va.norm()), float(vb.norm())
    if na <= 0.0 or nb <= 0.0:
        return None, na, nb, len(shared)
    return (float(torch.dot(va.double(), vb.double()) / (na * nb)),
            na, nb, len(shared))


def _regroup(full, depth):
    """{module: {param: g}} -> {depth-N key: {param: g}}; exact re-keying."""
    import train_branch_conflict as tbc
    out = OrderedDict()
    for params in full.values():
        for name, g in params.items():
            out.setdefault(tbc.group_key(name, depth), OrderedDict())[name] = g
    return out


def install(mine):
    """Wrap tbc.conflict_probe.  Idempotent."""
    import torch
    import train_branch_conflict as tbc

    original = tbc.conflict_probe

    def probe(model, probe_samples, text_features, args, scaler):
        st = STATE
        full_args = _copy_args(args, layer_depth=99, pdnorm_rows=False)

        if st["spec"] is None:
            device = next(model.parameters()).device
            # resume=None: build_model would otherwise reload the joint
            # checkpoint into the probe model before the specialist states go in.
            st["spec"] = tbc.unwrap(
                tbc.build_model(_copy_args(full_args, resume=None), device))
            st["spec"].eval()
            for p in st["spec"].parameters():
                p.requires_grad_(True)

            def _load(path):
                ck = torch.load(path, map_location="cpu")
                return ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            st["states"] = {"indoor": _load(mine.indoor_ckpt),
                            "outdoor": _load(mine.outdoor_ckpt)}
            for dom, sd in st["states"].items():
                miss, unexp = st["spec"].load_state_dict(sd, strict=False)
                tbc.log("  drift probe: %s specialist %s (%d missing, %d unexpected)"
                        % (dom, os.path.basename(getattr(mine, "%s_ckpt" % dom)),
                           len(miss), len(unexp)))
                if miss:
                    tbc.log("    WARNING: %d params absent -- left at init. "
                            "Check --no-pdnorm matches the checkpoints." % len(miss))
            st["mod_class"] = {n: type(m).__name__
                               for n, m in st["spec"].named_modules()}

        was_training = model.training
        model.eval()
        gj, gs = {}, {}
        try:
            for dom in ("indoor", "outdoor"):
                sample = probe_samples[dom]
                gj[dom] = tbc.backward_grads(model, sample, text_features,
                                             full_args, scaler)
                st["spec"].load_state_dict(st["states"][dom], strict=False)
                gs[dom] = tbc.backward_grads(st["spec"], sample, text_features,
                                             full_args, scaler)
                st["spec"].zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            model.zero_grad(set_to_none=True)
            st["spec"].zero_grad(set_to_none=True)
            model.train(was_training)
            tbc.log("  drift probe OOM -- skipped, training continues")
            return original(model, probe_samples, text_features, args, scaler)
        finally:
            model.train(was_training)

        if any(v is None for v in list(gj.values()) + list(gs.values())):
            tbc.log("  drift probe: non-finite gradient, probe skipped")
            return original(model, probe_samples, text_features, args, scaler)

        # --- joint vs specialist, per module -------------------------------
        drift = {}
        for dom in ("indoor", "outdoor"):
            per = {}
            for mod in set(gj[dom]) | set(gs[dom]):
                c, nj, ns, k = _cos_pair(gj[dom].get(mod) or {},
                                         gs[dom].get(mod) or {})
                per[mod] = dict(cos=c, norm_joint=nj, norm_specialist=ns,
                                n_shared=k)
            w, nj, ns, _ = _cos_pair(
                {k: v for p in gj[dom].values() for k, v in p.items()},
                {k: v for p in gs[dom].values() for k, v in p.items()})
            drift[dom] = dict(modules=per, whole_model_cos=w,
                              norm_joint=nj, norm_specialist=ns)

        # --- domain vs domain at the SAME full granularity (free) ----------
        dom_full = {}
        for mod in set(gj["indoor"]) | set(gj["outdoor"]):
            c, ni, no, k = _cos_pair(gj["indoor"].get(mod) or {},
                                     gj["outdoor"].get(mod) or {})
            dom_full[mod] = dict(cos=c, norm_indoor=ni, norm_outdoor=no,
                                 n_shared=k)

        st["rows"].append(drift)
        st["dom_rows"].append(dom_full)
        st["n"] += 1
        if st["path"] and st["n"] % st["dump_every"] == 0:
            dump(partial=True)

        # --- the depth-3 row the trainer stores, from the same gradients ----
        a = _regroup(gj["indoor"], args.layer_depth)
        b = _regroup(gj["outdoor"], args.layer_depth)
        row = {}
        for key in set(a) | set(b):
            pa, pb = a.get(key) or {}, b.get(key) or {}
            c, ni, no, k = _cos_pair(pa, pb)
            import torch as _t
            row[key] = dict(
                cos=c,
                norm_indoor=(float(_t.cat(list(pa.values())).norm()) if pa else None),
                norm_outdoor=(float(_t.cat(list(pb.values())).norm()) if pb else None),
                n_shared=k, n_indoor_only=len(pa) - k, n_outdoor_only=len(pb) - k)
        return row

    tbc.conflict_probe = probe


def dump(partial=False):
    st = STATE
    if not st["path"]:
        return
    out = dict(kind="joint_specialist_drift_timeline",
               note=("Per-probe cos(grad(domain, theta_joint(t)), "
                     "grad(domain, theta_specialist)), per module. "
                     "Index i lines up with probe_steps[i] of the run's own "
                     "branch_conflict_<tag>.json."),
               n_probes=st["n"], module_class=st["mod_class"],
               drift=st["rows"], domain_conflict_full=st["dom_rows"])
    p = st["path"] + ("_partial.json" if partial else ".json")
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, p)
    if not partial:
        print("drift timeline -> %s  (%d probes)" % (p, st["n"]))


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--indoor-ckpt", required=True,
                    help="ScanNet specialist weights")
    ap.add_argument("--outdoor-ckpt", required=True,
                    help="SemanticKITTI specialist weights")
    ap.add_argument("--drift-out", default=None,
                    help="path prefix for the drift JSON (default <plot-dir>/drift_<tag>)")
    ap.add_argument("--drift-dump-every", type=int, default=10)
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    import train_branch_conflict as tbc
    import train_conflict_scannet_semantickitti as joint

    args = joint.get_args()
    STATE["path"] = mine.drift_out or os.path.join(
        args.plot_dir, "drift_%s" % args.tag)
    STATE["dump_every"] = mine.drift_dump_every
    os.makedirs(os.path.dirname(STATE["path"]) or ".", exist_ok=True)

    install(mine)
    tbc.log("drift timeline: joint vs specialists every %d steps, per module"
            % args.conflict_every)
    tbc.log("  indoor  specialist %s" % mine.indoor_ckpt)
    tbc.log("  outdoor specialist %s" % mine.outdoor_ckpt)
    tbc.log("  -> %s.json" % STATE["path"])
    try:
        joint.main()
    finally:
        dump(partial=False)


if __name__ == "__main__":
    main()
