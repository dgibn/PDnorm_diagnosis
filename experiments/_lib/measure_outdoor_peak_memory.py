#!/usr/bin/env python
"""Peak GPU memory of one SemanticKITTI training fwd+bwd, per point_max, in the
run-11 memory state (3 models + 3 AdamW with materialised state resident).

No training, no probe: weights are never updated.  For every candidate
--point-max it rebuilds the SemKITTI TRAIN transform (same augmentations, same
GridSample, SphereCrop(point_max, random)) and runs forward+backward on the
sequence-01 frames (the ones that OOM) plus a control sample of other frames,
--repeats times each.  Reports per point_max: worst / p99 / median peak, OOMs.

    python measure_outdoor_peak_memory.py <the run-11 dataset flags> \
        --candidates 102400,96000,90000,84000,78000,72000,65536 --repeats 2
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
from datasets.transforms import Compose               # noqa: E402


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--candidates", default="102400,96000,90000,84000,78000,72000,65536")
    pre.add_argument("--repeats", type=int, default=2)
    pre.add_argument("--n-control", type=int, default=40)
    pre.add_argument("--out", required=True)
    mine, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = joint.get_args()
    tbc.build_datasets = joint.build_datasets
    tbc.ddp_setup()
    device = torch.device("cuda")
    log = tbc.log
    cap = torch.cuda.get_device_properties(0).total_memory / 2 ** 30

    tbc.set_seed(args.seed)
    train_sets, _, label_dict = tbc.build_datasets(args)
    base = tbc.build_model(args, device)
    models = [base, copy.deepcopy(base), copy.deepcopy(base)]
    opts = [torch.optim.AdamW(m.parameters(), lr=0.0) for m in models]
    for m, o in zip(models, opts):          # materialise Adam state, lr 0 => no change
        for p in m.parameters():
            p.grad = torch.zeros_like(p)
        o.step()
        m.zero_grad(set_to_none=True)
    text_features = tbc.clip_text_features(label_dict, device, args.amp)
    resident = torch.cuda.memory_allocated() / 2 ** 30
    log("card %.2f GiB; resident (3 models + 3 AdamW states + CLIP feats) %.2f GiB"
        % (cap, resident))

    ds0 = train_sets["outdoor"]
    names = [ds0.get_data_name(i) for i in range(len(ds0))]
    seq01 = [i for i, n in enumerate(names) if n.startswith("01_")]
    rng = np.random.RandomState(0)
    others = [i for i in range(len(ds0)) if i not in set(seq01)]
    control = sorted(rng.choice(others, size=min(mine.n_control, len(others)), replace=False).tolist())
    log("%d seq-01 frames, %d control frames" % (len(seq01), len(control)))

    results = {}
    m = models[0]
    m.train()
    for pm in [int(x) for x in mine.candidates.split(",")]:
        a2 = copy.copy(args)
        a2.point_max = pm
        grids, scales = tbc.geometry_for(args)
        t, patches = joint.build_transform_outdoor("train", tbc.OUTDOOR_DOMAIN, grids["outdoor"],
                                                   a2, coord_scale=scales["outdoor"])
        ds0.transform1 = Compose(t[:-2])
        ds0.transform2 = Compose(t[-2:])
        crop = [x for x in t if isinstance(x, dict) and x.get("type") == "SphereCrop"]
        log("point_max %d: SphereCrop in transform = %s" % (pm, crop))
        rec = {"seq01": [], "control": []}
        t0 = time.perf_counter()
        for group, idxs in (("seq01", seq01), ("control", control)):
            for i in idxs:
                for r in range(mine.repeats):
                    tbc.set_seed(1000 * r + i)
                    s = tbc.one_sample(ds0, i, device)
                    if s is None or s["point"].shape[0] == 0:
                        continue
                    nvox = int(s["coord"].shape[0])
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    loss = ld = sl = None
                    try:
                        loss, ld, sl = tbc.forward_loss(m, s, text_features, args)
                        loss.backward()
                        peak, oom = torch.cuda.max_memory_allocated() / 2 ** 30, False
                    except torch.cuda.OutOfMemoryError:
                        peak, oom = float("nan"), True
                    loss = ld = sl = None
                    del s
                    m.zero_grad(set_to_none=True)
                    rec[group].append(dict(idx=i, name=names[i], rep=r, voxels=nvox,
                                           peak_gib=peak, oom=oom))
        allr = rec["seq01"] + rec["control"]
        pk = np.array([x["peak_gib"] for x in allr if not x["oom"]])
        summ = dict(point_max=pm, n=len(allr), oom=sum(x["oom"] for x in allr),
                    oom_seq01=sum(x["oom"] for x in rec["seq01"]),
                    worst=float(np.max(pk)) if pk.size else None,
                    p99=float(np.percentile(pk, 99)) if pk.size else None,
                    median=float(np.median(pk)) if pk.size else None,
                    worst_seq01=float(np.nanmax([x["peak_gib"] for x in rec["seq01"]] or [np.nan])),
                    worst_control=float(np.nanmax([x["peak_gib"] for x in rec["control"]] or [np.nan])),
                    max_voxels=max(x["voxels"] for x in allr))
        results[pm] = dict(summary=summ, records=rec)
        log("point_max %6d: %3d passes, OOM %2d (seq01 %2d) | peak worst %.2f  p99 %.2f  median %.2f GiB"
            " | worst seq01 %.2f control %.2f | max voxels %d  (%.0fs)"
            % (pm, summ["n"], summ["oom"], summ["oom_seq01"], summ["worst"] or -1, summ["p99"] or -1,
               summ["median"] or -1, summ["worst_seq01"], summ["worst_control"], summ["max_voxels"],
               time.perf_counter() - t0))
        with open(mine.out, "w") as fh:
            json.dump(dict(card_gib=cap, resident_gib=resident, results=results), fh, default=str)
    log("-> %s" % mine.out)


if __name__ == "__main__":
    main()
