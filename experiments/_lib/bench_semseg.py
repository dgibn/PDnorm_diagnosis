#!/usr/bin/env python
"""Matched per-pass timing: SNAPSemSeg vs interactive SNAP, same scenes.

The smoke's numbers were not comparable -- its interactive arm ran at 28
prompts (process_data uses num_obj = len(unique_labels) when split == "val")
while training uses num_prompt_points=8, and its semseg mean averaged indoor
and outdoor while the interactive arm was indoor only.  This times each case
separately, median of N steps after 3 warmup steps, peak memory reset per case.
"""
import os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_branch_conflict as tbc
from semseg_data import KEYS_INDOOR, KEYS_OUTDOOR, one_sample, semantic_only, semseg_transforms
from train_semantickitti_scratch import SemanticKITTIFrames, read_frame_list
from src.snap_semseg import SNAPSemSeg
from src.snap import SNAP

SPL = "/scratch/gupta.divyam/SNAP/splits"
SN, SK = "/scratch/gupta.divyam/scannet_pointcept/scannet", "/scratch/gupta.divyam/SemanticKITTI"
N, WARM = 12, 3
dev = torch.device("cuda"); tbc.set_seed(42)
common = dict(num_prompt_points=8, num_object_points=5, test_mode=False,
              test_cfg=None, use_random_clicks=False)
scenes = tbc.read_scene_list(os.path.join(SPL, "scannet/scannetv2_train.txt"))[:40]
frames = read_frame_list(os.path.join(SPL, "semantickitti/semantickitti_train_no00.txt"))[:40]
res = {}

def timeit(label, fn, n=N):
    for i in range(WARM): fn(i)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(n):
        t0 = time.perf_counter(); fn(WARM + i); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    res[label] = dict(median=float(np.median(ts)), mean=float(np.mean(ts)),
                      peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    tbc.log("%-34s median %.3f s  mean %.3f s  peak %.2f GiB"
            % (label, res[label]["median"], res[label]["mean"], res[label]["peak_gib"]))

# ---- semantic
m = SNAPSemSeg(num_classes={"Indoor": 20, "Outdoor": 19}).to(dev); m.train()
o = torch.optim.AdamW(m.parameters(), lr=1e-4)
for dom, items, builder, grid, pmax, keys in (
        ("indoor", scenes, tbc.indoor_transform, 0.02, 102400, KEYS_INDOOR),
        ("outdoor", frames, tbc.outdoor_transform, 0.05, 96000, KEYS_OUTDOOR)):
    t, _ = semseg_transforms(builder, "train", dom.capitalize().replace("Indoor","Indoor"),
                             grid, pmax, False, keys=keys)
    dom_name = "Indoor" if dom == "indoor" else "Outdoor"
    t, _ = semseg_transforms(builder, "train", dom_name, grid, pmax, False, keys=keys)
    ds = (semantic_only(tbc.ScanNetSplit)(items, root=SN, split="train", transform=t,
          is_scannet_20=True, **common) if dom == "indoor" else
          SemanticKITTIFrames(items, root=SK, split="train", transform=t,
          things_only=False, **common))
    def step(i, ds=ds):
        s = one_sample(ds, i, dev)
        loss, _ = m.compute_loss(m(s), s["segment"])
        o.zero_grad(set_to_none=True); loss.backward(); o.step()
    timeit("semseg %s" % dom, step)
del m, o; torch.cuda.empty_cache()

# ---- interactive, indoor, at BOTH prompt counts
mi = SNAP(num_points=8, num_merge_blocks=1, use_aux_loss=True, use_localized_loss=True).to(dev)
mi.train(); oi = torch.optim.AdamW(mi.parameters(), lr=1e-4)
clip = torch.nn.functional.normalize(torch.randn(200, 512), dim=1).to(dev)
for split, lbl in (("train", "interactive indoor M=8 (train)"),
                   ("val", "interactive indoor M=all (val)")):
    t, _ = tbc.indoor_transform("train", "Indoor", 0.02, 102400, False)
    ds = tbc.ScanNetSplit(scenes, root=SN, split=split, transform=t, **common)
    seen = []
    def step(i, ds=ds, seen=seen):
        s = tbc.one_sample(ds, i, dev)
        if s is None: return
        sl, to, io, ax, lw, _, _ = mi(s, iterative=False, clicks=1)
        seen.append(int(sl[0].shape[0]))
        loss, _ = mi.compute_loss(sl, to, io, s["masks"], clip, s["mask_labels"], ax, lw)
        oi.zero_grad(set_to_none=True); loss.backward(); oi.step()
    timeit(lbl, step)
    res[lbl]["prompts"] = float(np.mean(seen)) if seen else None
    tbc.log("    prompts/step %.1f" % res[lbl]["prompts"])

out = "/projects/vig/divs/PDnorm_diagnosis/experiments/_throwaway/semseg_smoke/bench_semseg.json"
json.dump(res, open(out, "w"), indent=1)
tbc.log("wrote %s" % out)
