#!/usr/bin/env python
"""Conflict heatmaps for every run that has a per-step probe: whole model and block-wise.

For each comparison in a run directory it draws
    conflict_full_<comp>_<tag>.png    finest rows the run recorded (+ whole-model line)
    conflict_blocks_<comp>_<tag>.png  one row per block, exact block cosine (+ whole-model line)
and, where per-module rows exist (runs 10, 11), blocks/NN_<block>_<tag>.png with
every comparison side by side.

Sources, auto-detected:
    lockstep_<tag>.json        run 11: 3 comparisons, all at step t, 244 modules
    drift_<tag>.json           run 10: 3 comparisons (specialist = FINAL ckpt), 244 modules
    branch_conflict_<tag>[_partial].json   runs 04/08/09: joint vs joint, 38 depth-3 groups

Block cosine and whole-model cosine are exact (cos = Σ cos_m|a_m||b_m| / |a||b|).

    python conflict_heatmaps_all.py --run-dir ../09_scaled_outdoor_to_indoor
"""
import argparse
import glob
import json
import os

import numpy as np

from drift_timeline_figures import block_of, draw, draw_block, matrix, whole_model

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_LAYERS = os.path.join(EXP, "04_joint_scannet_semantickitti",
                          "branch_conflict_nopdnorm_sn_sk.json")
JVJ = ("joint_vs_joint", "Joint vs joint: ScanNet vs SemanticKITTI",
       "cos( ∇L_ScanNet(θ_joint(t)),  ∇L_SemKITTI(θ_joint(t)) )")


def load(run_dir):
    """-> tag, steps, fine-module order, [(stem, title, sub, rows, na, nb, stored_whole)], note"""
    ls = sorted(glob.glob(os.path.join(run_dir, "lockstep_*.json")))
    ls = [p for p in ls if not p.endswith("_partial.json")] or ls
    if ls:
        d = json.load(open(ls[-1]))
        tag = d["tag"]
        steps = np.array(d["probe_steps"])
        # Union over comparisons, not just joint-vs-joint: with plain specialists
        # the drift rows carry norm modules that joint-vs-joint cannot have.
        seen = set(d["joint_vs_joint"][0])
        for _dom in ("indoor", "outdoor"):
            seen |= set(d["drift"][_dom][0])
        mods = [m for m in d["module_class"] if m in seen]
        w = lambda key, dom=None: np.array([np.nan if r["cos"] is None else r["cos"]
                                            for r in (d[key][dom] if dom else d[key])])
        comps = [
            ("semkitti_joint_vs_specialist", "SemanticKITTI: joint vs specialist (both at step t)",
             "cos( ∇L_SK(θ_joint(t)),  ∇L_SK(θ_SK-only(t)) )",
             d["drift"]["outdoor"], "norm_joint", "norm_specialist", w("drift_whole", "outdoor")),
            ("scannet_joint_vs_specialist", "ScanNet: joint vs specialist (both at step t)",
             "cos( ∇L_SN(θ_joint(t)),  ∇L_SN(θ_SN-only(t)) )",
             d["drift"]["indoor"], "norm_joint", "norm_specialist", w("drift_whole", "indoor")),
            JVJ + (d["joint_vs_joint"], "norm_indoor", "norm_outdoor", w("joint_vs_joint_whole")),
        ]
        note = "lockstep: all models at step t" + (" · PARTIAL" if ls[-1].endswith("_partial.json") else "")
        return tag, steps, mods, comps, note

    dr = [p for p in glob.glob(os.path.join(run_dir, "drift_*.json")) if not p.endswith("_partial.json")]
    if dr:
        d = json.load(open(dr[0]))
        tag = os.path.basename(dr[0])[len("drift_"):-len(".json")]
        bc = json.load(open(os.path.join(run_dir, "branch_conflict_%s.json" % tag)))
        steps = np.array(bc["probe_steps"])
        mods = [m for m in d["module_class"] if m in set(d["domain_conflict_full"][0])]
        stored = lambda dom: np.array([np.nan if r[dom]["whole_model_cos"] is None
                                       else r[dom]["whole_model_cos"] for r in d["drift"]])
        comps = [
            ("semkitti_joint_vs_specialist", "SemanticKITTI: joint vs FINAL specialist",
             "cos( ∇L_SK(θ_joint(t)),  ∇L_SK(θ_SK-only(final)) )",
             [r["outdoor"]["modules"] for r in d["drift"]], "norm_joint", "norm_specialist",
             stored("outdoor")),
            ("scannet_joint_vs_specialist", "ScanNet: joint vs FINAL specialist",
             "cos( ∇L_SN(θ_joint(t)),  ∇L_SN(θ_SN-only(final)) )",
             [r["indoor"]["modules"] for r in d["drift"]], "norm_joint", "norm_specialist",
             stored("indoor")),
            JVJ + (d["domain_conflict_full"], "norm_indoor", "norm_outdoor", None),
        ]
        return tag, steps, mods, comps, "specialist side = final checkpoint"

    bcs = sorted(glob.glob(os.path.join(run_dir, "branch_conflict_*.json")))
    full = [p for p in bcs if not p.endswith("_partial.json")]
    path = (full or bcs)[0]
    d = json.load(open(path))
    tag = d["tag"]
    steps = np.array(d["probe_steps"])
    order = d.get("layers") or json.load(open(REF_LAYERS))["layers"]
    mods = [m for m in order if m in set(d["conflict"][0])]
    note = d.get("figure_note") or "38 depth-3 groups (inner layers not recorded)"
    if path.endswith("_partial.json"):
        note += " · PARTIAL: run stopped at step %d" % d["step"]
    return tag, steps, mods, [JVJ + (d["conflict"], "norm_indoor", "norm_outdoor", None)], note


def blocks_in_order(mods):
    out = []
    for m in mods:
        b = block_of(m)
        if b not in out:
            out.append(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    run = os.path.basename(os.path.normpath(a.run_dir))
    tag, steps, mods, comps, note = load(a.run_dir)
    blocks = blocks_in_order(mods)
    print("%s: tag %s, %d probes, %d rows, %d blocks, %d comparisons (%s)"
          % (run, tag, len(steps), len(mods), len(blocks), len(comps), note))

    for stem, title, sub, rows, na, nb, stored in comps:
        M = matrix(rows, mods)
        whole = whole_model(rows, mods, na, nb)
        if stored is not None:
            print("  %s: whole-model rebuilt vs stored, max |Δ| = %.1e"
                  % (stem, np.nanmax(np.abs(whole - stored))))
        sub2 = "%s\n%s   ·   %s" % (sub, run, note)
        draw(M, whole, steps, mods, title, sub2,
             os.path.join(a.run_dir, "conflict_full_%s_%s.png" % (stem, tag)))
        # block level: one row per block, exact cosine over that block's parameters
        B = np.array([whole_model(rows, [m for m in mods if block_of(m) == b], na, nb)
                      for b in blocks])
        draw(B, whole, steps, blocks, title + " — per block", sub2,
             os.path.join(a.run_dir, "conflict_blocks_%s_%s.png" % (stem, tag)))

    if len(mods) > 50:          # per-module data: one figure per block, inner layers
        bdir = os.path.join(a.run_dir, "blocks")
        os.makedirs(bdir, exist_ok=True)
        for i, b in enumerate(blocks):
            bm = [m for m in mods if block_of(m) == b]
            panels = [(t, matrix(r, bm), whole_model(r, bm, na, nb))
                      for _, t, _, r, na, nb, _ in comps]
            draw_block(b, bm, panels, steps, os.path.join(
                bdir, "%02d_%s_%s.png" % (i, b.replace(".", "_").replace("+", "_"), tag)))
        print("  blocks/: %d per-block figures" % len(blocks))


if __name__ == "__main__":
    main()
