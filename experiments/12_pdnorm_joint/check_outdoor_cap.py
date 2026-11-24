#!/usr/bin/env python
"""Does --outdoor-point-max actually reach the SemanticKITTI pipeline?

The result JSON cannot answer this.  `transform_patches` is recomputed by
tbc.transform_patches() from its own builders, not from the transforms the
datasets were actually constructed with -- run 09's README records the same
field claiming `ScaleCoord(0.084139) inserted` on a run where ScaleCoord fired
zero times.  So this interrogates the live dataset objects and then spies on
SphereCrop at call time, which is what run 08/09 needed and did not have.

Prints, for indoor and outdoor, train and val:
  * the point_max on the SphereCrop instance inside dataset.transform
  * the point_max SphereCrop is actually called with on one real sample

    python check_outdoor_cap.py --outdoor-point-max 96000 [trainer args...]
"""
import argparse
import copy
import os
import sys

SELF = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(os.path.dirname(SELF), "_lib")
for _p in (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(SELF)), LIB):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_branch_conflict as tbc                   # noqa: E402
import train_conflict_scannet_semantickitti as joint  # noqa: E402

SPLITS = "/scratch/gupta.divyam/SNAP/splits"
WANT_OUTDOOR = 96000
WANT_INDOOR = 102400

ARGV = [
    "--pdnorm", "--force-domain", "native", "--scratch",
    "--steps", "40", "--val-limit", "2", "--seed", "42",
    "--tag", "cap_check", "--plot-dir", os.path.join(SELF, "logs"),
    "--scannet-root", "/scratch/gupta.divyam/scannet_pointcept/scannet",
    "--semantickitti-root", "/scratch/gupta.divyam/SemanticKITTI",
    "--indoor-train-list", SPLITS + "/scannet/scannetv2_train.txt",
    "--indoor-val-list", SPLITS + "/scannet/scannetv2_val_fixed32.txt",
    "--outdoor-train-list", SPLITS + "/semantickitti/semantickitti_train_no00.txt",
    "--outdoor-val-list", SPLITS + "/semantickitti/semantickitti_val_fixed32.txt",
]

# ---- install the wrapper exactly as joint_pdnorm.py does --------------------
_orig_outdoor = joint.build_transform_outdoor


def _outdoor(split, domain, grid, a, coord_scale=1.0):
    a2 = copy.copy(a)
    a2.point_max = WANT_OUTDOOR
    t, patches = _orig_outdoor(split, domain, grid, a2, coord_scale=coord_scale)
    patches.append("SemKITTI SphereCrop point_max %d" % WANT_OUTDOOR)
    return t, patches


joint.build_transform_outdoor = _outdoor
sys.argv = [sys.argv[0]] + ARGV
tbc.build_datasets = joint.build_datasets
args = joint.get_args()
tbc.ddp_setup()
tbc.set_seed(args.seed)
train_sets, val_sets, _ = tbc.build_datasets(args)

fails = []


def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        fails.append(msg)


def spherecrops(ds):
    """Every SphereCrop inside a dataset's transform, whatever shape it is.

    The dataset may hold a Compose (`.transforms`, built objects) or the raw
    config list of dicts it was constructed from, so handle both -- the first
    version of this helper only looked for built objects, found none, and
    reported four false FAILs while the runtime spy below showed the pipeline
    was correct.
    """
    t = getattr(ds, "transform", None)
    seq = getattr(t, "transforms", None)
    if seq is None:
        seq = t if isinstance(t, (list, tuple)) else []
    out = []
    for x in seq:
        if isinstance(x, dict):
            if x.get("type") == "SphereCrop":
                out.append(argparse.Namespace(point_max=x.get("point_max")))
        elif type(x).__name__ == "SphereCrop":
            out.append(x)
    return out


print("\n1. point_max on the SphereCrop instances the datasets hold")
want = {"indoor": WANT_INDOOR, "outdoor": WANT_OUTDOOR}
for split, sets in (("train", train_sets), ("val", val_sets)):
    for dom in ("indoor", "outdoor"):
        sc = spherecrops(sets[dom])
        got = [getattr(x, "point_max", None) for x in sc]
        if not sc:
            print("  SKIP  %s/%-7s transform exposes no inspectable SphereCrop "
                  "(%s); the call-time spy below is the real check"
                  % (split, dom, type(getattr(sets[dom], "transform", None)).__name__))
            continue
        check(got == [want[dom]],
              "%s/%-7s SphereCrop point_max %s, expected %d"
              % (split, dom, got, want[dom]))

print("\n2. what SphereCrop is called with on one real sample")
import datasets.transforms as T   # noqa: E402

SphereCrop = None
for name in dir(T):
    if name == "SphereCrop":
        SphereCrop = getattr(T, name)
if SphereCrop is None:
    for sc in spherecrops(val_sets["outdoor"]) or spherecrops(train_sets["outdoor"]):
        SphereCrop = type(sc)
        break

seen = []
_orig_call = SphereCrop.__call__


def _spy(self, data_dict):
    n_in = len(data_dict.get("coord", []))
    out = _orig_call(self, data_dict)
    seen.append((self.point_max, n_in, len(out.get("coord", []))))
    return out


SphereCrop.__call__ = _spy
for dom in ("indoor", "outdoor"):
    seen.clear()
    _ = tbc.one_sample(val_sets[dom], 0, "cpu")
    caps = {c for c, _, _ in seen}
    print("   %s val item 0: SphereCrop fired %d time(s), caps %s, "
          "points %s" % (dom, len(seen), sorted(caps),
                         [(a, b) for _, a, b in seen]))
    check(caps == {want[dom]},
          "%s sample cropped with point_max %s, expected {%d}"
          % (dom, sorted(caps), want[dom]))
SphereCrop.__call__ = _orig_call

print("\n%s  (%d check(s) failed)"
      % ("FAILED" if fails else "ALL CHECKS PASSED", len(fails)))
sys.exit(1 if fails else 0)
