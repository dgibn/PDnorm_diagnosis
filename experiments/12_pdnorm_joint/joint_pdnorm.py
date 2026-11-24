#!/usr/bin/env python
"""Run 12 launcher: the joint trainer, with a SemanticKITTI-only crop cap.

`train_conflict_scannet_semantickitti.py` applies `--point-max` to BOTH domains,
but run 11 capped SemanticKITTI at 96,000 while ScanNet kept 102,400, and run 12
has to reproduce that pipeline exactly: run 11's joint arm is the only no-PDNorm
joint run on the no-00 train list, so it is run 12's control.  Setting
`--point-max 96000` instead would also crop ScanNet, which `SphereCrop` already
fires on for about 20 of the 32 val scenes, and would move the indoor side too.

So this adds `--outdoor-point-max`, the same wrapper run 11 uses
(`train_lockstep_triplet.py:103-110`): `build_datasets` looks
`build_transform_outdoor` up from module globals at call time, so rebinding it
here changes the outdoor pipeline without editing anything on disk.  Every other
argument is forwarded to the trainer untouched.

    python joint_pdnorm.py --outdoor-point-max 96000 --pdnorm [trainer args...]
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

import train_conflict_scannet_semantickitti as joint   # noqa: E402

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--outdoor-point-max", type=int, default=None,
                 help="SphereCrop cap for SemanticKITTI ONLY; ScanNet keeps "
                      "--point-max.  Default: same as --point-max.")
mine, rest = pre.parse_known_args()
sys.argv = [sys.argv[0]] + rest

if mine.outdoor_point_max:
    _orig_outdoor = joint.build_transform_outdoor

    def _outdoor(split, domain, grid, a, coord_scale=1.0):
        a2 = copy.copy(a)
        a2.point_max = mine.outdoor_point_max
        t, patches = _orig_outdoor(split, domain, grid, a2, coord_scale=coord_scale)
        patches.append("SemKITTI SphereCrop point_max %d (run 11's cap; "
                       "ScanNet keeps %d)" % (mine.outdoor_point_max, a.point_max))
        return t, patches

    joint.build_transform_outdoor = _outdoor

joint.main()
