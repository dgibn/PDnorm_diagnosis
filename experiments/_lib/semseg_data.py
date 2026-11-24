"""Semantic-segmentation data path: the same streams, with no prompts or masks.

SNAPSemSeg removes the M-fold replication on the MODEL side.  This removes the
second one, on the DATA side, which is easy to miss:

`process_data()` builds, for every sample, one binary mask of length N per
prompted instance (datasets/scannet.py:218-220, semantic_kitti.py similarly):

    binary_mask = np.zeros_like(labels)     # (N,)  int64
    binary_mask[point_idxs] = 1
    masks.append(binary_mask)               # x num_obj

On train that is `num_prompt_points`=8 masks -> 8 x 102,400 x 8 B = 6.5 MiB per
sample.  On val `num_obj = len(unique_labels)`, i.e. EVERY instance: a 50-
instance ScanNet scene at 160,981 points is 64 MiB of binary masks, built,
collated and moved to the GPU so the semantic model can ignore all of it.

So `semantic_only()` replaces process_data() with one that forwards the fields
the model actually reads and nothing else.  Prompt sampling, mask painting and
mask_labels all disappear, along with the empty-prompt failure mode: a sweep
with no *thing* instances left is a perfectly good semantic sample, which is
why the 608/1,207 empty-prompt skips of runs 11/13/14-step have no counterpart
here (CLAUDE.md 7(f)).

Collect keys are re-set to match, so nothing downstream indexes a key that is
no longer produced.

    from semseg_data import semantic_only, semseg_transforms, one_sample
"""

import numpy as np
import torch

import train_branch_conflict as tbc
from datasets import collate_utils


# What reaches the model.  InputEncoder reads coord/color/normal/strength and
# substitutes zeros for whatever is absent (src/snap.py:38-50); the backbone
# needs grid_coord and offset (Collect adds offset); PDNorm needs domain.
KEYS_INDOOR = ("coord", "grid_coord", "color", "normal", "segment",
               "condition", "domain")
KEYS_OUTDOOR = ("coord", "grid_coord", "strength", "segment",
                "condition", "domain")

_PASSTHROUGH = ("coord", "grid_coord", "color", "normal", "strength",
                "segment", "condition", "domain")


def semantic_only(cls):
    """Subclass `cls` with a process_data() that builds no prompts or masks."""

    class _SemSeg(cls):
        def process_data(self, data_dict):
            missing = [k for k in ("coord", "grid_coord", "segment")
                       if k not in data_dict]
            if missing:
                raise KeyError(
                    "%s: transform1 produced no %s -- check the GridSample "
                    "keys in the conf_input config carry 'segment'"
                    % (type(self).__name__, "/".join(missing)))
            out = {k: data_dict[k] for k in _PASSTHROUGH if k in data_dict}
            seg = np.asarray(out["segment"]).reshape(-1)
            if len(seg) != len(out["coord"]):
                raise ValueError(
                    "%s: %d labels against %d points after transform1"
                    % (type(self).__name__, len(seg), len(out["coord"])))
            out["segment"] = seg.astype(np.int64)
            return out

    _SemSeg.__name__ = "SemSeg" + cls.__name__
    _SemSeg.__qualname__ = _SemSeg.__name__
    return _SemSeg


def semseg_transforms(builder, *args, **kwargs):
    """Call one of tbc's transform builders, then strip Collect to KEYS_*.

    `builder` is tbc.indoor_transform or the outdoor equivalent; its own
    patches list is returned with ours appended, so the run log still shows
    every deviation from the stock config.

    Call this once PER DATASET.  Constructing a dataset mutates the transform
    list it is handed (DefaultDataset_new splits it into transform1/transform2
    and Compose rewrites the entries), so handing the same list to a second
    dataset raises `KeyError: 'type'` from transforms.py:1312.
    """
    keys = kwargs.pop("keys")
    t, patches = builder(*args, **kwargs)
    tbc._set_collect(t, tuple(keys), patches)
    return t, patches


def collate(batch):
    """Collate semantic-only samples.

    datasets.collate_utils.collate_fn cannot be used here: its Mapping branch
    does an UNCONDITIONAL `batch_["masks"] = [d["masks"] for d in batch]`
    (collate_utils.py:37) before its own guarded copy of the same line (:44),
    so a sample without "masks" raises KeyError.  That file is shared with
    every interactive run, so it is left alone and the few lines we need are
    reimplemented: concatenate the point tensors, keep `segment` per sample,
    pass strings through as a list, and cumsum the offsets.
    """
    out, first = {}, batch[0]
    for key in first:
        vals = [d[key] for d in batch]
        if key == "segment":
            out[key] = [torch.as_tensor(np.asarray(v)).long().reshape(-1)
                        for v in vals]
        elif isinstance(first[key], str):
            out[key] = list(vals)
        else:
            out[key] = torch.cat([torch.as_tensor(np.asarray(v)) for v in vals])
    out["offset"] = torch.cumsum(
        torch.tensor([len(np.asarray(d["coord"])) for d in batch]), dim=0).int()
    return out


def one_sample(dataset, idx, device):
    """Collate one item and move it to `device`.

    Unlike tbc.one_sample() this never returns None: there is no prompt to be
    empty.  `segment` stays a list of per-sample tensors, which is the shape
    SNAPSemSeg.compute_loss() expects.
    """
    batch = collate([dataset[idx % len(dataset)]])
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        elif k == "segment":
            out[k] = [s.to(device, non_blocking=True) for s in v]
        else:
            out[k] = v
    return out


def label_stats(dataset, n, ignore_index=-1, seed=0):
    """Fraction of ignored points and the observed label range over n samples.

    Cheap guard against the two traps in CLAUDE.md: a ScanNet set built without
    is_scannet_20=True (labels run to 199) and a SemanticKITTI set built with
    things_only=True (every stuff point is ignore_index, so ~80% of a sweep
    carries no loss).
    """
    rng = np.random.RandomState(seed)
    idxs = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    lo, hi, ign, tot = None, None, 0, 0
    for i in idxs:
        seg = np.asarray(dataset[int(i)]["segment"]).reshape(-1)
        valid = seg[seg != ignore_index]
        ign += int((seg == ignore_index).sum())
        tot += len(seg)
        if len(valid):
            lo = int(valid.min()) if lo is None else min(lo, int(valid.min()))
            hi = int(valid.max()) if hi is None else max(hi, int(valid.max()))
    return dict(n_samples=len(idxs), frac_ignored=ign / max(tot, 1),
                label_min=lo, label_max=hi, n_points=tot)
