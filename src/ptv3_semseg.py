"""SNAP's backbone + PointTransformerV3's OWN segmentation head, copied as is.

Source of the head (fetched 2026-11-23):
  https://raw.githubusercontent.com/Pointcept/Pointcept/main/pointcept/models/default.py
  class DefaultSegmentorV2 -- the segmentor every PTv3 semseg config uses
  (configs/scannet/semseg-pt-v3m1-0-base.py: type="DefaultSegmentorV2").

Upstream, verbatim:

    self.seg_head = (
        nn.Linear(backbone_out_channels, num_classes)
        if num_classes > 0
        else nn.Identity()
    )
    ...
    if isinstance(point, Point):
        while "pooling_parent" in point.keys():
            assert "pooling_inverse" in point.keys()
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        feat = point.feat
    else:
        feat = point
    seg_logits = self.seg_head(feat)

So the PTv3 head is ONE linear layer on the per-point backbone feature -- no
MLP, no norm, no class tokens.  That is what this file uses, unchanged.

SINGLE HEAD OVER THE UNION OF THE LABEL SPACES (user, 2026-11-23)
-----------------------------------------------------------------
There is ONE `seg_head`, exactly upstream's expression, with
num_classes = |ScanNet-20 U SemanticKITTI-19| = 39.  The two label sets share
no class name, so the union is the concatenation:

    union  0..19   ScanNet-20       (segment20 order)        offset  0
    union 20..38   SemanticKITTI-19 (learning_map order)     offset 20

The datasets are NOT touched: each sample's `segment` stays in its own domain's
0-based space and is shifted by the domain offset inside compute_loss /
compute_metrics.  The softmax runs over all 39 classes for every point, so the
model is NOT told the domain at the head -- predicting an indoor point as
"road" is a real error and costs loss.  (With use_pdnorm=True the backbone's
norms still see the domain; with PDNorm off nothing does.)

`backbone_out_channels` comes from SNAP's PTv3 (128, its decoder is
dec_channels=(128,128,128,256)), not the Pointcept config's 64.  SNAP's
backbone decodes back to voxel resolution itself
(ptv3_backbone_domain.py:1146-1190), so the `pooling_parent` loop is kept
verbatim but never fires.

NOT copied: upstream's criteria.  The PTv3 ScanNet config trains with
    CrossEntropyLoss(ignore_index=-1) + LovaszLoss(mode="multiclass", ignore_index=-1)
both weight 1.0.  compute_loss here is the cross-entropy term only (inherited
from SNAPSemSeg, after the label shift).  Lovasz is not implemented in this repo.

Metrics: compute_metrics keeps SNAPSemSeg's per-domain accumulators, now over
39 bins, so SNAPSemSeg.miou(acc) averages over the classes that occur in that
domain's targets -- i.e. that domain's own classes -- while every point
predicted into the OTHER domain's block counts against them.  It also returns
`cross_domain`: how many valid points were predicted into the other block.
"""
import torch
import torch.nn as nn

from .snap import InputEncoder
from .ptv3_backbone_domain import PointTransformerV3
from .snap_semseg import SNAPSemSeg

SCANNET20 = ["wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door",
             "window", "bookshelf", "picture", "counter", "desk", "curtain",
             "refrigerator", "shower curtain", "toilet", "sink", "bathtub",
             "otherfurniture"]
SEMKITTI19 = ["car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
              "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
              "other-ground", "building", "fence", "vegetation", "trunk",
              "terrain", "pole", "traffic-sign"]
DOMAIN_CLASSES = {"Indoor": SCANNET20, "Outdoor": SEMKITTI19}

assert not set(SCANNET20) & set(SEMKITTI19), "label spaces overlap -- union is not a concat"
UNION_CLASSES = [f"{d}/{c}" for d in DOMAIN_CLASSES for c in DOMAIN_CLASSES[d]]
DOMAIN_OFFSET, _o = {}, 0
for _d, _c in DOMAIN_CLASSES.items():
    DOMAIN_OFFSET[_d] = _o
    _o += len(_c)
NUM_UNION = _o                                   # 39


def ptv3_seg_head(backbone_out_channels, num_classes):
    """Pointcept DefaultSegmentorV2.seg_head, verbatim."""
    return (
        nn.Linear(backbone_out_channels, num_classes)
        if num_classes > 0
        else nn.Identity()
    )


class PTv3SemSeg(SNAPSemSeg):
    """SNAP InputEncoder + PTv3 backbone + ONE PTv3 linear head over 39 classes.

    forward() returns a list of (N_i, 39) logit tensors.  compute_loss /
    compute_metrics take `segment` in each domain's own 0-based space (what the
    existing data path produces) and shift it into the union themselves.
    """

    def __init__(
        self,
        use_pdnorm=False,
        pretrained_weights_path=None,
        ignore_index=-1,
        enable_flash=False,
    ):
        nn.Module.__init__(self)             # NOT SNAPSemSeg.__init__: no class tokens

        out_channels = 10
        self.num_classes = {d: NUM_UNION for d in DOMAIN_CLASSES}   # every domain sees all 39
        self.class_names = UNION_CLASSES
        self.domain_offset = dict(DOMAIN_OFFSET)
        self.domain_size = {d: len(c) for d, c in DOMAIN_CLASSES.items()}
        self.ignore_index = ignore_index
        self.enable_flash = enable_flash
        self._last_domains = None

        # --- identical to SNAP / SNAPSemSeg -----------------------------------
        self.input_encoder = InputEncoder(out_channels=out_channels)
        self.backbone = PointTransformerV3(
            in_channels=out_channels * 4,
            enable_flash=enable_flash,
            pdnorm_bn=use_pdnorm,
            pdnorm_ln=use_pdnorm,
        )
        D = self.backbone.backbone_out_channels
        self.embed_dim = D

        if pretrained_weights_path:
            self.load_backbone_weights(pretrained_weights_path)

        # --- PTv3's head: ONE, over the union ---------------------------------
        self.seg_head = ptv3_seg_head(D, NUM_UNION)

    def forward(self, data_dict):
        data_dict = self.input_encoder(data_dict)
        point = self.backbone(data_dict)

        # Pointcept DefaultSegmentorV2.forward, verbatim (a no-op for SNAP's
        # backbone, which has already unpooled to full resolution).
        if hasattr(point, "keys"):
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            feat = point.feat
        else:
            feat = point
        seg_logits = self.seg_head(feat)                    # (N_total, 39)

        offset = [0] + list(point.offset)
        batch_size = len(offset) - 1
        self._last_domains = self._domains(data_dict, batch_size)
        return [seg_logits[offset[i]:offset[i + 1]] for i in range(batch_size)]

    # ------------------------------------------------------------ label shift
    def to_union(self, segment_list, domains=None):
        """Shift each domain-local label tensor into the 39-class union space."""
        domains = domains if domains is not None else self._last_domains
        assert domains is not None and len(domains) == len(segment_list), (
            "need one domain per sample: pass domains=, or call forward() first"
        )
        out = []
        for seg, d in zip(segment_list, domains):
            seg = seg.long().reshape(-1)
            valid = seg != self.ignore_index
            if bool(valid.any()):
                hi = int(seg[valid].max())
                assert hi < self.domain_size[d], (
                    "label %d in domain %s, which has only %d classes -- the usual "
                    "cause is ScanNet built WITHOUT is_scannet_20=True (segment200)"
                    % (hi, d, self.domain_size[d])
                )
            out.append(torch.where(valid, seg + self.domain_offset[d], seg))
        return out

    def compute_loss(self, logits_list, segment_list, domains=None):
        return super().compute_loss(logits_list, self.to_union(segment_list, domains))

    @torch.no_grad()
    def compute_metrics(self, logits_list, segment_list, domains=None):
        domains = domains if domains is not None else self._last_domains
        seg_u = self.to_union(segment_list, domains)
        out = super().compute_metrics(logits_list, seg_u, domains)
        for logits_i, seg_i, d in zip(logits_list, seg_u, domains):
            seg_i = seg_i.to(logits_i.device)
            valid = seg_i != self.ignore_index
            pred = logits_i.argmax(dim=1)[valid]
            lo, n = self.domain_offset[d], self.domain_size[d]
            foreign = int(((pred < lo) | (pred >= lo + n)).sum())
            acc = out[d]
            acc["cross_domain"] = acc.get("cross_domain", 0) + foreign
            acc["n_valid"] = acc.get("n_valid", 0) + int(valid.sum())
        return out
