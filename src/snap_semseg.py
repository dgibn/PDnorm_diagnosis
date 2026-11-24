"""SNAP without the interactive path: plain per-point semantic segmentation.

The backbone is untouched -- this is SNAP's InputEncoder + PointTransformerV3
(PDNorm optional, exactly as in src/snap.py).  What is removed is the whole
promptable decoder:

    prompt_encoder, text_prompt_encoder, point_pos_embeddings_module,
    Merge (the prompt x point cross-attention), iou_token / mask_token /
    text_token, iou_head / text_head, run_mask_decoder, random_sample_clicks,
    compute_loss_weights, the iterative-click loop, and the
    dice / focal / iou / text losses.

WHAT REPLACES THE MASK TOKEN
----------------------------
SNAP computes its mask logits as a dot product between per-point features and
ONE prompt-conditioned query (src/snap.py:294):

    logits[n]   = point_feat[n] . mask_head(mask_token_out)        (N,)

Semantic segmentation is the same operation with a fixed bank of queries, one
per class, and no cross-attention conditioning:

    logits[n,c] = point_feat[n] . mask_head(class_token[c])        (N, C)

So `mask_head` is kept BIT-FOR-BIT as SNAP defines it -- Linear(D,D), ReLU,
Linear(D,D) -- and `nn.Embedding(1, D)` becomes `nn.Embedding(C_domain, D)`,
one bank per domain.  The head architecture is the interactive head's; only
the number of queries and the source of their conditioning change.

Dropped with no analogue: `iou_token`/`iou_head` (there is no per-mask quality
to predict when the prediction is an argmax over classes) and
`text_token`/`text_head` (closed-set: the class is the output index).  To go
open-vocabulary later, replace the class bank with frozen CLIP text embeddings
of the class names and keep a projection -- the shape of the dot product does
not change.

WHY IT IS CHEAPER
-----------------
`run_mask_decoder` replicates the entire cloud once per prompt
(`torch.repeat_interleave`, src/snap.py:253-254), so every stage after it is
M x N x D.  At N=102,400 and M=8 prompts that is 41.2 GMAC and 0.78 GiB of
activations held for backward; here it is 0.26 GMAC and 7.8 MiB, and the M
axis does not exist.  The backbone cost is unchanged.

DATA REQUIREMENT -- READ BEFORE TRAINING ON THE experiments/ STREAMS
--------------------------------------------------------------------
`segment` must survive to the model, at voxel resolution.  It is always
COMPUTED (it is where `mask_labels` comes from, datasets/scannet.py:188) but
SNAP itself never reads it -- src/snap.py has no reference to "segment" at all.
Three things to check:

1. It must be in the `Collect` keys.  In experiments/_lib/train_branch_conflict.py
   the outdoor builder collects it (:522) and the indoor one does NOT (:502),
   deliberately: both ScanNet splits are pinned to the train key set so
   prompted_miou() and the conflict probe push val samples through the
   identical forward.  Add "segment" to BOTH indoor splits, not just train, or
   that invariant breaks.

2. The outdoor `segment` is THINGS-ONLY by default.
   train_semantickitti_scratch.py:187 does `segment[panoptic == 0] = ignore_index`
   whenever `things_only=True`, which is what `--include-stuff` off means and
   what every run in CLAUDE.md 4d/4f used.  Every stuff point -- road,
   building, vegetation, sidewalk, terrain -- is then -1 and contributes no
   loss.  For semantic segmentation pass `--include-stuff`, or drop that line.

3. The indoor `segment` is ScanNet-200, not ScanNet-20 (see DEFAULT_NUM_CLASSES).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .snap import InputEncoder
from .ptv3_backbone_domain import PointTransformerV3


# Per-domain class counts.  Keys must match the `domain` string the dataset
# stamps on each sample (conf_input/<ds>.py, dict(type="Add", keys_dict=...)).
#
# These match what the experiments/ streams ACTUALLY put in `segment`, which is
# not what conf_input's class lists suggest -- check both before trusting them:
#
#   Indoor   datasets/scannet.py:94-97 picks segment20.npy vs segment200.npy
#            off `is_scannet_20`, which DEFAULTS TO FALSE and which nothing
#            under experiments/ passes -- so runs 01-16 all trained on
#            ScanNet-200.  For a 20-class head the dataset MUST be built with
#            is_scannet_20=True.  On disk (scene0000_00):
#              segment20.npy   [-1, 19],  16 distinct, 26.9% ignore
#              segment200.npy  [-1, 172], 41 distinct,  5.4% ignore
#   Outdoor  SemanticKITTI's learning_map -> 19 classes + ignore_index
#            (datasets/semantic_kitti.py:284-321).
DEFAULT_NUM_CLASSES = {
    "Indoor": 20,    # ScanNet-20  -- REQUIRES is_scannet_20=True on the dataset
    "Outdoor": 19,   # SemanticKITTI-19
}


class SNAPSemSeg(nn.Module):
    """Per-point semantic segmentation with SNAP's backbone and head form.

    Args:
        num_classes: {domain_name: n_classes}.  One class-token bank per entry.
        use_pdnorm:  pass through to the backbone's pdnorm_bn / pdnorm_ln.
        ignore_index: label value excluded from the loss and the metrics.
        share_mask_head: one `mask_head` for every domain (default, and the
            faithful analogue of SNAP, which has a single mask_head) or one
            per domain.
        logit_scale: optional fixed multiplier on the dot-product logits.  The
            interactive model fed these logits to BCE/dice, which is far less
            sensitive to their scale than softmax cross-entropy is; if training
            is slow to move, this is the first knob to try (e.g. 1/sqrt(D)
            normalisation, or set `normalize_queries=True`).
        normalize_queries: L2-normalise the class queries and the point
            features before the dot product, turning the logits into cosines.
        enable_flash: use FlashAttention in PTv3 instead of the fp32
            (N', H, K, K) path.  DEFAULT FALSE -- src/snap.py keeps its own
            hardcoded False and is untouched, so every earlier result and
            every cached sweep (CLAUDE.md 4e item 3, 5) is unaffected.  The
            non-flash path materialises N_pad * H * K floats per block, which
            is what OOMs on sparse outdoor sweeps; flash never builds it.
            Changes numerics: flash runs attention in fp16.
    """

    def __init__(
        self,
        num_classes=None,
        use_pdnorm=False,
        pretrained_weights_path=None,
        ignore_index=-1,
        share_mask_head=True,
        logit_scale=1.0,
        normalize_queries=False,
        enable_flash=False,
    ):
        super().__init__()

        out_channels = 10
        self.num_classes = dict(num_classes or DEFAULT_NUM_CLASSES)
        self.ignore_index = ignore_index
        self.share_mask_head = share_mask_head
        self.logit_scale = logit_scale
        self.normalize_queries = normalize_queries

        # --- identical to SNAP ------------------------------------------------
        self.input_encoder = InputEncoder(out_channels=out_channels)
        self.enable_flash = enable_flash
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

        # --- the class-token bank: SNAP's mask_token, one per class ----------
        self.class_tokens = nn.ModuleDict(
            {d: nn.Embedding(c, D) for d, c in self.num_classes.items()}
        )

        # --- SNAP's mask_head, unchanged (src/snap.py:126-130) ---------------
        def _mask_head():
            return nn.Sequential(
                nn.Linear(D, D),
                nn.ReLU(),
                nn.Linear(D, D),
            )

        if share_mask_head:
            self.mask_head = _mask_head()
        else:
            self.mask_head = nn.ModuleDict({d: _mask_head() for d in self.num_classes})

    # ------------------------------------------------------------------ utils
    def load_backbone_weights(self, path):
        """Load a PTv3 checkpoint into the backbone, dropping its seg_head.

        Same convention as SNAP.__init__ (src/snap.py:84-95).
        """
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = {}
        for k, v in checkpoint["state_dict"].items():
            if k in ("module.seg_head.weight", "module.seg_head.bias"):
                continue
            state_dict[k.replace("module.backbone.", "")] = v
        self.backbone.load_state_dict(state_dict)
        print("Weights loaded")

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def _domains(self, data_dict, batch_size):
        """The per-sample domain string.

        `collate_fn` turns a str field into a list of str (collate_utils.py:26),
        and PDNorm itself reads `point.domain[0]` (ptv3_backbone_domain.py:276-279),
        i.e. upstream already assumes one domain per batch.  Accept both forms,
        and a single string broadcast over the batch.
        """
        dom = data_dict["domain"]
        if isinstance(dom, str):
            return [dom] * batch_size
        dom = list(dom)
        if len(dom) == 1 and batch_size > 1:
            return dom * batch_size
        assert len(dom) == batch_size, (
            "got %d domain entries for a batch of %d" % (len(dom), batch_size)
        )
        return dom

    def queries(self, domain):
        """(C_domain, D) class queries, after the mask head."""
        assert domain in self.class_tokens, (
            "no class-token bank for domain %r; known: %s"
            % (domain, sorted(self.class_tokens))
        )
        head = self.mask_head if self.share_mask_head else self.mask_head[domain]
        q = head(self.class_tokens[domain].weight)
        if self.normalize_queries:
            q = F.normalize(q, p=2, dim=1)
        return q

    # ---------------------------------------------------------------- forward
    def forward(self, data_dict):
        """Returns a list of (N_i, C_i) logit tensors, one per batch element.

        A list rather than one tensor because the class count is per-domain, so
        a mixed-domain batch has ragged logits.  This matches the list-per-batch
        -element convention the rest of the codebase uses for masks/segment.
        """
        data_dict = self.input_encoder(data_dict)
        point = self.backbone(data_dict)

        offset = [0] + list(point.offset)
        batch_size = len(offset) - 1
        domains = self._domains(data_dict, batch_size)

        logits_list = []
        for i in range(batch_size):
            feat_i = point.feat[offset[i]:offset[i + 1], :]        # (N_i, D)
            if self.normalize_queries:
                feat_i = F.normalize(feat_i, p=2, dim=1)
            q = self.queries(domains[i])                            # (C_i, D)
            logits_i = feat_i @ q.t()                               # (N_i, C_i)
            if self.logit_scale != 1.0:
                logits_i = logits_i * self.logit_scale
            logits_list.append(logits_i)
        return logits_list

    # ------------------------------------------------------------------- loss
    def compute_loss(self, logits_list, segment_list):
        """Cross-entropy over the points of every batch element.

        segment_list: list of (N_i,) integer label tensors at VOXEL resolution,
        i.e. `data_dict["segment"]` as collate_utils.py:49 produces it.
        Points labelled `ignore_index` contribute nothing.
        """
        assert len(logits_list) == len(segment_list), (
            "%d logit tensors vs %d label tensors" % (len(logits_list), len(segment_list))
        )
        total, n_points = 0.0, 0
        for logits_i, seg_i in zip(logits_list, segment_list):
            seg_i = seg_i.to(logits_i.device).long().reshape(-1)
            assert seg_i.shape[0] == logits_i.shape[0], (
                "labels (%d) and points (%d) disagree -- `segment` must be the "
                "post-GridSample array, not the raw one"
                % (seg_i.shape[0], logits_i.shape[0])
            )
            valid = seg_i != self.ignore_index
            if n_valid := int(valid.sum()):
                hi = int(seg_i[valid].max())
                assert hi < logits_i.shape[1], (
                    "label %d but the head has only %d classes -- the usual "
                    "cause is a ScanNet dataset built WITHOUT is_scannet_20=True, "
                    "which loads segment200.npy (labels up to 199). Left "
                    "unchecked this surfaces as a CUDA device-side assert "
                    "inside backward()." % (hi, logits_i.shape[1])
                )
            if n_valid == 0:
                continue
            total = total + F.cross_entropy(
                logits_i[valid], seg_i[valid], reduction="sum"
            )
            n_points += n_valid

        if n_points == 0:
            # keep the graph alive so the step is a no-op rather than a crash
            loss = sum(l.sum() for l in logits_list) * 0.0
            return loss, {"CE Loss": loss, "Total loss": loss, "n_points": 0}

        loss = total / n_points
        return loss, {"CE Loss": loss, "Total loss": loss, "n_points": n_points}

    # ---------------------------------------------------------------- metrics
    @torch.no_grad()
    def compute_metrics(self, logits_list, segment_list, domains=None):
        """Per-domain intersection / union / target counts, for mIoU.

        Returns {domain: {"intersection": (C,), "union": (C,), "target": (C,)}}
        as int64 CPU tensors, to be summed over a whole val set before dividing
        -- mIoU is not an average of per-scene mIoUs.
        """
        out = {}
        for i, (logits_i, seg_i) in enumerate(zip(logits_list, segment_list)):
            dom = domains[i] if domains is not None else next(iter(self.num_classes))
            C = self.num_classes[dom]
            seg_i = seg_i.to(logits_i.device).long().reshape(-1)
            pred = logits_i.argmax(dim=1)

            valid = seg_i != self.ignore_index
            pred, seg_i = pred[valid], seg_i[valid]

            inter = pred[pred == seg_i]
            area_inter = torch.histc(inter.float(), bins=C, min=0, max=C - 1)
            area_pred = torch.histc(pred.float(), bins=C, min=0, max=C - 1)
            area_tgt = torch.histc(seg_i.float(), bins=C, min=0, max=C - 1)
            area_union = area_pred + area_tgt - area_inter

            acc = out.setdefault(dom, {
                "intersection": torch.zeros(C, dtype=torch.long),
                "union": torch.zeros(C, dtype=torch.long),
                "target": torch.zeros(C, dtype=torch.long),
            })
            acc["intersection"] += area_inter.long().cpu()
            acc["union"] += area_union.long().cpu()
            acc["target"] += area_tgt.long().cpu()
        return out

    @staticmethod
    def miou(acc):
        """mIoU over the classes that actually occur, from compute_metrics()."""
        seen = acc["target"] > 0
        if int(seen.sum()) == 0:
            return float("nan")
        iou = acc["intersection"][seen].double() / acc["union"][seen].double().clamp(min=1)
        return float(iou.mean())
