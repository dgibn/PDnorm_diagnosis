#!/usr/bin/env python
"""Which SNAP parameters actually receive a gradient?  Spy, no training.

Run 14's gradient buffer came out at 17.1M of the model's 49.3M parameters: the
24 `cpe.0` spconv SubMConv3d layers report p.grad is None.  cpe IS in the
forward (ptv3_backbone_domain.py:585), so this checks it on the real model, on a
real sample, in BOTH train() and eval() mode, and reports whether the optimizer
would ever move them.
"""
import os
import sys

SELF = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(SELF)), SELF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch                                          # noqa: E402
import train_branch_conflict as tbc                   # noqa: E402
import train_conflict_scannet_semantickitti as joint  # noqa: E402


def main():
    args = joint.get_args()
    tbc.build_datasets = joint.build_datasets
    tbc.ddp_setup()
    device = torch.device("cuda")
    tbc.set_seed(args.seed)
    train_sets, val_sets, label_dict = tbc.build_datasets(args)
    model = tbc.build_model(args, device)
    text_features = tbc.clip_text_features(label_dict, device, args.amp)

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("trainable: %.2fM in %d tensors"
          % (total / 1e6, sum(1 for p in model.parameters() if p.requires_grad)))

    sample = None
    for i in range(len(train_sets["indoor"])):
        sample = tbc.one_sample(train_sets["indoor"], i, device)
        if sample is not None and sample["point"].shape[0] > 0:
            break

    for mode in ("train", "eval"):
        getattr(model, mode)()
        model.zero_grad(set_to_none=True)
        loss, _, _ = tbc.forward_loss(model, sample, text_features, args)
        loss.backward()
        got = miss = 0
        miss_mods = {}
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                miss += p.numel()
                miss_mods[n.rsplit(".", 1)[0]] = miss_mods.get(n.rsplit(".", 1)[0], 0) + p.numel()
            else:
                got += p.numel()
        print("\n%s mode: %.2fM params WITH grad, %.2fM WITHOUT (%d modules)"
              % (mode, got / 1e6, miss / 1e6, len(miss_mods)))
        for k, v in sorted(miss_mods.items(), key=lambda x: -x[1])[:6]:
            print("    %7.2fM  %s" % (v / 1e6, k))
        model.zero_grad(set_to_none=True)

    # Would an optimizer step move them?  AdamW skips p.grad is None.
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    loss, _, _ = tbc.forward_loss(model, sample, text_features, args)
    loss.backward()
    opt.step()
    moved = frozen = 0
    frozen_mods = []
    for n, p in model.named_parameters():
        if torch.equal(p.detach(), before[n]):
            frozen += p.numel()
            mod = n.rsplit(".", 1)[0]
            if mod not in frozen_mods:
                frozen_mods.append(mod)
        else:
            moved += p.numel()
    print("\nafter ONE AdamW step at lr 1e-2: %.2fM params moved, %.2fM unchanged "
          "across %d modules" % (moved / 1e6, frozen / 1e6, len(frozen_mods)))
    print("unchanged modules (first 8):", frozen_mods[:8])

    # Is cpe.0's output actually consumed?  Perturb its weight and see if the
    # loss changes at all.
    model.eval()
    name = [n for n, _ in model.named_parameters() if n.endswith("cpe.0.weight")][0]
    p = dict(model.named_parameters())[name]
    torch.manual_seed(0)
    with torch.no_grad():
        l0 = float(tbc.forward_loss(model, sample, text_features, args)[0])
        p.add_(torch.randn_like(p) * p.std() * 5.0)
        torch.manual_seed(0)
        l1 = float(tbc.forward_loss(model, sample, text_features, args)[0])
    print("\nperturbing %s by 5 sd: loss %.6f -> %.6f (delta %.6f)"
          % (name, l0, l1, l1 - l0))
    print("=> cpe.0 %s the forward"
          % ("DOES affect" if abs(l1 - l0) > 1e-6 else "does NOT affect"))


if __name__ == "__main__":
    main()
