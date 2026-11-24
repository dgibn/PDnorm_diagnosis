#!/usr/bin/env python
"""Run 12 pre-flight: prove PDNorm is wired the way run 12 claims.

Run 08/09 shipped a bug where the provenance record said a transform was
inserted on a run where it never fired once (see 09/README.md).  The lesson was
to assert the mechanism with a spy rather than trust the log line, so this does
that for PDNorm before the run is launched.

Asserts, in order:

  1. The model built with --pdnorm actually contains PDNorm modules, each with
     decouple=True and adaptive=False (decoupled norms, no modulation path).
  2. A ScanNet forward drives ONLY the "Indoor" branch and a SemanticKITTI
     forward ONLY the "Outdoor" branch -- measured by a spy on PDNorm.forward,
     not inferred from the transform list.
  3. "Part" and "Aerial" receive no gradient on either pass.
  4. The per-domain norm parameters therefore appear in exactly one side's
     gradient, so _cos_pair() drops them: a pure-PDNorm module comes back
     n_shared=0 / cos=None, and the whole-model cosine is finite and computed
     over the SHARED parameters only.
  5. Reports the parameter-count delta against the no-PDNorm model (run 11's)
     and peak CUDA memory, so the 96,000 SemKITTI crop cap can be re-checked.

    python check_pdnorm_wiring.py          # needs a GPU; see smoke.sh
"""
import os
import sys

SELF = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(os.path.dirname(SELF), "_lib")
for _p in (os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(SELF)), LIB):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch                                          # noqa: E402

import train_branch_conflict as tbc                   # noqa: E402
import train_conflict_scannet_semantickitti as joint  # noqa: E402
from train_joint_drift_timeline import _copy_args, _cos_pair   # noqa: E402
from src.ptv3_backbone_domain import PDNorm           # noqa: E402

SPLITS = "/scratch/gupta.divyam/SNAP/splits"
OUTDOOR_POINT_MAX = 96000
EXPECT = {"indoor": "Indoor", "outdoor": "Outdoor"}

ARGV = [
    "--pdnorm", "--force-domain", "native", "--scratch",
    "--steps", "40", "--conflict-every", "10", "--val-limit", "2",
    "--layer-depth", "3", "--seed", "42", "--lr", "1e-4",
    "--tag", "pdnorm_wiring", "--plot-dir", os.path.join(SELF, "logs"),
    "--scannet-root", "/scratch/gupta.divyam/scannet_pointcept/scannet",
    "--semantickitti-root", "/scratch/gupta.divyam/SemanticKITTI",
    "--indoor-train-list", SPLITS + "/scannet/scannetv2_train.txt",
    "--indoor-val-list", SPLITS + "/scannet/scannetv2_val_fixed32.txt",
    "--outdoor-train-list", SPLITS + "/semantickitti/semantickitti_train_no00.txt",
    "--outdoor-val-list", SPLITS + "/semantickitti/semantickitti_val_fixed32.txt",
]

fails = []


def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        fails.append(msg)


# --- build exactly as run 12 will -------------------------------------------
sys.argv = [sys.argv[0]] + ARGV
_orig_outdoor = joint.build_transform_outdoor


def _outdoor(split, domain, grid, a, coord_scale=1.0):
    import copy as _c
    a2 = _c.copy(a)
    a2.point_max = OUTDOOR_POINT_MAX
    return _orig_outdoor(split, domain, grid, a2, coord_scale=coord_scale)


joint.build_transform_outdoor = _outdoor
tbc.build_datasets = joint.build_datasets
args = joint.get_args()
tbc.ddp_setup()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device: %s" % device)
tbc.set_seed(args.seed)
_, val_sets, label_dict = tbc.build_datasets(args)
model = tbc.build_model(args, device)
full_args = _copy_args(args, layer_depth=99, pdnorm_rows=False)

# --- 1. the model really has decoupled PDNorm --------------------------------
print("\n1. PDNorm modules present and configured as claimed")
pds = [(n, m) for n, m in model.named_modules() if isinstance(m, PDNorm)]
check(len(pds) > 0, "%d PDNorm modules in the model" % len(pds))
check(all(m.decouple for _, m in pds), "every PDNorm has decouple=True")
check(not any(m.adaptive for _, m in pds),
      "no PDNorm has adaptive=True (no modulation path, no 'context' needed)")
doms = {tuple(m.domains) for _, m in pds}
check(len(doms) == 1, "all PDNorm modules share one domain tuple: %s" % (doms,))
domains = list(doms)[0]
for want in EXPECT.values():
    check(want in domains, "'%s' is a branch of %s" % (want, (domains,)))

pdmap = tbc.pdnorm_param_domains(model)
by_dom = {}
for pn, d in pdmap.items():
    by_dom.setdefault(d, []).append(pn)
print("   per-domain norm parameters: %s"
      % {d: len(v) for d, v in sorted(by_dom.items())})

n_pd_par = sum(p.numel() for n, p in model.named_parameters() if n in pdmap)
n_all = sum(p.numel() for p in model.parameters())
print("   %.2fM total parameters, %.3fM of them in per-domain norm branches"
      % (n_all / 1e6, n_pd_par / 1e6))

# --- 2/3. spy on which branch each domain's forward drives -------------------
print("\n2. a forward drives exactly one branch, and it is the right one")
seen = {"domains": set(), "indices": set()}
_orig_fwd = PDNorm.forward


def _spy(self, point):
    d = point.domain if isinstance(point.domain, str) else point.domain[0]
    seen["domains"].add(d)
    seen["indices"].add(self.domains.index(d) if self.decouple else -1)
    return _orig_fwd(self, point)


PDNorm.forward = _spy


def probe_sample(dom):
    ds = val_sets[dom]
    for i in range(len(ds)):
        s = tbc.one_sample(ds, i, device)
        if s is not None and s["point"].shape[0] > 0:
            return tbc.cap_prompts(s, args.num_prompt_points)
    raise SystemExit("no usable val item for %s" % dom)


text_features = tbc.clip_text_features(label_dict, device, args.amp)
samples = {d: probe_sample(d) for d in ("indoor", "outdoor")}
print("   probe clouds: indoor %d pts, outdoor %d pts"
      % (samples["indoor"]["coord"].shape[0], samples["outdoor"]["coord"].shape[0]))

grads, used = {}, {}
model.eval()
for dom in ("indoor", "outdoor"):
    seen["domains"], seen["indices"] = set(), set()
    torch.manual_seed(1234)
    grads[dom] = tbc.backward_grads(model, samples[dom], text_features, full_args, None)
    used[dom] = (set(seen["domains"]), set(seen["indices"]))
    check(grads[dom] is not None, "%s backward produced finite gradients" % dom)
    check(used[dom][0] == {EXPECT[dom]},
          "%s forward drove branch(es) %s, expected {'%s'}"
          % (dom, sorted(used[dom][0]), EXPECT[dom]))
PDNorm.forward = _orig_fwd

print("\n3. the undriven branches receive nothing")
flat = {dom: {n: v for p in g.values() for n, v in p.items()}
        for dom, g in grads.items()}
for dom in ("indoor", "outdoor"):
    wrong = [n for n in flat[dom] if pdmap.get(n) not in (None, EXPECT[dom])]
    check(not wrong, "%s gradient touches no foreign norm branch (%d offenders)"
          % (dom, len(wrong)))
dead = [d for d in domains if d not in EXPECT.values()]
touched_dead = [n for dom in flat for n in flat[dom] if pdmap.get(n) in dead]
check(not touched_dead,
      "branches %s receive no gradient on either pass (%d offenders)"
      % (dead, len(touched_dead)))

# --- 4. what the cosine is then computed over --------------------------------
print("\n4. the cosine is taken over the shared parameters only")
cos, n_in, n_out, n_shared = _cos_pair(flat["indoor"], flat["outdoor"])
n_only_in = len(set(flat["indoor"]) - set(flat["outdoor"]))
n_only_out = len(set(flat["outdoor"]) - set(flat["indoor"]))
check(cos is not None and abs(cos) <= 1.0,
      "whole-model cos = %s (finite, |cos| <= 1)"
      % ("%.4f" % cos if cos is not None else None))
print("   %d shared parameters;  indoor-only %d, outdoor-only %d"
      % (n_shared, n_only_in, n_only_out))
check(n_only_in > 0 and n_only_out > 0,
      "each side has its own norm parameters, excluded from the cosine")
pure = [m for m in grads["indoor"]
        if all(pdmap.get(n) for n in grads["indoor"][m])]
if pure:
    m0 = pure[0]
    c0, _, _, k0 = _cos_pair(grads["indoor"].get(m0) or {},
                             grads["outdoor"].get(m0) or {})
    check(k0 == 0 and c0 is None,
          "pure-PDNorm group '%s' -> n_shared=0, cos=None (blank heatmap row)" % m0)
    print("   %d of %d probe groups are pure per-domain norm"
          % (len(pure), len(grads["indoor"])))

# --- 5. memory, against run 11's budget --------------------------------------
print("\n5. memory")
if device.type == "cuda":
    print("   peak allocated during this check: %.2f GiB (one model, two backwards)"
          % (torch.cuda.max_memory_allocated() / 1024 ** 3))
    print("   note the 40-step smoke that follows is what tests the real "
          "budget at the 96,000 SemanticKITTI cap.")

print("\n%s  (%d check(s) failed)" % ("FAILED" if fails else "ALL CHECKS PASSED", len(fails)))
sys.exit(1 if fails else 0)
