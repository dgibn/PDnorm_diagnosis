"""FlashAttention vs the dense fp32 path: memory, speed, and gradient agreement.

Three questions, in order of what would stop the run:

1. Does flash fit the frames that OOM?  Peak CUDA memory for one fwd+bwd on
   each domain, over a window that straddles SemanticKITTI sequence 01
   (list indices 0-68), which CLAUDE.md 6 fingers as the OOM source.

2. How much does it cost or save in wall clock?

3. DOES IT CHANGE THE MEASUREMENT?  Flash runs attention in fp16.  The whole
   point of this run is a cosine between an indoor and an outdoor gradient
   whose measured value is ~+0.005.  If fp16 attention perturbs a gradient by
   more than that, the estimator is noise.  So: same weights, same seeds, one
   pass each way, report cos(g_flash, g_dense) and the relative L2 gap -- per
   domain and per block.  Both models are loaded from ONE state_dict, so the
   only difference is the attention kernel.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.environ.get("SNAP_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_epoch_conflict as tec
import train_branch_conflict as tbc
from semseg_data import one_sample
from src.snap_semseg import SNAPSemSeg

log = tbc.log


def build_model(device, state, flash):
    m = SNAPSemSeg(num_classes={"Indoor": 20, "Outdoor": 19},
                   use_pdnorm=False, enable_flash=flash).to(device)
    m.load_state_dict(state)
    m.train()
    return m


def fwd_bwd(model, sample, seed):
    """One training fwd+bwd at a pinned seed. Returns (loss, seconds, peak GiB)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.zero_grad(set_to_none=True)
    loss, _ = model.compute_loss(model(sample), sample["segment"])
    loss.backward()
    torch.cuda.synchronize()
    return (float(loss), time.perf_counter() - t0,
            torch.cuda.max_memory_allocated() / 2 ** 30)


def grads(model):
    return {n: p.grad.detach().reshape(-1).double().clone()
            for n, p in model.named_parameters() if p.grad is not None}


def compare(ga, gb):
    """whole-model cos, relative L2 gap, and the worst per-block cos."""
    dot = na = nb = 0.0
    blocks = {}
    for n in ga:
        if n not in gb:
            continue
        a, b = ga[n], gb[n]
        d, x, y = float(torch.dot(a, b)), float(torch.dot(a, a)), float(torch.dot(b, b))
        dot += d; na += x; nb += y
        k = ".".join(n.split(".")[:2])
        s = blocks.setdefault(k, [0.0, 0.0, 0.0])
        s[0] += d; s[1] += x; s[2] += y
    whole = dot / np.sqrt(na * nb) if na > 0 and nb > 0 else float("nan")
    rel = np.sqrt(max(na + nb - 2 * dot, 0.0)) / np.sqrt(na)
    per = {k: v[0] / np.sqrt(v[1] * v[2]) for k, v in blocks.items()
           if v[1] > 0 and v[2] > 0}
    return whole, rel, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, nargs="+",
                    default=[0, 30, 60, 63, 64, 66, 70, 100, 113, 150, 200])
    ap.add_argument("--grad-idx", type=int, nargs="+", default=[0, 64, 150],
                    help="pairs used for the flash-vs-dense gradient comparison")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pairs", type=int, default=250)
    ap.add_argument("--skip-dense-outdoor", action="store_true",
                    help="dense outdoor needs ~43 GiB; set this on a small card")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    assert torch.cuda.is_available(), "no GPU"
    dev = torch.device("cuda")
    tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    log("device %s  %.1f GiB" % (torch.cuda.get_device_name(0), tot))

    ns = argparse.Namespace(
        pairs=a.pairs, indoor_grid=0.02, outdoor_grid=0.05,
        indoor_point_max=102400, outdoor_point_max=96000,
        scannet20=True, include_stuff=True,
        scannet_root=tec.SCANNET_ROOT, semantickitti_root=tec.SEMKITTI_ROOT,
        indoor_train_list=os.path.join(tec.SPLITS, "scannet/scannetv2_train.txt"),
        outdoor_train_list=os.path.join(tec.SPLITS,
                                        "semantickitti/semantickitti_train_no00.txt"),
        indoor_val_list=os.path.join(tec.SPLITS, "scannet/scannetv2_val_fixed32.txt"),
        outdoor_val_list=os.path.join(tec.SPLITS,
                                      "semantickitti/semantickitti_val_fixed32.txt"),
        val_limit=1)
    sets, _ = tec.build(ns)

    # one init, shared by both models -- the ONLY difference is the kernel
    tbc.set_seed(a.seed)
    ref = SNAPSemSeg(num_classes={"Indoor": 20, "Outdoor": 19}, use_pdnorm=False)
    state = {k: v.clone() for k, v in ref.state_dict().items()}
    del ref
    models = {"flash": build_model(dev, state, True),
              "dense": build_model(dev, state, False)}
    log("two models built from one state_dict (%d tensors)" % len(state))

    rows, oom = [], {"flash": 0, "dense": 0}
    log("\n%-5s %-8s | %9s %9s | %9s %9s | %7s" %
        ("idx", "domain", "dense GiB", "flash GiB", "dense s", "flash s", "saved"))
    log("-" * 78)
    for i in a.idx:
        for dom in ("indoor", "outdoor"):
            ds = sets[(dom, "train")]
            if i >= len(ds):
                continue
            s = one_sample(ds, i, dev)
            npts = int(s["coord"].shape[0])
            r = {"idx": i, "domain": dom, "points": npts}
            for mode in ("dense", "flash"):
                if mode == "dense" and dom == "outdoor" and a.skip_dense_outdoor:
                    r[mode] = None
                    continue
                try:
                    lo, sec, pk = fwd_bwd(models[mode], s, a.seed)
                    r[mode] = dict(loss=lo, seconds=sec, peak_gib=pk)
                except torch.cuda.OutOfMemoryError as exc:
                    oom[mode] += 1
                    r[mode] = dict(oom=str(exc)[:120])
                    log("  idx %d %s %s OOM" % (i, dom, mode))
                finally:
                    models[mode].zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
            d, f = r.get("dense"), r.get("flash")
            log("%-5d %-8s | %9s %9s | %9s %9s | %7s"
                % (i, dom,
                   "OOM" if d is None or "oom" in d else "%.2f" % d["peak_gib"],
                   "OOM" if f is None or "oom" in f else "%.2f" % f["peak_gib"],
                   "-" if d is None or "oom" in d else "%.2f" % d["seconds"],
                   "-" if f is None or "oom" in f else "%.2f" % f["seconds"],
                   "%.1fx" % (d["peak_gib"] / f["peak_gib"])
                   if d and f and "oom" not in d and "oom" not in f else "-"))
            rows.append(r)
            del s
            torch.cuda.empty_cache()

    # ---- does the kernel change the gradient? ------------------------------
    log("\nflash vs dense gradient, same weights, same seed:")
    log("%-5s %-8s | %10s %10s | %s" % ("idx", "domain", "cos", "rel L2", "worst blocks"))
    log("-" * 88)
    agree = []
    for i in a.grad_idx:
        for dom in ("indoor", "outdoor"):
            ds = sets[(dom, "train")]
            if i >= len(ds):
                continue
            if dom == "outdoor" and a.skip_dense_outdoor:
                continue
            s = one_sample(ds, i, dev)
            try:
                fwd_bwd(models["dense"], s, a.seed)
                gd = grads(models["dense"])
                models["dense"].zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                fwd_bwd(models["flash"], s, a.seed)
                gf = grads(models["flash"])
                models["flash"].zero_grad(set_to_none=True)
                whole, rel, per = compare(gd, gf)
                worst = sorted(per.items(), key=lambda kv: kv[1])[:3]
                log("%-5d %-8s | %10.6f %10.4f | %s"
                    % (i, dom, whole, rel,
                       ", ".join("%s %.4f" % (k, v) for k, v in worst)))
                agree.append(dict(idx=i, domain=dom, cos=whole, rel_l2=rel,
                                  blocks=per))
            except torch.cuda.OutOfMemoryError as exc:
                log("  idx %d %s grad-compare OOM" % (i, dom))
            finally:
                for m in models.values():
                    m.zero_grad(set_to_none=True)
                del s
                torch.cuda.empty_cache()

    out = dict(device=torch.cuda.get_device_name(0), total_gib=tot,
               seed=a.seed, rows=rows, oom=oom, agreement=agree)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    log("\nwrote %s  (dense OOM %d, flash OOM %d)"
        % (a.out, oom["dense"], oom["flash"]))


if __name__ == "__main__":
    main()
