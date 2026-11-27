"""What the PDNorm branches of SNAP_C.pth actually learned.  CPU only, ~20 s.

    python plots/pdnorm_weight_analysis.py      (from /projects/vig/divs/PDnorm_diagnosis)

Writes plots/pdnorm_analysis/{modules.csv, summary.json, *.png}.

Branch order is the constructor's: ("Outdoor", "Indoor", "Part", "Aerial")
(src/ptv3_backbone_domain.py:816).  A PDNorm module = has `.norm.{0..3}.weight`.
BN branches also carry running_mean / running_var / num_batches_tracked.
"""
import json, os, re
from collections import OrderedDict
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "pdnorm_analysis")
os.makedirs(OUT, exist_ok=True)
DOM = ["Outdoor", "Indoor", "Part", "Aerial"]
EPS = 1e-3                                   # BatchNorm1d eps used by PTv3 here


def load(name):
    return {k: v.float().numpy() if v.dtype.is_floating_point else v.numpy()
            for k, v in torch.load(f"{ROOT}/checkpoints/SNAP_{name}.pth",
                                   map_location="cpu", weights_only=False)["model"].items()}


def pdnorm_modules(sd):
    mods = OrderedDict()
    for k in sd:
        m = re.match(r"(.*)\.norm\.([0-3])\.weight$", k)
        if m:
            mods.setdefault(m.group(1), None)
    out = OrderedDict()
    for m in mods:
        bn = f"{m}.norm.0.running_mean" in sd
        d = dict(type="BN" if bn else "LN",
                 g=np.stack([sd[f"{m}.norm.{i}.weight"] for i in range(4)]),
                 b=np.stack([sd[f"{m}.norm.{i}.bias"] for i in range(4)]))
        if bn:
            d["mu"] = np.stack([sd[f"{m}.norm.{i}.running_mean"] for i in range(4)])
            d["var"] = np.stack([sd[f"{m}.norm.{i}.running_var"] for i in range(4)])
            d["nbt"] = np.array([int(sd[f"{m}.norm.{i}.num_batches_tracked"]) for i in range(4)])
        out[m] = d
    return out


def stage_of(m):
    s = m.replace("backbone.", "")
    if s.startswith("embedding"):
        return "stem"
    g = re.match(r"enc\.(enc\d)", s) or re.match(r"(dec\d)", s)
    if g:
        return g.group(1)
    return {"ups2": "dec2", "ups1": "dec1", "ups": "dec0"}.get(s.split(".")[0], "?")


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def top_jaccard(a, b, q=0.25):
    k = max(1, int(round(q * len(a))))
    A = set(np.argsort(-a)[:k]); B = set(np.argsort(-b)[:k])
    return len(A & B) / len(A | B)


C = load("C")
M = pdnorm_modules(C)
assert len(M) == 79, len(M)
specs = {n: pdnorm_modules(load(n)) for n in ["Indoor", "Outdoor", "Aerial"]}

rows, pairs = [], [(i, j) for i in range(4) for j in range(i + 1, 4)]
for m, d in M.items():
    g, b = d["g"], d["b"]
    C_ = g.shape[1]
    r = OrderedDict(module=m, stage=stage_of(m), type=d["type"], channels=C_)
    gm = g.mean(0)
    # how far each branch's gamma sits from the cross-domain mean, relative to |gamma|
    r["gamma_rel_spread"] = float(np.linalg.norm(g - gm, axis=1).mean() / np.linalg.norm(gm))
    r["beta_spread_over_gamma"] = float(np.linalg.norm(b - b.mean(0), axis=1).mean() / np.linalg.norm(gm))
    for i, j in pairs:
        tag = DOM[i][0] + DOM[j][0]
        r[f"corr_gamma_{tag}"] = pearson(g[i], g[j])
        r[f"jacc_top25_absgamma_{tag}"] = top_jaccard(np.abs(g[i]), np.abs(g[j]))
        r[f"signflip_gamma_{tag}"] = float((g[i] * g[j] < 0).mean())
    for i in range(4):
        r[f"gamma_mean_{DOM[i]}"] = float(np.abs(g[i]).mean())
        r[f"frac_dead_{DOM[i]}"] = float((np.abs(g[i]) < 0.05 * np.median(np.abs(g))).mean())
    if d["type"] == "BN":
        mu, sd_ = d["mu"], np.sqrt(d["var"] + EPS)
        r.update({f"nbt_{DOM[i]}": int(d["nbt"][i]) for i in range(4)})
        for i, j in pairs:
            tag = DOM[i][0] + DOM[j][0]
            pooled = np.sqrt((sd_[i] ** 2 + sd_[j] ** 2) / 2)
            r[f"bn_meanshift_sd_{tag}"] = float(np.median(np.abs(mu[i] - mu[j]) / pooled))
            r[f"bn_abslog_var_ratio_{tag}"] = float(np.median(np.abs(np.log(sd_[i] ** 2 / sd_[j] ** 2))))
        # what ONE shared BN would do at eval: mixture running stats, weights = training share
        w = d["nbt"] / d["nbt"].sum()
        mu_mix = (w[:, None] * mu).sum(0)
        var_mix = (w[:, None] * (sd_ ** 2 + mu ** 2)).sum(0) - mu_mix ** 2
        sd_mix = np.sqrt(var_mix)
        for i in range(4):
            # domain-i features after shared normalisation: mean (mu_i-mu_mix)/sd_mix, std sd_i/sd_mix
            r[f"sharedBN_offset_{DOM[i]}"] = float(np.median(np.abs(mu[i] - mu_mix) / sd_mix))
            r[f"sharedBN_std_{DOM[i]}"] = float(np.median(sd_[i] / sd_mix))
        # effective per-channel gain a_d = gamma_d / sigma_d   (the BN layer is y = a_d x + c_d)
        a = g / sd_
        for i, j in pairs:
            tag = DOM[i][0] + DOM[j][0]
            r[f"eff_gain_abslog_ratio_{tag}"] = float(np.median(np.abs(np.log(np.abs(a[i]) / np.abs(a[j])))))
            r[f"stats_vs_gamma_abslog_{tag}"] = float(np.median(np.abs(np.log(np.abs(g[i] / g[j])))))
    # specialists: which branches moved away from init (gamma=1, beta=0)?
    for n, S in specs.items():
        sg, sb = S[m]["g"], S[m]["b"]
        moved = [float(np.abs(sg[i] - 1).mean() + np.abs(sb[i]).mean()) for i in range(4)]
        r[f"spec_{n}_moved"] = ",".join("%.3g" % x for x in moved)
        k = DOM.index(n)
        r[f"spec_{n}_corr_with_C_{n}"] = pearson(sg[k], g[k])
    rows.append(r)

# ---- whole-network domain fingerprints: concatenate every branch's (gamma, beta)
vec = np.stack([np.concatenate([np.concatenate([M[m]["g"][i] - M[m]["g"].mean(0),
                                                M[m]["b"][i] - M[m]["b"].mean(0)]) for m in M])
                for i in range(4)])
cosmat = (vec @ vec.T) / np.outer(np.linalg.norm(vec, axis=1), np.linalg.norm(vec, axis=1))
rawvec = np.stack([np.concatenate([np.concatenate([M[m]["g"][i], M[m]["b"][i]]) for m in M]) for i in range(4)])
rawcos = (rawvec @ rawvec.T) / np.outer(np.linalg.norm(rawvec, axis=1), np.linalg.norm(rawvec, axis=1))

import csv
keys = list(OrderedDict((k, None) for r in rows for k in r))
with open(f"{OUT}/modules.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]


def agg(sel, key):
    v = [r[key] for r in rows if sel(r) and key in r and r[key] == r[key]]
    return (float(np.median(v)), float(np.min(v)), float(np.max(v))) if v else None


S = OrderedDict()
S["n_modules"] = {"BN": sum(r["type"] == "BN" for r in rows), "LN": sum(r["type"] == "LN" for r in rows)}
S["bn_num_batches_tracked_stem"] = {DOM[i]: int(M["backbone.embedding.stem.norm"]["nbt"][i]) for i in range(4)}
S["domain_fingerprint_cos_centered"] = {f"{DOM[i]}-{DOM[j]}": float(cosmat[i, j]) for i, j in pairs}
S["domain_fingerprint_cos_raw"] = {f"{DOM[i]}-{DOM[j]}": float(rawcos[i, j]) for i, j in pairs}
for t in ["BN", "LN"]:
    sel = lambda r, t=t: r["type"] == t
    S[f"{t}_gamma_rel_spread"] = agg(sel, "gamma_rel_spread")
    S[f"{t}_beta_spread_over_gamma"] = agg(sel, "beta_spread_over_gamma")
    for i, j in pairs:
        tag = DOM[i][0] + DOM[j][0]
        S[f"{t}_corr_gamma_{tag}"] = agg(sel, f"corr_gamma_{tag}")
        S[f"{t}_jacc_top25_{tag}"] = agg(sel, f"jacc_top25_absgamma_{tag}")
        S[f"{t}_signflip_{tag}"] = agg(sel, f"signflip_gamma_{tag}")
bnsel = lambda r: r["type"] == "BN"
for i, j in pairs:
    tag = DOM[i][0] + DOM[j][0]
    for k in ["bn_meanshift_sd", "bn_abslog_var_ratio", "eff_gain_abslog_ratio", "stats_vs_gamma_abslog"]:
        S[f"{k}_{tag}"] = agg(bnsel, f"{k}_{tag}")
for i in range(4):
    S[f"sharedBN_offset_{DOM[i]}"] = agg(bnsel, f"sharedBN_offset_{DOM[i]}")
    S[f"sharedBN_std_{DOM[i]}"] = agg(bnsel, f"sharedBN_std_{DOM[i]}")
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))
np.savez(f"{OUT}/arrays.npz", cosmat=cosmat, rawcos=rawcos)
