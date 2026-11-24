# 05 — gradient conflict at four different sets of weights

`compare_sn_sk` · job 11586422 · 2026-11-03 · ~1 min

Not training. Loads four checkpoints and, at each, measures the
ScanNet-vs-SemanticKITTI gradient cosine on **one fixed pair of samples**, 2 repeats,
same 38 layers as run 04. Run 04 asks "how does conflict evolve during training?";
this asks "does it depend on where in weight space you stand?".

| weight set | mean cosine (2 repeats) | layers negative |
|---|---|---|
| random init | −0.160 / −0.140 | 33/38 |
| **ScanNet only** (`sn_scratch_bn.pth`) | **+0.040 / +0.035** | **13/38** |
| SemKITTI only (`sk_scratch_bn_fix.pth`) | +0.004 / −0.004 | 27/38 |
| joint BN (`nopdnorm_sn_sk.pth`) | −0.053 / −0.035 | 27/38 |

The ScanNet-only weights are the least conflicted of the four and the joint weights
sit in the conflicted regime — worth following up before writing any of this up.
Single fixed sample pair, 2 repeats: treat the ordering as suggestive, not measured.

    sbatch experiments/05_checkpoint_compare/run.sh
