# Oct 13–20 branch-conflict experiment — never finished

The original five-arm experiment: *native*, *forced*, *forced+grid*
(`--geom-to-forced`, tag `geomgrid`), *forced+coords* (`--geom-coords-only`, tag
`coordonly`) and *nopdnorm*, measuring per-layer cosine between per-domain gradients
on the released checkpoints' domains.

**There is no completed result.** Only three `_partial` JSONs exist, all 2026-10-19:
`branch_conflict_scratch_{native,forced_indoor,forced_outdoor}_partial.json`. No
`branch_conflict_<tag>.json` was ever written. Nothing in CLAUDE.md should be read
as reporting this experiment.

The launchers (`train_branch_conflict{,_scratch,_splits}.sh`) still reference
`$SNAP/plots` and `tools/train_branch_conflict.py`; **the module now lives in
`experiments/_lib/`**, so they need the same path edit the run folders' `run.sh`
already carry before they will run.

Run 04 is the descendant that did finish, with a narrower question (two datasets,
no forcing).

Note: this probe needs ~23 GiB and OOMs on a5000 — request a6000.

`logs/` holds the Oct 13–20 SLURM output for these arms plus the node-diagnosis jobs
from the same period.
