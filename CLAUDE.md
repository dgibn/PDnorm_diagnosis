# CLAUDE.md — working context for `/projects/vig/divs/PDnorm_diagnosis` (originally `SNAP/`)

Carried-over state from previous Claude Code sessions (2026-10-02 → 2026-11-24).
Last updated 2026-11-24 (runs 16–18 written up in **§4k**, the repo move in §2).
**This copy is the newest.** `SNAP/CLAUDE.md` stops at Nov 23 and
`/projects/vig/divs/CLAUDE.md` at Nov 17. Everything below was verified on disk or
measured in a run; numbers quoted are from executed cells, not estimates.

> **Nov 3 reorganisation — read first.** Every *training* script and result moved
> out of `SNAP/tools/` and `SNAP/plots/` into **`SNAP/experiments/`**, one folder per
> run (`experiments/README.md` is the index). Paths in §2–§4e below that say
> `tools/train_*` or `plots/{scannet,semantickitti}_*` are historical; the files now
> live under `experiments/_lib/` and `experiments/0N_*/`. The gradient-conflict work
> (runs 04–11) is in **§4f**. The §4–§4c inference-sweep outputs (`plots/mious_*`,
> the three sweep JSONs, `input_stats.txt`) are **no longer on disk anywhere** — see §7.


> **Copied into `PDnorm_diagnosis` on 2026-11-24.** Paths below describe the
> original `/projects/vig/divs/SNAP` layout: `SNAP/experiments/X` is now
> `PDnorm_diagnosis/experiments/X`, and `SNAP/src`, `datasets`, `utils`,
> `conf_input`, `checkpoints` are at this repo's root. Runs 02 and 10, `_throwaway/`
> and `_legacy_oct19_branch_conflict/` were left in SNAP. The `run.sh` launchers
> still `cd` into SNAP. See README.md.

> **Nov 27 — `SNAP/` deleted; this repo is now the only copy.** Everything in the old
> `SNAP/` was transferred here first (`rsync --ignore-existing`, then a dry run showed 0
> missing files and matching sizes for `checkpoints/`, `experiments/`, `plots/`,
> `data_cache/`, `assets/`). Paths: `/projects/vig/divs/SNAP` is
> now `/projects/vig/divs/PDnorm_diagnosis` in every `.py` and `.sh` file; `grep` finds
> no remaining references in code. Historical mentions of `SNAP/` in this document are
> left as written.
>
> **Decisions made in the merge:**
> - `experiments/_lib/train_epoch_conflict.py` — taken from the old `SNAP/` copy (Nov 25
>   version with the geometry-norm and `--common-grid` options that runs 19–22 used),
>   with its hardcoded path replaced by the `SNAP_ROOT` form.
> - Where the copies differed only by the `SNAP_ROOT` environment-variable fallback, this
>   repo's version was kept (`tools/grid_scaled_sweep.py`, `tools/preprocess_scannet.py`,
>   and the `_lib/` launch scripts).
> - `README.md`, `CLAUDE.md`, `.gitignore`: this repo's versions kept. The old
>   `SNAP/.gitignore` also excluded `dev_logs/` and `dev_checkpoints/`; not carried over.
> - **Nov 27 — `dg_logs/` and `dev_logs/` deleted** on request. `dg_logs/` held SLURM
>   `.out`/`.err` files from the earlier diagnostic and smoke jobs; `dev_logs/` held three
>   Dec-2025 single-mask test logs. Nothing in the code reads them. The launch scripts
>   write SLURM output to `logs/` inside each run folder, so `sbatch` needs no `dg_logs/`.
> - Not carried over, because deleted in the old `SNAP/` working tree:
>   `Evaluation.md`, `ipython_demo_support/utils.py`.
> - The old `SNAP/` git history (upstream `neu-vi/SNAP` commits and its 14 uncommitted
>   changes) is gone from disk. The only retained history is this repo's git. The
>   uncommitted code changes exist here as files; `src/snap.py` was already identical.
>
> **Still not in git:** `.gitignore` excludes checkpoints, JSON, NPZ, PNG and logs, so the
> results exist only on disk. Nothing in this repo has been committed for the Nov 27
> merge; commit when you decide what to track.
>
> **Doc drift:** `/projects/vig/divs/CLAUDE.md` (Nov 17) and the old `SNAP/CLAUDE.md`
> (Nov 23) are superseded by this file.

---

## 1. The work

Evaluating **SNAP** (promptable 3D point-cloud segmentation, PTv3 backbone with
PDNorm domain branches) in *segment-everything* mode, across three domains:

| domain | probe cloud | GT instances (after voxelisation) |
|---|---|---|
| Aerial | `SNAP/data_examples/STPLS3D/example_1.pth` | 31 |
| Indoor | `SNAP/data_examples/ScanNet/scene0046_02` | 50 |
| Outdoor | KITTI-360 raw sweep, drive_0000 frame 2337 | 34 |

Two axes are swept: the **PDNorm branch** (conditioning) and the **checkpoint**
(`SNAP_C` / `SNAP_Indoor` / `SNAP_Outdoor` / `SNAP_Aerial`).

### Machine / environment

- Login node is `explorer-02` — **no GPU, and it kills heavy Python (exit 137)**.
  GPU work goes through `srun`, e.g.
  `srun --partition=jiang --gres=gpu:a6000:1 --cpus-per-task=8 --mem=64G --time=01:00:00 ...`
- Conda env for SNAP: **`Lidar_Seg`** (torch 2.4.1). It has **no `ipykernel`/`nbconvert`**;
  a kernelspec pointing at `/projects/vig/divs/envs/UFM` was registered to execute
  notebooks in place. Running code extracted from cells needs `PYTHONPATH=/projects/vig/divs/SNAP`.
- **Disk:** `/projects/vig` is at its 66 TiB quota (~135 GB free, 100% used) — it is a
  per-directory quota, not a full filesystem. Large data goes to `/scratch/gupta.divyam`
  (`/home/gupta.divyam` also has ~107 TB free).

---

## 2. Layout of what was built

```
/projects/vig/divs/
├── SNAP/
│   ├── mIOUS.ipynb                     <- the mIoU work lives here (11 cells)
│   ├── ipython_demo.ipynb              <- 29 cells; mIoU cells were REMOVED from it
│   ├── gamma_beta.py                   <- user's PDNorm feature probe (DO NOT EDIT)
│   ├── gamma_beta_joint.py             <- copy of it with the 2x2 joint t-SNE panel
│   ├── plot_scaled_clouds.py
│   ├── tools/kitti360_recover_frame_labels.py
│   ├── tools/probe_input_stats.py      <- input tensor per (cloud x branch x cond), no GPU
│   ├── tools/grid_scaled_sweep.py      <- §4c headless; same cache + fingerprints as cell 9
│   ├── tools/grid_scaled_figures.py    <- its nine PNGs (Agg backend)
│   ├── tools/train_branch_conflict.py  <- Oct 20. SHARED: prompted_miou() + forward_loss()
│   │                                      that §4d imports. Do not edit casually (§4d).
│   ├── tools/branch_conflict_figures.py<- Oct 20, cross-run figures (--summarize)
│   ├── tools/make_val_subsets.py       <- Oct 18, builds the frozen 32-item val lists
│   ├── tools/train_scannet_scratch.py      } §4d, both Nov 2 17:02;
│   ├── tools/train_semantickitti_scratch.py} launchers are *.sh in SNAP/, not tools/
│   ├── train_{scannet,semantickitti}_scratch.sh        <- sbatch wrappers
│   ├── train_branch_conflict{,_scratch,_splits}.sh     <- Oct 13-20
│   ├── checkpoints/SNAP_{C,Indoor,Outdoor,Aerial}.pth
│   ├── data_cache/probes/*.npz         <- cached probe clouds, see §5
│   ├── plots/                          <- 27 PNGs + 3 sweep caches + input_stats.txt (§5)
│   ├── plots/{semantickitti,scannet}_*.{json,png}      <- §4d training runs
│   ├── plots/partials/                 <- Oct 19 branch-conflict partials ONLY (§7)
│   └── plots/ipython_demo_support/     <- SegmentationModel lives HERE, not in SNAP/ (§6)
├── data_3d_semantics/train/            <- KITTI-360 accumulated labelled tiles, 9 drives
└── recoverKITTI360label/               <- cloned; its curl port is buggy, see §5

/scratch/gupta.divyam/KITTI-360/
├── data_3d_raw/<seq>/velodyne_points/data/*.bin   136 GB, 76,715 frames
├── data_poses/, calibration/                      fetched from the KITTI-360 S3 bucket
├── data_3d_semantics -> /projects/vig/divs/data_3d_semantics/train   (symlink)
└── data_3d_recovered/<seq>/<frame>.npz            recovered labels (5 frames so far)
/scratch/gupta.divyam/kitti360_scripts/{fetch_kitti360.sh,verify_kitti360.sh}
/scratch/gupta.divyam/
├── snap_semantickitti_scratch/sk_scratch_bn_fix.pth   <- §4d usable SemKITTI ckpt
│                             sk_scratch_bn.pth        <- dead Oct 29 run
├── snap_scannet_scratch/sn_scratch_bn.pth             <- §4d ScanNet ckpt
├── SemanticKITTI/, scannet_pointcept/                 <- §4d training roots
└── SNAP/splits/{semantickitti,scannet,kitti360}/*.txt <- train + frozen val32 lists
```

**Since Nov 3 — `SNAP/experiments/` (training runs; see §4f):**

```
SNAP/experiments/
├── README.md                         index of runs 01–05 (06–11 documented in §4f)
├── _lib/                             ALL training + figure modules, one flat dir on
│                                     purpose (they import each other by bare name)
│   ├── train_branch_conflict.py      shared prompted_miou/forward_loss/backward_grads
│   ├── train_conflict_scannet_semantickitti.py   joint ScanNet+SemKITTI trainer
│   ├── train_joint_drift_timeline.py run 10 (joint vs FINAL specialists)
│   ├── train_lockstep_triplet.py     run 11 (joint + both specialists, lockstep)
│   ├── drift_timeline_figures.py     heatmap drawing (draw / draw_block), run 10
│   ├── conflict_heatmaps_all.py      full + per-block heatmaps for ANY run dir
│   ├── grad_norm_figures.py          per-block / per-layer gradient-norm lines
│   ├── whole_model_grad_norm_figure.py  whole-model ‖g₁‖, ‖g₂‖ lines
│   ├── whole_model_conflict_lines.py whole-model cosine lines, 3 comparisons
│   ├── pdnorm_vs_nopdnorm_lines.py   run 12 vs run 11 over the 165 SHARED layers (§4g)
│   ├── geometry_norm.py              the recentre+rescale transform, runs 14/15-geomnorm
│   ├── train_geomnorm_joint.py       their trainer   (§4h)
│   ├── verify_geometry_norm.py       builds the datasets twice and diffs the tensors
│   ├── train_joint_step_conflict.py  run 14-step: cosine between CONSECUTIVE TRAINING
│   │                                 gradients, per 100-step bin  (§4i)
│   ├── step_conflict_figures.py      its figures; re-bins from the .npz at any width
│   ├── check_cpe_grads.py            the spy proving cpe.0 takes NO gradient in eval (§6)
│   ├── train_val_conflict_probe.py   run 16: the old probe over 32 frozen val pairs
│   ├── val_conflict_figures.py       its figures
│   ├── train_epoch_conflict.py       runs 17/18: per-epoch TRAIN + VAL conflict,
│   │                                 semantic seg; --head {snap,ptv3}, --flash
│   ├── semseg_data.py                ScanNet-20 / SemKITTI-19 semantic datasets
│   ├── epoch_conflict_figures.py     17/18 headline, block heatmaps, mIoU (§4k)
│   ├── epoch_conflict_layer_figures.py  Nov 24: per-layer heatmaps, blocks/, and the
│   │                                 79 PDNorm-position norm layers (§4k)
│   ├── val_pair_ranking_figure.py    Nov 24: the 32 val pairs ranked by conflict (§4k)
│   └── bench_flash.py / smoke_semseg.py / bench_semseg.py   flash + semseg pre-flights
├── 01_scannet_scratch/  02_…oom_dead/  03_semantickitti_scratch_fixed/   (§4d)
├── 04_joint_scannet_semantickitti/   05_checkpoint_compare/  06_specialist_drift/
├── 07_domain_scaled/  08_scaled_indoor_to_outdoor/  09_scaled_outdoor_to_indoor/
├── 10_joint_specialist_drift/        11_lockstep_triplet/              (§4f)
├── 12_pdnorm_joint/                  13_pdnorm_lockstep_triplet/      (§4g)
├── 14_geomnorm_indoor_scale/         15_geomnorm_outdoor_scale/        (§4h)
├── 14_joint_step_conflict/                                             (§4i)
│       ^^ TWO dirs claim index 14 (the geomnorm pair was numbered 14/15 on Nov 10,
│          the step-conflict run on Nov 16). Cite them by name, not by number.
├── 16_val_conflict_probe/  17_epoch_conflict_semseg/  18_epoch_conflict_ptv3head/  (§4k)
├── _index/  _cross_run_figures/  _throwaway/  _legacy_oct19_branch_conflict/
/scratch/gupta.divyam/snap_{conflict_sn_sk,scale_in2out,scale_out2in,drift_timeline,lockstep,
                            pdnorm_joint,pdnorm_lockstep,geomnorm_in,geomnorm_out,
                            step_conflict,val_conflict,epoch_conflict}/
                                      checkpoints — FINAL ONLY (see §6)
```

**Since Nov 24 — `/projects/vig/divs/PDnorm_diagnosis/`** (git: `dgibn/PDnorm_diagnosis`).
A cleaned **copy** of the work above. **SNAP was left untouched** (the user chose to
copy, not move), so every original still exists in `SNAP/`.

```
PDnorm_diagnosis/
├── experiments/          SNAP/experiments minus 02, 10, _throwaway/, _legacy_oct19_*
│                         (and the dangling _index link to 02). Full results kept.
├── src/ datasets/ utils/ conf_input/   SNAP's code (MIT, LICENSE-SNAP), INCLUDING the
│                         local changes: src/ptv3_semseg.py, src/snap_semseg.py (new),
│                         src/snap.py enable_flash=False (upstream has True)
├── checkpoints/          SNAP_{C,Indoor,Outdoor,Aerial}.pth, real copies (760 MB)
├── data_examples/        real copy (290 MB)
├── tools/  analysis/ (pdnorm_layer_map.*)  plots/ipython_demo_support/
├── docs/patches/         snap.py + python_demo.py diffs against upstream
├── env.sh  README.md  CLAUDE.md (this file)  LICENSE-SNAP  .gitignore
```

- **Root resolution:** every module that used to derive SNAP's root from its own
  location now uses `os.environ.get("SNAP_ROOT") or <that same relative path>`, so
  with nothing set it resolves to **this repo** (verified: `REPO`, `src.snap`,
  `datasets`, checkpoints all under `PDnorm_diagnosis`). This includes the 4 files
  that had `sys.path.insert(0, "/projects/vig/divs/SNAP")`. `SNAP_ROOT` overrides it.
- **NOT changed, by the user's choice:** the absolute paths in the `run.sh`/`smoke.sh`
  launchers (`cd /projects/vig/divs/SNAP`, outputs into `SNAP/experiments/<run>/`)
  and the `/scratch/...` data paths. **Re-running a launcher as-is runs SNAP's copy.**
- **`.gitignore`** excludes checkpoints, data_examples, every `.json/.npz/.npy/.png/
  .csv/.pkl`, `logs/`, `.out/.err`, raw clouds, `_throwaway/`, and
  `experiments/mIOUS.ipynb` (user's call). What git tracks is ~166 files / 1.5 MB:
  code, launchers, READMEs, this file. **Nothing committed or pushed as of Nov 24.**

---

## 3. Session log

**Oct 2 — cloud scale + joint t-SNE** (`SNAP/`)
Measured probe diagonals: ScanNet 8.80 m, KITTI `.bin` 170.11, STPLS3D 101.70 raw /
10.17 after the loader's built-in ×0.1. Derived scale factors to room-size
(Outdoor 0.052, Aerial 0.865, Indoor 1.0). Wrote `gamma_beta_joint.py` — a copy of
`gamma_beta.py` producing one figure, 2×2 (native/scaled × pre-/post-norm), with the
t-SNE fitted **once per column** so the rows share an embedding and movement is real.
Never run (login node has no GPU). **`gamma_beta.py` itself was left untouched, on request.**

**Oct 8 — mIoU machinery** (`SNAP/`)
Built the IoU / mIoU / Top-K evaluation, first appended to `ipython_demo.ipynb`, then
moved wholesale into **`mIOUS.ipynb`** and deleted from the demo notebook. Ran the 3×3
branch sweep and the 4-checkpoint sweep, produced the first figure sets. Established
that no outdoor example in `data_examples/` has ground truth.

**Oct 9 — KITTI-360 ground truth** (`data_3d_semantics/`)
Audited the accumulated tiles; chose `static/` over `dynamic/` for the experiment.
Patched `mIOUS.ipynb` to read PLY labels directly (open3d silently drops the
`semantic`/`instance` fields). The accumulated tile then **OOM'd** on the A6000
(12.41 GiB single allocation in PTv3 attention). Pivoted to single raw sweeps.

**Oct 10 (a) — dataset download** (`/scratch/gupta.divyam`)
Downloaded KITTI-360 `data_3d_raw`, 9 train sequences, in ~2h20m → 136 GB, 76,715 `.bin`.

**Oct 10 (c) — caching + the geometry sweep** (`SNAP/`)
Made both sweeps resume from disk (§5), then executed the whole notebook on the UFM
kernel: cell 5 all cache hits, cell 7's 108 runs in 457 s, 0 errors, 18 figures.

**Oct 10 (b) — label recovery + unified sweep** (`SNAP/`)
Wrote `tools/kitti360_recover_frame_labels.py`, picked frame 2337, collapsed the two
overlapping sweeps into one, added repeats with min–max whiskers, re-rendered the
9 figures. Then started a geometry-matched (scaled) second experiment — **unfinished**.

**Oct 11 — the third condition + an input report** (`SNAP/`)
Added `centred` (recentred at scale exactly 1.0) to the geometry sweep, taking it to
18 configurations × 3 conditions × 3 repeats = 54 records, and re-rendered the nine
`mious_scaled_*` figures. That is what settles the translation/scale confound (§4b).
Also wrote `tools/probe_input_stats.py` → `plots/input_stats.txt`: what the model
actually receives per (cloud × branch × condition) — voxel counts, `grid/spacing`,
`|offset|`, serialization depth, and which feature channels are real versus
backfilled constants. No model, no GPU.

**Oct 14 — grid-scaled sweep** (`SNAP/`)
Asked what §4b could not answer: scale the coordinates **and** the voxel grid by the
same factor, with each cloud keeping its own grid under every branch, so the
voxelisation is held fixed and only the coordinate magnitude moves. New cells 9–10 in
`mIOUS.ipynb`, plus a headless twin `tools/grid_scaled_sweep.py` +
`grid_scaled_figures.py` sharing one cache. See §4c.

**Oct 29 / Nov 2 — from-scratch single-domain baselines** (`SNAP/tools/`)
`train_semantickitti_scratch.py` (Oct 29) then `train_scannet_scratch.py` (Nov 2),
both single-GPU, random init, PDNorm off. ScanNet completed 15,000/15,000 steps
with 0 OOM and reached 0.6373 prompted mIoU; the first SemanticKITTI run lost
13,832 of 15,000 steps to a sustained OOM beginning at step 296 and is **not a
usable result**. See §4d for the numbers and §4e for the post-mortem.

**Nov 2 (late) — SemanticKITTI re-run, fixed** (`SNAP/tools/`)
Applied the §4e fixes to `train_semantickitti_scratch.py`: `loss`/`loss_dict`/
`seg_logits` cleared every iteration, the real CUDA OOM string logged with
allocated/reserved/free alongside it, and an `--abort-after-oom` guard. The
re-run (`sk_scratch_bn_fix`) took **14,069/15,000** steps with **56 scattered
OOMs, all recovered**, and reached **0.8511** prompted mIoU. The §4e lock-in
hypothesis is now confirmed by intervention — same trigger step, no lock-in.
This was the last blocking piece; §4d now has both domains.

**Nov 3 — gradient-conflict runs 04–10 + the `experiments/` reorg** (`SNAP/experiments/`)
Joint ScanNet+SemKITTI training with a per-layer gradient-cosine probe every 50
steps (04); a 4-checkpoint conflict comparison (05); joint vs specialist at final
weights (06); per-domain mean diagonals (07); coordinate-scaled joint arms (08, 09);
and a replicate of 04 that also tracks drift from the specialists (10). Run 08 was
cancelled from this account at step 11,000/15,000. Results and caveats in §4f.

**Nov 4 — reading the conflict runs; lockstep run designed** (`SNAP/experiments/`)
Found that run 04's PNGs had vanished in the reorg (regenerated), that the
specialist side of every joint-vs-specialist number is the *final* checkpoint, and
that PTv3's `shuffle_orders` adds noise to every probe (§6). Drew full-model and
per-block heatmaps for 04/08/09/10, gradient-norm line plots, and the exact
whole-model cosine decomposition (§4f). Wrote `train_lockstep_triplet.py` (run 11)
so joint and specialists are compared at the same step, with the probe seed fixed.

**Nov 5 — run 11 finished; run 12 (PDNorm ON) designed and launched** (`SNAP/experiments/`)
Run 11 completed 15,000 lockstep steps in 11 h 07 m (job 11627060) with 25 OOMs in
total — the 96,000 cap held. Numbers in §4f. Then run 12: the same joint stream with
**PDNorm enabled**, pre-flighted by two spy scripts (`check_pdnorm_wiring.py`,
`check_outdoor_cap.py`) and a 40-step smoke, and launched that evening.

**Nov 6 — run 12 finished, in two jobs** (`SNAP/experiments/12_pdnorm_joint/`)
Job 11658310 died at ~step 12,250 with a CUDA device-side assert; 11684949 resumed
from the step-12,000 checkpoint and completed. The two halves were later stitched.
PDNorm lifts prompted mIoU on both domains but **relocates** the gradient conflict
rather than removing it — §4g.

**Nov 9 — run 12 stitched and read; run 13 built** (`SNAP/experiments/`)
Merged the two run-12 JSONs into `12_pdnorm_joint/stitched/` (301 probes) and
redrew its figures over the full run; wrote `_lib/pdnorm_vs_nopdnorm_lines.py` to
compare run 12 against run 11's joint arm over the 165 layers they share. Wrote
`12_pdnorm_joint/final_drift_vs_specialists.py` as a one-shot end-state
joint-vs-specialist probe, then superseded it with **run 13** — run 11's lockstep
triplet with a PDNorm joint and `--plain-specialists`. Also extended
`conflict_heatmaps_all.py` to take its row set from the union over comparisons, so
the drift heatmaps keep their 79 norm rows. Smoke-tested clean (jobs 11761845 /
11761852) after three failures.

**Nov 10 — run 13 launched** (`SNAP/experiments/13_pdnorm_lockstep_triplet/`)
`sbatch run.sh` → **job 11765612** on a6000 `d3168`, ~12 h; figures chained
`afterok` as job 11765613. Pre-flight: all four split lists present, both data
roots present, SemKITTI seq 00 still unlabelled (the no-00 list is the one used),
233 T free on `/scratch`. Details and what it is for in §4g.

**Nov 10 (late) — run 13 finished; the geometry-normalised pair built and run**
Run 13 completed all 15,000 lockstep steps in 11 h 07 m and its chained figure job
ran clean; it **replicates run 12's PDNorm mIoU gain in a second run** (§4g).
The same evening the per-cloud geometry normalisation that §7 had been holding since
Nov 4 was built as **two** arms — `14_geomnorm_indoor_scale` and
`15_geomnorm_outdoor_scale` — verified against the live pipeline (jobs 11804157 /
11804185, tensors diffed native vs patched), smoke-tested, and both run to completion
(jobs 11804276 / 11804279, 3 h 55 m each, 0 OOM). Results in §4h.

**Nov 23 — val-pair visualisations, PDNorm layer map, PTv3 union head** (§4j)
Visualised frozen val pairs 9, 17 and 27 of run 16 (`16_val_conflict_probe`) with
their per-pair conflict curves; mapped all 79 PDNorm modules (13 BN / 66 LN) from
the `SNAP_C.pth` weights; copied Pointcept's PTv3 segmentation head into
`src/ptv3_semseg.py` as ONE linear layer over the 39-class ScanNet-20 ∪ SemKITTI-19
union; smoke-tested it on a GPU (job 12091772).

**Nov 16–17 — the conflict measured on the TRAINING gradients** (`14_joint_step_conflict`)
Every conflict number on disk until now came from two extra backward passes on *one
fixed val cloud per domain*. The joint stream already alternates domains, so each
consecutive pair of steps is already one indoor and one outdoor gradient: keep each
step's gradient, cosine it against the previous step's, discard it. Built Nov 16 after
four smoke iterations, run overnight (job 11926349, 4 h 37 m, finished Nov 17 06:06).
**It reframes §4f and §4g — read §4i before quoting any conflict number.**

**Nov 17–18 — run 16, the old probe on 32 val pairs** (`16_val_conflict_probe`)
The runs 04–13 probe unchanged, but over 32 frozen (indoor *i*, outdoor *i*) val
pairs every 100 steps. Job 11958530, 5 h 59 m, COMPLETED, 0 pairs dropped, 0 probe
OOMs. 32-pair mean ends at **−0.016 ± 0.016** — §4k.

**Nov 18–19 — run 17, epoch-averaged conflict on SEMANTIC segmentation** (`17_epoch_conflict_semseg`)
First attempt (job 11981618, dense attention) OOM'd from outdoor pair 64 onward and
died with no output. Added `--flash` as an argument (`src/snap.py` untouched),
benched it (3.5–3.9× less memory, gradient cos 0.99995 against dense), and re-ran:
job 12000191, 2 h 38 m, 0 OOM. TRAIN conflict ≈ 0 every epoch — §4k.

**Nov 23 — run 18, run 17 with PTv3's own head over the 39-class union**
(`18_epoch_conflict_ptv3head`). Job 12092170, 2 h 45 m, 0 OOM. Conflict only in
epoch 0 — §4j/§4k.

**Nov 24 — finer figures, val-pair ranking, and the repo move**
Per-layer and norm-layer figures for run 18; a ranking of the 32 val pairs by conflict;
point-cloud figures for pairs 27 / 18 / 13 (§4k). Then the whole work was copied into
`/projects/vig/divs/PDnorm_diagnosis` with SNAP's code, checkpoints and example data
(§2).

---

## 4. Results currently on disk

`SNAP/plots/mious_sweep.json` + `mious_top{1,3,5}_{aerial,indoor,outdoor}_cloud.png`
(9 files, 17:11 Oct 10). One sweep cell is the single source of truth; every
`(cloud, checkpoint, branch)` is computed exactly once. Bar = mean of **5 repeats**,
whisker = min–max.

Top-1 / Top-5 mIoU, mean [min–max]:

| configuration | Top-1 | Top-5 | masks |
|---|---|---|---|
| Aerial · SNAP-C · Indoor | 0.012 [0.008–0.016] | 0.023 | 41 |
| Aerial · SNAP-C · Outdoor | 0.147 [0.130–0.164] | 0.155 | 19 |
| **Aerial · SNAP-C · Aerial** (native) | **0.276 [0.267–0.292]** | 0.280 | 26 |
| **Indoor · SNAP-C · Indoor** (native) | **0.417 [0.399–0.435]** | 0.444 | 53 |
| Indoor · SNAP-C · Outdoor | 0.041 | 0.041 | 7 |
| Indoor · SNAP-C · Aerial | 0.027 | 0.027 | 5 |
| Outdoor · SNAP-C · Indoor | 0.034 | 0.051 | 46 |
| **Outdoor · SNAP-C · Outdoor** (native) | **0.699 [0.686–0.721]** | 0.799 [0.785–0.820] | 216 |
| Outdoor · SNAP-C · Aerial | 0.196 | 0.208 | 26 |
| Aerial · SNAP-Aerial · Aerial | 0.197 [0.191–0.213] | 0.197 | 17 |
| Indoor · SNAP-Indoor · Indoor | 0.474 [0.458–0.497] | 0.494 | 58 |
| Outdoor · SNAP-Outdoor · Outdoor | 0.766 [0.748–0.780] | 0.787 | 200 |
| (the other 6 specialist-on-foreign-cloud runs) | 0.000 | 0.000 | 0–3 |

What these say:

- **The native branch wins every cloud**, and mismatched branches don't merely score
  worse — they *produce far fewer masks*, because predicted-IoU scores collapse below
  `iou_score_thresh=0.5` and get filtered out.
- **Specialists beat SNAP-C on their own domain, and score 0 everywhere else.**
  SNAP-Indoor 0.474 vs SNAP-C 0.417 on Indoor; SNAP-Outdoor 0.766 vs 0.699 on Outdoor.
  On Top-1 those intervals don't overlap, so the gap is real.
- `0.000` here means *"ran, produced no masks"* — a genuine zero, distinct from
  *"this cloud has no GT"* (hatched / `None`). An earlier version of the sweep code
  conflated the two; five of twelve runs hit the second case, so it mattered.

---

## 4b. Geometry-matched sweep (cells 7–8, re-run Oct 11 19:11)

`plots/mious_geometry_sweep.json` + `mious_scaled_top{1,3,5}_{aerial,indoor,outdoor}_cloud.png`.
**54 records** = 18 configurations × **3 conditions** × 3 repeats, `GEOM_MAX_ITERS = 3`.
Here the **branch** sets the pipeline, the voxel grid *and* the coordinate range.

| condition | coords | grid |
|---|---|---|
| native | as loaded | `NATIVE_GRID[branch]` |
| centred | `c − bbox centre`, scale exactly **1.0** | `NATIVE_GRID[branch]` |
| scaled | `(c − bbox centre)·s`, `s = DIAG[branch]/DIAG[cloud]` | `NATIVE_GRID[branch]` |

`centred` is the control the Oct 10 version lacked: `centred − native` is the
translation alone, `scaled − centred` the resizing alone.

**On KITTI the whole "scaling" effect was translation.** Scale is exactly 1.000 there
(Outdoor cloud at its own branch), so `centred` and `scaled` are the *same geometry*:

| Outdoor cloud | native | centred (s=1.0) | scaled |
|---|---|---|---|
| SNAP-C · Outdoor br | 0.6332 [0.614–0.656] | **0.7091** [0.688–0.730] | 0.7315 |
| SNAP-Outdoor · Outdoor br | 0.6988 [0.694–0.705] | **0.7307** [0.716–0.740] | 0.7176 |

native→centred intervals are disjoint in both rows. Recentring the sensor-at-origin
sweep is the single largest free win on that cloud. `plots/input_stats.txt` shows the
mechanism in its `|offset|` column: recentring drives it to 0.00 only on Outdoor-branch
rows, because **only the Outdoor pipeline has no `CenterShift`** (see §6).

Top-1 where real rescaling happens, mean of 3:

| cloud | configuration | scale | native | centred | scaled |
|---|---|---|---|---|---|
| Aerial | SNAP-C · Indoor br | 0.087 | 0.0107 | 0.0136 | **0.0521** |
| Aerial | SNAP-C · Outdoor br | 2.008 | **0.1849** | 0.0552 | 0.0415 |
| Indoor | SNAP-C · Outdoor br | 23.197 | 0.0355 | 0.0267 | **0.0613** |
| Indoor | SNAP-C · Aerial br | 11.554 | 0.1283¹ | 0.1283¹ | **0.2004** |
| Outdoor | SNAP-C · Indoor br | 0.043 | 0.0132 | 0.0137 | **0.0000**² |
| Outdoor | SNAP-C · Aerial br | 0.498 | **0.3533** | 0.3226 | 0.1656² |

Matching the diagonal helps on three and hurts on three — not a general fix.

**These numbers are not comparable to §4**, which runs 5 prompt rounds and pins the
grid per cloud. ¹ Indoor at the Aerial branch's 0.33 keeps 819 of 199,774 voxels and
**1** GT instance — that 0.1283 is one object. ² Scaling down destroys the GT: the
Outdoor cloud keeps 12,688 voxels / 4 GT at the Indoor grid, 8,206 / 3 at the Aerial
grid. **This is exactly the confound §4c removes.**

---

## 4c. Grid-scaled sweep — coordinate magnitude alone (cells 9–10, run Oct 14 19:02)

`plots/mious_gridscaled_sweep.json` + `mious_gridscaled_top{1,3,5}_{aerial,indoor,outdoor}_cloud.png`.
54 records × 3 repeats, 144 new runs in **486 s**. Also runnable headless as
`tools/grid_scaled_sweep.py` — same fingerprints, same cache, neither recomputes the
other's work.

The grid is pinned per **cloud** (the cell-5 convention) in every branch, and `scaled`
multiplies the grid *and* the prompt voxel by the same `s` as the coordinates:

| condition | coords | grid | prompt voxel |
|---|---|---|---|
| native | as loaded | `NATIVE_GRID[cloud]` | `PROMPT_VOXEL[cloud]` |
| centred | `c − bbox centre` | `NATIVE_GRID[cloud]` | `PROMPT_VOXEL[cloud]` |
| scaled | `(c − bbox centre)·s` | `NATIVE_GRID[cloud]·s` | `PROMPT_VOXEL[cloud]·s` |

`GridSample` buckets on `coord/grid_size`, so multiplying both leaves the bucketing
unchanged. No branch pipeline normalises coordinates, and `CenterShift` is
scale-equivariant, so the tensor reaching the model is literally `s ×` the centred
one — `grid_coord` identical, `feat` identical, **`coord` the only thing that moves**.
Verified every run: *centred vs scaled is invariant everywhere* (same voxel count,
same GT count). The six configurations that re-voxelise under *translation* are
exactly the six Outdoor-branch ones.

**The noise floor is measured, not assumed.** The twelve `s = 1.0` pairs are the same
input run twice: max |Δ| = **0.0233**, mean 0.0044.

Top-1, coordinate magnitude alone (`scaled − centred`):

| cloud | branch | s | centred | scaled | Δ | |
|---|---|---|---|---|---|---|
| Aerial | Indoor | 0.087 | 0.0056 | **0.1478** | **+0.1422** | 6× floor |
| Outdoor | Aerial | 0.498 | 0.1067 | 0.0318 | **−0.0748** | 3× floor |
| Indoor | Aerial | 11.554 | 0.0080 | **0.0560** | **+0.0480** | 2× floor |
| Outdoor | Indoor | 0.043 | 0.0144 | 0.0006 | −0.0138 | under floor, but a 96% collapse (masks 8→2) |
| Indoor | Outdoor | 23.197 | 0.0255 | 0.0264 | +0.0009 | nothing |
| Aerial | Outdoor | 2.008 | 0.0323 | 0.0317 | −0.0005 | nothing |

- **Coordinate scale is a real input and can dominate the cell.** Aerial under the
  Indoor branch goes 0.006 → 0.148 — 26× — from multiplying `coord` by 0.0865 and
  nothing else. Consistent with `PositionEmbeddingCoordsSine` doing `xyz * 2π` against
  a fixed wavelength ladder with no normalisation (`src/prompt_encoder.py:41`).
- **"Match the branch's diagonal" does not predict the direction.** Two configurations
  were rescaled to the Indoor branch's own 8.80 m — Aerial (+0.142) and Outdoor
  (−0.014) — and went opposite ways. Scaling up did nothing twice (s=2.0, s=23.2) and
  helped once (s=11.6). The diagonal is not the right matching variable.
- Translation re-confirmed at the cloud-pinned grid: Outdoor · SNAP-C +0.0951,
  Outdoor · SNAP-Outdoor +0.0632, both 3–4× the floor.
- Against §4b the same cells read very differently (Aerial·Indoor br 0.0658 → **0.1478**,
  Indoor·Aerial br 0.2087 → **0.0560**) because there the voxelisation moved too.

---

## 4d. From-scratch single-domain baselines (Oct 29 / Nov 2, SemKITTI re-run Nov 2)

A different experiment from §4–§4c: not inference sweeps of the released
checkpoints, but **SNAP trained from random init with PDNorm disabled**, one
domain at a time. Loss is logged and **prompted mask mIoU** is measured on a
frozen 32-scene/frame val subset before and after training.

`tools/train_semantickitti_scratch.py` + `train_semantickitti_scratch.sh`
`tools/train_scannet_scratch.py`      + `train_scannet_scratch.sh`
Both import `tools/train_branch_conflict.py` and never modify it.

**The mIoU here is NOT the segment-everything mIoU of §4.** `prompted_miou()`
prompts with one group per *ground-truth* instance (centroid plus
`num_object_points-1` points on it) and scores that mask against that instance.
§4's number has to *find* the instances too, and scores far lower. Only
before-vs-after within one run is comparable.

| | SemKITTI **dead** (`sk_scratch_bn`) | SemKITTI **good** (`sk_scratch_bn_fix`) | ScanNet (`sn_scratch_bn`) |
|---|---|---|---|
| run | Oct 29, job 11462727, 1h05m | **Nov 2, 4h09m** | Nov 2, job 11570748, 3h11m |
| steps that updated weights | 293 / 15,000 | **14,069 / 15,000** | **15,000 / 15,000** |
| OOM-dropped / empty-prompt | 13,832 / 875 | **56 / 875** | **0 / 0** |
| mIoU before (random init) | 0.0022 (426 inst.) | 0.0022 (426 inst.) | 0.0129 (967 inst.) |
| mIoU after | 0.0905 — *not real* | **0.8511** (426 inst.) | **0.6373** (953 inst.) |
| loss first → last | 14.7 → ~6.9 | **14.7 → 2.81** (last-500 mean 3.27) | 19.1 → 7.4 |
| LR trajectory | never left warmup (peaked 6.3e-5) | full OneCycle ramp, 14,069/15,000 schedule steps | full OneCycle → 1.0e-7 |
| grid / config | 0.05, `conf_input/semantic_kitti.py` | 0.05, `conf_input/semantic_kitti.py` | 0.02, `conf_input/scannet.py` |

`plots/semantickitti_sk_scratch_bn_fix.{json,png}` is the usable SemanticKITTI
result; `plots/semantickitti_sk_scratch_bn.{json,png}` is the dead Oct 29 run,
kept only as the §4e evidence. Plus `plots/scannet_sn_scratch_bn.{json,png}`.
Checkpoints under `/scratch/gupta.divyam/snap_{semantickitti,scannet}_scratch/`
(`sk_scratch_bn_fix.pth`, `sn_scratch_bn.pth`).

`scheduler.step()` is only reached on a successful step, so the OneCycle schedule
advanced 14,069 of 15,000 times and ended just short of its 1.0e-7 floor. The 56
OOMs are **scattered, not a run**: first at step 285 — essentially where Oct 29
died — then clusters of at most 2–4 (5089, 5090, 5092, 5100), every one recovered.
Same trigger, no lock-in: that is the §4e fix working, tested by intervention
rather than argued.

**Do not difference the two mIoU columns — 0.851 > 0.637 is NOT "outdoor beats
indoor."** The SemanticKITTI run is now real, so the first of the old three
reasons is gone, but the other two stand and both run in SemanticKITTI's favour:

- **The instance definitions differ.** ScanNet uses upstream's (`instance.npy`,
  −1 dropped, masked to `segment != -1`), which **counts `wall` and `floor` as
  instances**; the SemanticKITTI run uses `include_stuff=False`, mapping stuff
  out to avoid the whole-road-is-one-instance trap (§6). That is **426 instances
  over 32 frames (13.3/frame) of compact, well-separated objects** against
  **953 over 32 scenes (29.8/scene)** including huge planar ones.
- **The grids differ**, 0.05 against 0.02.

The per-scene spread shows how lopsided the difficulty is: SemanticKITTI's
*worst* frame (0.681) scores better than ScanNet's *best* scene (0.800).
SemanticKITTI min/med/max 0.681 / 0.866 / 0.963; ScanNet 0.469 / 0.667 / 0.800.
Neither has a degenerate scene. **Each number is valid against its own dataset
only**, and only before-vs-after within one run is a clean comparison.

Protocol held identical across the two, and this was re-checked field-by-field
from the two JSONs' `config` blocks after the re-run: batch 1, lr 1e-4, OneCycle
3% warmup, clip 1.0, wd 0.005, seed 42, 15,000 steps, `num_prompt_points=8`,
`num_object_points=5`, `clicks=3`, `point_max=102400`, `mask_threshold=0.5`,
`use_aux_loss`/`use_localized_loss` on, `--no-pdnorm` (0 PDNorm modules). The
only config differences are the dataset-specific ones (grid, root, split lists,
tag, ckpt) plus two flags that did not exist when ScanNet ran
(`abort_after_oom`, `include_stuff`) and ScanNet's `no_elastic`.

**The eval code is shared and was not touched between the two runs.**
`prompted_miou()` lives in `tools/train_branch_conflict.py`, unmodified since
Oct 20; the Nov 2 17:02 edits hit only the two scratch scripts. So ScanNet
(finished 16:31, before that edit) and SemanticKITTI (21:56, after) were scored
by identical code. Worth re-checking if either script is edited again.

**`--no-pdnorm` is a null for a single-domain run** and is kept only so the two
can be compared directly. PDNorm with every sample on one branch *is* a plain
norm layer: `decouple=True` just indexes one entry of the 4-way `ModuleList`
(`src/ptv3_backbone_domain.py:266,281-283`) and `adaptive=False` leaves the
modulation path off (`:287`). The flag strips the three unused branches, so the
only difference is the RNG shift from building one norm instead of four.

**Batch 1 is structural, not a tuning choice.** It is upstream's own default
(`main.py:70`), there is no DataLoader in the loop — `tbc.one_sample()` is
literally `collate_fn([item])` — and scale was meant to come from DDP ranks
(`train_branch_conflict.py:1663` logs `"%d rank(s) x 1 sample = effective
batch %d"`). Note **batch 1 does not make BatchNorm degenerate**: `PDNorm.forward`
is `point.feat = norm(point.feat)` on an `(N_points, C)` tensor (`:286`), so
`BatchNorm1d` normalises over ~10^5 *points*, not over scenes. What batch 1 does
cost is that the statistics are per-scene; `momentum=0.01` (`:853`) is the
mitigation, and after only ~293 steps the SemanticKITTI run's running stats were
nowhere near converged — a second reason its 0.0905 is not a real number.

---

## 4e. Why the Oct 29 SemanticKITTI run died — CONFIRMED and fixed Nov 2

> **Status: resolved.** The lock-in hypothesis below was *not proven* when first
> written. It is now, by intervention: clearing the three locals every iteration
> (and changing nothing else about the memory budget — same `point_max`, same
> `enable_flash=False`, same card) took the run from **14,704 consecutive OOMs**
> to **56 scattered ones, all recovered**, with the *first OOM at essentially the
> same step* (285 vs 296). The trigger was never the problem; the inability to
> leave the state was. Keep this section — it is the evidence, and the same trap
> exists in any loop that frees only the inputs on an OOM.

Steps 0–295 ran at ~1 s/step. **Every step from 296 to 14999 then OOM'd —
14,704 consecutive failures, zero recoveries.** The job still exited 0.

**It was not the data.** `idx = step % 1201`, so step 296 is
`01/velodyne/000183.bin`: 124,335 points against a **median of 124,594**, and
**630 of the 1,201 training frames are larger**. Steps 297 and 298 are *smaller*
(120,185 / 113,986) and OOM'd too. `SphereCrop(point_max=102400)` caps what
reaches the model anyway, and `num_prompt_points=8` caps the prompt side, so no
frame can be a dramatic outlier. The memory was gone before the frame mattered.

**It was not PyTorch-internal fragmentation either.** `torch.cuda.empty_cache()`
runs on *every* OOM, returning cached-but-free blocks to the driver 14,704
times. Whatever held the memory was still *referenced*.

**The mechanism — a self-sustaining lock-in via `loss`** (hypothesised Nov 2,
confirmed the same day). In the loop
(`train_semantickitti_scratch.py:351`), `loss, _, _ = forward_loss(...)` binds a
function-scope local that is **never deleted**; the OOM path frees only `sample`
(`:365`). While a forward succeeds this is harmless — the next iteration rebinds
`loss` and the old graph drops. But if the **forward** OOMs, `loss` is never
rebound, so the previous step's autograd graph stays pinned, leaving less memory
for the next forward, which also OOMs, which again fails to rebind it. Once
entered, the state cannot be left. The timing agrees: the 14,704 OOMs took
~0.24 s each (3500 s) against ~1 s for a real step — the allocator refusing
early, not grinding through a near-complete forward.

**Why it could not be proven from the Oct 29 log** (fixed since): that run's
except clause was bare (`except torch.cuda.OutOfMemoryError:`, no `as e`) and
logged only `"OOM, step dropped"`, so CUDA's *"tried to allocate X; Y free;
Z reserved"* was discarded 13,832 times, and the alternative — another process
appearing on the GPU at step 296 and never leaving — could not be ruled out.
**The Nov 2 re-run settles it without needing that log.** Clearing the locals
was the *only* memory-relevant change, and it converted 14,704 consecutive OOMs
into 56 recovered ones on the same card at the same `point_max`. A squatting
process would not have cared what the loop did with its locals.

**ScanNet is the control:** 15,000 consecutive steps through the identical loop,
same never-deleted `loss`, **0 OOM**. The lock-in needs a first OOM to latch
onto. This also rules out a plain leak in the shared training code.

**2 GPUs would not help, and would make it worse.** DDP is *data* parallel: each
rank holds a full model replica and processes its own sample, so **per-GPU peak
memory for one sample is unchanged** — it buys effective batch, not headroom.
Per GPU it is slightly worse (gradient buckets ≈200 MB for 49.3M params, plus
NCCL buffers). And **the current OOM-skip logic is unsafe under DDP**: a rank
that OOMs and `continue`s while its peers reach the allreduce desynchronises the
collective, turning a dropped step into a 20-minute NCCL timeout. Both scratch
scripts therefore leave `WORLD = 1` deliberately.

What would actually help, cheapest first — **1, 2 and the guard below are now
done; 3–7 remain available and were not needed**:

1. ~~**`del loss` in the OOM path**~~ — **DONE Nov 2**, and it was the root
   cause. The loop now clears `loss = loss_dict = seg_logits = None` on *every*
   iteration, not only the OOM path (`train_semantickitti_scratch.py:383`).
2. ~~**Log the real OOM message**~~ — **DONE Nov 2**. The except clause binds
   `as exc` and logs the first 300 chars, plus allocated / reserved / peak /
   free measured *after* `empty_cache()`, which is the diagnostic that
   distinguishes "something of ours still holds it" from "another process owns
   the card".
3. **`enable_flash=True`** (`src/snap.py:82` hardcodes `False`). This is the
   biggest single lever: §6 already blames that line for the 12.41 GiB
   allocation. **`flash_attn` is installed in `Lidar_Seg`**, and
   `PointTransformerV3`'s own defaults (`:806-809`) are already
   `enable_rpe=False, upcast_attention=False, upcast_softmax=False` — exactly
   the three assertions the flash path requires (`:343-352`) — so no other
   change is needed, and the flash branch casts to fp16 itself (`:473`) rather
   than needing AMP. **But it changes numerics and `src/snap.py` is shared with
   every sweep in §4–§4c, whose fingerprints do NOT cover model code (§5).
   Flipping it in place silently invalidates all three sweep caches.** Make it
   an argument, not an edit to the hardcode.
4. **Lower `--point-max`** (102,400 → e.g. 65,536). Bounded, no change to the
   model, directly cuts the quadratic attention cost.
5. **`--amp`** — implemented with `GradScaler` already, defaults off; halves
   activation memory.
6. **Chunk-halving retry** on OOM (`num_object_chunk` 16→8→4), already proven on
   the inference side (§6).
7. **A bigger card.** `jiang` is a6000 (48 GB) and a5000 only. The `gpu` and
   `sharing` partitions have h200, h100, a100 and l40s.

~~Also missing and worth adding: **an abort-on-sustained-OOM guard.**~~ **DONE
Nov 2** — `--abort-after-oom`, default 500 consecutive. It did not fire in the
fixed run (`aborted_at: null`), which is itself the result: the longest OOM run
was 2–4 steps.

**The one thing still not settled** is what actually triggers the ~56 individual
OOMs. They are survivable now, so this is no longer blocking, but 56 dropped
steps is 0.4% of the run and the real CUDA strings are in the Nov 2 job log —
unread as of this writing. If it matters later, read them.

---

## 4f. Gradient conflict between ScanNet and SemanticKITTI (runs 04–11, Nov 3–5)

*PDNorm is **off** in every run here. With it on, see §4g (runs 12–13).*

> **Read §4i first.** Every number in §4f and §4g is
> `cos(∇L(scene0568_00), ∇L(08_000058))` — **two fixed val scenes**. Run 14-step
> (Nov 17) measured the same thing on the actual training gradients and got ≈ 0 for
> the whole run, with a 22-point calibration showing a *random* training pair
> measured the old way also scatters around zero. The −0.15 to −0.26 below is
> reproducible, but it is a property of those two clouds, not shown to be a property
> of the training distribution. The §4f/§4g probes also silently dropped the 22
> `cpe.0` layers — 32.2M of 49.3M parameters (§6).

All runs: SNAP from random init, `--no-pdnorm`, batch 1, AdamW lr 1e-4, OneCycle
3% warmup, clip 1.0, seed 42, 15,000 steps, joint stream alternates ScanNet (even
steps) / SemKITTI (odd). Probe every 50 steps (301 probes) on **one fixed val cloud
per domain — `scene0568_00` and `08_000058`** (val item 0 of the frozen val32 lists,
first 8 instances), model in eval mode, raw gradient before clipping.

| run | what | probe granularity | state | prompted mIoU in / out |
|---|---|---|---|---|
| 04 `nopdnorm_sn_sk` | joint, native geometry — **the control** | 38 depth-3 groups | done | 0.498 / 0.781 |
| 05 `compare_sn_sk` | conflict at 4 fixed weight sets, 1 sample pair | layer × weight set | done | – |
| 06 `specialist_drift_sn_sk` | joint vs specialist, final weights, 16 items | 244 modules, no time | done | – |
| 07 | mean robust diagonal: ScanNet 7.35 m, SemKITTI 87.31 m (ratio 11.89×) | – | done | – |
| 08 `scale_in2out` | indoor coords ×11.885 (grid co-scaled) | 38 groups | **cancelled at 11,000** | none |
| 09 `scale_out2in` | outdoor coords ×0.0841 (grid co-scaled) | 38 groups | done | **0.574** / 0.777 |
| 10 `drift_tl` | run 04's protocol again + drift vs **FINAL** specialists | 244 modules | done | 0.495 / 0.791 |
| 11 `lockstep` | joint + ScanNet-only + SemKITTI-only **in lockstep**, one init | 244 modules | **done** Nov 5, job 11627060, 11 h 07 m | joint 0.478 / 0.773 |

**Run 10 is a replicate of run 04** (identical protocol), which gives the only noise
estimate available: mIoU repeats to 0.003 (indoor) / 0.010 (outdoor), so **run 09's
indoor +0.076 over the control is ~25× replicate noise** — scaling the *outdoor*
cloud down improved *indoor* mIoU (one seed). The per-probe conflict curve does NOT
repeat that well: 04 vs 10 over steps 5k–11k is +0.008 (20/38 negative) vs −0.042
(32/38) — as large as any 08/09-vs-control difference. Read conflict trends, not
single probes, and do not rank arms on conflict without repeats.

**Joint-vs-joint findings (run 10, 244 modules; 04/09 agree at block level):**
whole-model cos +0.47 at init, through zero within a few hundred steps, mean −0.065,
end −0.086, 220/244 modules negative at the last probe. Conflict **grows after ~10k
steps** and concentrates in `enc3` (block cos −0.124 after 10k, 50/50 layers negative,
strongest in its `norm1`/`norm2`), `proj_layers` (−0.136) and `merge` (−0.101).
`iou_head` stays aligned throughout. Gradient norms on the joint model: SemKITTI's
grows 12.9 → 54.6 while ScanNet's stays ~26 → 32.5; they cross at ~4–5k steps.

**Joint vs specialist (run 10) compares joint(t) with the FINISHED specialist** —
only final specialist checkpoints exist (§6), so those plots mix "step t" with
"step 15,000" and their flat dashed specialist lines are a fixed reference, not a
trajectory. Whole-model cos stays within ±0.15 (mean +0.023 SK, −0.013 SN). Two
further reasons not to over-read it: separately trained nets are near-orthogonal by
default (unit permutation; no seed control exists), and small modules swing by
chance — std of cos over time correlates −0.82/−0.85 with log(#params); the three
tokens are 128 params each (chance level 1/√128 = 0.088). Only big, steady
departures mean anything (`text_head.2` +0.42/+0.69). **Run 11 replaces this**: all
three models from one bit-identical init, compared at the same step.

**What the plotted numbers are** (asked repeatedly — keep this):
- Heatmap cell = `cos_m = g₁,m·g₂,m / (‖g₁,m‖‖g₂,m‖)` over layer *m*'s flattened
  parameters (weight + bias), float64, `_cos_pair()` in `train_joint_drift_timeline.py`.
- Top line = **whole-model cosine** `g₁·g₂ / (‖g₁‖‖g₂‖)` over all 49.3M params. It
  equals `Σ_m w_m cos_m` with `w_m = ‖g₁,m‖‖g₂,m‖ / (‖g₁‖‖g₂‖)`; Σw_m ≤ 1
  (Cauchy–Schwarz; ~0.92 here). It is NOT the plain mean of the rows. Weight sits
  ~60% in `merge`, ~25% in the heads; `enc3` layers are ~1e-7, so encoder conflict
  is invisible in the top line. Per-layer weights:
  `10_joint_specialist_drift/whole_model_layer_weights_drift_tl.csv`.
- Rebuilt-vs-stored whole cos agrees to 4e-5; 38-group vs 244-module rebuilds agree
  to 5e-4 — block/whole values from runs 04/08/09 are as reliable as run 10's.
- Gradient-norm plots are plain L2 norms (no weighting); bold = running median of 9
  probes, faint = raw.
- Heatmap colour: red #8f1f1e/#e34948 → gray #f0efec at 0 → blue #2a78d6/#0d366b,
  **display-clipped at ±(99th percentile |cos|)** per figure (per block figure,
  shared by its panels). Data are not clipped; colours are not comparable across
  figures — read the colour-bar.

Figures per run dir: `conflict_full_<comp>_<tag>.png` (finest rows),
`conflict_blocks_<comp>_<tag>.png` (15 blocks, exact block cos), and for 10/11
`blocks/NN_<block>_<tag>.png` (inner layers, comparisons side by side) plus
`grad_norm_*` line plots. Regenerate (CPU, ~1 min):
`python experiments/_lib/conflict_heatmaps_all.py --run-dir experiments/<run>`.

**Run 11 design** (`experiments/11_lockstep_triplet/run.sh`, ~11–13 h on an a6000):
one model built at seed 42 and deep-copied twice (identity asserted); each step
the joint model takes its alternating sample and each specialist takes one sample
of its own domain, so all three have taken t steps on the same LR schedule
(**15,000 specialist updates — the user's choice**, matching runs 01/03). Each
probe runs 4 backwards (joint and specialist on each cloud) under a **fixed CPU
seed per domain** (1234 / 1235; training RNG saved and restored), so joint and
specialist see the same serialization order. Output `lockstep_<tag>.json`,
including a startup determinism check. Smoke test (job 11625045, Nov 4) verified
before crashing: the three inits identical; fixed-seed passes give identical norms
(32.9656 / 32.9656 indoor, 22.0297 / 22.0297 outdoor) and cos 1.000 (prints
1.0003 — float32 norms against a float64 dot, not a real excess); unfixed passes
give cos 0.998 / 0.9998 and norms differing by ~1% *at init*; step-0 drift
cos = +1.000 as it must be. **Plan for its use:** joint-vs-joint plots
stay on run 10; run 11 supplies the two joint-vs-specialist comparisons, and its
own joint-vs-joint is a free replicate of 10.
**Superseded the same day by the user's decision (Nov 4): run 11 supplies ALL THREE
comparisons — joint vs joint included — every one measured with all models at the
same step t. Run 10 is set aside and is not to be used for the reported plots.**
Run 11 also **excludes SemanticKITTI sequence 00** (its labels were deleted, §7):
outdoor train list = `/scratch/gupta.divyam/SNAP/splits/semantickitti/semantickitti_train_no00.txt`,
916 of 1,201 frames, all labels verified present (seqs 01–07, 09, 10; val32 is all
seq 08 and unchanged). So run 11's SemKITTI training data differs from runs
03/04/08/09/10 — compare run 11 against itself, not against those.

**Run 11 also caps SemanticKITTI at `--outdoor-point-max 96000`** (train + val +
probe; ScanNet keeps 102,400) — a run-11-only flag that wraps
`build_transform_outdoor`, shared scripts unedited. Chosen by the user from a
measurement (job 11626253, `11_lockstep_triplet/memory/peak_memory_by_point_max.json`):
one training fwd+bwd on all 69 seq-01 + 40 control frames × 2 crops, in run 11's
memory state (3 models + 3 AdamW, 1.66 GiB resident), 47.41 GiB card:

| point_max | OOM / passes | worst peak | p99 | median |
|---|---|---|---|---|
| 102,400 | 6 / 190 | 46.46 GiB | 46.35 | 33.17 |
| 96,000 | 1 / 189 | 46.21 | 45.70 | 33.31 |
| 90,000 | 0 / 188 | 45.64 | 43.22 | 32.13 |
| 84,000 | 0 / 183 | 40.08 | 40.06 | 30.00 |

So 96,000 keeps ~0.5% OOMs per SemKITTI pass (expect on the order of 100 dropped
steps across joint + SemKITTI-only over the run); 84,000 was the first value with
real headroom. Frames AT the cap peak near the limit regardless of sequence —
seq 01 tips over most often. The 93,272-point SemKITTI probe cloud is under 96,000,
so the probe cloud should be uncropped.

**Run 11 — RESULT** (job 11627060, finished Nov 5 05:30, 11 h 07 m, **283 of 301
scheduled probes** — the other 18 OOM'd in the probe itself, see below).
`11_lockstep_triplet/lockstep_lockstep.json` (33 MB) plus the full figure set.
The 96,000 cap held: **25 OOMs in the whole run** (joint 10, SemKITTI-only 15,
ScanNet-only 0) against 7 in 40 steps at 102,400. Empty-prompt skips are large and
unexplained: joint 608, SemKITTI-only 1,207, ScanNet-only 0.

prompted mIoU after 15,000 lockstep steps (all three at the same step, one init):

| model | indoor | outdoor |
|---|---|---|
| joint | 0.4781 | 0.7729 |
| scannet_only | **0.6310** | 0.0679 |
| semkitti_only | 0.0085 | **0.8285** |

**The 18 missing probes are probe OOMs, and 14 of them sit in one place.** The log
says so outright — `[probe @ N] OOM -- skipped`, 18 lines, matching the 18 steps
absent from `probe_steps` exactly: 5350, 9300, 9600, then **9800–10500 almost solid**
(9800, 9850, 9900, 9950, 10000, 10050, 10100, 10150, 10200, 10300, 10350, 10400,
10450, 10500 — 14 probes, only 10250 surviving), then 12650. The probe is the
memory peak of the whole script: it runs **four** fwd+bwd passes (joint and
specialist on each cloud) with three models and three AdamW states already resident,
and it needs ~23 GiB on its own. A probe OOM is caught and the probe dropped, so it
costs no training step — all 15,000 steps still ran — but the series has a hole.
**That hole is in the worst possible place:** §4f's headline joint-vs-joint finding is
that conflict *grows after ~10k steps*, and 9,800–10,500 is exactly where the
evidence is thinnest. Read that region off run 13 instead, and expect the same
failure mode there — run 13 adds PDNorm's four-way norms to the joint model, so its
probe is no cheaper.

Whole-model numbers (the only ones to quote, per §8):
- **joint vs joint** +0.462 at init → **−0.197** at step 15,000; mean −0.061 over the
  run, last-20-probe mean −0.145, minimum −0.434; **230 of 244 modules negative** at
  the last probe. Joint gradient norms converge rather than diverge here:
  indoor 22.9 → 42.0, outdoor 18.0 → 42.0.
- **joint vs specialist, same step** — indoor +1.000 → **+0.085** (last-20 +0.099),
  outdoor +1.000 → **−0.157** (last-20 −0.110). Both start at exactly +1.000 because
  the three models *are* each other at step 0, which is the run's own correctness
  check. This is the comparison run 10 could not make (§4f above).

---

## 4g. PDNorm ON — runs 12 and 13 (Nov 5–10)

§4f's runs all pass `--no-pdnorm`. These turn PDNorm on in the **joint** model.
Shared with run 11 and with each other: no-00 SemKITTI list (916 frames), SemKITTI
`SphereCrop` 96,000 / ScanNet 102,400, the frozen val32 lists, seed 42, 15,000
steps, batch 1, AdamW lr 1e-4, OneCycle 3% warmup, clip 1.0, probe every 50 steps.

| run | what | state | prompted mIoU in / out |
|---|---|---|---|
| 12 `pdnorm_joint` | joint only, PDNorm ON, 244-module probe (`--layer-depth 99`) | done Nov 6, in **two** jobs | **0.5583 / 0.7961** |
| 13 `pdnorm_lockstep` | run 11's triplet: PDNorm joint + **plain-norm** specialists | **done Nov 10**, job 11765612, 11 h 07 m | **0.5665 / 0.8137** |

**What PDNorm is here.** 79 PDNorm modules, each a 4-way `ModuleList` over
`("Outdoor","Indoor","Part","Aerial")` indexed by `point.domain`
(`ptv3_backbone_domain.py:283,816`); 158 parameters per branch, 0.121M of 49.40M.
`decouple=True`, `adaptive=False` — decoupled norms only, no CLIP-conditioned
modulation. ScanNet stamps `"Indoor"`, SemanticKITTI `"Outdoor"`; **`Part` and
`Aerial` are never driven and sit at random init for the whole run.** All 16 wiring
assertions verified on the real model with a spy on `PDNorm.forward` (job 11657137).

**Run 12's control is run 11's joint arm**, not 04 / 09 / 10 — those trained on the
old 1,201-frame list. Two unavoidable residual differences: run 11's joint shared a
process with two other models (different RNG stream), and run 11 probed under a fixed
per-domain seed while run 12 does not, so **run 12's probe curve carries the
`shuffle_orders` noise of §6** and its block numbers are 20-probe means for that
reason.

**Result 1 — PDNorm helps the mIoU.** Indoor 0.4781 → **0.5583** (+0.080, ~25× the
04-vs-10 replicate noise of 0.003); outdoor 0.7729 → **0.7961** (+0.023, ~2× its own
0.010, so weaker). One seed, no repeat.

**Result 2 — the conflict RELOCATES, it does not disappear.** Restricting *both*
runs to the 165 layers they share (`_lib/pdnorm_vs_nopdnorm_lines.py`), block cosine
averaged over the last 20 probes:

| block | PDNorm on | PDNorm off | delta |
|---|---|---|---|
| backbone.enc3 | **+0.021** | −0.056 | +0.077 |
| backbone.enc4 | **+0.057** | −0.032 | +0.089 |
| backbone.dec3 | −0.007 | −0.057 | +0.051 |
| backbone.enc0 | −0.167 | −0.054 | −0.113 |
| backbone.proj_layers | −0.220 | −0.085 | −0.134 |
| tokens | **−0.550** | −0.198 | −0.351 |
| merge | −0.276 | −0.153 | −0.123 |
| heads | −0.245 | −0.197 | −0.049 |
| **whole model** | **−0.251** | −0.145 | −0.106 |

`enc3` — the worst block in runs 10/11, strongest in exactly the `norm1`/`norm2`
PDNorm decouples — goes **non-negative**, and `enc4`/`dec3` improve with it, while
everything downstream of the backbone gets worse and the whole-model cosine over the
shared set is about twice as negative. The restriction is sound: at step 0 the two
runs read +0.451 (PDNorm) and +0.461 (plain) over those same 165 layers, as they must
— PDNorm's branches initialise to constants, so step 0 computes the same function.
`tokens` is three 128-parameter modules, chance level 1/√128 = 0.088.

**Reading run 12's output — three traps.**
- **The per-domain norms are excluded from every one of its cosines.**
  `grad_groups()` skips parameters whose `.grad is None` and `_cos_pair()`
  intersects names, so the indoor pass offers only `norm.1.*` and the outdoor only
  `norm.0.*`; nothing survives. A pure-PDNorm module reports `n_shared=0, cos=None`
  and draws **grey**, not as zero conflict. 244 modules − 79 PDNorm = **165 scored**.
  So run 12's whole-model top line is over a different parameter set than run 11's
  — **not comparable to run 11's −0.197**; block rows over shared weights are.
- **The run is split across two JSONs.** Job 11658310 (Nov 5) died at ~step 12,250
  with a CUDA device-side assert in `loss.backward()`; 11684949 (Nov 6) resumed from
  the step-12,000 checkpoint and finished 15,000 steps, 0 OOM, 131 empty-prompt
  skips. `branch_conflict_pdnorm_joint.json` therefore holds **only probes
  12,000 → 15,000**, steps 0 → 12,000 are in
  `branch_conflict_pdnorm_joint_partial_step12000_job11658310.json`, and the three
  PNGs in the run's own directory were drawn from the final JSON alone — **they show
  the last 3,000 steps only.** `stitched/` holds the merged 301-probe series and the
  full-run figures. Use `stitched/`.
- **`transform_patches` in the result JSON misreports the crop** — it says the
  outdoor `SphereCrop` is 102,400 while the pipeline runs at 96,000, because tbc
  recomputes that field from its own builders instead of reporting the transforms the
  datasets were built with. (Run 09's README has the same field claiming a
  `ScaleCoord(0.084139)` that a spy proved never fired.) Ignore it; run
  `check_outdoor_cap.py`, which spies on `SphereCrop.__call__`. Verified job 11657571:
  indoor val item 0 cropped 160,981 → 102,400, outdoor val item 0 93,272 → 93,272 with
  the cap at 96,000 — under it, so **the probe cloud is uncropped**, as in run 11.

**Run 13 — why it exists and what is new in it.** Run 12 held **one** model, so
there is no specialist side at any step, and `--save-every` overwrites a single path
per model, so no intermediate weights survive any run: `cos(∇L(θ_joint(t)),
∇L(θ_specialist(t)))` is only measurable **inline while training**. Hence a PDNorm
lockstep triplet. Changes from run 11: the joint model gets `--pdnorm`, and nothing
else — **the specialists stay plain-norm** (`--plain-specialists`), because PDNorm on
a single-domain model drives one branch and leaves three at init, and keeping them
plain makes them architecturally identical to run 11's (a free consistency check).

That mismatch is handled in three places, all new code:
1. **Init** — specialists are built plain and loaded from the joint's own init
   (shared tensors copied, each specialist's plain norm taking the joint's branch for
   *its* domain), so all three still start as the same function and step-0 drift must
   read cos = +1.000.
2. **Probe** — `to_plain_names()` renames the joint's *active* branch onto the plain
   names before the drift comparison (Indoor on the indoor pass, Outdoor on the
   outdoor pass), so **the drift rows DO include the normalization layers**, keyed
   exactly as run 11's. Branches are found by walking PDNorm instances and reading
   each one's `.domains` tuple — never by matching `.norm.<digit>.` on the name,
   which also hits 32 always-active parameters.
   Joint-vs-joint still excludes them (indoor and outdoor drive different branches,
   so there is nothing shared) and they draw grey in that one figure, as in run 12.
3. **Figures** — `conflict_heatmaps_all.py` now builds its row set from the **union**
   over comparisons instead of from joint-vs-joint alone; without that the drift
   heatmaps would lose their 79 norm rows at draw time with the data still in the
   JSON. Verified not to change run 11's output (244 rows, 3 comparisons).

Run 13's smoke (jobs 11761845 / 11761852, Nov 9, 40 steps, output in
`_throwaway/pdnorm_lockstep_smoke/`, after three failures): three inits identical,
fixed-seed determinism cos 1.0003 with identical norms (32.9656 indoor / 22.0297
outdoor — bit-for-bit run 11's, as expected since PDNorm's branches initialise to
constants and draw no random numbers), step-0 drift +1.000 on both domains, 244
drift rows with the norms present and carrying cosines, **1 joint OOM in 40 steps**.
The two plots it exists for are
`conflict_full_{scannet,semkitti}_joint_vs_specialist_pdnorm_lockstep.png`.

**Run 13 — RESULT** (job 11765612, finished Nov 10 11:20, 11 h 07 m, **290 of 301
probes**; figures drawn by the chained job 11765613).
`13_pdnorm_lockstep_triplet/lockstep_pdnorm_lockstep.{json,npz}` + 13 top-level PNGs
and `blocks/`. All three correctness checks passed: the three inits identical,
fixed-seed determinism cos 1.000 at identical norms (22.8965 indoor / 17.9571
outdoor), step-0 drift +1.000 on both domains. 15,000/15,000 steps; 10 joint and
14 SemKITTI-only OOMs, all dropped-and-recovered; empty-prompt skips 608 / 0 / 1,207,
**identical to run 11's**, which is the data stream reproducing sample-for-sample.

prompted mIoU at step 15,000, all three models at the same step, one init:

| model | indoor | outdoor |
|---|---|---|
| joint (PDNorm) | **0.5665** | **0.8137** |
| scannet_only (plain norm) | 0.6295 | 0.0699 |
| semkitti_only (plain norm) | 0.0207 | 0.8360 |

- **This is the second seed-independent run of the PDNorm gain, and it replicates.**
  Against run 11's plain-norm joint: indoor 0.4781 → 0.5665 (**+0.088**), outdoor
  0.7729 → 0.8137 (**+0.041**); run 12 gave +0.080 / +0.023. Result 1 above is no
  longer a single run — though both runs share one seed (42), so this is a
  replication across runs, not across seeds.
- **The specialists land on run 11's**, 0.6295 vs 0.6310 and 0.8360 vs 0.8285 — the
  free consistency check the `--plain-specialists` design was built for.

Whole-model numbers (the only ones to quote, per §8):
- **joint vs joint** +0.462 at init → **−0.269** at 15,000; mean −0.022, last-20
  −0.222, minimum −0.486; 138 of the **165** scored modules negative at the last
  probe. Same exclusion as run 12: the 79 PDNorm modules score `None`, so this top
  line is over a different parameter set than run 11's −0.197 and is **not directly
  comparable to it**.
- **joint vs specialist, same step** — indoor +1.000 → **+0.035** (last-20 +0.037),
  outdoor +1.000 → **+0.151** (last-20 +0.132). These rows **do** include the norms
  (244 scored rows on each domain, via `to_plain_names()`), so they are keyed exactly
  as run 11's. **The outdoor sign flips against run 11** (−0.157 end / −0.110
  last-20): with PDNorm the joint model's outdoor gradient stays *aligned* with the
  outdoor specialist instead of turning against it. Indoor is weaker than run 11's
  (+0.085 / +0.099) but the same sign.
- Joint gradient norms stay flat — indoor 22.9 → 15.2, outdoor 17.9 → 17.6 — where
  run 11's both climbed to ~42.

**The probe-OOM hole came back, in the same place.** 11 probes lost to
`[probe @ N] OOM -- skipped`: 9300, 9350, 9500, 9650, 9700, 10150, 10200, 10250,
10300, 10400, 10500. Better than run 11's 18, but again sitting on the 9–10.5k window
where §4f's "conflict grows after 10k" claim lives. Neither run covers it well; §4i's
run is the one with a dense series there.

Superseded by run 13 and **never submitted**:
`12_pdnorm_joint/final_drift_vs_specialists.py` + `run_final_drift.sh`, a one-shot
end-state probe of run 12's joint against run 11's two specialists at step 15,000.
Still valid as a fallback if run 13 fails — it is the only comparison possible from
checkpoints alone, and it recomputes run 11's two columns rather than reusing its
stored rows so that all four land on identical clouds.

---

## 4h. Geometry normalisation instead of PDNorm — `14_geomnorm_indoor_scale` / `15_geomnorm_outdoor_scale` (Nov 10)

The question §4g raises: PDNorm bought +0.08 indoor mIoU and flipped `enc3`
non-negative, and the two domains differ **11.885×** in mean robust diagonal
(ScanNet 7.346 m, SemKITTI 87.309 m, run 07). Is that gap the work PDNorm is doing?
So: **normalise the input geometry, keep plain BatchNorm**, and see.

Applied at the end of `transform1` — after `GridSample` **and after `SphereCrop`**,
before `ToTensor` (`_lib/geometry_norm.py`):

```
coord' = (coord − robust_centre(coord)) · s_domain
robust_centre(c) = (percentile(c,1,axis=0) + percentile(c,99,axis=0)) / 2
```

Centre per cloud on all three axes; **scale one constant per domain**, so relative
sizes inside a domain survive and individual clouds do not land exactly on the target
diagonal (by design). Arm 14 = indoor ×1.0 / outdoor ×0.084139; arm 15 = indoor
×11.885152 / outdoor ×1.0 — the run 08/09 constants verbatim. Everything else is run
11's joint arm: plain BN, no-00 list, 96,000/102,400 crops, seed 42, probe seed
1234/1235 fixed (so **no `shuffle_orders` noise**, unlike run 12).

**Verified on the live pipeline, not from `transform_patches`** (which has lied twice
— §4g): `verify_geometry_norm.py` builds the datasets twice and diffs the tensors
(jobs 11804157 / 11804185). Voxel counts identical (102,400 / 93,272), `grid_coord`
**identical**, robust centre → exactly 0, robust diagonal ×0.084139 / ×11.885152 as
intended, prompts followed. Note **indoor is not a no-op**: `CenterShift(apply_z=False)`
leaves z's *minimum* at 0, so recentring moves indoor ~1.06 m in z.

Both ran to 15,000 steps, 3 h 55 m each, **0 OOM**, 608 empty-prompt skips (run 11's
number again).

| arm | geometry | indoor | outdoor |
|---|---|---|---|
| run 11 joint — **the control** | native | 0.4781 | **0.7729** |
| **14** `geomnorm_in` | everything at indoor scale | **0.5641** | 0.7598 |
| **15** `geomnorm_out` | everything at outdoor scale | 0.5553 | 0.7555 |
| 12 / 13 (PDNorm, native geometry) | native | 0.5583 / 0.5665 | 0.7961 / 0.8137 |

**Result 1 — geometry normalisation buys the indoor gain, and PDNorm is not needed
for it.** +0.086 (arm 14) and +0.077 (arm 15) indoor over the control, against
PDNorm's +0.080 / +0.088, with plain BatchNorm throughout. Which scale you normalise
*to* barely matters (0.5641 vs 0.5553).

**Result 2 — it does not buy the outdoor gain; it costs a little.** −0.013 / −0.017
outdoor, against PDNorm's +0.023 / +0.041. Outdoor is where the two mechanisms part.

**Result 3 — it does NOT remove the gradient conflict.** Whole-model cosine, rebuilt
from the per-module rows (the rebuild reproduces run 11's stored values exactly):

| arm | init | end | mean | last-20 | modules negative at last probe |
|---|---|---|---|---|---|
| run 11 joint (control) | +0.462 | −0.197 | −0.061 | −0.145 | 230 / 244 |
| 14 `geomnorm_in` | +0.478 | **−0.177** | −0.061 | −0.181 | 185 / 244 |
| 15 `geomnorm_out` | +0.472 | **−0.117** | −0.054 | −0.124 | 76 / 244 |

Both stay firmly negative. Arm 15's last-20 is milder than the control and arm 14's
is worse, but §4f's own replicate spread (04 vs 10 differ by ~0.05 on the same
protocol) covers that range, so **do not rank the arms on conflict** — and see §4i
before reading these cosines as a property of the domains at all.

Caveats carried from the design: scale and recentring are **deliberately confounded**
here (08/09 scaled without recentring; recentring alone was worth +0.095 Top-1 on the
inference side, §4b/§4c). The runs are **not** comparable to 08/09 — those used the
old 1,201-frame list at 102,400. Recentring also changes `compute_loss_weights`
(`src/snap.py:184-188` normalises by norms **from the origin**): the scale half
cancels in that ratio, the recentring half does not. One seed each.

Arm 15 also largely closes §7's open thread (a) — run 08 was cancelled at step 11,000
and has no mIoU; arm 15 is that direction (indoor coords ×11.885) run to completion,
modulo the recentring and the list change.

---

## 4i. The conflict measured on the TRAINING gradients — `14_joint_step_conflict` (Nov 17)

**The most important result in the conflict thread. Read it before quoting §4f/§4g.**

Every conflict number in §4f and §4g is
`cos(∇L(scene0568_00, θ(t)), ∇L(08_000058, θ(t)))` — **two fixed val scenes**, from
two extra backward passes every 50 steps. That is one draw from the data, re-read 301
times. The joint stream already alternates ScanNet (even steps) / SemKITTI (odd), so
**every consecutive pair of steps is already one indoor and one outdoor gradient**:

```
pair at t :  cos( g(x_a, θ(t)),  g(x_b, θ(t+1)) )
bin b     :  mean over pairs starting in [100b, 100b+100)      ~99 distinct pairs
```

Zero extra passes. Protocol otherwise = run 11's joint arm; PDNorm is off and the
script **refuses `--pdnorm`** (a within-model comparison needs both gradients on the
same parameters; with PDNorm the 79 norms are disjoint and score `n_shared=0`).

**RESULT** — job 11926349, Nov 17, **4 h 37 m, COMPLETED**. 13,781 pairs over 15,000
steps, 150 bins (median 96 pairs), 1 OOM (step 11079), 608 empty-prompt steps (run
11's number again — the stream reproduces), 609 pairs broken by a dropped step and
never silently bridged. prompted mIoU after: indoor 0.5055 / outdoor 0.7672.

| whole model, training gradients | |
|---|---|
| per-pair cosine | mean **+0.0142**, sd 0.1095, n = 13,781 |
| SE of a 100-step bin mean | 0.0112 |
| bins 0–1000 → 14,000–15,000 | **+0.0209 → −0.0029** |
| first half / second half | +0.0211 / +0.0071 |
| bins below zero | 32 of 150 |

**Averaged over the training data the cross-domain conflict is ≈ 0 for the whole
run.** Nothing resembling the −0.20 to −0.26 the fixed-cloud probe reports at the
same steps — and the same run records that probe too, reproducing run 11:
**+0.4619 → −0.2461, last-20 −0.2646** (run 11's joint arm: +0.462 → −0.197, −0.145).

Last 20 bins vs last 20 probes, per block:

| block | training gradients | fixed val clouds |
|---|---|---|
| heads | +0.0002 | **−0.3903** |
| tokens | −0.0012 | **−0.3630** |
| merge | +0.0001 | **−0.2642** |
| backbone.proj_layers | −0.0016 | **−0.2265** |
| backbone.dec0 | +0.0012 | **−0.1678** |
| backbone.enc3 | −0.0005 | −0.0167 |
| **whole model** | **+0.0008** | **−0.2646** |

**The calibration rules out the obvious explanations.** `--calibrate-every 500` takes
22 *random cross-domain training pairs* and re-measures each one exactly the way the
probe does — two `eval()`-mode passes at one θ, fixed serialization seed, the same
17.1M-parameter subset. Mean **+0.0250**, scatter ±0.15:

| step | training gradients (bin) | calibration, same θ, eval | fixed-cloud probe |
|---|---|---|---|
| 12,000 | −0.0333 | **+0.2725** | −0.2532 |
| 13,000 | −0.0047 | **−0.1682** | −0.3631 |
| 14,500 | +0.0280 | **−0.0540** | −0.2495 |

So it is not the train()/eval() mode, not drop-path, not the θ(t)/θ(t+1) staleness.
**Most of the conflict reported in runs 04–13 is a property of `scene0568_00` and
`08_000058`, not of the training distribution.** The probe's steadiness across 301
readings is the steadiness of a fixed sample, not evidence that the number
generalises.

**Two measured differences between the estimators** (both documented, neither a
defect — this *is* the conflict between the update directions actually applied):
1. the pair is at θ(t) and θ(t+1) and the step between them was taken along `g₁`, so
   to first order `η·g₁ᵀH₂g₁` leaves the dot product — a bias toward *more* apparent
   conflict, and alternating the domain order does not cancel it;
2. both sides are `train()`-mode gradients, each with its own drop-path mask
   (`drop_path=0.3`, never overridden by SNAP), which at batch 1 drops whole residual
   branches and attenuates the cosine toward 0.

**Not settled:** how much a train()-mode single-sample gradient (sd 0.11 per pair)
attenuates a true signal; one seed; 22 calibration points give SE ≈ 0.032 — enough to
exclude −0.25, not to pin the mean closer than ±0.03.

Outputs: `step_conflict_step_conflict.json` (bins, calibration, the 50-step probe)
and `.npz` (**raw per-pair arrays** — any other bin width re-bins from it without
re-running), `step_conflict_whole_*.png` (headline: every pair faint, bin mean bold
with ±1 sd, calibration points, old probe dashed),
`conflict_{full,blocks}_{trainbins,probe}_*.png`, `blocks/`. Redraw at any width:
`python experiments/_lib/step_conflict_figures.py --run-dir experiments/14_joint_step_conflict --bin-width 250`.

---

## 4j. Nov 23 — val pairs, the PDNorm map, and PTv3's head over a class union

Runs **16** (`16_val_conflict_probe`, the probe on 32 frozen val pairs) and **17**
(`17_epoch_conflict_semseg`) were run Nov 17–20. **Their results are in §4k**, along
with run 18's full table.

**Val-pair visualisations** — `experiments/16_val_conflict_probe/viz_val_pair.py --pair N`
(CPU, seconds) → `val_pairNN_<scene>_<frame>.png`: raw clouds top-down (RGB /
segment20 / instances; intensity / SemKITTI semantic / thing instances, ±35 m) plus
that pair's whole-model cosine over run 16 against the 32-pair mean, the 10–90%
band and pair 0. Pair *i* = indoor val32 item *i* × outdoor val32 item *i*,
**0-indexed**, header line skipped; run 16 dropped none of the 32.

| pair | indoor | outdoor | init | end | last-20 | rank of 32 |
|---|---|---|---|---|---|---|
| 9 | scene0608_02 (47% unlabelled) | 08/001206 | +0.739 | +0.206 | **+0.216** | most positive |
| 27 | scene0700_01 | 08/003503 | +0.565 | +0.087 | +0.106 | 2nd most positive |
| 17 | scene0353_02 | 08/002224 | +0.693 | −0.218 | **−0.201** | most negative |

32-pair mean of the last-20 means is **−0.016**; per-pair last-20 spans −0.201 →
+0.216. All three start clearly positive and separate late in training.

**Where PDNorm sits** — `plots/pdnorm_layer_map.{py,png}` + `plots/pdnorm_modules_SNAP_C.csv`.
Read from the `SNAP_C.pth` state dict (PDNorm = has `.norm.{0..3}`; BN = has
`running_mean`): **79 = 13 BatchNorm + 66 LayerNorm**, matching the constructor.
`src/snap.py:83` passes `pdnorm_bn = pdnorm_ln = use_pdnorm`, so both switch
together — there is no BN-only or LN-only PDNorm.
- BN (13): stem 1, `SerializedPooling` enc1–4 4, `SerializedUnpooling` proj +
  proj_skip × 4 decoder stages 8.
- LN (66): every `Block`'s `cpe` LN, `norm1`, `norm2` × 22 blocks (14 enc, 8 dec).
  **`enc3` `norm1`/`norm2` — the §4f conflict hot-spot — are LayerNorms.**
- 30,272 affine params per branch × 4 = 121,088 (the §4g "0.121M").
- No PDNorm in `backbone.proj_layers{,1,2}` (Linear+GELU only) or anything
  outside the backbone.

**`src/ptv3_semseg.py` — `PTv3SemSeg`.** Pointcept `DefaultSegmentorV2`'s head,
verbatim (`nn.Linear(backbone_out_channels, num_classes) if num_classes > 0 else
nn.Identity()`, fetched from Pointcept `main` Nov 23), on SNAP's InputEncoder +
PTv3 backbone. **User decision (Nov 23): ONE head over the union of the label
spaces**, not one per domain.
- ScanNet-20 and SemKITTI-19 share no class name (asserted), so the union is the
  concatenation: 0–19 ScanNet-20 (`segment20` order), 20–38 SemKITTI-19
  (`learning_map` order). `Linear(128, 39)`, 5,031 params. `UNION_CLASSES` holds
  the names.
- Datasets untouched: `segment` stays domain-local; `to_union()` adds the domain
  offset inside `compute_loss`/`compute_metrics`. `forward()` stores each
  sample's domain, so the existing `compute_loss(model(s), s["segment"])` call
  works unchanged.
- Softmax over all 39 for every point — the head is NOT told the domain.
  `compute_metrics` adds `cross_domain` / `n_valid` (points predicted into the
  other domain's block); `SNAPSemSeg.miou` then averages the domain's own
  present classes with foreign predictions counted against them.
- Differences from upstream: `backbone_out_channels` = 128 (SNAP's decoder), not
  64; the `pooling_parent` loop is kept but never fires (SNAP's backbone already
  unpools); **Lovász loss is NOT included** — upstream trains CE + Lovász, here CE only.
- `src/snap_semseg.py` (`SNAPSemSeg`, class-token head, imported by five `_lib`
  scripts) is untouched. Constructor differs: `PTv3SemSeg()` takes no `num_classes`.
- `_lib/smoke_semseg.py --head {snap,ptv3}` (default `snap`, old behaviour);
  launcher `_throwaway/semseg_smoke/smoke_ptv3.sh`.

**Smoke — job 12091808, Nov 23, `d3168`, 1 m 47 s, SMOKE OK** (40 steps from random
init, PDNorm off; output `_throwaway/semseg_smoke/smoke_semseg_ptv3.json` +
`smoke_ptv3_12091808.out`). Job 12091772 before it died in 35 s on **`d3169`**, the
node that cannot create a CUDA context (see memory); `smoke_ptv3.sh` now excludes
it and preflights with `set_device` + `scontrol requeue`.

| | `snap` head (job 11979950) | `ptv3` union head (job 12091808) |
|---|---|---|
| params | 48.437M | 48.404M (head 5,031) |
| steps / OOM | 40 / 0 | 40 / 0 |
| peak memory | 42.95 GiB | 42.95 GiB |
| s/step | 1.19 | 1.48 |
| loss first-6 → last-6 | 7.64 → 2.77 | **3.63 → 2.37** |
| mIoU in / out (4 val items) | 0.099 / 0.106 | 0.078 / 0.126 |
| points predicted into the other domain | – | indoor 38.9% / outdoor 25.6% |

The ptv3 head's step-0 loss (3.91) sits at ln 39 = 3.66, i.e. near-uniform logits at
init; the class-token head starts at 7.9 because its unnormalised dot-product logits
are large. Peak memory is identical — the backbone sets it. The two loss columns
are not comparable (39-way vs per-domain 20/19-way softmax), and none of these
numbers is a result — 40 steps. The cross-domain rate is the one to watch in a real
run: at 40 steps a quarter to a third of points still land in the wrong domain.

**Run 18 — `18_epoch_conflict_ptv3head` (submitted Nov 23).** Run 17 re-run with ONE
change, `--head ptv3` (new flag on `_lib/train_epoch_conflict.py`, default `snap` =
run 17's behaviour). Same 916 training pairs × 10 epochs, TRAIN cosine per pair +
VAL cosine on the 32 frozen pairs once per epoch. The shared head is scored (235
modules, nothing excluded; run 17 excluded its 2 class-token banks), so the two runs'
cosines are over slightly different parameter sets. Chain: smoke 12092169 → run
**12092170** (`afterok`) → figures 12092171 (`afterany`). Smoke (1 epoch × 40 pairs,
1 m 41 s, 0 OOM): TRAIN −0.074 ± 0.018 (80% negative), VAL +0.033 ± 0.011 over 4
pairs, 36% / 20% of val points predicted into the other domain — 40 pairs inside a
compressed one-epoch LR schedule, not a result. **A shared 39-way head is a
structural source of conflict** that run 17's per-domain banks could not have: an
indoor point's cross-entropy pushes the 19 outdoor logits down, and an outdoor point
pushes the 20 indoor logits down, through the same weights. Look at the `heads` row
first when reading run 18. Details and result: the run's README.
**RESULT** (2 h 45 m, 0 OOM): the head conflict is real but confined to **epoch 0**.
Epoch 0's TRAIN mean is −0.0182 ± 0.0021, carried by `heads`, `proj_layers` and `dec0`.
Epochs 1–9 are within ±0.0013 of 0, like run 17. VAL stays within ±0.004 of 0. Indoor
val points predicted into outdoor classes: 42–55% through epoch 3, then 3.5% by
epoch 9. Indoor mIoU lags run 17 over those epochs. Final mIoU 0.3183 / 0.3076 vs run
17's 0.3247 / 0.3258 (one seed, no replicate).

---

## 4k. Runs 16–18 — conflict over many pairs, and on semantic segmentation (Nov 17–24)

All three: PDNorm **off** (the scripts refuse `--pdnorm`), seed 42, one seed each.

### Run 16 — the old probe over 32 frozen val pairs (`16_val_conflict_probe`)

Job 11958530, Nov 17→18, **5 h 59 m, COMPLETED**. 151 probes (every 100 steps) × 32
pairs, **0 pairs dropped, 0 probe-pass OOMs**, 612 empty-prompt training steps.
Protocol = run 14-step's joint arm (prompted SNAP, eval-mode probe, 244 modules /
17.1M params, `cpe.0` excluded as in runs 04–13, serialization seed pinned per pair).
Prompted mIoU after: indoor 0.4729 / outdoor 0.7607.

| whole-model cosine | init | end | last-20 probes |
|---|---|---|---|
| **mean over 32 pairs** | +0.315 | −0.014 | **−0.016** (SE 0.016) |
| pair 0 = the legacy `scene0568_00 × 08_000058` | +0.4617 | −0.078 | −0.063 |
| per-pair last-20, range over the 32 | | | −0.201 … +0.216 (sd 0.089) |

- **Averaged over val pairs, the conflict is ≈ 0 by the end**, consistent with §4i's
  training-gradient result. 19 of 32 pairs are negative over the last 20 probes. The
  sign varies pair to pair.
- **Pair 0 reproduces the init value exactly** (+0.4617, as in runs 11/13/14-step),
  but ends at −0.06, not the −0.20…−0.26 of runs 11/14-step. The trajectories are not
  identical: mIoU 0.473 vs 14-step's 0.506, and 612 vs 608 empty-prompt steps.
  **Cause not investigated.**
- Most / least conflicting pairs, and the three visualised: see §4j's table
  (17 most negative, 9 and 27 most positive).

### Run 17 — epoch-averaged conflict, semantic segmentation (`17_epoch_conflict_semseg`)

Job 12000191, Nov 19, **2 h 38 m, COMPLETED, 0 OOM**, `--flash`. `SNAPSemSeg`
(class-token head, per-domain banks excluded from the cosine: 4,992 params).
ScanNet-20 + SemKITTI-19 with stuff kept, 916 fixed (indoor *i*, outdoor *i*)
training pairs × 10 epochs. TRAIN = mean of the 916 per-pair cosines,
`cos(∇L(scene_i, θ_t), ∇L(frame_i, θ_t+1))`, both in train() mode, so `cpe.0` **is**
scored (236 modules / 48.4M). VAL = the 32 frozen val pairs once per epoch, both at one θ.

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| TRAIN | +0.0020 | +0.0010 | +0.0013 | +0.0016 | +0.0013 | +0.0004 | +0.0019 | +0.0010 | +0.0006 | −0.0019 |
| VAL | +0.0081 | +0.0035 | +0.0029 | −0.0124 | −0.0109 | −0.0026 | +0.0093 | +0.0156 | +0.0114 | +0.0115 |
| mIoU in / out | .139/.184 | .183/.211 | .200/.209 | .226/.232 | .265/.273 | .282/.275 | .285/.300 | .291/.305 | .320/.328 | .328/.336 |

TRAIN SE ≈ 0.0010 per epoch, VAL SE ≈ 0.006. Mean over all 9,160 training pairs
**+0.0009**. Final semantic mIoU **0.3247 / 0.3258** (from 0.011 / 0.004).
**The training-gradient conflict is ≈ 0 in every epoch**, and the val series
swings ±0.015 without a consistent sign.

`--flash` (fp16 attention) was required, not optional. The dense path OOMs on a LiDAR
sweep at 0.05 because it barely shrinks under pooling (outdoor `enc3` 10.1 GiB vs
indoor 1.1 GiB). Measured `cos(g_flash, g_dense)` = 0.99994–0.99996 at fixed weights.
`src/snap.py` keeps its hardcoded `False`: flash is a `SNAPSemSeg` constructor argument.

### Run 18 — run 17 with PTv3's union head (`18_epoch_conflict_ptv3head`)

Job 12092170, Nov 23, **2 h 45 m, COMPLETED, 0 OOM**; figures job 12092171 clean.
One change from run 17, `--head ptv3`: one shared `Linear(128, 39)`, nothing excluded
from the cosine (235 modules). Full per-epoch table in the run's README; summary in §4j.

| | run 17 | run 18 |
|---|---|---|
| TRAIN epoch 0 | +0.0020 | **−0.0182 ± 0.0021** (~9 SE) |
| TRAIN epochs 1–9 | −0.0019 … +0.0019 | −0.0006 … +0.0013 (SE ~0.0005) |
| VAL, any epoch | −0.0124 … +0.0156 | −0.0009 … +0.0039 |
| final mIoU in / out | 0.3247 / 0.3258 | 0.3183 / 0.3076 |

Epoch 0's conflict sits in `heads`, `proj_layers` and `dec0`. It is the shared-head
conflict, gone once the head learns which logit block belongs to which domain. Indoor
val points predicted into SemKITTI classes: 46 / 48 / 42 / 55% over epochs 0–3, then
20, 9.5, 5.0, 4.0, 4.1, 3.5%. Outdoor < 4% from epoch 1. One seed, so the −0.006 /
−0.018 mIoU gap is not shown to be real.

### Nov 24 analysis of run 18 (CPU, from the `.npz`; no new runs)

**Per-layer figures** — `_lib/epoch_conflict_layer_figures.py --run-dir <17 or 18>`:
`epoch_conflict_full{,_val}_<tag>.png` (all 235 layers × epoch, one shared colour
scale, ±0.107 for run 18), and `blocks/00…12_<block>_<tag>.png` in network order,
each with TRAIN | VAL side by side and the exact block cosine on top. `backbone.enc3`
is +0.001…+0.010 on TRAIN in every epoch, so §4f's fixed-cloud `enc3` conflict does
not appear here. On VAL `enc3` goes +0.067 → −0.006.

**The 79 PDNorm-position norms** — `epoch_conflict_norms{,_lines}_<tag>.png`. Rows are
exactly the 79 modules PDNorm replaces when on (66 LN: `norm1`/`norm2`/`cpe.2` × 22
blocks; 13 BN: stem, 4 `down.norm`, 8 `up.proj`/`proj_skip`), selected by regex and
asserted to be 79 (matches §4j's state-dict count). With PDNorm off these are the
*shared* norms PDNorm would split. Exact group cosine over the 79, TRAIN:

| | epoch 0 | epochs 1–9 |
|---|---|---|
| the 79 norms together | **−0.028** | −0.001 … **+0.009** |
| everything except the norms | −0.018 | −0.001 … +0.001 |

By kind at epoch 0: `cpe.2` −0.030, `norm1` −0.028, `norm2` −0.025, `up.proj` −0.025,
`up.proj_skip` −0.031, `stem.norm` −0.002, `down.norm` **+0.006**. After epoch 0
every kind is +0.004…+0.009. The norms carry only **0.42% (indoor) / 0.30% (outdoor)
of ‖g‖²**, so the whole-model line is identical to the rest-of-model line. On VAL the
norm group swings −0.024 … +0.026 with SE ~0.02, so it has no reliable sign.
**Read this as: in run 18 the shared norms are not where the domains fight.** They
conflict at epoch 0 like everything else, then lean slightly *aligned*. One seed,
PDNorm off. Whether PDNorm-on changes it would need runs 17/18 with `--pdnorm`, which
the script currently refuses (disjoint branches score `n_shared=0`).

**Val-pair ranking** — `_lib/val_pair_ranking_figure.py` → `val_pair_ranking_<tag>.png`:
the 32 pairs ranked by whole-model cosine averaged over the 10 epochs, min–max bars,
plus a pair × epoch heatmap. Run 18, 32-pair mean **+0.0018**, full range
−0.024 … +0.031:

| most conflict | mean | | least conflict | mean |
|---|---|---|---|---|
| 18 scene0064_01 × 08/002355 | −0.024 | | 27 scene0700_01 × 08/003503 | +0.031 |
| 11 scene0671_01 × 08/001467 | −0.018 | | 22 scene0086_01 × 08/002864 | +0.017 |
| 8 scene0307_00 × 08/001076 | −0.013 | | 7 scene0599_02 × 08/000959 | +0.015 |
| 25 scene0686_00 × 08/003242 | −0.009 | | 9 scene0608_02 × 08/001206 | +0.013 |
| 30 scene0095_01 × 08/003881 | −0.008 | | 6 scene0193_01 × 08/000828 | +0.012 |

Pairs 18, 8 and 25 are negative in all 10 epochs. Pair 11 flips from +0.025 to −0.037.
Pair 27 is the most aligned and is also near the top in run 16. **Pair 17, run 16's most
negative (−0.201), is +0.009 here.** So the ranking depends on the model and task,
not only on the clouds. The spread is ~10× narrower than run 16's.

**Point-cloud figures** — `16_val_conflict_probe/viz_val_pair.py --pair N --run-dir
experiments/18_epoch_conflict_ptv3head` (the `--run-dir` flag is new Nov 24; without
it the script draws run 16's curve as before) → `18_…/val_pair{27,18,13}_*.png`.
Pair 27: an office, and a street that is 52% vegetation. Pair 18: a long
bookshelf-lined room, and a narrow street with buildings, fences and 13% cars. Pair 13
(rank 15, the middle): a bedroom that is 51% unlabelled, and open terrain with a
105 m diagonal. Three pairs from one seed don't explain the ranking.

---

## 5. Caching — the sweep does not re-run (added Oct 10, verified)

A full sweep is ~90 `segment_everything` calls, about **28 minutes** on one card.
Loading the clouds is **60 ms** of that, so the point cloud was never what cost the
time — the *runs* are. Both sweep cells now resume from disk.

**How it works.** Every record carries a `fingerprint` of the configuration that
produced it: probe identity (size+mtime, and for the Outdoor probe its recovered-label
`.npz` separately), checkpoint bytes, branch, grid, prompt voxel, the full
`SEGMENT_EVERYTHING_KW`, `SEED`, `MIN_GT_POINTS`, `IGNORE_INSTANCE_IDS`, `TOPK` and
`CACHE_VERSION`. On execution a record whose fingerprint still matches is reused and
only **missing repeats** are computed; weights are loaded only when a repeat actually
has to run, so a fully cached sweep never touches the GPU.

```
plots/mious_sweep.json            cell 5, 18 configurations x 5 repeats
plots/mious_geometry_sweep.json   cell 7, 18 x 3 conditions x 3 repeats = 54 records
plots/mious_gridscaled_sweep.json cell 9, 18 x 3 conditions x 3 repeats = 54 records
                                  (also written by tools/grid_scaled_sweep.py --
                                   identical fingerprints, so the two never
                                   recompute each other's runs)
data_cache/probes/*.npz           the three probe clouds, self-contained
```

- Raising `REPEATS` **tops up** — it computes only the extra runs and keeps the old
  ones. Lowering it truncates the *view*, never the file: every repeat ever computed
  stays on disk.
- `FORCE_RECOMPUTE = True` (config cell) ignores the cache entirely.
- The fingerprint does **not** cover the scoring code. After changing `iou_matrix`,
  `topk_iou`, `build_gt_masks` or `run_segment_everything`, bump `CACHE_VERSION` by hand.
- `data_cache/probes/` exists for durability, not speed: the Outdoor probe lives on
  `/scratch` (not backed up) and its labels are not distributed with KITTI-360 at all —
  they exist only because `tools/kitti360_recover_frame_labels.py` was run on frame 2337.
  The cached `probe_id` is the *original* file identity, stored inside the `.npz`, so
  fingerprints keep matching even if `/scratch` is purged. Verified: all three caches
  reconstruct their source arrays bit-for-bit.

**Verified on Oct 10:** the 18 existing records were stamped with their fingerprints
(all inputs predate the 17:11 run, so they are valid for the current configuration),
and cell 5 then replayed all 18 as cache hits in **0 s with `run_segment_everything`
replaced by a guard that raises** — proving no GPU work happened. A separate test
truncated one configuration to 3 repeats: the cell computed exactly the 2 missing runs
in 7 s, left the other 3 byte-identical, and a second pass did no GPU work at all.

---

## 6. Things to not re-learn the hard way

**Jupyter overwrites edits made on disk.** On Oct 8 a `mIOUS.ipynb`/`ipython_demo.ipynb`
cell written by Claude vanished because an open Jupyter session saved its in-memory
copy over the file. **Check the mtime before editing a notebook the user may have open,
and back it up first.** Tell the user to File → Reload Notebook from Disk before saving.

**`iou_scores` returned by `segment_everything` are NOT IoU.** They come from SNAP's
learned `iou_head` (`src/snap.py:120,285-290`) — a self-estimate. Measured
`corr(predicted score, true IoU)` = **0.42–0.70**; on an Indoor run the mean predicted
score was 0.676 against a mean true IoU of 0.453. Never plot it on an axis labelled mIoU.

**Runs are not deterministic; `SEED=0` only pins `GridSample`.** `segment_everything`
drifts by **~0.05 mIoU run to run**, and mask counts land anywhere in 210–223. Causes:
the mIoU denominator is 34 instances (1 instance = 0.029), every post-model step is a
hard threshold, and the 5 coarse→fine rounds are a feedback loop (round *i+1* seeds
from what round *i* left uncovered). **Any single run is a sample from an interval —
report repeats.** This is what produced the puzzling 0.787-vs-0.802 discrepancy between
two figures: they were the *same configuration computed twice*.

**Top-K candidate rule.** "Any mask touching a GT" gives garbage (Top-1 = 0.237 — a tiny
high-confidence mask clipping the 43k-point floor outranks the correct one). Correct rule:
**assign each mask to the GT it overlaps most, then rank within that set** by predicted score.
Also, SNAP's decoder has one `mask_token` and a scalar `iou_head` — one mask per prompt,
no SAM-style multimask output — so Top-K must rank over the *pool* `segment_everything` emits.
With `nms_iou_thresh=0.1` there are only ~1.3 candidates per GT, so Top-K barely spreads.

**Min–max over 3 repeats is NOT a significance test.** In §4c the twelve `s = 1.0`
pairs are the *same input run twice*, and one of them — Aerial · SNAP-C · Aerial —
came out with disjoint ranges ([0.2530–0.2665] vs [0.2347–0.2415]). Use the measured
floor (the largest |Δ| over those nulls, **0.0233**), not interval separation.

**Only the Outdoor pipeline lacks `CenterShift`** (`datasets/demo.py`). Indoor and
Aerial open with `CenterShift(apply_z=True)` and repeat it with `apply_z=False` after
`GridSample`, so pre-recentring the input is a **no-op** under those branches — native
and centred are bit-identical, a free second read of the noise floor. Outdoor has
none, so a translation both reaches the model and shifts the grid phase (80,717 →
80,731 voxels). Note `CenterShift(apply_z=True)` zeroes x/y but puts z *min* at 0, so
`|offset|` stays at half the z-extent (Aerial 11.66, Indoor 1.27) — a nonzero
`|offset|` in `input_stats.txt` does not mean the recentring failed.

**Nothing normalises coordinates.** No pipeline has `NormalizeCoord`, and
`PositionEmbeddingCoordsSine` does `xyz * 2π` straight into a fixed wavelength ladder
(`src/prompt_encoder.py:41`), while `InputEncoder.xyz_encoder` is a bare
`nn.Linear(3, 10)` on raw coordinates (`src/snap.py:14,54`). Absolute coordinate
magnitude is a live input — §4c measures a 26× swing from changing it alone.

**`ipython_demo_support` lives in `SNAP/plots/`, not `SNAP/`.** Executing
`mIOUS.ipynb` headless needs BOTH directories on `PYTHONPATH`, and a kernelspec whose
argv is an **absolute** path to `/projects/vig/divs/envs/UFM/bin/python`. The
registered `python3` spec has a bare `python`, which resolves to anaconda's
interpreter and dies on `import spconv`. What works:

```
JUPYTER_PATH=<dir with kernels/ufm/kernel.json> \
PYTHONPATH=/projects/vig/divs/SNAP:/projects/vig/divs/SNAP/plots \
  jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=ufm --ExecutePreprocessor.timeout=3600 mIOUS.ipynb
```

**GT alignment.** `DemoDatset.process_data()` drops labels and `GridSample` keeps one
random point per voxel, so GT ids can't be recovered by index. The notebook widens the
`GridSample`/`Collect` key tuples to carry `"instance"` through, then pops it.

**`recoverKITTI360label`'s curl correction is wrong.** It uses `atan2(y, z)` instead of
`atan2(y, x)` and multiplies the translation by a boolean. Measured against the tile it is
*worse than no correction*: 78.8% of points within 10 cm vs 87.5% uncorrected; the
accumuLaser form reaches 91.3%. It also keeps only `semantic` and writes `int16`, which
overflows the `semantic*1000 + localId` encoding (reaches ~44000).
`tools/kitti360_recover_frame_labels.py` fixes all of this (int32, semantic+instance+RGB,
numpy structured dtype instead of a per-point `struct.unpack` loop).

**KITTI-360 `instance = semantic*1000 + localId`, and `localId == 0` means "stuff".**
~80% of a static tile is stuff. Passed through `build_gt_masks` unfiltered, the road
becomes one 617k-point "instance". Remap stuff to `-1` so `IGNORE_INSTANCE_IDS` drops it.

**`drive_0002` starts at frame 4391.** It has 14,849 `.bin` against 19,240 timestamps.
Confirmed upstream (the S3 archive's central directory holds exactly 14,852 entries) —
not a transfer failure. Frames present are contiguous. **Any loader indexing by
`timestamps.txt` line number will be off by 4391 on this sequence — index off filenames.**

**`static/` vs `dynamic/` in `data_3d_semantics`.** Identical filenames, same spatial
window, split by whether a thing moved. `static/` = 300 tiles, 805M points, the fused
cloud, and the only thing the official split lists reference. `dynamic/` = per-frame
observations (extra `timestamp` field), 29M points, **95 of 300 tiles empty**, ~7
instances each, and one instance is smeared along its trajectory (a car spanning 23 m).
Use `static/`.

**OOM and the prompt explosion** (both hit on Oct 10, both fixed in the notebook):
- PTv3 takes the fp32 quadratic attention path because `src/snap.py:82` hardcodes
  `enable_flash=False`. A 1.9M-point accumulated tile at grid 0.05 wants 12.41 GiB in
  one allocation — this is why single sweeps (~110k points) are used instead.
- Scaling a ScanNet room ×23 at the Outdoor branch's 0.05 grid merges nothing, so the
  decoder's prompt×point attention blows 24 GB. Fixed by adapting `num_object_chunk`
  (16→8→4) with a halving retry on OOM, plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- That same configuration then ran >20 min: coverage stalls, so prompts per round go
  117 → 324 → 1190 → ~4000. **`max_iters=3` takes it to 30.5 s.** Rounds 4–5 add almost
  nothing where a configuration works and are ruinous where it doesn't.

---

**PTv3 re-rolls its serialization on every forward, even in eval.**
`shuffle_orders=True` (`src/ptv3_backbone_domain.py:805`) permutes which of the four
curves (`z`, `z-trans`, `hilbert`, `hilbert-trans`, `:788`) each attention block uses,
via `torch.randperm` on the CPU generator (`:124`, again after pooling `:674`); blocks
take curve slots round-robin (`:910`). Same weights + same cloud ⇒ different 1024-point
windows ⇒ different gradient. Measured: the *fixed* final specialists' gradient norm
ranged 18.1–20.7 (ScanNet) and 15.7–29.7 (SemKITTI) across run 10's probes. Every
probe before run 11 carries this noise. Fix for measurement: `torch.manual_seed(k)`
before each probe pass, restore the CPU RNG state after (training unaffected).
`iterative=False` in all these runs, so the click sampler (`src/snap.py:316`) is not
a second source.

**`cpe.0` takes NO gradient in eval mode — every probe in runs 04–13 silently
dropped 32.2M of 49.3M parameters.** In `train()` mode 266 modules / **49.22M**
parameters carry a gradient; in `eval()` only 244 / **17.09M**. The 22 `cpe.0`
spconv layers are the difference. Every fixed-cloud conflict probe runs the model in
eval, so its "whole-model" cosine is a whole-*subset* cosine over a third of the
network. `_lib/check_cpe_grads.py` is the spy that establishes it;
`train_joint_step_conflict.py` records which modules an eval pass can score, so a
training-gradient cosine can be restricted to that old subset for a like-for-like
read.

**One fixed probe cloud per domain is ONE DRAW, however many times you re-read it.**
The 50-step probe used by runs 04–13 reports −0.25 at the end of training; a random
cross-domain *training* pair measured exactly the same way scatters around 0 (mean
+0.025 over 22 points, §4i). Consistency across probe steps is consistency of a fixed
sample. Any claim about "the domains conflicting" needs the training-gradient
estimator, not more probe steps.

**Checkpoints are final-only.** `--save-every 1000` overwrites one path in every
training script, so no intermediate weights survive any run. Anything "at step t"
must be measured inline during training (that is why run 11 exists).

**SemanticKITTI sequence 01 (highway) is what OOMs.** Its frames need ~46 GiB of
*live* PyTorch allocation for one forward+backward on a 47.4 GiB a6000 (run 10's
OOM messages: "45.3 GiB is allocated by PyTorch", alloc after cleanup 0.8 GiB — a
genuine peak, not a leak). In the original 1,201-frame list seq 01 is indices
285–353, which is why run 03 first OOM'd at step 285 and run 10 at steps 573–591
(outdoor index ~287–295). This answers §4e's "what triggers the ~56 individual
OOMs". The no-00 list *starts* with seq 01, and run 11 holds three models + three
optimizers (~1.6 GB more than run 10), so its smoke test OOM'd 7 times in 40 steps.

**The figure scripts glob.** `branch_conflict_figures.py --summarize` picks up every
`branch_conflict_*.json` in a directory and once drew a 40-step smoke run as an arm.
Keep smoke runs in `experiments/_throwaway/`.

---

## 7. Where things stand / open threads

- **(Nov 4) BLOCKER: SemanticKITTI sequence 00 has no labels on disk.**
  `/scratch/gupta.divyam/SemanticKITTI/dataset/sequences/00/labels/` is gone (the
  `00/` dir was modified 2026-11-04 08:38; `velodyne/`, `poses.txt`, `times.txt`
  remain; sequences 01–10 are intact). **285 of the 1,201 frames in
  `semantickitti_train.txt` are sequence 00**, so every SemKITTI training run
  (run 11, a re-run of 08, anything on that list) crashes with FileNotFoundError on
  the first such frame. The frozen val32 list has no sequence-00 frames, so eval and
  the probe cloud are unaffected. Runs 03/04/09/10 trained before this and are fine.
  **Decision (user, Nov 4): skip sequence 00 altogether** — run 11 uses
  `semantickitti_train_no00.txt` (916 frames). The original list is untouched.
  Any future re-run of 08/09 against the old list will still crash unless it also
  switches lists (which then breaks comparison with its earlier runs).
- **(Nov 10) Per-cloud geometry normalisation — BUILT AND RUN**, as two arms,
  `14_geomnorm_indoor_scale` and `15_geomnorm_outdoor_scale` (§4h). The open design
  questions were resolved as: centre per cloud on all three axes, **scale one
  constant per domain**, both target diagonals run as separate arms, scale
  augmentation left in place. Indoor mIoU +0.086 / +0.077 with plain BatchNorm —
  matching PDNorm's indoor gain — but outdoor −0.013 / −0.017 and the gradient
  conflict unchanged. One seed each.
- **(Nov 24) State: nothing running; runs 16, 17 and 18 all finished and are in §4k.**
  Three independent estimators now agree that the ScanNet/SemKITTI gradient conflict
  is **≈ 0** once you average over data: training gradients (§4i), 32 val pairs on
  the probe (run 16, −0.016 ± 0.016), and semantic segmentation per epoch (runs 17/18,
  |TRAIN| ≤ 0.002 after epoch 0). The one non-zero signal is run 18's epoch 0 (−0.018),
  from the shared 39-way head. The norm layers PDNorm would replace are slightly
  *aligned* after epoch 0 in run 18. So PDNorm's mIoU gain (§4g) is **not** explained
  by it resolving a norm-layer gradient conflict, at least at this measurement's
  resolution. Open: (i) any of this with PDNorm on (the epoch-conflict script refuses
  `--pdnorm`); (ii) a second seed; (iii) why run 16's pair 0 ends at −0.06 when runs
  11/14-step's ends at −0.20…−0.26.
  Next steps not run: commit/push `PDnorm_diagnosis`, and switch its launchers off SNAP.
- **(Nov 17) Gradient-conflict thread — nothing is running; every launched run has
  finished.** 11, 12, 13 (§4f/§4g), the geomnorm pair (§4h) and the training-gradient
  run (§4i) are all complete and written up here.
  **The headline question is now open in a new way:** §4i shows the conflict averaged
  over the training data is ≈ 0, so the −0.15…−0.26 that §4f/§4g report is a property
  of two val scenes. Everything built on that probe — the `enc3` story, PDNorm
  "relocating" the conflict, the geomnorm arms' cosines — is a statement about
  `scene0568_00` and `08_000058` until it is re-measured. The cheapest next step is
  the one run 14-step already paid for: its `.npz` holds the raw per-pair cosines
  **and per-module norms**, so per-block/per-layer training-gradient curves at any
  bin width need no GPU.
  Still open: (a) a second seed anywhere — **every conclusion in §4g, §4h and §4i is
  one seed** (runs 12 and 13 replicate the PDNorm mIoU gain across runs, but both at
  seed 42); (b) a second seed of 09 to confirm its indoor gain; (c) more calibration
  points in §4i — 22 gives SE ≈ 0.032; (d) `_index/` does not link 08–15, so
  `_cross_run_figures/` still shows run 04 only; (e) `experiments/README.md`
  documents runs 01–05 only — 10, 12, 13, the geomnorm pair and 14-step have their
  own READMEs (14-step's carries its full result), 11 has none; (f) the 608 joint /
  1,207 SemKITTI-only empty-prompt skips are still unexplained, and now known to be
  **exactly reproducible** across runs 11, 13, 14-geomnorm, 15 and 14-step, so they
  are deterministic in the data stream, not random; (g) run 13 lost 11 probes to OOM
  in the probe itself (9,300–10,500, §4g), run 11 lost 18 in the same window — if
  that window ever matters again, use §4i's dense series or drop the probe to two
  passes per step; (h) **two run directories claim index 14** (see §2).
- **(Nov 4) The §4–§4c inference-sweep outputs are gone** — `plots/mious_*.png`, the
  three sweep JSONs and `input_stats.txt` are not under `/projects/vig/divs`,
  `/home/gupta.divyam` or `/scratch/gupta.divyam` (checked Nov 3). The tables in
  §4–§4c are the only record. `data_cache/probes/*.npz` survived; regenerating means
  ~90 `segment_everything` calls per sweep with no cache.

- **`mIOUS.ipynb` is 11 cells and fully executed, 0 errors** (Oct 14 19:27, UFM
  kernel). Cells 9–10 are the grid-scaled sweep of §4c.
- **All three sweeps replayed entirely from cache on that run** — cell 5 `0 newly
  computed in 0s`, cell 7 the same, cell 9 the same. Cell 9's 54 records were computed
  by `tools/grid_scaled_sweep.py`, so that 0 is also the proof that the script and the
  notebook cell generate **identical fingerprints** and will never redo each other's
  work. Holds only while fingerprints match — see §5.
- **Both previously-open conditions have now been run:** recentred-at-scale-1.0 (§4b,
  Oct 11) and grid-co-scaled (§4c, Oct 14).
- **Both from-scratch baselines are done and clean** (§4d) — this was the last
  blocking piece and it is closed:
  - ScanNet `sn_scratch_bn`, Nov 2: 15,000/15,000 steps, 0 OOM,
    0.0129 → **0.6373** prompted mIoU, 3h11m on one a6000.
  - SemanticKITTI `sk_scratch_bn_fix`, Nov 2: 14,069/15,000 steps, 56 recovered
    OOMs, 0.0022 → **0.8511**, 4h09m.
  **Read §4d before putting those two numbers side by side** — the instance
  definitions differ (stuff excluded for SemanticKITTI, `wall`/`floor` counted
  as instances for ScanNet) and the gap is not a domain result.
- *(Superseded Nov 3 — the arms below were archived as
  `experiments/_legacy_oct19_branch_conflict/`; the live work is §4f.)*
  **Still unrecorded here: the Oct 18–29 branch-conflict work.** The
  infrastructure is on disk and substantial — `tools/train_branch_conflict.py`
  (105 KB, Oct 20; also the home of the shared `prompted_miou()` and
  `forward_loss()` that §4d depends on), `tools/branch_conflict_figures.py`
  (Oct 20), `tools/make_val_subsets.py` (Oct 18). Its arms are *native*,
  *forced*, *forced+grid* (`--geom-to-forced`, tag `geomgrid`), *forced+coords*
  (`--geom-coords-only`, tag `coordonly`) and *nopdnorm*, measuring per-layer
  cosine between per-domain gradients. **But only three `_partial` JSONs exist**
  (`plots/partials/branch_conflict_scratch_{native,forced_indoor,forced_outdoor}_partial.json`,
  all Oct 19), and **no completed `branch_conflict_<tag>.json`** — so there is
  no finished result to write up, and nothing above should be taken as one.
  Whoever ran it should either finish a run or say what the partials showed.
  (Per memory: that probe needs ~23 GiB and OOMs on a5000 — use a6000.)
- **Open:** nothing yet explains *why* rescaling helps the Aerial cloud under the
  Indoor branch (+0.142) but hurts the Outdoor cloud under that same branch (−0.014),
  when the two land on the same 8.80 m diagonal. Untested candidates: points per voxel
  (unchanged by §4c's co-scaling, so it is a free variable), and the interaction with
  the dead feature channels `plots/input_stats.txt` lists per (cloud × branch).
- `plots/` also holds older subdirectories (`aerial_plots/`, `indoor_plots/`,
  `outdoor_plots/`, `snap_plots/`) from before this work — not produced by these sessions.
- `gamma_beta_joint.py` and `plot_scaled_clouds.py` are **still unrun** — they only pass
  a syntax check. They need a GPU node.
- Only 5 frames have recovered labels (`data_3d_recovered/`): drive_0000 frames
  1169 / 2337 / 2377 / 2417, drive_0003 frame 771. Frame 2337 was chosen as the richest
  (34 GT instances over 11 classes surviving the 0.05 grid and the 100-point floor);
  93.4% of its points matched the tile at a median 4.0 cm.
- The Outdoor probe is a raw sweep with **real intensity** (mean 0.25) — the accumulated
  tile had none, which left the Outdoor PDNorm branch reading an all-zero `strength` channel.

---

## 8. Working preferences observed

- Figures: PNG files on disk, saved under `SNAP/plots/`, not just inline output.
  A typical ask is "9 graphs: 3 clouds × top-1/3/5, all configurations in one graph".
- Consistency between figures matters — don't let two cells compute the same
  configuration independently.
- Don't edit `gamma_beta.py`; work on a copy.
- Don't install packages into the user's conda envs without asking.
- **Explain every step of a training/probe run before submitting it**, and wait for
  the go-ahead — the user asked for this explicitly (Nov 4). Smoke-test first.
- Comparisons must be **consistent in time**: both sides of a comparison at the same
  training step, not "model at step t vs a final checkpoint".
- When asked for "whole model" values, give whole-model numbers only — not a per-block
  or per-layer breakdown on top.
- Training-run figures go in that run's folder under `experiments/<run>/` (now in
  `PDnorm_diagnosis/`; the originals are under `SNAP/experiments/`).
- Restructuring (Nov 24): **copy, don't move**. SNAP stays intact. Confirm scope before
  deleting anything; the user chose what got dropped (02, 10, `_throwaway`, `_legacy`).
- Wants figures in plain terms: "which pairs conflict most/least", point clouds of
  specific pairs, per-layer detail. Pair numbering is 0-indexed val32 items.
