---
name: run-study
description: >-
  Use this skill when designing, pre-registering, training, extracting features,
  scoring, or archiving any experiment or study in ablation/, synthesis/, or phase3/.
  Covers the Phase 2/3 pre-registration and dev-to-eval commit gate, GPU scheduling,
  smartlab1 RAM-integrity mitigations, noise floors, and score/curve archival.
---

# Running Studies in OS-SCL

Follow this runbook for every study under `phase3/` (or updates to `ablation/` and `synthesis/`).

## 1. Study Setup & Pre-Registration (Before Compute or Scoring)

1. Place new studies under `phase3/<study>/` with the standard layout (`README.md`, `run.sh`, `make_plots.py`, `plots/`, `scores/`, scratch `results/`).
2. Unless directed to work on `main`, branch `phase3/<study>` in a sibling worktree (check with the user before merging).
3. Commit `README.md` **before** running training or scoring:
   - State the research question, candidate arms/rules, exact tie-breakers, stop rules, and decision rules (`D0`, `D1`, ...).
   - Separate known arithmetic (**C**, derivable from committed `scores/`) from genuine numeric predictions (e.g., 80% intervals).
   - **Post-hoc disclosure:** every existing checkpoint's eval score (including fresh seeds `2060–2067`) has already been observed. Any study recombining existing checkpoints must state **post hoc** in its opening lines. Clean claims require newly trained networks pre-registered beforehand.
   - **External pretraining track:** any system containing BEATs stays on the external-pretraining track and never enters from-scratch tables.

## 2. Two-Stage Dev → Eval Protocol

Enforce dev-only selection in `score.py` and `run.sh` (see `phase3/beats-clean/` and `phase3/beats-band/` as references):

1. **Stage A (`dev`):** evaluate candidates on dev only, apply pre-registered tie-breakers, and write `scores/selection.json` + `scores/dev_*.csv` (recording the SHA-256 of the dev CSV).
2. **Stop rule check:** if dev fails the pre-registered threshold or diagnostic (`D0`), stop and **do not score eval**.
3. **Commit gate:** commit `scores/selection.json` and `scores/dev_*.csv` cleanly before Stage B. `score.py eval` must assert a clean git status on those files and verify the recorded SHA-256.
4. **Stage B (`eval`):**
   - Assert incumbent reproduction against committed baselines (e.g., `≤ 5e-4` Amean vs `synthesis/ensemble-g8/scores/ensembles.csv`).
   - Score eval **once**, computing paired clip-bootstrap 95% CIs (2,000 draws).

## 3. Metrics & Noise Floors

- **Amean** = `(AUC + pAUC) / 2` (pAUC at max FPR 0.1), averaged over the 6 machine types.
- `eval.py` pools machine IDs within each type; published papers report per-ID mean AUC. Compare against literature on per-ID numbers only (`RESULTS.md`).
- **Noise floors** (report paired seed deltas with bootstrap CIs; never read single-seed deltas below these):
  - Single-seed eval AUC: `~1.0` pt (`> 4` pts on `ToyConveyor`).
  - `mAUC` (minimum per-ID AUC per type): `< ~2.0` pts unresolvable.
  - Ensemble Amean: `< ~0.15` pts is seed noise.

## 4. Training, Extraction & Scoring on `smartlab1`

`smartlab1` has faulty non-ECC host RAM (ECC-clean GPUs) and asymmetric GPU PCIe links (`GPU 0` x16, `GPU 2` x4, `GPU 1` x1). Apply every relevant safeguard:

1. **GPU scheduling:**
   - Assign GPUs in `0 2 1` order, put the longest job on GPU 0, run **one job per GPU**, and set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
   - For `SCLTFSTgramMFN` runs, use the shared runner:
     ```bash
     ABL_ROOT=phase3 ablation/train_one.sh <study> <desc> <epochs> <train.py args...>
     ```
     It handles cross-study `/tmp/os-scl-*-locks/gpu<g>` locking, idle checks, `--state_every 10`, up to 3 `--crash_resume` retries, `done` sentinel, `wall.csv`, and `crashes.csv`.
   - For BEATs runs, follow the `train_one` retry loop in `phase3/beats-clean/run.sh` (`--state_every`, `--crash_resume`, `done` sentinel, `sha256sum` check on `BEATs_iter3.pt`).
2. **Cache & extraction integrity:**
   - Run `python cache_data.py --verify` after building `data/cache` (runtime reads are guarded by `dataloader.cached_item_ok`).
   - Save extracted `.npz` features using `ablation/pooled-knn/extract.py::save_verified` (`fsync` + `POSIX_FADV_DONTNEED` + CRC re-read). For large multi-GB dumps, compute float64 row checksums on the ECC GPU and verify/recompute after page-cache eviction (pattern in `phase3/beats-band/extract.py`).
3. **Replicated scoring (`rep_score` pattern):**
   - Run `score.py` in at least two independent processes into separate `results/<stage>_try{1,2}` directories and require `diff -rq` byte-identity before copying into `scores/`. On mismatch (RAM bit-flip), run `try3` and accept only an exact 2-of-3 match; abort if all 3 differ.
4. **FLOPs profiling:**
   - Run PyTorch `FlopCounterMode` on **CUDA** (CPU mode silently drops `sdpa=1` self-attention FLOPs on BEATs).

## 5. Archival, Curves & Verification

1. **Scores:** write `eval.py --csv <phase>/<study>/scores/<model_name>/eval_{dev,eval}.csv` directly (never rely on bare `--csv`, which writes to gitignored `check_points/`), and copy `config.json` into `scores/<model_name>/`.
2. **Cross-study lookups:** import `scores_dir` / `scores_csv` from `ablation/scores_path.py` (resolves across `ablation/`, `synthesis/`, and `phase3/`).
3. **Training curves:** distill before logs are cleaned:
   - For `SCLTFSTgramMFN_*` runs in `ablation/`: `python ablation/distill_curves.py <study>`.
   - For `SCLTFSTgramMFN_*` runs in `synthesis/` or `phase3/`: pass relative path (e.g., `python ablation/distill_curves.py ../phase3/<study>`).
   - For `BEATsASD_*` runs: extract `curve.csv` inline in `run.sh` (see `phase3/beats-clean/run.sh` `curves` target).
   - Sparse `EPOCH` rows are expected: `trainer.py` logs an `EPOCH` line only when validation loss improves.
4. **Durability check:** verify `git status` shows **zero** tracked or staged files under any `results/` or `check_points/` directory.
5. **Supersede by annotation:** if new results revise an earlier study, add a top note and inline tagged corrections (e.g., `**[n=4]**`) rather than overwriting historical numbers.
6. Update `RESULTS.md` and `phase3/README.md` if headline numbers or study statuses change, then invoke the `plot-study` skill to produce and inspect figures.
