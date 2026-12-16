# Session Handoff — OS-SCL Research & Wave 1 Breakthroughs

> **Last updated:** 2026-12-16 · **Remote:** `git@github.com:algasami/OS-SCL.git` (`main`, all 34 branches synced)
> **Purpose:** Complete context, findings, cloud/backup status, recovery runbook, and prioritized next steps to resume seamlessly after a server reset or on a new machine.

---

## 1. Cloud Backup Status (Before Server Reset)

### Permanently Backed Up on GitHub (`origin`: `git@github.com:algasami/OS-SCL.git`)
- **All source code, study drivers, configs, committed `scores/` CSVs/JSONs, distilled `curve.csv` logs, visually verified `plots/*.png`, agent instructions (`AGENTS.md`, `CLAUDE.md`, `.agents/skills/`), `RESULTS.md`, `phase3/README.md`, and this `HANDOFF.md`.**
- All **34 local branches** match `origin` identically; zero tracked files exist under `results/` or `check_points/`.

### NOT on GitHub (Gitignored Large Binaries on Local Disk)
> **Important:** No third-party cloud object-storage CLI (`rclone`, `hf`, `gh`, `aws`, `gsutil`) or API token is configured on `smartlab1`, and GitHub enforces a 100 MB per-file git limit (no `git-lfs`). Only GitHub SSH (`origin`) is authenticated from this host.

| Asset | Local Size | Replaceable? | Pre-Staged Tarball (SHA-256 verified in `check_points/backup_bundles/SHA256SUMS.txt`) |
|---|---:|---|---|
| **12 fresh from-scratch headline checkpoints** (`8 × fc_nogain_s2060–67` + `4 × fc_spec_s2060–63`, ~150 GPU-h) | **82 MB** (tar.gz) | Retrainable, expensive | `check_points/backup_bundles/fresh12_from_scratch_ckpts.tar.gz` (`sha256: d36af254…82cee9`) |
| **3 headline BEATs checkpoints** (`BEATsASD_bt_arc_s2040–42`, ~60 GPU-h) | **1.1 GB** (tar) | Retrainable, expensive | `check_points/backup_bundles/beats_bt_arc_ckpts.tar` (`sha256: e53f6651…7cc7e`) |
| **3 gentler BEATs checkpoints** (`BEATsASD_bt_clean_s2040–42`, ~12 GPU-h) | **1.1 GB** (tar) | Retrainable | `check_points/backup_bundles/beats_bt_clean_ckpts.tar` (`sha256: c3fe8d49…76bc89`) |
| Extracted embeddings (`results/emb/`, `results/raw_mel.npz`) | ~35 GB | Easily re-extracted (~1 h on 3 GPUs from checkpoints) | Do not need off-server backup if checkpoints are saved |
| `data/dataset`, `data/eval_dataset`, `data/cache`, `data/pretrained/hf/BEATs_iter3.pt` | ~95 GB | Publicly re-downloadable (`datadownload.sh`, `cache_data.py`, `ablation/beats/run.sh fetch`) | Do not need backup |

**Pull the 2.2 GB of irreplaceable weights off `smartlab1` from your local machine (if `/home` will be wiped):**
```bash
# Minimal critical pull (only 82 MB — all 12 fresh from-scratch headline nets):
scp f74134118@<server>:/home/f74134118/OS-SCL/check_points/backup_bundles/fresh12_from_scratch_ckpts.tar.gz .

# Full headline weights pull (~2.2 GB — all 12 from-scratch + 6 BEATs nets + SHA256SUMS.txt):
rsync -avP f74134118@<server>:/home/f74134118/OS-SCL/check_points/backup_bundles/ ./os-scl-ckpts-backup/
```
*(If the hard reset only reboots the server without wiping `/home` on `/dev/sdb1`, all checkpoints and sibling worktrees `/home/f74134118/OS-SCL-*` remain intact.)*

---

## 2. Where the Research Stands (Through Wave 1)

Benchmark: **DCASE 2020 Task 2** (unsupervised ASD, normal audio only).
Metric: **Amean = (AUC + pAUC) / 2** averaged over 6 machine types (`fan`, `pump`, `slider`, `ToyCar`, `ToyConveyor`, `valve`).
- **Pooled** = `eval.py` convention (pools IDs within a machine type).
- **Per-ID** = official DCASE / published paper convention (compare to literature on **per-ID** only).

### Headline Progression Table

| Track & System | External Pretraining | Members | Dev Amean (pooled / per-ID) | Eval Amean (pooled / per-ID) | Compute (GFLOPs/clip) | Status / Source |
|---|---|---:|---:|---:|---:|---|
| OS-SCL paper (published) | no | 1 | 92.97 / — | 93.22 / — | 4.50 | `synthesis/final/PUBLISHED.md` |
| Phase-2 single `C1ᵀ` (8 fresh seeds) | no | 1 | 94.11 / 94.23 | 94.37 / 94.39 | 13.51 | `synthesis/ensemble-g8` (fresh) |
| **Wave-1 single `COMB_single`** (`log-CE` + `Ratio-LDN k=5`) | no | 1 | **95.41 / 95.47** | **95.25 / 95.26** | 13.51 | `phase3/backend-v2` (**D1 PASS**, post hoc) |
| Phase-2 ensemble `GS12f` (8 `nogain` + 4 `spec`) | no | 12 | 95.01 / 95.15 | 95.03 / 94.80 | 54.73 | `synthesis/ensemble-g8` (fresh) |
| **Wave-1 ensemble `COMB_ens`** (`GS12f` + `log-CE` + `Ratio-LDN` + `C1ᵀ` + `RAW_mel_maha w=2`) | no | 12 | **96.33 / 96.38** | **95.95 / 95.86** | 164.19 | `phase3/backend-v2` (**D2 PASS**, post hoc) |
| Phase-2 `X1f` (`GS12f` + 3 `bt_arc zK'`) | **yes** (BEATs) | 15 | 95.19 / 95.35 | 95.51 / 95.35 | 351.72 | `synthesis/ensemble-g8` |
| `X1f-lite` (`GS12f` + 1 `bt_arc` × 4.5) | **yes** (BEATs) | 13 | 95.20 / 95.32 | 95.44 / 95.25 | 153.73 | `phase3/beats-count` (post hoc) |
| **Wave-1 single BEATs `B6_adabeam_k5`** (`bt_arc Lmulti`, 3-seed mean) | **yes** (BEATs) | 1 | **94.67 / 94.71** | **95.86 / 96.01** | **99.00** (28% `X1f`) | `phase3/beats-adabeam` (**D1 PASS**, post hoc) |
| **Wave-1 `E1_arc_adabeam`** (`GS12f` + 3 `bt_arc Lmulti B6`) | **yes** (BEATs) | 15 | **95.47 / 95.63** | **95.72 / 95.50** | 351.72 | `phase3/beats-adabeam` (**D2 PASS**, post hoc) |
| *Wave-1 descriptive `X1f_v2`* (`COMB_ens` + 3 `bt_arc zK'`) | **yes** (BEATs) | 15 | *96.30 / 96.39* | *96.16 / 96.12* | 461.19 | `phase3/backend-v2` (D3 descriptive, post hoc) |
| *Published reference: PerMix-BEATs* | yes | 1 | — / 94.49 | — / 95.58 | ~99 | `PUBLISHED.md` (3 seeds) |
| *Published reference: AdaBEAM (TASLP)* | yes | 1 | — / 95.6 ± 0.1 | — / 96.2 ± 0.2 | ~99 | `PUBLISHED.md` (5 trials) |

### Key Mechanistic Findings from This Session

1. **Error concentration (where remaining headroom lives):**
   - **9 of 15 non-ToyConveyor eval IDs** and **12 of 20 non-ToyConveyor dev IDs** are already **≥ 99.89%–100.00%** (zero headroom).
   - **ToyConveyor** carries **~58%** of remaining error (`X1f` dev `83.26` / eval `84.43`; dev `id_02` alone is 27% of all dev error; eval `id_05`/`id_06` carry ~90% of eval TC error).
   - Excluding ToyConveyor, **89% of eval error** sits in 3 IDs (`ToyCar id_05`, `pump id_03`, `valve id_05`) and **94% of dev error** in 5 IDs (`fan id_04`, `ToyCar id_01`, `pump id_02`, `pump id_00`, `slider id_02`).

2. **Wave 1 — `phase3/backend-v2` (From-Scratch Zero-Retraining Breakthrough, `07904cf`, `0bdec68`, `6bdfd75`):**
   - **Ratio Local-Density Normalization (`GEO2_ldn_ratio`, `k=5`)** drove the largest single-axis gain (`+0.86` single / `+0.59` ensemble on eval) and **improved all 6 machines monotonically**, including `valve` (`+0.58` single / `+0.23` ensemble) and `ToyConveyor` (`+2.64` single / `+2.26` ensemble).
   - **`log(R0 + 1e-6)` (`CAL1_logce`) + `Ratio-LDN`** unlocked a synergy (`+0.32` dev): compressing CE's explosive right tail prevents `zR0'` from drowning out the cleaner LDN kNN scores.
   - **`COMB_single`** (`95.25 / 95.26` eval, `+0.88 [+0.69, +1.08]`, **8/8 seeds positive**): 6/8 individual single 1.38M-param nets now beat 12-net `GS12f` (`95.03`).
   - **`COMB_ens`** (`95.95 / 95.86` eval, `+0.93 [+0.70, +1.16]` pooled / `+1.06` per-ID): lifts eval `ToyConveyor` by **`+4.36 [+3.56, +5.14]`** (`84.16 → 88.51`) and surpasses published PerMix fine-tuned BEATs (`95.58`) with zero external pretraining.
   - **Zero-NN ToyConveyor proof (`RAW_mel_maha`):** Plain 128-d log-Mel temporal mean + OAS Mahalanobis (no neural network) scored **`84.86` pooled / `85.01` per-ID** on eval `ToyConveyor`, beating 12-net `GS12f` (`84.16`).
   - **Caveat:** `COMB_ens` loses `−1.67 [−2.54, −0.83]` pooled (`−0.66` per-ID) on eval `valve` due to `ENS2_c1t` (`−0.95`), `CAL1_logce` (`−0.70`), and `RAW_mel_maha` (`−0.18`). Pure `Ratio-LDN` alone has zero valve regression.
   - Pure Axis A calibrations (`CAL2_robust`, `CAL3_probit`), `k=5` without LDN (`GEO1`), and pooled ZCA Mahalanobis (`GEO5a`) did not beat baseline overall.

3. **Wave 1 — `phase3/beats-adabeam` (BEATs Gap Solved, `34c7a57`, `61c8164`, `010ca15`):**
   - **Why `beats-band` only gained `+0.42` dev is now completely solved:** On `bt_arc L12`, LDN alone adds `+0.81`, standalone sub-band BEAM adds `+2.20`, DMM + `k=5` adds `+0.34`, and multi-layer `Lmulti` (`L6,8,10,12`) adds `+0.26` — while adding `zK'` back (`B9`) **hurt by `−0.99` dev**. `beats-band`'s forced 50% mix with over-trained `zK'` + missing LDN/k=5 erased ~90% of AdaBEAM's gain.
   - **Single BEATs `bt_arc Lmulti B6_adabeam_k5`** (1 net, 99 GFLOPs = 28% `X1f` FLOPs): jumped **`+3.60 [+3.17, +4.02]` eval** (`+3.40` per-ID) to **`95.86` pooled / `96.01` per-ID** (`3/3` seeds > 95.8 pooled & > 95.9 per-ID; **6/6 machines up**, **`ToyConveyor +11.95`** to `86.19`, `fan +3.43`, `valve +2.91`, `pump +2.00`, `ToyCar +1.05`, `slider +0.26`). Beats 15-net `X1f`, beats PerMix-BEATs (`95.58`), and lands within **0.19 pts (1 SD)** of AdaBEAM (`96.2 ± 0.2`).
   - **`bt_clean L12 B6_adabeam_k5`** also jumped `+3.96` eval to **`95.75` pooled / `95.71` per-ID**.
   - **Fresh zero-shot frozen `BEATs_iter3` (`L12 B6_adabeam_k5`, 0 training steps, never previously evaluated on eval):** **`87.03` dev / `89.18` eval pooled** (**`87.28 / 90.21` per-ID**, `+14.92` eval over `B0_global`), hitting **`82.07` eval `ToyConveyor`** with zero training! `E3_frozen_adabeam` (1 frozen net, 44% FLOPs) added `+0.27` eval over `GS12f` (`95.30`).
   - **Ensemble `E1_arc_adabeam`** (`GS12f + 1.5·Σ B6_adabeam_k5`) passed D2 (`95.72` pooled / `95.50` per-ID, `+0.20 [+0.11, +0.29]` over `X1f`), but was diluted by keeping `X1f`'s fixed 73%-weight on old `GS12f` (`95.03`).

4. **Four Verified Code Bugs Found in From-Scratch Training Pipeline (Not Yet Fixed — Saved for Wave 2):**
   - `losses.py:182-188`: `WeightEMA.step()` applies `wd` to all float32 state tensors, shrinking **BatchNorm `running_mean` & `running_var` to `0.72×`** over 300 epochs (and `alpha=0.9999` with no warmup keeps `ema_net` at `0%` valid acc through epoch 106).
   - `trainer.py:290-291`: `wave_aug` Gaussian noise `std ~ U[0.001, 0.005]` is **not scaled by clip RMS** (7× RMS difference across machines: hammers quiet MIMII at 7–21 dB SNR vs loud ToyConveyor at 13–38 dB).
   - `utils.py:34-49`: `lam = max(lam, 1 - lam)` is commented out (corrupting SupCon positives and ArcFace margin on 50% of batches), and `mixup_data` linearly mixes Log-Mel **in dB space** while mixing waveforms linearly.
   - `ablation/aug-ops`: `--wave_aug_ops noise,shift` (`±3–8%` circular shift) causes a shared **`−7.3` AUC drop on eval `ToyCar id_05`** across all 12 members of `GS12f` (whereas `FAST42`, mixing unshifted models, reached `95.35` eval purely from scratch).

---

## 3. Prioritized Next Steps (When Resuming)

### Wave 1.5 — Immediate Zero-Training Fusion (`phase3/wave15-fusion`, CPU-only, < 1 hour)
- **What:** Combine our **two** Wave-1 winners that have never been fused together:
  - From-scratch **`COMB_ens`** (`95.95 / 95.86` eval) — AND test the valve-safe variant **`GS12f_GEO2_ldn_ratio`** (`95.61 / 95.38`, zero valve regression) —
  - With external **`bt_arc Lmulti B6_adabeam_k5`** (`95.86 / 96.01` eval, both 3-net and 1-net lite!), **re-weighted properly** (since 1 BEATs AdaBEAM net now matches the entire 12-net from-scratch ensemble, `X1f`'s old 73:27 weight ratio heavily underweights BEATs!).
- **Why #1 next move:** Both sides already sit at `~95.9–96.0` eval with low score correlation (`r ≈ 0.75`), making this a high-probability shot at **`96.5+` eval** (surpassing AdaBEAM `96.2 ± 0.2`) in < 1 hour on CPU.
- **Note:** Post hoc on existing checkpoints; keep strict Phase-3 dev-only selection → commit gate → eval-once protocol.

### Wave 2 — Breaking the From-Scratch Ceiling + Clean Fresh-Seed Confirmation (GPU training)
1. **Clean Fresh-Seed Confirmation of Wave 1 Rules (`COMB_single` / `COMB_ens`):** Train a small fresh set (e.g., 4 new `ao_nogain` seeds) under frozen `COMB_single` / `GEO2_ldn_ratio` rules to convert the post-hoc Wave 1 gain into a clean non-post-hoc claim.
2. **Fix the 4 Training Bugs + Objective Upgrade (`phase3/mfn-v2`):**
   - Fix `WeightEMA` BN decay + warmup; switch to SNR-relative Gaussian noise; replace destructive `±3–8%` circular shift with SpecAugment/small jitter; fold `mixup` `lam` + linear-power Mel mixing + within-machine-type hard-negative mixing.
   - Activate `ArcMarginProduct(sub=16)` (already implemented in `losses.py:51-53`, never called!) and remove `BasicHead`'s `128→64→128` bottleneck.
3. **Replace Wasted 60%-Compute `TFgram` + Fix `SpecNet` (`phase3/frontend-v2`):**
   - Drop redundant `TFgram` (`f4` is 2.1× faster and previously beat `f1` by `+2.7–4.2` eval ToyConveyor) and replace it with short-window Log-Mel (`25ms/10ms`) or PCEN + per-branch normalization before `conv1` (fixing the 36× std mismatch). Fix `SpecNet` with `log(|rfft| + ε)` + un-choked head.
4. **True From-Scratch Diversity (`corr < 0.85`):** Add genuinely orthogonal families (fine-time ECAPA-TDNN/ConvNeXt-Audio, Wilkinghoff-style FDY-CNN, or a Non-ID ToyConveyor Outlier-Exposure / Masked Spectrogram Autoencoder expert).

### Wave 3 — External-Pretraining SOTA & Second SSL Foundation Model (GPU training)
1. **Fix BEATs Fine-Tuning + Fresh BEATs Seeds (`phase3/beats-lora-permix`):**
   - `bt_clean` under-trained the backbone 50× (`0.01` vs `0.50` integrated LR budget). Test **LoRA (rank 8–16) + LLRD + Head BN + EMA** or **PerMix loss on BEATs** at proper LR budget (`0.1–0.5`), scored with `B6_adabeam_k5` on **fresh seeds** (making both single-BEATs and `X1f-lite` clean non-post-hoc claims!).
2. **Second Audio SSL Backbone (`EAT` or `Dasheng`):** MAE-pretrained directly on continuous spectrograms (no BEATs acoustic-tokenizer quantization loss). Run **frozen EAT/Dasheng + `B6_adabeam_k5`** first (~30 min on 1 GPU) before any fine-tuning.

---

## 4. Recovery & Resume Runbook

### Scenario A: Hard Reboot Only (`/home` Survived)
```bash
cd /home/f74134118/OS-SCL
git status -sb                          # should show main...origin/main (only untracked results/)
nvidia-smi                              # verify all 3 GPUs healthy
ls -lh phase3/backend-v2/results/raw_mel.npz phase3/beats-adabeam/results/emb/*/DONE
```
Everything is immediately ready for **Wave 1.5** (`phase3/wave15-fusion`) — all extracted `GS12f` dumps (`/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb`), `raw_mel.npz`, and multi-layer BEATs dumps (`phase3/beats-adabeam/results/emb/`) are already on disk!

### Scenario B: Full Disk Wipe or New Machine Migration
```bash
# 1. Clone repo
git clone git@github.com:algasami/OS-SCL.git && cd OS-SCL

# 2. Recreate conda environment
# On smartlab1 (CentOS 7 / glibc 2.17):
conda env create -f environment-cu124.yml && conda activate os-scl-cu124
# On modern CUDA 12.8 host (torch/torchaudio pinned to 2.8.0+cu128, < 2.9!):
conda env create -f environment.yml && conda activate os-scl

# 3. Re-download DCASE 2020 data & build verified cache (~37 GB)
bash datadownload.sh
cp Preparation/{*.csv,split.py} data/eval_dataset/ && (cd data/eval_dataset && python split.py)
python cache_data.py --verify

# 4. Re-download & SHA-256 verify pretrained BEATs_iter3.pt
bash ablation/beats/run.sh fetch

# 5. Restore backed-up checkpoints (if pulled before wipe)
tar -xzf fresh12_from_scratch_ckpts.tar.gz -C check_points/
tar -xf beats_bt_arc_ckpts.tar -C check_points/
tar -xf beats_bt_clean_ckpts.tar -C check_points/
# Note: update hardcoded sibling worktree paths (OS-SCL-syn-fresh, OS-SCL-beats) in run.sh / score.py
# to point to check_points/ when running on a fresh single checkout, then re-extract dumps:
#   - From-scratch dumps: synthesis/ensemble-g8/run.sh extract
#   - Multi-layer BEATs dumps: phase3/beats-adabeam/run.sh extract
#   - Raw mel features: phase3/backend-v2/run.sh raw

# 6. If checkpoints were NOT backed up, retrain the core models:
#   - 8 fresh ao_nogain (seeds 2060-2067): see synthesis/ensemble-g8/run.sh
#   - 4 fresh sb_spec (seeds 2060-2063): see synthesis/fresh-confirm/run.sh
#   - 3 BEATs bt_arc (seeds 2040-2042): see ablation/beats/run.sh
```

### Hardware & Protocol Reminders (`AGENTS.md` + `.agents/skills/run-study/SKILL.md`)
- **`smartlab1` faulty non-ECC host RAM:** Always use ECC-GPU float64 row checksums for large extractions (`phase3/beats-adabeam/extract.py`), `save_verified` for `.npz`, and 2-of-3 byte-identical replicated scoring (`rep_score` caught real RAM bit-flips in both `backend-v2` Stage A and Stage B!).
- **GPU PCIe order:** `0 2 1` (GPU 0 x16 fastest, GPU 2 x4, GPU 1 x1 slowest); 1 job per GPU; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- **Plotting:** Use `base` conda Python (`/home/f74134118/anaconda3/bin/python`) and follow `.agents/skills/plot-study/SKILL.md`.
- **Commits:** Single subject line ≤ 120 chars, no body/trailers, NEVER commit anything under `results/` or `check_points/`.
- **Phase 3 protocol:** Pre-register `README.md` → commit Stage 0 → run Stage A dev only → commit `selection.json` + `dev_*.csv` → run Stage B eval once → generate & visually verify plots → update `RESULTS.md` & `phase3/README.md`.

---

## 5. Copy-Pasteable Prompt to Resume in a New Session

```text
Read HANDOFF.md, RESULTS.md, phase3/README.md, and AGENTS.md to restore full context.
Verify whether local checkpoints and dumps survived the server reset (Scenario A vs Scenario B in HANDOFF.md).
Once verified, let's plan and execute the next phase (starting with Wave 1.5 fusing our two Wave-1 winners — backend-v2 COMB_ens/Ratio-LDN and beats-adabeam B6_adabeam_k5 — or moving to Wave 2 fresh-seed training) with you acting as orchestrator.
```
