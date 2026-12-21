# phase3/wave15-fresh — Clean Non-Post-Hoc Fresh-Seed Confirmation of Wave 1 & Wave 1.5

> **Status: PRE-REGISTERED (Stage 0 — before training).**
>
> **Clean non-post-hoc replication (Phase-3 Rule 2):** Every scoring rule and fusion weight in this study is **100% frozen from Wave 1 and Wave 1.5 before a single weight is trained**. All **9 networks** (`4 × fc_nogain`, `2 × fc_spec`, `3 × bt_arc`, brand-new seeds `2070+`) have never existed or been evaluated on dev or eval. Eval is scored **once** after all 9 checkpoints finish training and verified extraction.
>
> **Track separation:** From-scratch claims (`C1`, `C3`: `COMB_single`, `FS_LDN6`, `COMB_ens6`) use **zero external pretraining** and stay strictly on the from-scratch track. External-pretraining claims (`C2`, `C4`, `C5`: `B6_adabeam_k5`, `W15_full6`, `W15_lite6`, `VS_full6`, `VS_lite6`, `W15_2net`) use `BEATs_iter3` and stay strictly on the external-pretraining track.

---

## Research Question

Wave 1 (`phase3/backend-v2`, `phase3/beats-adabeam`) and Wave 1.5 (`phase3/wave15-fusion`) produced large zero-retraining gains on existing Phase-1/2 checkpoints:
- From-scratch single net `COMB_single`: `94.37 → 95.25` eval pooled (`+0.88`, `95.26` per-ID).
- From-scratch 12-net ensemble `COMB_ens`: `95.03 → 95.95` eval pooled (`+0.93`, `95.86` per-ID); valve-safe `FS_LDN`: `95.61 / 95.38`.
- Single BEATs `B6_adabeam_k5`: `92.26 → 95.86` eval pooled (`+3.60`, `96.01` per-ID).
- Wave 1.5 fusion `W15_full` / `W15_lite` (`α = 0.35`): `96.78 / 96.80` eval pooled (`96.77 / 96.78` per-ID); valve-safe `VS_full` / `VS_lite` (`α = 0.65`): `96.87 / 96.87` (`96.76 / 96.74` per-ID); 2-net `W15_2net`: `96.41 / 96.44`.

Because all of those scores were computed on existing checkpoints whose eval scores had already been seen under earlier rules, **every Wave-1 and Wave-1.5 headline is currently post hoc**.

**Question:** Do the exact frozen Wave-1 and Wave-1.5 scoring and fusion rules replicate cleanly on **9 brand-new seeds (`2070+`)** — 6 from-scratch networks (`4 × nogain` + `2 × spec`, exact 2:1 ratio of `GS12f`) + 3 BEATs networks (`bt_arc`) — trained from scratch with zero hyperparameter tuning and scored on eval **once**?

---

## Experimental Design (100% Frozen Before Training)

### Brand-New Models (Zero Seed Overlap with `2024–2067`)

| group | run names | count | recipe (byte-for-byte identical to Phase 1/2) | GPU queue |
|---|---|---:|---|---|
| Fresh BEATs (`B`) | `BEATsASD_w15f_bt_arc_s{2070,2071,2072}` | 3 | `ablation/beats/run.sh`: `BEATs_iter3.pt` (SHA-256 verified), `10,000` steps, `warmup 960`, `lr 1e-4`, `wd 0.01`, `16×16` accum, `m 0.4`, `arc_s 30`, SpecAug `40/80`, `bf16`, `sdpa 1`, `nw 6`, `valid_every 250`, `state_every 500` | GPUs `0, 2, 1` (1 each, first wave) |
| Fresh `spec` (`S`) | `SCLTFSTgramMFN_w15f_spec_s{2070,2071}` | 2 | `synthesis/fresh-confirm/run_one.sh spec`: `300` ep, `m 0.4`, `fussion 1`, `ht basic`, `nw 8`, `amp fp16`, `cudnn_bench 1`, `lean 1`, `--wave_aug 1 --wave_aug_ops noise,shift --spec_branch 1` | GPUs `0, 2` (second wave) |
| Fresh `nogain` (`G`) | `SCLTFSTgramMFN_w15f_nogain_s{2070,2071,2072,2073}` | 4 | `synthesis/fresh-confirm/run_one.sh nogain`: identical to `spec` without `--spec_branch 1` | GPUs `0, 2, 1, 1` (second & third waves) |

- **Estimated total wall-clock on 3× RTX A4000 (`0, 2, 1`):** GPU 0 ~41 h, GPU 2 ~42 h, GPU 1 ~49 h (~2 days unattended, fully resumable with `done` sentinels and `--crash_resume`).
- **Extraction integrity (`smartlab1` faulty non-ECC RAM):**
  - 6 FS models: `synthesis/fresh-confirm/extract.py` (3-shift TTA `[0.0, 0.01, -0.01]`, `ce`, `pre`, `gmean`, `save_verified` fsync + page-cache eviction + CRC check).
  - 3 BEATs models: `phase3/beats-adabeam/extract.py` (`L6, L8, L10, L12` + `ce`, `pre`, ECC-GPU float64 row checksums + up to 4 recompute rounds).
  - Raw Mel: existing verified `phase3/backend-v2/results/raw_mel.npz` (zero learned parameters, network-free).
- **Scoring integrity:** `score.py` runs via 2-of-3 byte-identical replication (`run.sh score`) and refuses to run unless all 9 `DONE`/extraction artifacts exist and `README.md` is cleanly committed in `HEAD`.

### Exact Frozen Scoring & Fusion Rules (Zero Tuning / Zero Selection)

All rules use exact definitions from `phase3/backend-v2` and `phase3/beats-adabeam` (plus exact zero-leakage LOO sensitivity logged beside them):

1. **From-Scratch Track (6 fresh nets: `4 G + 2 S`, zero external pretraining):**
   - `C1T_fresh`: mean over 4 fresh `G` seeds of `zR0'ᵀ + zK'ᵀ + zGmean` (`CAL0`, `GEO0_1nn`).
   - `COMB_single_fresh`: mean over 4 fresh `G` seeds of `CAL1_logce(R0ᵀ) + GEO2_ldn_ratio(Kᵀ) + GEO2_ldn_ratio(Gmean)` (`n_terms = 3.0`).
   - `GS6_fresh`: `Σ_{6 nets} (zR0' + zK')` (shift-0, `CAL0`, `GEO0_1nn`; `n_terms = 12.0`).
   - `FS_LDN6_fresh`: `Σ_{6 nets} (zR0' + GEO2_ldn_ratio(K))` (shift-0, `CAL0`; `n_terms = 12.0`).
   - `COMB_ens6_fresh`: `Σ_{6 nets} (CAL1_logce(R0ᵀ) + GEO2_ldn_ratio(Kᵀ) + GEO2_ldn_ratio(Gmean)) + 1.0 · RAW_mel_maha` (`n_terms = 19.0`; note `raw_w = 1.0` preserves the exact `2 / 36 = 1 / 18 = 5.56%` raw-to-neural weight ratio of 12-net `COMB_ens`).
2. **External-Pretraining Track (3 fresh BEATs nets + 6 fresh FS nets):**
   - `B_zKp_fresh`: mean over 3 fresh `bt_arc` seeds of `zK'` (1-NN cosine on `pre`).
   - `B6_arc_1net_fresh`: mean over 3 fresh `bt_arc` seeds of `Lmulti B6_adabeam_k5` (`L6,8,10,12`, sub-band DMM + exact LOO Ratio-LDN `k=5`).
   - `B3_arc_fresh`: `mean_{s ∈ {2070,2071,2072}} B6_adabeam_k5[s]` (3-net BEATs ensemble).
   - `B1_arc_fresh`: `B6_adabeam_k5[s2070]` (fixed first fresh seed, plus 3-seed mean over `{2070, 2071, 2072}`).
   - `X1f6_fresh`: legacy `α = 4.5 / 28.5 = 0.1579` fusion `(1 − α)·(GS6_fresh / 12.0) + α·B3_zKp_fresh` (exact Phase-2 baseline at matched 6+3 scale).
   - `W15_full6_fresh`: `0.65 · (COMB_ens6_fresh / 19.0) + 0.35 · B3_arc_fresh` (exact frozen `D1` rule, `α = 0.35`).
   - `W15_lite6_fresh`: `0.65 · (COMB_ens6_fresh / 19.0) + 0.35 · B1_arc_fresh` (exact frozen `D2` rule, `α = 0.35`; fixed `s2070` + 3-seed mean).
   - `VS_full6_fresh`: `0.35 · (FS_LDN6_fresh / 12.0) + 0.65 · B3_arc_fresh` (exact frozen valve-safe rule, `α = 0.65`).
   - `VS_lite6_fresh`: `0.35 · (FS_LDN6_fresh / 12.0) + 0.65 · B1_arc_fresh` (exact frozen valve-safe lite rule, `α = 0.65`; fixed `s2070` + 3-seed mean).
   - `W15_2net_fresh`: mean over all `4 × 3 = 12` completely fresh `(COMB_single, B1_arc)` pairs of `0.65 · (COMB_single / 3.0) + 0.35 · B1_arc` (`α = 0.35`).
3. **Scale-Matched Semi-Fresh Cross-Check (descriptive only, clearly separated):**
   - Fuse **existing 12-net `FS_COMB` / `FS_LDN`** with the **3 fresh BEATs `B3_arc_fresh` / `B1_arc_fresh`** (exact `12 + 3` / `12 + 1` compute match to Wave 1.5, isolating BEATs freshness).

---

## Pre-Registered Clean Confirmation Decisions (`C1`–`C5`, Eval Scored ONCE)

All CIs use 2,000-draw stratified paired clip bootstrap (seed 0):

| ID | claim being cleanly confirmed | pass criterion (eval) |
|---|---|---|
| **`C1`** | Single from-scratch `COMB_single` (`backend-v2` D1) | `COMB_single_fresh − C1T_fresh` pooled 95% CI lower bound `> 0`, per-ID Δ `> 0`, and `≥ 3/4` fresh seeds positive. |
| **`C2`** | Single BEATs `B6_adabeam_k5` (`beats-adabeam` D1) | `B6_arc_1net_fresh − B_zKp_fresh` pooled Δ `≥ +2.0` with 95% CI lower bound `> 0`, per-ID Δ `> 0`, and `3/3` fresh seeds positive. |
| **`C3`** | From-scratch ensemble `COMB_ens` (`backend-v2` D2) | `COMB_ens6_fresh − GS6_fresh` pooled 95% CI lower bound `> 0` and per-ID Δ `> 0`. |
| **`C4`** | Wave-1.5 Full & Lite Fusion (`wave15-fusion` D1/D2) | `W15_full6_fresh` beats `X1f6_fresh`, `COMB_ens6_fresh`, AND `B6_arc_1net_fresh` (all 3 pooled 95% CIs `lo > 0` and per-ID Δ `> 0`); AND `W15_lite6_fresh` (both `s2070` and 3-seed mean) beats `X1f6_fresh` & `COMB_ens6_fresh` (CI `lo > 0`) and stays within `0.15` pooled of `W15_full6_fresh`. |
| **`C5`** | Valve-safe fusion & 2-net Pareto (`wave15-fusion` diag.) | `VS_full6_fresh` beats `X1f6_fresh` & `FS_LDN6_fresh` (CI `lo > 0`) with eval `valve ≥ GS6_fresh − 0.15`; AND `W15_2net_fresh` beats both `COMB_single_fresh` and `B6_arc_1net_fresh` on eval pooled & per-ID Amean. |

---

## Pre-Registered 80% Predictions (Before Training Starts)

| ID | quantity (all 100% fresh seeds `2070+`, eval) | 80% prediction |
|---|---|---|
| F1 | `COMB_single_fresh` pooled / per-ID (and Δ vs `C1T_fresh`) | `95.20 [94.85, 95.55]` / `95.20 [94.85, 95.55]` (Δ `+0.85 [+0.55, +1.15]`, 4/4 seeds positive) |
| F2 | `B6_arc_1net_fresh` pooled / per-ID (and Δ vs `B_zKp_fresh`) | `95.80 [95.45, 96.15]` / `95.95 [95.60, 96.30]` (Δ `+3.50 [+2.80, +4.20]`, 3/3 seeds positive) |
| F3 | `COMB_ens6_fresh` pooled / per-ID (and `FS_LDN6_fresh`) | `COMB_ens6`: `95.85 [95.50, 96.20]` / `95.75 [95.40, 96.10]`; `FS_LDN6`: `95.50 [95.15, 95.85]` |
| F4 | `W15_full6_fresh` (`α = 0.35`) pooled / per-ID | `96.68 [96.35, 97.00]` / `96.65 [96.30, 97.00]` (`~0.10` below 12-net `W15_full` due to 6 vs 12 FS nets; still `~+0.45` above AdaBEAM `96.2 ± 0.2`) |
| F5 | `W15_lite6_fresh` (3-seed mean) pooled / gap vs `W15_full6_fresh` | `96.62 [96.25, 96.95]` (gap `−0.06 [−0.14, +0.02]`) |
| F6 | `VS_full6_fresh` / `VS_lite6_fresh` (`α = 0.65`) pooled & eval `valve` | `VS_full6`: `96.75 [96.40, 97.05]`; `VS_lite6` 3-seed mean: `96.68 [96.30, 97.00]`; `valve ≥ 96.6` (zero regression vs `GS6_fresh`) |
| F7 | `W15_2net_fresh` (12 fresh pairs, `α = 0.35`) pooled / per-ID | `96.35 [96.00, 96.70]` / `96.38 [96.05, 96.72]` |
| F8 | Semi-fresh check (existing 12 FS + 3 fresh BEATs) `W15_full` / `VS_full` | `96.75 [96.45, 97.05]` / `96.82 [96.50, 97.10]` |
| F9 | Decisions `C1`–`C5` all PASS | 85% (all 5 pass cleanly) |

---

## Reproduce

```bash
bash phase3/wave15-fresh/run.sh train     # 9 fresh nets across GPUs 0, 2, 1 (~45-49 h, resumable)
bash phase3/wave15-fresh/run.sh records   # archive config.json, wall.csv, crashes.csv, curve.csv -> scores/
bash phase3/wave15-fresh/run.sh extract   # verified FS (TTA) + BEATs (multi-layer) dumps -> results/
bash phase3/wave15-fresh/run.sh score     # ONCE: frozen rules, 2-of-3 byte-identical -> scores/
/home/f74134118/anaconda3/bin/python phase3/wave15-fresh/make_plots.py
```

*(Results, Predictions Scored, and Figures will be populated once the 9 fresh networks complete training, extraction, and single-pass replicated scoring.)*
