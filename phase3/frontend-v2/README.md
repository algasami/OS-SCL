# phase3/frontend-v2 — Replacing Redundant 65%-FLOPs `TFgram` with Multi-Resolution STFT & `LogSpecNet`

> **Status: PRE-REGISTERED (Stage 0, before any training).**
>
> **Clean non-post-hoc study (Phase-3 Rule 2):** All three candidate front-ends (`F1_stgram`, `F2_multires`, `F3_logspec`) train **brand-new 300-epoch checkpoints** at seeds `2070, 2071, 2072` using our newly adopted `M1_slowema` recipe (`--ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1`), paired against our clean incumbent **`B1` = `M1_slowema`** (`SCLTFSTgramMFN_mfnv2b_m1s_s{2070,2071,2072}` from `phase3/mfn-v2b`). Selection happens strictly on **dev** (`Stage A`) under 100% frozen Wave-1/1.5 scoring rules; eval is scored **at most once** (`Stage B`) after committing `scores/selection.json` and `scores/dev_*.csv`.
>
> **Track separation:** Primary selection and adoption decisions (`D1_acc`, `D1_eff`, `D2_mix6`) belong strictly to the **from-scratch track** (zero external pretraining). Downstream fusion checks (`D3`, pairing with `w15f_bt_arc_s2070–72`) are labeled **WITH EXTERNAL PRETRAINING (descriptive)** and never enter from-scratch tables or decisions.

---

## Research Question

CUDA FLOP profiling (`torch.utils.flop_counter`) revealed a striking bottleneck in our adopted from-scratch champion **`B1` (`M1_slowema`, `fussion=1`)**:
- `TFgram` alone consumes **`2.932` out of `4.503` GFLOPs = 65.1% of forward compute** (and ~55% of training wall time), despite Phase 1 (`ablation/gram-branch-redundancy`) proving that `TFgram` has **`0.81` frame-level CKA** with Log-Mel (`R² = 0.63`) and acts as a redundant rectified peak-energy envelope detector.
- Dropping `TFgram` (`fussion=4`) cuts compute by **2.87×** (`4.503 → 1.571` GFLOPs) and leaves room for genuinely **orthogonal** front-ends at **`0.35×–0.39×` of `B1`'s FLOPs**:
  1. **`F1_stgram` (`--fussion 4`):** Pure `Log-Mel(2048) + Tgram` (`1.571` GFLOPs = `0.349× B1`, `1.178 M` params). Never tested under `ao_nogain + M1_slowema + COMB_single` — establishes the exact cost of dropping `TFgram`.
  2. **`F2_multires` (`--fussion 8`):** Replace `TFgram` with a **short-window 32 ms Log-Mel branch** (`win_length=512, n_fft=1024, hop_length=512, n_mels=128`, verified 0 empty mel filters, exact `(128, 313)` shape) alongside 128 ms `Log-Mel(2048)` + `Tgram` (`1.624` GFLOPs = `0.361× B1`, `1.179 M` params). Captures sharp mechanical transients (`valve`, `slider`, impulsive bearing impacts in `ToyCar`/`ToyConveyor`) that a 128 ms STFT smears.
  3. **`F3_logspec` (`--fussion 4 --spec_branch 1 --spec_log 1 --ht wide`):** Replace `TFgram` with Wilkinghoff's whole-clip **0.1 Hz `|FFT|` branch (`SpecNet`)** upgraded with **`log1p(|FFT|)` compression** (fixing raw `|FFT|`'s 5-decade dynamic range where loud fundamentals drown weak tonal harmonics) and an **un-bottlenecked full-rank BNNeck `WideHead(256)`** (fixing `BasicHead(256)`'s `256 → 64` ReLU choke) (`1.743` GFLOPs = `0.387× B1`, `2.768 M` params).

**Questions:**
1. **Single-net accuracy or 2.6–2.9× speedup (`D1_acc`, `D1_eff`):** Can `F1_stgram`, `F2_multires`, or `F3_logspec` beat `B1` (`M1_slowema`, `95.85` eval) — or match it within seed noise at **61–65% fewer FLOPs**?
2. **Cross-frontend ensemble diversity (`D2_mix6`):** Does pairing 3 `B1` nets with 3 diverse new-frontend nets (**`MIX6 = 3 B1 + 3 arm`**, only `~55–56` GFLOPs = `0.16× X1f`) beat pure 3-net `B1 COMB_ens3` (`96.44` eval) and push from-scratch performance even further past AdaBEAM (`96.2 ± 0.2`)?
3. **Downstream external fusion (`D3`, descriptive):** Does `MIX6_FS_LDN + BEATs` push past our `97.10 / 97.17` clean eval records?

---

## Arithmetic First (Paired Baseline `B1` = `M1_slowema`, Known from `phase3/mfn-v2b`)

Paired incumbent `B1` = `SCLTFSTgramMFN_mfnv2b_m1s_s{2070,2071,2072}` (`n = 3` clean seeds, exact same 95/5 splits; exact reproduction `< 5e-4` asserted in `score.py`):

| metric (`B1` = `M1_slowema`, seeds `2070–2072`) | dev pooled / per-ID | eval pooled / per-ID | GFLOPs / clip |
|---|---:|---:|---:|
| `C1ᵀ` | 94.7455 / 94.8401 | 94.7845 / 94.9243 | 13.51 (3× TTA) |
| **`COMB_single`** (primary single-net) | **96.0590 / 96.0787** | **95.8461 / 95.9170** | **13.51** |
| `FS_LDN3` (3-net, shift-0, valve-safe) | 95.8172 / 95.9318 | 96.0021 / 95.9006 | 13.51 |
| **`COMB_ens3`** (3-net from-scratch incumbent) | **96.5030 / 96.5227** | **96.4370 / 96.3694** | **40.53** |
| *`EXT_W15_2net` / `EXT_VS_lite3` / `EXT_VS_full3`* *(external, desc.)* | *96.79 / 96.65 / 96.75* | *96.85 / 97.10 / 97.17* | *112.5 / 112.5 / 310.5* |

---

## Experimental Design (3 Factorized Arms × 3 Paired Seeds `2070, 2071, 2072`)

Base training recipe shared by all arms (`M1_slowema`: `300` epochs, `--m 0.4 --num_workers 8 --amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache --probe_every 5 --wave_aug 1 --wave_aug_ops noise,shift --ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1`, `state_every 10`):

| arm | run prefix | flags differing from `B1` | GFLOPs / pass (`× B1`) | params | hypothesis isolated |
|---|---|---|---:|---:|---|
| `B1` (incumbent) | `mfnv2b_m1s_s{2070..72}` | *(archived in `mfn-v2b`, 0 GPU-h)* | `4.503` (`1.00×`) | `1.378 M` | Adopted `M1_slowema` (`Mel + Tgram + TFgram`) |
| **`F1_stgram`** | `fev2_f1_s{2070..72}` | `--fussion 4` | **`1.571` (`0.349×`)** | **`1.178 M`** | Drop redundant `TFgram` (`Log-Mel + Tgram` only) |
| **`F2_multires`** | `fev2_f2_s{2070..72}` | `--fussion 8` | **`1.624` (`0.361×`)** | **`1.179 M`** | Replace `TFgram` with 32 ms `Log-Mel(win=512, n_fft=1024)` |
| **`F3_logspec`** | `fev2_f3_s{2070..72}` | `--fussion 4 --spec_branch 1 --spec_log 1 --ht wide` | **`1.743` (`0.387×`)** | `2.768 M` | Replace `TFgram` with `log1p(|FFT|)` `SpecNet` + BNNeck `WideHead(256)` |

- **Compute budget (strict 2-GPU fairness cap: GPUs `0` & `2` ONLY; GPU `1` ALWAYS left free):**
  - 9 runs = 5 runs on GPU `0` (`x16`) + 4 runs on GPU `2` (`x4`), `~4.5–6.0 h/run` (2–2.5× faster than `B1`!) → **`~22–26 h` total wall time**.
  - Extraction (`synthesis/fresh-confirm/extract.py`): 3-shift TTA `[0.0, 0.01, -0.01]` + `gmean` (`save_verified` fsync + page-cache eviction + CRC check) on GPUs `0` & `2` (~15 min).

---

## Frozen Scoring Rules, Stage A Selection & Stage B Decisions (`D1`–`D3`)

Every scoring rule is **100% frozen** from Wave 1 / Wave 1.5 (zero back-end retuning):
- **Single-net & 3-net pure ensembles:** `R0`, `C1ᵀ`, `C1ᵀ+LDN`, `COMB_single`, `FS_LDN3`, `COMB_ens3`.
- **Diverse 6-net from-scratch ensembles (`MIX6 = 3 B1 + 3 arm`):**
  - `MIX6_FS_LDN` = `B1.FS_LDN3 + arm.FS_LDN3` (`18.2–18.7` GFLOPs, shift-0, valve-safe).
  - `MIX6_COMB` = `Σ_3 B1(COMB_single) + Σ_3 arm(COMB_single) + 1.0 · RAW_mel_maha` (`54.7–56.2` GFLOPs, exact `1 / 18 = 5.56%` raw-to-neural ratio).
- **Downstream external-track diagnostic (`D3`, `WITH EXTERNAL PRETRAINING (descriptive)`):** `EXT_W15_2net`, `EXT_VS_lite3`, `EXT_VS_full3`, plus `EXT_VS_mix6_lite` (`0.35 · MIX6_FS_LDN / 12 + 0.65 · B1_arc`, `~117.5` GFLOPs = `0.33× X1f`) and `EXT_VS_mix6_full` (`+ B3_arc`, `~315.5` GFLOPs = `0.90× X1f`).

### Stage A (`dev` ONLY) — Selection & Unlock Rule
1. **Single-net pick (`best_single`):** maximize dev pooled `COMB_single` among `(F1_stgram, F2_multires, F3_logspec)` passing per-ID guard (`≥ best_perID − 0.05` or within `0.05` simplicity tie-break `F1 > F2 > F3`).
2. **Diverse-ensemble pick (`best_mix6`):** maximize dev pooled `MIX6_COMB` among `(F1_stgram, F2_multires, F3_logspec)` (`0.05` simplicity tie-break `F1 > F2 > F3`).
3. **Unlock Stage B (`eval` ONCE) iff ANY of:**
   - `unlock_acc`: `best_single − B1` dev `COMB_single ≥ +0.10` pooled & `≥ +0.05` per-ID; **OR**
   - `unlock_eff`: `best_single` (`≤ 0.40×` FLOPs of `B1`) has dev `COMB_single ≥ B1 − 0.05` on BOTH pooled & per-ID; **OR**
   - `unlock_mix6`: `best_mix6 MIX6_COMB − B1 COMB_ens3 ≥ +0.15` pooled & `≥ +0.10` per-ID on dev.
   - If none holds, **`stop = true`** and **do NOT score eval**.
4. **Commit gate:** Commit `scores/selection.json` and `scores/dev_*.csv` cleanly before `score.py eval`.

### Stage B (`eval` ONCE, 2-of-3 Byte-Identical, 2,000-Draw Paired Clip Bootstrap)

| ID | track | criterion to PASS / ADOPT |
|---|---|---|
| **`D1_acc`** | From-scratch single net (accuracy) | `best_single − B1` on eval `COMB_single`: 95% CI lower bound `> 0`, eval per-ID `Δ > 0`, and `3/3` seeds positive. |
| **`D1_eff`** | From-scratch single net (`≤ 0.40×` FLOPs parity) | `best_single` uses `≤ 0.40×` FLOPs of `B1`, eval `COMB_single` 95% CI lower bound `> −0.15`, and eval pooled & per-ID `Δ ≥ −0.05`. |
| **`D2_mix6`** | From-scratch diverse 6-net ensemble | `best_mix6 MIX6_COMB − B1 COMB_ens3` on eval: 95% CI lower bound `> 0` and eval per-ID `Δ > 0`. |
| *`D3`* | *WITH EXTERNAL PRETRAINING (descriptive)* | Report `best_single` (`EXT_W15_2net`, `EXT_VS_lite3`) and `best_mix6` (`EXT_VS_mix6_lite`, `EXT_VS_mix6_full`) vs `B1` with 95% bootstrap CIs. |

---

## Pre-Registered 80% Predictions (Before Any Training Starts)

| ID | quantity (3-seed mean `2070–2072`, `COMB_single` unless noted) | 80% prediction |
|---|---|---|
| P1 | `F1_stgram − B1` dev / eval pooled `COMB_single` Δ | dev `−0.05 [−0.25, +0.15]`; eval `−0.05 [−0.25, +0.15]` (dropping `TFgram` cuts 65% FLOPs at near-parity) |
| P2 | `F2_multires − B1` dev / eval pooled `COMB_single` Δ | dev `+0.08 [−0.12, +0.30]`; eval `+0.10 [−0.12, +0.35]` (32 ms `Mel512` helps `valve`/`slider`/`ToyCar` transients at 0.36× FLOPs) |
| P3 | `F3_logspec − B1` dev / eval pooled `COMB_single` Δ | dev `+0.05 [−0.20, +0.30]`; eval `+0.10 [−0.18, +0.40]` (`log1p(|FFT|)` + BNNeck shines on `pump`/`ToyConveyor`, strongest ensemble diversity) |
| P4 | Dev picks (`best_single` / `best_mix6`) | `best_single`: `F2` 45%, `F3` 35%, `F1` 20%; `best_mix6`: `F3` 60%, `F2` 30%, `F1` 10% |
| P5 | `best_mix6 MIX6_COMB − B1 COMB_ens3` dev / eval pooled Δ | dev `+0.25 [+0.08, +0.45]` (`~96.75`); eval **`+0.25 [+0.08, +0.45]`** (`~96.68`, ~56 GFLOPs, 0 pretraining!) |
| P6 | Downstream `D3` `EXT_VS_mix6_full` eval pooled (Δ vs `B1 VS_full3 97.17`) | **`97.25 [97.12, 97.40]`** (`+0.08 [−0.05, +0.23]`) |
| P7 | Decisions | Stage A unlocks: 90%; `D1_acc` PASS: 25%; `D1_eff` PASS: 70%; `D2_mix6` PASS: 80% |

---

## Reproduce

```bash
bash phase3/frontend-v2/run.sh smoke    # verify B1 baseline + meta alignment before training
bash phase3/frontend-v2/run.sh train    # 9 fresh nets across GPUs 0 & 2 ONLY (GPU 1 free; ~22-26 h, resumable)
bash phase3/frontend-v2/run.sh status   # live training progress & GPU status
bash phase3/frontend-v2/run.sh records  # archive config.json, wall.csv, probe.csv, curve.csv -> scores/
bash phase3/frontend-v2/run.sh extract  # verified 3-shift TTA + gmean dumps on GPUs 0 & 2 -> results/fs_emb/
bash phase3/frontend-v2/run.sh dev      # Stage A (dev ONLY; 2-of-3 byte-identical -> scores/)
# Commit scores/selection.json and scores/dev_*.csv cleanly before Stage B!
bash phase3/frontend-v2/run.sh eval     # Stage B (eval ONCE; 2-of-3 byte-identical -> scores/)
/home/f74134118/anaconda3/bin/python phase3/frontend-v2/make_plots.py
```

*(Results, Predictions Scored, and Figures will be populated after training, Stage A, and Stage B complete.)*
