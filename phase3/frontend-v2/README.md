# phase3/frontend-v2 — Replacing Redundant 65%-FLOPs `TFgram` with Multi-Resolution STFT & `LogSpecNet`

> **Interpretation note (2027-01-02, no number changed):** `MIX6` has 6 nets and its `COMB_ens3` baseline has 3. The exploratory `+0.215` for `3 B1 + 3 F1` may therefore come from ensemble size rather than front-end diversity; a 6-net `B1` control was not trained.

> **Status: DONE (2026-12-29) — Pre-registered `D1_acc`, `D1_eff`, and `D2_mix6` all FAIL (no change formally adopted over `B1 = M1_slowema`).** Two major findings: (1) dropping 65%-FLOPs `TFgram` (`F1_stgram`, `0.349×` FLOPs) achieves near-exact eval parity (`95.91` vs `95.85` pooled, `−0.075` per-ID, narrowly missing the strict `−0.15` CI / `−0.05` per-ID parity gate) and reaches **`96.65` pooled (`+0.215 [+0.097, +0.332]`, 6/6 machines positive)** in exploratory `MIX6_COMB` (`3 B1 + 3 F1`) and **`97.29`** with BEATs (`+0.117 [+0.045, +0.182]`); (2) dev-selected `best_mix6 = F3_logspec` suffers a textbook **dev→eval reversal** (`+0.67` dev → `−0.44` eval) because whole-clip `log1p(|FFT|)` destroys impulsive eval `valve` (`84.87` single, `−10.73` pts vs `B1`), dragging `MIX6_COMB` `valve` down `−3.93` pts despite boosting stationary `fan` (`99.87`) and `pump` (`98.11`).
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

---

## Results

All 9 fresh 300-epoch networks (`fev2_f{1,2,3}_s207{0,1,2}`) trained cleanly across GPUs `0` (`x16`) and `2` (`x4`) only (GPU `1` left free; `32.2 h` wall time, `0` crashes): `F1` `6.35 h/run`, `F2` `6.45 h/run`, `F3` `6.67 h/run` (vs `B1`'s `11.2 h/run`). Baseline `B1` (`M1_slowema`) reproduced committed `mfn-v2b` scores to `4.97e-5` (dev) and `4.47e-5` (eval) (`< 5e-4`). Stage A (`dev`) was committed at `ac7cacc` before Stage B (`eval`, 2-of-2 byte-identical).

### 1. Stage A (`dev` Selection) & Stage B (`eval` ONCE) — From-Scratch Track

| arm (FLOPs / pass, `× B1`) | metric | dev pooled / per-ID (`Δ vs B1`) | eval pooled / per-ID (`Δ vs B1` [95% CI]) | GFLOPs / clip | status / verdict |
|---|---|---:|---:|---:|---|
| `B1` (`4.503`, `1.00×`) | `COMB_single` | 96.06 / 96.08 (0.00) | 95.85 / 95.92 (0.00) | 13.51 | Incumbent (`M1_slowema`) |
| `B1` (`4.503`, `1.00×`) | `COMB_ens3` | 96.50 / 96.52 (0.00) | 96.44 / 96.37 (0.00) | 40.53 | 3-net incumbent |
| **`F1_stgram`** (`1.571`, **`0.349×`**) | **`COMB_single`** *(dev `best_single`)* | **96.47 / 96.58** (`+0.412 / +0.505`, 3/3) | **95.91 / 95.84** (`+0.060 [−0.164, +0.264]`, pID `−0.075`; 1/3 seeds) | **4.71** | **`D1_acc` FAIL; `D1_eff` FAIL** *(narrow miss: CI lb `−0.164` vs `−0.15`, pID `−0.075` vs `−0.05`)* |
| `F1_stgram` (`1.571`, `0.349×`) | `COMB_ens3` | 96.89 / 97.06 (`+0.383`) | 96.45 / 96.31 (`+0.011 [−0.210, +0.225]`, pID `−0.064`) | 14.14 | Pure 3-net eval tie at `0.35×` FLOPs |
| `F1_stgram` (`0.349×`) | *`MIX6_COMB` (`3 B1 + 3 F1`)* | *96.82 / 96.96 (`+0.320`)* | ***96.65 / 96.50** (`+0.215 [+0.097, +0.332]`, pID `+0.133 [+0.010, +0.251]`)* | *54.67* | **Exploratory (non-adopted; not dev-picked for `D2_mix6`, 6/6 machines +)** |
| `F1_stgram` (`0.349×`) | *`MIX6_FS_LDN` (shift-0)* | *96.20 / 96.31 (`+0.380`)* | *96.24 / 96.07 (`+0.237 [+0.089, +0.388]`, pID `+0.167 [+0.032, +0.297]`)* | *18.22* | **Exploratory (valve-safe, 6/6 machines +)** |
| `F2_multires` (`1.624`, `0.361×`) | `COMB_single` | 96.28 / 96.35 (`+0.222`, 3/3) | 95.82 / 95.83 (`−0.025 [−0.256, +0.190]`, pID `−0.090`) | 4.87 | Near-parity; `ToyCar +0.41` offset by `ToyConveyor −0.94` |
| `F2_multires` (`0.361×`) | *`MIX6_COMB` (`3 B1 + 3 F2`)* | *96.77 / 96.87 (`+0.270`)* | *96.60 / 96.50 (`+0.164 [+0.050, +0.284]`, pID `+0.129`)* | *55.15* | **Exploratory (non-adopted)** |
| `F3_logspec` (`1.743`, `0.387×`) | `COMB_single` | 95.18 / 95.09 (`−0.878`, 0/3) | 93.76 / 94.54 (`−2.090 [−2.457, −1.701]`, 0/3) | 5.23 | Crushed by eval `valve` (`84.87`, `−10.73`) |
| **`F3_logspec`** (`1.743`, `0.387×`) | **`MIX6_COMB`** *(dev `best_mix6`)* | **97.17 / 97.08** (`+0.670 / +0.553`) | **96.00 / 96.17** (`−0.439 [−0.685, −0.197]`, pID `−0.199`) | 56.22 | **`D2_mix6` FAIL — severe dev→eval reversal** (`valve −3.93`) |

- **Per-seed `COMB_single` eval Δ vs paired `B1` (`s2070, s2071, s2072`):**
  - `F1_stgram`: `+0.4841, −0.0628, −0.2404` (`1/3` positive; dev was `3/3` positive: `+0.273, +0.368, +0.596`).
  - `F2_multires`: `+0.1702, +0.0041, −0.2482` (`2/3` positive).
  - `F3_logspec`: `−1.7180, −1.9050, −2.6471` (`0/3` positive).

### 2. Eval Per-Machine Breakdown & Acoustic Mechanism (`scores/eval_machines.csv`, `bootstrap.json`)

| system (`eval` pooled Amean) | `fan` | `pump` | `slider` | `ToyCar` | `ToyConveyor` | `valve` | mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1` `COMB_single` | 99.22 | 96.97 | 99.23 | 95.48 | 88.58 | 95.60 | 95.85 |
| `F1_stgram` `COMB_single` (`Δ`) | **99.41** (`+0.19*`) | **97.55** (`+0.58*`) | 99.04 (`−0.19`) | 95.49 (`+0.01`) | 88.05 (`−0.54`) | 95.90 (`+0.31`) | 95.91 (`+0.06`) |
| `F2_multires` `COMB_single` (`Δ`) | 99.36 (`+0.14`) | 97.22 (`+0.26`) | 99.16 (`−0.07`) | **95.89** (`+0.41*`) | **87.65** (`−0.94*`) | 95.65 (`+0.06`) | 95.82 (`−0.02`) |
| `F3_logspec` `COMB_single` (`Δ`) | **99.71** (`+0.49*`) | **97.68** (`+0.71`) | 98.03 (`−1.20*`) | 94.97 (`−0.51*`) | 87.28 (`−1.30*`) | **84.87** (`−10.73*`) | 93.76 (`−2.09*`) |
| `B1` `COMB_ens3` | 99.47 | 97.23 | 99.45 | 95.86 | 90.29 | 96.32 | 96.44 |
| `F3_logspec` `MIX6_COMB` (`D2_mix6`, `Δ`) | **99.87** (`+0.41*`) | **98.11** (`+0.88*`) | 99.17 (`−0.28`) | 95.84 (`−0.03`) | 90.60 (`+0.31`) | **92.39** (`−3.93*`) | 96.00 (`−0.44*`) |
| *`F1_stgram` `MIX6_COMB` (exploratory, `Δ`)* | *99.62 (`+0.16*`)* | *97.65 (`+0.42*`)* | *99.49 (`+0.04`)* | *95.96 (`+0.09`)* | ***90.60** (`+0.32`)* | *96.59 (`+0.26`)* | ***96.65** (`+0.22*`)* |

*\* 95% paired clip bootstrap CI excludes 0.*

**Acoustic mechanisms explained:**
1. **Why `F3_logspec` reversed from `+0.67` dev to `−0.44` eval:** Whole-clip `log1p(|FFT|)` discards temporal locality across the 10 s clip. That gives extraordinary frequency precision for stationary/periodic eval **`fan` (`99.71` single / `99.90` 3-net)** and **`pump` (`97.68` / `98.10`)**, but completely smears sparse, short mechanical clicks in **`valve`**, where dev `valve` was nearly saturated (`99.93` on `B1`, masking `F3`'s `92.23` drop to only `−0.24` in `MIX6`) while harder eval `valve` (`96.32` on `B1`) exposed `F3`'s catastrophic **`−10.73` single / `−3.93` MIX6** collapse (`84.87` / `92.39`).
2. **Why `F2_multires` split `ToyCar` vs `ToyConveyor`:** Adding the 32 ms short-window `Mel(win=512, n_fft=1024)` branch gave a statistically significant **`+0.412 [+0.142, +0.699]`** boost on impulsive eval **`ToyCar` (`95.89` single / `96.19` 3-net)**, but trading fine frequency resolution for temporal sharpness cost **`−0.935 [−1.730, −0.176]`** on stationary bearing harmonics in eval **`ToyConveyor`**.
3. **Why `F1_stgram` worked best overall — and why `3 B1 + 3 F1` is so clean:** Simply removing the 65%-FLOPs `TFgram` branch freed the shared `MobileFaceNet` backbone to sharpen stationary `pump` (`+0.58*`) and `fan` (`+0.19*`) at **2.87× fewer FLOPs**, losing only slightly on `ToyConveyor` (`−0.54`, unresolved) where `TFgram` still contributes minor high-frequency envelope diversity. Combining both (`3 B1 + 3 F1`, exploratory `MIX6`) captures the best of both worlds with **6/6 eval machines positive** (`96.65 / 96.50`, `ToyConveyor 90.60 / 90.63`).

### 3. `D3` Downstream Fusion — WITH EXTERNAL PRETRAINING (Descriptive Only)

| system (`3 × w15f_bt_arc_s2070–72`) | dev pooled / per-ID | eval pooled / per-ID (`Δ vs B1` [95% CI]) | GFLOPs (`× X1f`) | note |
|---|---:|---:|---:|---|
| `B1` `EXT_W15_2net` / `VS_lite3` / `VS_full3` | 96.79 / 96.65 / 96.75 | 96.85 / 97.10 / 97.17 *(pID 96.83 / 96.94 / 97.00)* | 112.5 / 112.5 / 310.5 | Incumbent (`mfn-v2b`) |
| **`F1` `EXT_W15_2net`** *(pre-reg `D3` `best_single`)* | 97.08 / 97.11 | **96.95 / 96.84** (`+0.100 [−0.030, +0.222]`, `pump +0.28*`, `valve +0.49*`) | **103.7 (`0.295×`)** | Faster & slightly higher than `B1` 2-net |
| **`F3` `EXT_VS_mix6_lite` / `mix6_full`** *(pre-reg `D3` `best_mix6`)* | 96.93 / 96.99 | 96.97 / 97.06 (`−0.114 [−0.214, −0.014]` vs `B1 VS_full3`) | 117.7 / 315.7 | Hurt by `F3` eval `valve` (`−1.02*`) |
| *`F1` `EXT_VS_lite3` / `VS_full3` (exploratory)* | *96.91 / 97.00* | ***97.18** (`96.97` pID) / **97.26** (`97.03` pID)* | ***103.7 (`0.295×`)** / 301.7* | *Exploratory (`valve 98.11 / 98.19`)* |
| *`F1` `EXT_VS_mix6_lite` / `mix6_full` (exploratory)* | *96.83 / 96.92* | ***97.21** (`97.01` pID) / **97.29** (`97.07` pID, `+0.117 [+0.045, +0.182]`)* | *117.2 / 315.2* | *Exploratory (`valve +0.47*`, `fan +0.11*`)* |

---

## Predictions Scored

| ID | 80% pre-registered prediction | observed | hit? | lesson |
|---|---|---|---|---|
| P1 | `F1_stgram − B1` dev `−0.05 [−0.25, +0.15]`; eval `−0.05 [−0.25, +0.15]` | dev **`+0.412`**; eval **`+0.060`** | dev MISS, **eval HIT** | Dropping `TFgram` performed even better than expected on dev and matched `B1` at `0.35×` FLOPs on eval. |
| P2 | `F2_multires − B1` dev `+0.08 [−0.12, +0.30]`; eval `+0.10 [−0.12, +0.35]` | dev **`+0.222`**; eval **`−0.025`** | **dev HIT, eval HIT** | `Mel512` helped `ToyCar` (`+0.41*`), but the `ToyConveyor` (`−0.94*`) trade-off kept overall eval flat. |
| P3 | `F3_logspec − B1` dev `+0.05 [−0.20, +0.30]`; eval `+0.10 [−0.18, +0.40]` | dev **`−0.878`**; eval **`−2.090`** | MISS (both) | Underestimated how severely whole-clip `log1p(|FFT|)` degrades impulsive `valve` (`−10.73` eval) without a temporal gate. |
| P4 | Dev picks: `best_single` `F2 45% / F3 35% / F1 20%`; `best_mix6` `F3 60% / F2 30% / F1 10%` | `best_single = F1_stgram`, `best_mix6 = F3_logspec` | `best_single` MISS, **`best_mix6` HIT** | `F1` dominated dev single-net; `F3` won dev `MIX6` precisely because dev `valve` was saturated at `99.93`. |
| P5 | `best_mix6 MIX6_COMB − B1 COMB_ens3` dev/eval `+0.25 [+0.08, +0.45]` | dev **`+0.670`** (`97.17`); eval **`−0.439`** (`96.00`) | MISS (both) | Classic dev→eval reversal on `F3` `valve`; notably, exploratory `F1 MIX6_COMB` landed squarely inside P5 at **`+0.215`** (`96.65`). |
| P6 | `D3` `EXT_VS_mix6_full` eval `97.25 [97.12, 97.40]` | `F3` (pre-reg): **`97.06`** (`−0.114`) | MISS | Reversed by `F3` `valve` (exploratory `F1` hit **`97.29`**). |
| P7 | Stage A unlock 90%; `D1_acc` 25%; `D1_eff` 70%; `D2_mix6` 80% | Unlock YES; `D1_acc` NO; `D1_eff` NO; `D2_mix6` NO | 2/4 | Strict `D1_eff` parity gate (`−0.15` CI / `−0.05` pID) barely rejected `F1`; `D2_mix6` failed due to `F3` overfitting dev's easy `valve`. |

---

## Figures

Regenerated from `scores/` only via `/home/f74134118/anaconda3/bin/python phase3/frontend-v2/make_plots.py`:

| figure | file | what it shows |
|---|---|---|
| Fig 1 | [`plots/fig1_dev_vs_eval_reversal.png`](plots/fig1_dev_vs_eval_reversal.png) | Headline Stage A (`dev`) vs Stage B (`eval`) comparison across `COMB_single` (left) and `MIX6_COMB` (right), contrasting `F1_stgram`'s `0.35×`-FLOPs near-parity and exploratory `MIX6` (`96.65`) against `F3_logspec`'s `+0.67 → −0.44` reversal. |
| Fig 2 | [`plots/fig2_per_machine_mechanism.png`](plots/fig2_per_machine_mechanism.png) | Eval per-machine `Δ` vs `B1` (`COMB_single` and `MIX6_COMB`, 95% CIs) exposing the acoustic physics: `F3` `fan`/`pump` gain vs `−10.73` / `−3.93` `valve` collapse, `F2` `ToyCar` (`+0.41*`) vs `ToyConveyor` (`−0.94*`) trade-off, and `F1` `MIX6`'s 6/6 positive sweep. |
| Fig 3 | [`plots/fig3_compute_efficiency_frontier.png`](plots/fig3_compute_efficiency_frontier.png) | Cross-study eval Amean vs forward GFLOPs/clip Pareto frontier (log scale), placing `F1_stgram` (`4.71` / `14.1` GFLOPs) and exploratory `F1 MIX6` / `+BEATs` alongside `mfn-v2b`, `wave15-fresh`, `GS12f`, `X1f`, and `AdaBEAM`. |
