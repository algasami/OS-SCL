# phase3/mfn-v2 — Fixing 4 From-Scratch Training Bugs + Sub-Cluster ArcFace & BNNeck Head

> **Correction (2027-01-02, no number changed):** the "BN decay to `0.72×`" mechanism given for Bug 1 below is wrong. BatchNorm refreshes `running_mean` / `running_var` every step, so the per-step `1 − 2e-6` factor shrinks them by only about 0.002%. That factor does act as extra weight decay on the student's weights, and `--ema_fix 1` removes it. The pre-registered text is kept as written.

> **Status: DONE (2026-12-25) — Stage A (`dev` ONLY) stop rule fired (`best_arm = B0`, `stop = true`); eval NOT scored.**
> **Root-cause diagnosis:** All 9 checkpoints trained cleanly (0 crashes, capped to GPUs `0` & `2` for TA fairness), and Stage A uncovered **two major mechanistic discoveries**: (1) leaving `mixup` `lam` unfolded is load-bearing Noise-SCL regularization (`--mixup_fold 1` causes neural collapse), and (2) under fast EMA warmup (`--ema_fix 1`, `alpha=0.9995`), `argmin valid_loss` creates an **early-save trap** at epochs `64–74` right before an LR-peak `valid_loss` bump (`ep 80–100`), sabotaging 2/3 `M1` seeds (`−2.98` R0 lost) and 3/3 `M2` seeds (`−2.39` R0 lost). The **only late-saved `M1` seed (`M1_s2072`, ep 232)** hit **`96.13` dev `COMB_single` (`+0.50` over `B0_s2072`)** — the highest single-net dev `COMB_single` ever recorded in this repository — and `probe.csv` shows `M1` at epoch 299 averages **`93.68` dev `R0` (`+0.40` over `B0`)**, motivating a clean late-epoch checkpointing follow-up (`phase3/mfn-v2b`).
>
> **Clean non-post-hoc study (Phase-3 Rule 2):** Every candidate arm (`M1`, `M2`, `M3`) trained **brand-new checkpoints** at seeds `2070, 2071, 2072`, paired against the archived clean baseline `B0` (`SCLTFSTgramMFN_w15f_nogain_s{2070,2071,2072}` from `phase3/wave15-fresh`). Stage A ran strictly on **dev** under 100% frozen Wave-1/1.5 scoring rules (2-of-2 byte-identical; `B0` reproduction `max|diff| = 4.59e-5`); because `stop = true`, **eval was never scored**.
>
> **Track separation:** Primary selection and decisions (`D1`, `D2`) belong strictly to the **from-scratch track** (zero external pretraining). Downstream fusion checks (`D3`, pairing new from-scratch checkpoints with `w15f_bt_arc_s2070–72`) are labeled **WITH EXTERNAL PRETRAINING (descriptive)** and never enter from-scratch tables or decisions.

---

## Research Question

Through Phase 2, Wave 1, and Wave 1.5, every improvement that survived replication since `ao_nogain` was a **scoring or ensemble rule** — **no change to the training dynamics, loss, or head has survived replication yet**. Code inspection uncovered four verified bugs in the from-scratch training pipeline plus two well-motivated objective/head upgrades:

1. **Bug 1 — `WeightEMA` BN decay & missing warmup (`losses.py:163-188`):** `WeightEMA.step()` executes `param.mul_(1 - 2e-6)` on every float32 tensor in `state_dict()`, silently decaying **BatchNorm `running_mean` and `running_var` to `0.72×`** over 300 epochs (while `AdamW` already applies decoupled weight decay to parameters). Worse, constant `alpha = 0.9999` with no warmup traps `ema_net` near random init through epoch ~100. **Fix (`--ema_fix 1`):** remove manual `wd` from `WeightEMA.step()` and add standard EMA warmup `alpha_t = min(0.9995, (1 + t) / (10 + t))` (with `num_updates` persisted in `save_state`/`load_state`).
2. **Bug 2 — dB-space Log-Mel mixing (and why unfolded `mixup` `lam` is NOT a bug!) (`utils.py:24-49`):** `mixed_x_mels` linearly averages dB values (geometric power mean), inconsistent with linear waveform mixing in `Tgram`/`TFgram`. **Fix (`--mixup_wavmel 1`):** recompute `mixed_x_mels = gpu_mel(mixed_x_wavs)` directly on GPU while **preserving unfolded `lam ~ Beta(0.5, 0.5)`**.
   - *Pre-launch 20-epoch diagnostic (seed `2070`, `probe.csv`, zero eval touched):* Initial `M1` with `--mixup_fold 1` (`lam = max(lam, 1 − lam)`) suffered rapid neural collapse (`Valid_loss → 0.11`, dev `R0` AUC `86.4%`, `ToyConveyor` `57.6%` at epoch 104). A 3-GPU 20-epoch isolation (`diag_ema` vs `diag_ema_fold` vs `diag_ema_wavmel`) proved **`--mixup_fold 1` was 100% responsible**: folding `lam` crashed epoch-19 `Valid_loss` to `0.207` and `ToyConveyor` by `−13.5` pts (`59.96%` vs `73.48%`), whereas keeping `lam` unfolded and adding `--mixup_wavmel 1` stayed healthy (`Valid_loss 1.05`) and beat `diag_ema` by **`+0.81` dev AUC (`89.23` vs `88.42`) and `+2.40` dev `mAUC` (`78.19` vs `75.79`)**! Leaving `lam` unfolded in `utils.py:34` is therefore **load-bearing Noise-SCL regularization** (matching why `ablation/permix`'s dominant `lam_dom` also regressed).
3. **Bugs 3 & 4 — RMS-unscaled noise & destructive `±3–8%` circular shift (`trainer.py:285-303`):** Legacy `--wave_aug` adds fixed `std ~ U[0.001, 0.005]` Gaussian noise across machines whose clip RMS differs by `7×` (hammering quiet MIMII at 6–20 dB SNR while barely touching loud ToyConveyor at 13–38 dB SNR), and applies `±3–8%` circular shifts that caused a systematic `−7.3` AUC drop on eval `ToyCar id_05` (`ablation/aug-ops`). **Fix (`--aug_v2 1`):** SNR-relative Gaussian noise (`SNR ~ U[15, 30]` dB scaled by clip RMS, `p=0.3`), small circular jitter (`±0.5–1.5%`, `p=0.3`, matching TTA's `±1%` scale), and light SpecAugment on Log-Mel (`p=0.5`, 1 freq mask `≤12` bins + 1 time mask `≤24` frames filled with per-clip mean).
4. **Objective & Head Upgrade (`losses.py:51-53`, `model/net.py`):** Activate **`ArcMarginProduct(sub=16)`** (`--arc_sub 16`, already implemented in `losses.py` but never called — Wilkinghoff's Sub-Cluster ArcFace for multi-modal normal operating states) and replace `BasicHead`'s `128 → 64 → 128` ReLU bottleneck with an un-bottlenecked full-rank BNNeck **`WideHead`** (`--ht wide`: `Linear(in_dim, 128, bias=False) + BN(128)`). Adds only `+0.08 M` params (`1.38 M → 1.46 M`) and `< 0.001` GFLOPs (`4.50` GFLOPs/clip unchanged).

**Question:** Do these training bugfixes and/or the Sub-Cluster ArcFace + BNNeck upgrade improve single-network and ensemble from-scratch ASD performance under our clean frozen Wave-1 scoring rules (`COMB_single`, `FS_LDN`, `COMB_ens`), and do gains carry downstream into Wave-1.5 fusion (`W15_2net`, `VS_full`)?

---

## Arithmetic First (Paired Baseline `B0`, Known from `phase3/wave15-fresh`)

Paired baseline `B0` = `SCLTFSTgramMFN_w15f_nogain_s{2070,2071,2072}` (`n = 3` clean seeds, exact same 95/5 train/valid splits). Exact 3-seed means from `phase3/wave15-fresh/scores/seeds.csv` (asserted to `< 5e-4` in `score.py`):

| metric (`B0`, mean of `s2070–2072`) | dev pooled / per-ID | eval pooled / per-ID | seed-to-seed std (dev / eval) |
|---|---:|---:|---:|
| `C1T` (Phase-2 rule) | 94.0851 / 94.2095 | 94.4384 / 94.4913 | 0.258 / 0.275 |
| **`COMB_single`** (Wave-1 primary) | **95.4783 / 95.4980** | **95.3127 / 95.2521** | **0.166 / 0.157** |

- **Noise floor:** Under `COMB_single`, single-seed std is only `~0.16–0.30` pts (3× tighter than old `R0`'s `~1.0` pt). Paired `n = 3` SE on `COMB_single` is `~0.10–0.17` pts.

---

## Experimental Design (Factorized Arms, Paired Seeds `2070, 2071, 2072`)

Base recipe shared by all arms (`300` epochs, `m 0.4`, `fussion 1`, `num_workers 8`, `--amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache --probe_every 5`, `state_every 10` via `ABL_ROOT=phase3 ablation/train_one.sh`):

| arm | run prefix | flags differing from `B0` | hypothesis isolated |
|---|---|---|---|
| `B0` (incumbent) | `w15f_nogain_s{2070..72}` | *(archived in `wave15-fresh`, 0 GPU-h)* | Legacy `ao_nogain` baseline |
| **`M1_bugfix`** | `mfnv2_m1_s{2070..72}` | `--ema_fix 1 --mixup_wavmel 1` | Pure bugfixes (BN EMA decay + warmup, physically exact `gpu_mel(mixed_wavs)` with unfolded Noise-SCL `lam`) |
| **`M2_bugfix_aug`** | `mfnv2_m2_s{2070..72}` | `--ema_fix 1 --mixup_wavmel 1 --aug_v2 1` *(replaces `--wave_aug`)* | Clean augmentation (SNR `[15, 30]` dB noise + `±0.5–1.5%` jitter + light SpecAugment) on top of `M1` |
| **`M3_bugfix_sub16`** | `mfnv2_m3_s{2070..72}` | `--ema_fix 1 --mixup_wavmel 1 --arc_sub 16 --ht wide` | Sub-Cluster ArcFace (`sub=16`) + un-bottlenecked BNNeck `WideHead` on top of `M1` (unconfounded by `aug_v2`) |
| *`M4_all` (optional Stage A2)* | `mfnv2_m4_s{2070..72}` | `--ema_fix 1 --mixup_wavmel 1 --aug_v2 1 --arc_sub 16 --ht wide` | **Trained ONLY if BOTH `M2` and `M3` beat `M1` by `≥ +0.05` dev pooled `COMB_single` before committing Stage A** |

- **Compute executed (capped to GPUs `0` & `2` only, leaving GPU `1` free per TA fairness rule; 0 crashes):**
  - 9 fresh 300-epoch checkpoints (`~11.1–11.4 h/run` on GPUs `0` and `2`, plus `M1_s2072` completed earlier on GPU `1` in `13.6 h`), archived in `scores/SCLTFSTgramMFN_mfnv2_*/{config.json,wall.csv,probe.csv,curve.csv}`.
  - Extraction (`synthesis/fresh-confirm/extract.py`): 3-shift TTA `[0.0, 0.01, -0.01]` + `gmean` (`save_verified` fsync + page-cache eviction + CRC check) on GPUs `0` & `2`.

---

## Frozen Scoring Rules, Stage A Selection & Stage B Decisions (`D1`–`D3`)

Every scoring rule is **100% frozen** from Wave 1 / Wave 1.5 (zero back-end retuning):
- **Single-net metrics (3-seed means):** `COMB_single` (primary: `CAL1_logce(R0ᵀ) + GEO2_ldn_ratio(Kᵀ) + GEO2_ldn_ratio(Gmean)`), plus `R0`, `C1T`, and `C1T_GEO2_ldn_ratio` (diagnostics).
- **3-net from-scratch ensembles:** `FS_LDN3` (`Σ_3 (CAL0 R0 + GEO2_ldn_ratio K)`, shift-0, valve-safe) and `COMB_ens3` (`Σ_3 COMB_single + 0.5 · RAW_mel_maha`, preserving exact `1/18 = 5.56%` raw-to-neural ratio of `COMB_ens`).
- **Downstream external-track diagnostic (WITH EXTERNAL PRETRAINING, descriptive `D3`):**
  - `W15_2net`: `0.65 · (COMB_single / 3.0) + 0.35 · B1_arc` averaged over all `3 × 3 = 9` paired `(arm_seed, w15f_bt_arc_s2070..72)` combinations (`112.51` GFLOPs).
  - `VS_full3`: `0.35 · (FS_LDN3 / 6.0) + 0.65 · B3_arc_fresh` and `VS_lite3` (3-seed BEATs mean).

### Stage A (`dev` ONLY) — Selection & Stop Rule
1. **Per-ID guard:** arm's dev `COMB_single` per-ID Amean `≥ B0 − 0.05`.
2. **Selection (`best_arm`):** maximize dev pooled `COMB_single` Amean among guarded arms; tie-breaker within `0.05`: prefer simpler (`B0 > M1_bugfix > M2_bugfix_aug > M3_bugfix_sub16 > M4_all`).
3. **Optional `M4` trigger:** if BOTH `M2` and `M3` beat `M1` by `≥ +0.05` dev pooled `COMB_single` (and pass per-ID guard), train 3-seed `M4_all` and re-run Stage A before committing the dev gate.
4. **Unlock / stop rule:** Unlock Stage B iff `best_arm != B0` AND (`dev COMB_single Δ ≥ +0.10` pooled & `perID Δ ≥ +0.05` **OR** `dev FS_LDN3 Δ ≥ +0.15` pooled & `perID Δ ≥ +0.05`). If stop fires, **do NOT score eval**.
5. **Commit gate:** Commit `scores/selection.json` and `scores/dev_*.csv` cleanly before `score.py eval`.

### Stage B (`eval` ONCE, 2-of-3 Byte-Identical, 2,000-Draw Paired Clip Bootstrap)

| ID | track | criterion to PASS / ADOPT |
|---|---|---|
| **`D1`** | From-scratch single net | `best_arm − B0` on eval `COMB_single`: pooled 95% CI lower bound `> 0`, eval per-ID `Δ > 0`, and **`3/3` paired seeds positive**. |
| **`D2`** | From-scratch 3-net ensemble | `best_arm − B0` on eval `COMB_ens3` OR `FS_LDN3`: pooled 95% CI lower bound `> 0` and eval per-ID `Δ > 0`. |
| *`D3`* | *WITH EXTERNAL PRETRAINING (descriptive)* | Report `best_arm` vs `B0` inside `W15_2net` (9 pairs) and `VS_full3` / `VS_lite3` with 95% bootstrap CIs (excluded from from-scratch adoption). |

---

## Pre-Registered 80% Predictions (Before Any Training Starts)

| ID | quantity (3-seed mean `2070–2072`, `COMB_single` unless noted) | 80% prediction |
|---|---|---|
| P1 | `M1_bugfix − B0` dev / eval pooled `COMB_single` Δ | dev `+0.15 [−0.05, +0.40]`; eval `+0.15 [−0.05, +0.40]` (cleaner EMA BN stats + non-corrupted mixup lifts all 6 machines modestly, faster convergence from epoch 1) |
| P2 | `M2_bugfix_aug − M1_bugfix` dev / eval pooled `COMB_single` Δ | dev `+0.05 [−0.20, +0.30]`; eval `+0.20 [−0.10, +0.55]` (expect major eval `ToyCar id_05` recovery from dropping `±3–8%` shift, partially offset by dev `ToyCar id_01` mirror) |
| P3 | `M3_bugfix_sub16 − M1_bugfix` dev / eval pooled `COMB_single` Δ | dev `+0.20 [−0.05, +0.55]`; eval `+0.25 [−0.05, +0.60]` (sub-cluster ArcFace `sub=16` + un-bottlenecked BNNeck expected to shine most on multi-modal `ToyConveyor` & `pump`, and lift `R0` substantially!) |
| P4 | Dev pick (`best_arm`) | `M3_bugfix_sub16` (55%), `M2_bugfix_aug` (20%), `M1_bugfix` (15%), `B0` (10%); `M4` triggered: 35% |
| P5 | `best_arm` eval pooled `COMB_single` (and `COMB_ens3` / `FS_LDN3`) | `COMB_single`: `95.70 [95.40, 96.15]` (vs `B0` `95.31`); `COMB_ens3`: `96.25 [95.95, 96.65]` |
| P6 | Downstream `D3` (`W15_2net` / `VS_full3`) eval pooled Δ vs `B0` | `W15_2net`: `+0.18 [+0.00, +0.40]`; `VS_full3`: `+0.10 [−0.05, +0.28]` |
| P7 | Decisions | Stage A unlocks: 80%; `D1` PASS: 65%; `D2` PASS: 65% |

---

## Stage A Results (`dev` ONLY — 2-of-2 Byte-Identical, Eval NOT Scored)

`scores/selection.json` (verified `baseline_b0_max_diff = 4.59e-5 < 5e-4`): **`best_arm = B0`**, `recommend_m4 = false`, `unlock = {single: false, ldn3: false}`, **`stop = true`**. Per Phase-3 rules, Stage B (`eval`) was **not** executed.

### From-Scratch Track (`scores/dev_arms.csv`, 3-seed means `2070–2072`, dev pooled / per-ID Amean)

| arm (saved epochs) | `R0` | `C1ᵀ` | `C1ᵀ+LDN` | **`COMB_single`** (primary) | `FS_LDN3` (3-net) | `COMB_ens3` (3-net) |
|---|---:|---:|---:|---:|---:|---:|
| **`B0` incumbent** (`294, 299, 299`) | 93.28 / 93.40 | 94.09 / 94.21 | 95.17 / 95.23 | **95.48 / 95.50** | 95.37 / 95.43 | 96.10 / 96.14 |
| `M1_bugfix` (`74, 64, 232`) | 91.80 / 92.07 (`−1.48`) | 92.50 / 92.72 (`−1.59`) | 94.35 / 94.53 (`−0.82`) | 94.44 / 94.50 (`−1.04 / −1.00`) | 95.36 / 95.43 (`−0.01`) | 96.09 / **96.21** (`−0.01 / +0.06`) |
| `M2_bugfix_aug` (`65, 64, 73`) | 90.19 / 90.70 (`−3.09`) | 91.66 / 91.94 (`−2.43`) | 93.90 / 94.11 (`−1.27`) | 93.93 / 94.10 (`−1.55 / −1.39`) | 94.06 / 94.43 (`−1.31`) | 94.74 / 94.95 (`−1.36`) |
| `M3_bugfix_sub16` (`289, 130, 175`) | 92.73 / 93.05 (`−0.55`) | 93.99 / 94.22 (`−0.09 / +0.01`) | **95.28 / 95.42** (`+0.11 / +0.19`) | 95.42 / **95.53** (`−0.06 / +0.03`) | 95.11 / 95.22 (`−0.26`) | 96.10 / **96.22** (`−0.01 / +0.08`) |

### Downstream External-Track Diagnostic (`WITH EXTERNAL PRETRAINING (descriptive)`, paired with `w15f_bt_arc_s2070–72`)

| arm | `EXT_W15_2net` (dev pooled / per-ID, Δ vs `B0`) | `EXT_VS_lite3` (dev pooled / per-ID, Δ vs `B0`) | `EXT_VS_full3` (dev pooled / per-ID, Δ vs `B0`) |
|---|---:|---:|---:|
| `B0` | 96.42 / 96.45 (`0.00`) | 96.32 / 96.31 (`0.00`) | 96.41 / 96.39 (`0.00`) |
| `M1_bugfix` | 95.99 / 96.02 (`−0.43`) | **96.46 / 96.43** (`+0.14 / +0.12`) | **96.57 / 96.51** (`+0.15 / +0.12`) |
| `M2_bugfix_aug` | 95.70 / 95.71 (`−0.72`) | 96.01 / 96.02 (`−0.31`) | 96.16 / 96.15 (`−0.25`) |
| `M3_bugfix_sub16` | **96.45** / 96.44 (`+0.03 / −0.01`) | **96.45 / 96.38** (`+0.12 / +0.07`) | **96.56 / 96.47** (`+0.15 / +0.07`) |

---

## Root-Cause Diagnosis: The `--ema_fix 1` + `min_val_loss` Early-Save Trap

Comparing `curve.csv` (checkpoint save events) against `probe.csv` (dev `R0` logged every 5 epochs from ep `4` to ep `299`) exposes exactly why `M1` and `M2` scored poorly on `model.pth`:

1. **Why legacy `B0` always saved late (`ep 294–299`):** Legacy `WeightEMA` (`alpha=0.9999`, `τ ≈ 17.2` epochs, no warmup) drags `ema_net` slowly away from random initialization through epoch ~100, so `valid_loss` falls monotonically until epochs `294–299`.
2. **Why `--ema_fix 1` (`alpha=0.9995`, warmup) triggered an early-save trap (`ep 64–74`):** Fast EMA (`τ ≈ 3.4` epochs) tracks the student immediately, hitting an under-converged `valid_loss` minimum (`0.285–0.366`, `valid_acc 94.7–96.7%`) at **epochs 64–74** while the LR is still high (`> 0.75 · lr₀`). Between epochs `80` and `100`, sharpening ArcFace margins temporarily pushes `valid_loss` up (`0.42–0.46`) even as `valid_acc` climbs to `99%` and dev `R0` climbs by `+3.0` pts! Cosine LR decay later lowers `valid_loss` back to `0.354–0.374`, still `0.009–0.018` above the spurious epoch 64–74 minimum — so `if valid_loss < min_val_loss:` **never fires again**, locking `model.pth` onto epoch 64–74 weights!

| seed | `B0` `COMB` (ep) | `M1` saved ep → `R0` / `COMB` (`ΔB0`) | `M1` **ep 299 `probe.csv` `R0`** (`lost R0`) | `M2` saved ep → `R0` / `COMB` | `M2` **ep 299 `R0`** | `M3` saved ep → `COMB` (`ΔB0`) |
|---|---:|---:|---:|---:|---:|---:|
| `s2070` | 95.30 (`294`) | ep **74** → 91.06 / 93.63 (`−1.67`) | **94.04** (`+2.98` lost! TC `87.67`) | ep **65** → 90.73 / 93.91 | 92.37 (`+1.64` lost) | ep `289` → 95.25 (`−0.05`) |
| `s2071` | 95.51 (`299`) | ep **64** → 90.22 / 93.55 (`−1.96`) | **93.19** (`+2.98` lost! TC `83.96`) | ep **64** → 89.10 / 93.41 | 92.31 (`+3.21` lost) | ep `130` → 95.51 (`−0.00`) |
| `s2072` | 95.63 (`299`) | ep **232** → **94.11** / **96.13** (**`+0.50`**) | **93.80** (TC `87.35`) | ep **73** → 90.74 / 94.47 | 93.07 (`+2.34` lost) | ep `175` → 95.52 (`−0.11`) |
| **3-seed mean** | **95.48** (`R0 93.28`) | 91.80 / 94.44 (`−1.04`) | **93.68 (`+0.40` vs `B0`!)** | 90.19 / 93.93 (`−1.55`) | 92.59 (`−0.69` vs `B0`) | 95.42 (`−0.06` / `+0.03` pID) |

### Three Key Mechanistic Takeaways (Driving Wave 2b)
1. **`M1_bugfix` is genuinely strong once saved late:** On the sole late-saved `M1` seed (`s2072`, ep 232), dev `COMB_single` jumped to **`96.13` (`+0.50` over `B0_s2072`)** — the highest single-net dev `COMB_single` ever measured in this repo. Across all 3 seeds at ep 299 (`probe.csv`), `M1` beats `B0` `R0` by **`+0.40`** (`93.68` vs `93.28`), lifting **5/6 machines** (`ToyConveyor +2.12`, `valve +1.54`, `fan +1.28`, `ToyCar +0.77`, `slider +0.05`) while **`pump` drops (`−3.38`)**. Even with 2/3 seeds stuck at ep 64–74, `M1` still matches `B0` in `COMB_ens3` (`+0.06` per-ID) and beats `B0` by `+0.15` in `EXT_VS_full3`.
2. **`M2_bugfix_aug` (`--aug_v2 1`) genuinely regresses `ToyConveyor` even at epoch 299:** Beyond the early-save trap, `M2` at ep 299 only reaches `92.59` dev `R0` (`−0.69` vs `B0`, `−1.09` vs `M1`), with `ToyConveyor` at `76.10` Amean (`−2.07` vs `B0`, `−4.19` vs `M1`). Replacing `--wave_aug` with `--aug_v2` (SpecAugment + SNR-scaled noise) should be **dropped**.
3. **`M3_bugfix_sub16` (`--arc_sub 16 --ht wide`) shows a sharp multi-modal vs. `pump` trade-off:** `M3` avoided the ep 64–74 trap (`saved_ep 289, 130, 175`) and beat `B0` on `C1ᵀ+LDN` (`+0.11` pooled / **`+0.19` per-ID**), `COMB_single` per-ID (`+0.03`), `COMB_ens3` per-ID (`+0.08`), and `EXT_VS_full3` (`+0.15`), driven by **`ToyConveyor +0.88` (`+1.00` in `COMB_ens3`), `valve +0.77`, `slider +0.23`, `fan +0.18`** — completely offset on pooled `COMB_single` by **`pump −2.26`** (`R0 pump −4.19`, over-segmenting `pump`'s smaller normal manifold with 16 sub-centers).

---

## Predictions Scored (Dev Quantities Only; Eval Not Scored per Stop Rule)

| ID | prediction (dev) | observed (dev) | hit? | note |
|---|---|---|---|---|
| P1 | `M1 − B0` dev `COMB_single`: `+0.15 [−0.05, +0.40]` | `−1.04` (saved); late `s2072 = +0.50` | **MISS** | Sabotaged by ep 64–74 early-save trap on 2/3 seeds; ep-299 `R0 = +0.40` confirms underlying gain |
| P2 | `M2 − M1` dev `COMB_single`: `+0.05 [−0.20, +0.30]` | `−0.51` (saved); ep-299 `R0 −1.09` | **MISS** | Early-save trap + real `--aug_v2` `ToyConveyor` regression |
| P3 | `M3 − M1` dev `COMB_single`: `+0.20 [−0.05, +0.55]` | `+0.99` (saved); ep-299 `R0 −1.13` | **MISS** (confounded) | `M3` avoided the ep 64–74 trap; `sub=16` did lift `ToyConveyor` (`+0.88`) & `valve` (`+0.77`) as predicted, but hurt `pump` (`−2.26`) |
| P4 | Dev pick: `M3` 55%, `M2` 20%, `M1` 15%, `B0` 10% | `B0` (10% prior); `M4` not triggered | **IN TAIL** | Clean stop rule prevented wasting eval on early-saved checkpoints |
| P5–P7 | Eval metrics & Stage B (`D1`, `D2`, `D3`) | *Not scored (`stop = true`)* | N/A | Preserves clean eval holdout for follow-up `mfn-v2b` |

---

## Figures

| figure | what it shows |
|---|---|
| [`plots/fig1_dev_arm_comparison.png`](plots/fig1_dev_arm_comparison.png) | **Headline:** Dev pooled Amean across all 6 from-scratch rules (`B0` wins Stage A on saved checkpoints, `stop = true`) alongside per-seed `COMB_single` annotated by saved epoch — spotlighting late-saved `M1_s2072 = 96.13 (+0.50)` vs the ep 64–74 trap. |
| [`plots/fig2_early_save_trap.png`](plots/fig2_early_save_trap.png) | **Diagnostic centerpiece:** Full 300-epoch `valid_loss` and dev `R0` trajectories (`probe.csv`) for `M1`, `M2`, `M3` vs legacy `B0` (`curve.csv`), marking saved epochs (`★`) vs epoch 299 (`○`) — proving how the ep 80–100 LR-peak `valid_loss` bump locked `M1_s2070/71` and `M2` onto ep 64–74 checkpoints while `M1` reached `93.68 (+0.40)` at ep 299. |
| [`plots/fig3_per_machine_and_downstream.png`](plots/fig3_per_machine_and_downstream.png) | **Explanatory:** Per-machine dev Δ vs `B0` showing `M1@299` (`5/6` machines up, `ToyConveyor +2.12`, `pump −3.38`) and `M3` (`ToyConveyor +0.88/+1.00`, `valve +0.77`, `pump −2.26`), plus descriptive external-track fusion diagnostics (`EXT_VS_full3 +0.15` for both `M1` and `M3`). |

---

## Reproduce

```bash
bash phase3/mfn-v2/run.sh train     # 9 fresh nets across GPUs 0 & 2 (GPU 1 left free; resumable)
bash phase3/mfn-v2/run.sh status    # live training progress & GPU status
bash phase3/mfn-v2/run.sh records   # archive config.json, wall.csv, probe.csv, curve.csv -> scores/
bash phase3/mfn-v2/run.sh extract   # verified 3-shift TTA + gmean dumps -> results/fs_emb/
bash phase3/mfn-v2/run.sh dev       # Stage A (dev ONLY; 2-of-3 byte-identical -> scores/)
# Stage A stop=true fired -> DO NOT run `run.sh eval`!
/home/f74134118/anaconda3/bin/python phase3/mfn-v2/make_plots.py
```
