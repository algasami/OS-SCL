# phase3/mfn-v2 — Fixing 4 From-Scratch Training Bugs + Sub-Cluster ArcFace & BNNeck Head

> **Status: PRE-REGISTERED (Stage 0; amended before full runs after 20-epoch diagnostic refuted folding `mixup` `lam`).**
>
> **Clean non-post-hoc study (Phase-3 Rule 2):** Every candidate arm (`M1`, `M2`, `M3`, plus optional `M4`) trains **brand-new checkpoints** at seeds `2070, 2071, 2072`, paired against the already-archived clean baseline `B0` (`SCLTFSTgramMFN_w15f_nogain_s{2070,2071,2072}` from `phase3/wave15-fresh`). All selection happens strictly on **dev** (`Stage A`) under 100% frozen Wave-1/1.5 scoring rules; eval is scored **at most once** (`Stage B`) after committing `scores/selection.json` and `scores/dev_*.csv`.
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

- **Compute budget (3× RTX A4000, PCIe order `0, 2, 1`, 1 job/GPU):**
  - 9 runs = 3 waves across 3 GPUs: GPU 0 (`s2070`, ~34 h), GPU 2 (`s2071`, ~35 h), GPU 1 (`s2072`, ~40 h).
  - Extraction (`synthesis/fresh-confirm/extract.py`): 3-shift TTA `[0.0, 0.01, -0.01]` + `gmean` (`save_verified` fsync + page-cache eviction + CRC check), ~25 min on 3 GPUs.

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

## Reproduce

```bash
bash phase3/mfn-v2/run.sh train     # 9 fresh nets across GPUs 0, 2, 1 (~34-40 h, resumable)
bash phase3/mfn-v2/run.sh status    # live training progress & GPU status
bash phase3/mfn-v2/run.sh records   # archive config.json, wall.csv, crashes.csv, curve.csv -> scores/
bash phase3/mfn-v2/run.sh extract   # verified 3-shift TTA + gmean dumps -> results/fs_emb/
bash phase3/mfn-v2/run.sh dev       # Stage A (dev ONLY; 2-of-3 byte-identical -> scores/)
# Commit scores/selection.json and scores/dev_*.csv cleanly before Stage B!
bash phase3/mfn-v2/run.sh eval      # Stage B (eval ONCE; 2-of-3 byte-identical -> scores/)
/home/f74134118/anaconda3/bin/python phase3/mfn-v2/make_plots.py
```

*(Results, Predictions Scored, and Figures will be populated after training, Stage A, and Stage B complete.)*
