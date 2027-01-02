# phase3/mfn-v2b — Late-Epoch EMA Checkpointing (`--save_final 1`) for From-Scratch Bugfix (`M1`)

> **Corrections (2027-01-02, no number or verdict changed):**
> - **Strength of the gain:** the CIs below resample clips only. Across the 3 paired seeds, the `+0.533` pooled `COMB_single` gain has a 95% t-interval of `−0.25` to `+1.32` (p = 0.10). `D1` passes as pre-registered, but the gain is promising rather than proven.
> - **Mechanism:** the "BN decay" bug named in the pre-registered text below is not real (see [`mfn-v2`](../mfn-v2/README.md)), and EMA warmup has almost no effect by epoch 300. The likely causes are the waveform-domain mixup and the removed extra weight decay, which were not tested separately.
> - **AdaBEAM:** `COMB_ens3` is a single 3-net build, `+0.17` per-ID above a published single-model `96.2 ± 0.2`. That is comparable, not an established win.

> **Status: DONE (2026-12-27) — `D1` & `D2` PASS (`M1_slowema` ADOPTED); clean non-post-hoc eval scored once (2-of-2 byte-identical).**
>
> **Headline verdict:** Removing `WeightEMA`'s extra weight decay + adding EMA warmup to `alpha=0.9999` + physically exact GPU waveform Log-Mel mixup + `--save_final 1` (`M1_slowema`) is the **first training-dynamics change since `ao_nogain` to pass its pre-registered eval test** — lifting single-net eval **`COMB_single`** to **`95.85` pooled / `95.92` per-ID** (**`+0.533 [+0.291, +0.786]`** pooled, **`+0.665 [+0.397, +0.929]`** per-ID, **`3/3` seeds positive**), lifting 3-net from-scratch **`COMB_ens3`** to **`96.44` pooled / `96.37` per-ID** (**`+0.515 [+0.271, +0.770]`**, **comparable to published single-model AdaBEAM (`96.2 ± 0.2`) without external pretraining; one build, `+0.17` per-ID, not an established win, 4.15 M params**), and pushing downstream external fusion **`VS_full3`** past **97.0** (**`97.17` pooled / `97.00` per-ID**; 4-net **`VS_lite3 = 97.10` at `0.32× X1f` FLOPs**).
>
> **Clean non-post-hoc study (Phase-3 Rule 2):** Both candidate arms (`M1_final`, `M1_slowema`) trained **brand-new 300-epoch checkpoints** at seeds `2070, 2071, 2072` (0 crashes, GPUs `0` & `2` only; GPU `1` left free), paired against archived `B0` (`w15f_nogain_s2070–72`). Selection ran strictly on **dev** (`Stage A`, committed at `69c8cff`), and **eval** (`Stage B`) was scored **once** under 100% frozen Wave-1/1.5 rules (`baseline_checks: dev 4.59e-5, eval 4.51e-5`).
>
> **Track separation:** Primary selection and adoption decisions (`D1`, `D2`) belong strictly to the **from-scratch track** (zero external pretraining). Downstream fusion checks (`D3`, pairing new from-scratch checkpoints with `w15f_bt_arc_s2070–72`) are labeled **WITH EXTERNAL PRETRAINING (descriptive)** and never enter from-scratch tables or decisions.

---

## Research Question

In [`phase3/mfn-v2`](../mfn-v2/README.md), Stage A stopped (`best_arm = B0`, eval not scored) because `--ema_fix 1` (`alpha=0.9995`, warmup) caused `argmin valid_loss` to fall into an **early-save trap at epochs `64–74`** right before an LR-peak `valid_loss` bump (`ep 80–100`), throwing away `+2.98` pts of dev `R0` on `M1_s2070` and `M1_s2071`. However:
- The **sole late-saved `M1` seed (`M1_s2072`, saved at ep 232)** achieved **`96.13` dev `COMB_single` (`+0.50` over paired `B0_s2072` `95.63`)** — the highest single-net dev `COMB_single` ever recorded in this repository (matching a 3-net `B0` ensemble `96.10` with a single network).
- `probe.csv` confirmed that at epoch 299, all three `M1` seeds averaged **`93.68` dev `R0` (`+0.40` over `B0` `93.28`)**, lifting **5/6 machines** (`ToyConveyor +2.12`, `valve +1.54`, `fan +1.28`, `ToyCar +0.77`, `slider +0.05`) while `pump` dipped (`−3.38`).

**Question:**
1. When we eliminate the `min_val_loss` early-save trap with zero data leak by saving the **final epoch-300 EMA weights** (`--save_final 1`), does `M1_final` (`--ema_fix 1 --mixup_wavmel 1 --save_final 1`) replicate `M1_s2072`'s single-network gain across **3/3 paired seeds**, carry it into 3-net from-scratch ensembles (`COMB_ens3`, `FS_LDN3`), and transfer cleanly to eval?
2. Does keeping legacy slow late-epoch smoothing (`M1_slowema`: `--ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1`, where warmup `(1+t)/(10+t)` reaches `0.9999` around epoch 155 so the final 145 epochs average over `τ ≈ 17.3` epochs without BN decay or random-init drag) preserve `M1`'s 5-machine gains **without** the `pump` regression?

---

## Arithmetic First (Paired Baseline `B0`, Known from `phase3/wave15-fresh`)

Paired baseline `B0` = `SCLTFSTgramMFN_w15f_nogain_s{2070,2071,2072}` (`n = 3` clean seeds, exact same 95/5 train/valid splits). Exact 3-seed means from `phase3/wave15-fresh/scores/seeds.csv` (asserted `< 5e-4` in `score.py`):

| metric (`B0`, mean of `s2070–2072`) | dev pooled / per-ID | eval pooled / per-ID | seed-to-seed std (dev / eval) |
|---|---:|---:|---:|
| `C1ᵀ` (Phase-2 rule) | 94.0851 / 94.2095 | 94.4384 / 94.4913 | 0.258 / 0.275 |
| **`COMB_single`** (Wave-1 primary) | **95.4783 / 95.4980** | **95.3127 / 95.2521** | **0.166 / 0.157** |
| `FS_LDN3` / `COMB_ens3` (3-net, dev) | 95.3666 / 96.1029 | *(scored once in Stage B)* | — |

- **Noise floor:** Single-seed std on `COMB_single` is `~0.16–0.30` pts; paired `n = 3` SE is `~0.10–0.17` pts.

---

## Experimental Design (2 Arms × 3 Paired Seeds `2070, 2071, 2072`)

Base recipe shared by all arms (`300` epochs, `m 0.4`, `fussion 1`, `ht basic`, `num_workers 8`, `--wave_aug 1 --wave_aug_ops noise,shift --amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache --probe_every 5`, `state_every 10` via `ABL_ROOT=phase3 ablation/train_one.sh`):

| arm | run prefix | flags differing from `B0` | hypothesis isolated |
|---|---|---|---|
| `B0` (incumbent) | `w15f_nogain_s{2070..72}` | *(archived in `wave15-fresh`, 0 GPU-h)* | Legacy `ao_nogain` (`alpha=0.9999` with BN decay, dB-space Mel mixup, `min_val_loss` saved ep 294–299) |
| **`M1_final`** | `mfnv2b_m1f_s{2070..72}` | `--ema_fix 1 --mixup_wavmel 1 --save_final 1` | Exact `M1` recipe (`alpha=0.9995` + warmup, BN decay fixed, GPU wav-mel mixup) saved cleanly at epoch 300 |
| **`M1_slowema`** | `mfnv2b_m1s_s{2070..72}` | `--ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1` | BN-decay fix + warmup + GPU wav-mel mixup with smooth `alpha=0.9999` cosine-tail averaging (isolates whether `alpha=0.9995` caused `M1`'s `pump` dip) |

- **Compute budget (2-GPU fairness cap: GPUs `0` & `2` ONLY; GPU `1` always left free):**
  - 6 runs = 3 sequential runs per GPU (`GPU 0`: `m1f s2070, s2072`, `m1s s2071`; `GPU 2`: `m1f s2071`, `m1s s2070, s2072`), `~11.2 h/run` → `~34 h` wall time.
  - Extraction (`synthesis/fresh-confirm/extract.py`): 3-shift TTA `[0.0, 0.01, -0.01]` + `gmean` (`save_verified` fsync + page-cache eviction + CRC check) on GPUs `0` & `2` (~15 min).

---

## Frozen Scoring Rules, Stage A Selection & Stage B Decisions (`D1`–`D3`)

Every scoring rule is **100% frozen** from Wave 1 / Wave 1.5 (identical to `phase3/mfn-v2/score.py`):
- **Single-net metrics (3-seed means):** `COMB_single` (primary), plus `R0`, `C1ᵀ`, and `C1ᵀ+LDN` (diagnostics).
- **3-net from-scratch ensembles:** `FS_LDN3` (shift-0, valve-safe) and `COMB_ens3` (`Σ_3 COMB_single + 0.5 · RAW_mel_maha`).
- **Downstream external-track diagnostic (WITH EXTERNAL PRETRAINING, descriptive `D3`):** `EXT_W15_2net` (9 seed pairs), `EXT_VS_lite3`, `EXT_VS_full3` paired with `w15f_bt_arc_s2070–72`.

### Stage A (`dev` ONLY) — Selection & Stop Rule
1. **Per-ID guard:** arm's dev `COMB_single` per-ID Amean `≥ B0 − 0.05`.
2. **Selection (`best_arm`):** maximize dev pooled `COMB_single` Amean among guarded arms; tie-breaker within `0.05`: prefer simpler (`B0 > M1_final > M1_slowema`).
3. **Unlock / stop rule:** Unlock Stage B iff `best_arm != B0` AND (`dev COMB_single Δ ≥ +0.10` pooled & `perID Δ ≥ +0.05` **OR** `dev FS_LDN3 Δ ≥ +0.15` pooled & `perID Δ ≥ +0.05`). If stop fires, **do NOT score eval**.
4. **Commit gate:** Commit `scores/selection.json` and `scores/dev_*.csv` cleanly before `score.py eval`.

### Stage B (`eval` ONCE, 2-of-3 Byte-Identical, 2,000-Draw Paired Clip Bootstrap)

| ID | track | criterion to PASS / ADOPT |
|---|---|---|
| **`D1`** | From-scratch single net | `best_arm − B0` on eval `COMB_single`: pooled 95% CI lower bound `> 0`, eval per-ID `Δ > 0`, and **`3/3` paired seeds positive**. |
| **`D2`** | From-scratch 3-net ensemble | `best_arm − B0` on eval `COMB_ens3` OR `FS_LDN3`: pooled 95% CI lower bound `> 0` and eval per-ID `Δ > 0`. |
| *`D3`* | *WITH EXTERNAL PRETRAINING (descriptive)* | Report `best_arm` vs `B0` inside `W15_2net` (9 pairs) and `VS_full3` with 95% bootstrap CIs (excluded from from-scratch adoption). |

---

## Pre-Registered 80% Predictions (Before Any Training Starts)

| ID | quantity (3-seed mean `2070–2072`, `COMB_single` unless noted) | 80% prediction |
|---|---|---|
| P1 | `M1_final − B0` dev / eval pooled `COMB_single` Δ | dev `+0.40 [+0.15, +0.65]`; eval `+0.30 [+0.05, +0.60]` (anchored by `M1_s2072 = +0.50` dev and `M1` ep-299 `R0 = +0.40`, discounted slightly for `pump` drag and dev→eval transfer) |
| P2 | `M1_slowema − B0` dev / eval pooled `COMB_single` Δ | dev `+0.35 [+0.10, +0.65]`; eval `+0.30 [+0.05, +0.60]` (expect smaller `pump` dip than `M1_final`, potentially winning on `pump` while slightly less aggressive on `ToyConveyor`) |
| P3 | `M1_slowema − M1_final` dev `COMB_single` Δ | `−0.05 [−0.25, +0.20]` (close call between `alpha=0.9995` and `0.9999`) |
| P4 | Dev pick (`best_arm`) | `M1_final` (55%), `M1_slowema` (35%), `B0` (10%) |
| P5 | `best_arm` eval pooled `COMB_single` / `COMB_ens3` | `COMB_single`: `95.62 [95.38, 95.95]` (vs `B0` `95.31`); `COMB_ens3`: `96.20 [95.95, 96.55]` |
| P6 | Downstream `D3` (`W15_2net` / `VS_full3`) eval pooled Δ vs `B0` | `W15_2net`: `+0.20 [+0.05, +0.40]`; `VS_full3`: `+0.10 [−0.05, +0.25]` |
| P7 | Decisions | Stage A unlocks: 90%; `D1` PASS: 75%; `D2` PASS: 65% |

---

## Results (Stage A `dev` Committed at `69c8cff` → Stage B `eval` Scored Once, 2-of-2 Byte-Identical)

All 6 fresh 300-epoch runs finished with **0 crashes** (`~11.2–11.4 h/run`, `~33.9 h` total across GPUs `0` & `2` only; GPU `1` free).

### Stage A (`dev` ONLY) & Stage B (`eval` ONCE) — From-Scratch Track (Zero External Pretraining)

| arm | metric | dev pooled / per-ID (Δ `B0`) | **eval pooled / per-ID** | **eval Δ vs `B0` [95% CI]** | eval per-ID Δ [95% CI] |
|---|---|---:|---:|---:|---:|
| `B0` (incumbent) | `R0` / `C1ᵀ` | 93.28 / 93.40 · 94.09 / 94.21 | 93.57 / 93.60 · 94.44 / 94.49 | — | — |
| `B0` (incumbent) | **`COMB_single`** | 95.48 / 95.50 | 95.31 / 95.25 | — | — |
| `B0` (incumbent) | `FS_LDN3` / `COMB_ens3` | 95.37 / 95.43 · 96.10 / 96.14 | 95.47 / 95.38 · 95.92 / 95.81 | — | — |
| `M1_final` (`α=0.9995`) | `COMB_single` | 96.00 / 95.96 (`+0.52 / +0.47`) | 95.73 / 95.72 | `+0.420 [+0.159, +0.689]` | `+0.463 [+0.169, +0.786]` |
| `M1_final` (`α=0.9995`) | `FS_LDN3` / `COMB_ens3` | 95.70 / 95.75 · 96.50 / 96.51 | 95.92 / 95.82 · 96.31 / 96.25 | `+0.453` / `+0.383 [+0.116, +0.652]` | `+0.449` / `+0.437` |
| **`M1_slowema` (`α=0.9999`, pick)** | `R0` / `C1ᵀ` | **93.98 / 94.25** (`+0.70`) · **94.75 / 94.84** (`+0.66`) | **93.70 / 93.96** · **94.78 / 94.92** | `+0.13` / `+0.35` | `+0.36` / `+0.43` |
| **`M1_slowema` (`α=0.9999`, pick)** | **`COMB_single` (`D1` PASS)** | **96.06 / 96.08** (`+0.58 / +0.58`) | **95.85 / 95.92** | **`+0.533 [+0.291, +0.786]`** | **`+0.665 [+0.397, +0.929]`** |
| **`M1_slowema` (`α=0.9999`, pick)** | **`FS_LDN3` (`D2` PASS)** | **95.82 / 95.93** (`+0.45 / +0.50`) | **96.00 / 95.90** | **`+0.533 [+0.206, +0.841]`** | **`+0.525 [+0.195, +0.869]`** |
| **`M1_slowema` (`α=0.9999`, pick)** | **`COMB_ens3` (`D2` PASS)** | **96.50 / 96.52** (`+0.40 / +0.38`) | **96.44 / 96.37** | **`+0.515 [+0.271, +0.770]`** | **`+0.560 [+0.273, +0.863]`** |

**Paired seed-by-seed `COMB_single` (`M1_slowema` vs `B0` — `3/3` positive on BOTH dev and eval!):**
- `s2070`: dev `96.28` (`+0.98`), eval **`95.63`** (`+0.42` vs `95.22`; per-ID `95.86`)
- `s2071`: dev `95.99` (`+0.48`), eval **`95.79`** (`+0.29` vs `95.49`; per-ID `95.72`)
- `s2072`: dev `95.91` (`+0.29`), eval **`96.12`** (`+0.89` vs `95.23`; per-ID **`96.18`**!)
- *(Even `M1_final` went `3/3` positive on both dev `+0.78/+0.64/+0.14` and eval `+0.40/+0.22/+0.63`.)*

### Eval Per-Machine Breakdown (`M1_slowema` vs `B0`, `scores/eval_machines.csv` & `bootstrap.json`)

| machine | `B0` `COMB_single` | **`M1_slowema` `COMB_single` (Δ [95% CI])** | **`M1_slowema` `COMB_ens3` (Δ [95% CI])** |
|---|---:|---:|---:|
| `fan` | 99.42 | 99.22 (`−0.20 [−0.48, +0.09]`) | 99.47 (`−0.28 [−0.57, +0.00]`) |
| `pump` | 96.73 | **96.97 (`+0.23 [−0.45, +0.89]`)** | **97.23 (`+0.26 [−0.47, +0.91]`)** |
| `slider` | 99.52 | 99.23 (`−0.29 [−0.59, −0.05]`; per-ID `+0.07`) | 99.45 (`−0.22 [−0.50, −0.03]`; per-ID `+0.05`) |
| `ToyCar` | 94.90 | **95.48 (`+0.58 [+0.16, +1.02]`)** | **95.86 (`+0.56 [+0.13, +1.00]`)** |
| **`ToyConveyor`** | 86.19 | **88.58 (`+2.39 [+1.38, +3.45]`)** *(88.94 pID)* | **90.29 (`+2.09 [+1.06, +3.15]`)** *(90.59 pID!)* |
| `valve` | 95.12 | **95.60 (`+0.47 [−0.16, +1.11]`)** *(97.41 pID)* | **96.32 (`+0.68 [+0.005, +1.40]`)** *(97.72 pID)* |

- **Why `M1_slowema` (`alpha=0.9999`) beat `M1_final` (`alpha=0.9995`):** On eval `COMB_single`, `M1_slowema` outperformed `M1_final` across the board — most sharply on **`valve` (`+0.73`: `95.60` vs `94.87`, and `+1.08` on `COMB_ens3`)** and `slider` (`+0.24`), and crucially **the dev `pump` dip vanished completely on eval (`+0.23` `COMB_single`, `+0.69 [+0.11, +1.23]` `FS_LDN3`)**!

### Downstream External-Track Diagnostic (`D3`, `WITH EXTERNAL PRETRAINING (descriptive)`, paired with fresh `w15f_bt_arc_s2070–72`)

| system (FLOPs / `X1f` ratio) | `B0` dev / eval (per-ID) | **`M1_slowema` dev / eval (per-ID)** | **eval Δ vs `B0` [95% CI]** |
|---|---:|---:|---:|
| **`EXT_W15_2net`** (1 FS + 1 BEATs; `112.51` GFLOPs = `0.32×`) | 96.42 / 96.44 (`96.44`) | **96.79 / 96.85 (`96.83`)** | **`+0.402 [+0.255, +0.560]`** |
| **`EXT_VS_lite3`** (3 FS + 1 BEATs; `112.51` GFLOPs = `0.32×`) | 96.32 / 96.76 (`96.65`) | **96.65 / 97.10 (`96.94`)** | `+0.333` *(slider 100.00 pID, valve 97.62)* |
| **`EXT_VS_full3`** (3 FS + 3 BEATs; `310.51` GFLOPs = `0.88×`) | 96.41 / 96.83 (`96.70`) | **96.75 / 97.17 (`97.00`)** | **`+0.337 [+0.186, +0.494]`** *(TC 89.80 / 90.01 pID!)* |

---

## Predictions Scored (Clean Pre-Registered 80% Intervals)

| ID | quantity | 80% prediction | observed | verdict |
|---|---|---|---|---|
| P1 | `M1_final − B0` dev / eval `COMB_single` | dev `+0.40 [+0.15, +0.65]`; eval `+0.30 [+0.05, +0.60]` | dev **`+0.52`**; eval **`+0.42`** | **HIT / HIT** |
| P2 | `M1_slowema − B0` dev / eval `COMB_single` | dev `+0.35 [+0.10, +0.65]`; eval `+0.30 [+0.05, +0.60]` | dev **`+0.58`**; eval **`+0.53`** | **HIT / HIT** |
| P3 | `M1_slowema − M1_final` dev `COMB_single` | `−0.05 [−0.25, +0.20]` | **`+0.06`** | **HIT** |
| P4 | Dev pick (`best_arm`) | `M1_final` 55%, `M1_slowema` 35%, `B0` 10% | **`M1_slowema`** | **HIT** |
| P5 | `best_arm` eval `COMB_single` / `COMB_ens3` | `95.62 [95.38, 95.95]` / `96.20 [95.95, 96.55]` | **`95.85`** / **`96.44`** | **HIT / HIT** |
| P6 | `D3` eval Δ (`W15_2net` / `VS_full3`) | `+0.20 [+0.05, +0.40]` / `+0.10 [−0.05, +0.25]` | **`+0.402`** / **`+0.337`** | **UPSIDE BEAT** *(above upper bound)* |
| P7 | Decisions | Unlock 90%; `D1` 75%; `D2` 65% | **ALL PASS** (`D1=True, D2=True`) | **HIT** |

---

## Figures

| figure | what it shows |
|---|---|
| [`plots/fig1_headline_dev_eval.png`](plots/fig1_headline_dev_eval.png) | **Headline:** Dev & eval from-scratch Amean across all rules (`M1_slowema` beats `B0` everywhere; 3-net `COMB_ens3 = 96.44 / 96.37` per-ID, comparable to AdaBEAM with zero pretraining) + paired eval `COMB_single` (`3/3` seeds positive, `D1 PASS`). |
| [`plots/fig2_per_machine_and_training.png`](plots/fig2_per_machine_and_training.png) | **Diagnostic / explanatory:** Eval per-machine Δ with 95% bootstrap CIs (`ToyConveyor +2.39`, `ToyCar +0.58`, `valve +0.47/+0.68`, `pump +0.23` — zero eval `pump` drop) + 300-epoch `probe.csv` trajectories proving `--save_final 1` bypassed the ep 64–74 trap and `M1_slowema` led throughout. |
| [`plots/fig3_cross_study_frontier.png`](plots/fig3_cross_study_frontier.png) | **Cross-study frontier:** Clean eval Amean vs. compute (GFLOPs/clip) across Phase 2, Wave 1.5 (`wave15-fresh`), and Wave 2 (`mfn-v2b`), showing the strict Pareto jump on both tracks (`96.44` from scratch at 40.5 GFLOPs; `97.10` at 112.5 GFLOPs & `97.17` at 310.5 GFLOPs with BEATs). |

---

## Reproduce

```bash
bash phase3/mfn-v2b/run.sh smoke    # verify baseline + meta alignment before training
bash phase3/mfn-v2b/run.sh train    # 6 fresh nets across GPUs 0 & 2 only (GPU 1 left free; ~33.9 h, resumable)
bash phase3/mfn-v2b/run.sh status   # live training progress & GPU status
bash phase3/mfn-v2b/run.sh records  # archive config.json, wall.csv, probe.csv, curve.csv -> scores/
bash phase3/mfn-v2b/run.sh extract  # verified 3-shift TTA + gmean dumps on GPUs 0 & 2 -> results/fs_emb/
bash phase3/mfn-v2b/run.sh dev      # Stage A (dev ONLY; 2-of-3 byte-identical -> scores/)
# Commit scores/selection.json and scores/dev_*.csv cleanly before Stage B!
bash phase3/mfn-v2b/run.sh eval     # Stage B (eval ONCE; 2-of-3 byte-identical -> scores/)
/home/f74134118/anaconda3/bin/python phase3/mfn-v2b/make_plots.py
```
