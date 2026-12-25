# phase3/mfn-v2b — Late-Epoch EMA Checkpointing (`--save_final 1`) for From-Scratch Bugfix (`M1`)

> **Status: PRE-REGISTERED (Stage 0, before any training).**
>
> **Clean non-post-hoc study (Phase-3 Rule 2):** Both candidate arms (`M1_final`, `M1_slowema`) train **brand-new 300-epoch checkpoints** at seeds `2070, 2071, 2072`, paired against the archived clean baseline `B0` (`SCLTFSTgramMFN_w15f_nogain_s{2070,2071,2072}` from `phase3/wave15-fresh`). Selection happens strictly on **dev** (`Stage A`) under 100% frozen Wave-1/1.5 scoring rules; eval is scored **at most once** (`Stage B`) after committing `scores/selection.json` and `scores/dev_*.csv`.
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

## Reproduce

```bash
bash phase3/mfn-v2b/run.sh smoke    # verify baseline + meta alignment before training
bash phase3/mfn-v2b/run.sh train    # 6 fresh nets across GPUs 0 & 2 only (GPU 1 left free; ~34 h, resumable)
bash phase3/mfn-v2b/run.sh status   # live training progress & GPU status
bash phase3/mfn-v2b/run.sh records  # archive config.json, wall.csv, probe.csv, curve.csv -> scores/
bash phase3/mfn-v2b/run.sh extract  # verified 3-shift TTA + gmean dumps on GPUs 0 & 2 -> results/fs_emb/
bash phase3/mfn-v2b/run.sh dev      # Stage A (dev ONLY; 2-of-3 byte-identical -> scores/)
# Commit scores/selection.json and scores/dev_*.csv cleanly before Stage B!
bash phase3/mfn-v2b/run.sh eval     # Stage B (eval ONCE; 2-of-3 byte-identical -> scores/)
/home/f74134118/anaconda3/bin/python phase3/mfn-v2b/make_plots.py
```

*(Results, Predictions Scored, and Figures will be populated after training, Stage A, and Stage B complete.)*
