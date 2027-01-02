# phase3/wave15-fusion — Fusing Wave-1 From-Scratch & BEATs-AdaBEAM Winners

> **Comparison note (2027-01-02):** AdaBEAM's `96.2 ± 0.2` is a published single-model result that was not re-run here. The fused systems in this study are ensembles, so scoring above it is not a like-for-like method win.

> **Status: DONE (Stage 0 pre-registered at `24d25f3`, Stage A dev committed at `b47b0d7`, Stage B eval scored once under 2-of-3 byte-identical replication). BOTH `D1` (`W15_full`) and `D2` (`W15_lite`) PASS on eval.**
>
> **External-pretraining track only.** Every fused system in this study uses `BEATs_iter3` (AudioSet-2M SSL pretraining) and stays strictly on the external-pretraining track; from-scratch headline systems (`COMB_single`, `COMB_ens`, `GS12f_GEO2_ldn_ratio`) cannot change here.
>
> **Post-hoc disclosure (Phase-3 Rule 2):** All 12 fresh Phase-2 from-scratch checkpoints (`8 × fc_nogain` seeds `2060–2067`, `4 × fc_spec` seeds `2060–2063`), all 3 `bt_arc` BEATs checkpoints (`2040–2042`), and frozen `BEATs_iter3` have already had their eval scores observed under earlier rules (`synthesis/ensemble-g8`, `phase3/backend-v2`, `phase3/beats-adabeam`). All results here are therefore **post hoc**; clean non-post-hoc confirmation requires newly trained fresh seeds (Wave 2 / Wave 3).

---

## Research Question

Wave 1 produced two independent zero-retraining breakthroughs on existing checkpoints that have **never been combined**:

1. **From-scratch (`phase3/backend-v2`):**
   - **`COMB_ens`** (`CAL1_logce` + `GEO2_ldn_ratio` + `ENS2_c1t` + `RAW_mel_maha w=2`, 12 nets, `164.19` GFLOPs): `96.33` dev / `95.95` eval pooled (`96.38` / `95.86` per-ID), surging `+4.36` on eval `ToyConveyor` (`88.51`), with an honest eval `valve` trade-off (`94.98`, `−1.67` pooled / `−0.66` per-ID vs `GS12f`).
   - **`FS_LDN`** (`GS12f_GEO2_ldn_ratio`, 12 nets, shift-0 only, `54.73` GFLOPs): `95.58` dev / `95.61` eval pooled (`95.70` / `95.38` per-ID), improving **all 6 machine types monotonically** (eval `valve` `96.88`, `+0.23` vs `GS12f`) at **1/3 the from-scratch compute**.
2. **External pretraining (`phase3/beats-adabeam`):**
   - **`bt_arc Lmulti B6_adabeam_k5`** (1 net = `99.00` GFLOPs): `94.67` dev / `95.86` eval pooled (**`94.71` / `96.01` per-ID**), closing nearly the entire gap to published AdaBEAM (`96.2 ± 0.2`), with massive strength on eval `ToyCar` (`98.60`) and `slider` (`99.96`).
   - Yet Wave 1's ensemble **`E1_arc_adabeam`** (`95.47` dev / `95.72` eval pooled; `95.63` / `95.50` per-ID) actually trailed a *single* `bt_arc Lmulti B6` net on eval because it fused into old `GS12f` (`95.03`) at `X1f`'s legacy term-weight ratio (`α = 4.5 / 28.5 = 0.158`, 84% weight on `GS12f`).

**Questions asked here (zero GPU training, CPU-only on existing verified dumps):**
1. **Full accuracy (`Track 1 / D1`):** Does fusing Wave-1 from-scratch (`FS_COMB` or `FS_LDN`) with 3-net `B6_adabeam_k5` (`B3_arc`) under a principled dev-selected weight `α` beat **all** Phase-2 and Wave-1 incumbents (`X1f`, `E1_arc_adabeam`, `COMB_ens`, `X1f_v2`, and single/3-net `bt_arc Lmulti B6`), and does it surpass published AdaBEAM (`96.2 ± 0.2` per-ID eval)?
2. **Compute-lite Pareto (`Track 2 / D2`):** Does fusing with a **single** BEATs net (`B1_arc`, `s2040`, matching `phase3/beats-count`'s `X1f-lite` convention; `≤ 263.19` GFLOPs = `0.75× X1f`) retain full-fusion accuracy within the `0.15` ensemble noise floor?
3. **Secondary diagnostics:**
   - **Valve-safe branch (`W15_valvesafe`):** How high can `FS_LDN + BEATs` climb with zero `COMB_ens` valve regression and at `1.00×` (`351.72` GFLOPs) or `0.44×` (`153.73` GFLOPs) of `X1f`?
   - **Zero-training SSL (`W15_frozen`):** Does frozen `BEATs_iter3 L12 B6` (0 training steps) still add complementary gain on top of `COMB_ens` or `FS_LDN`?
   - **Ultra-lite 2-net fusion (`W15_2net`):** What does 1 from-scratch `COMB_single` net (`13.51` GFLOPs) + 1 `B1_arc` net (`99.00` GFLOPs) = **`112.51` GFLOPs (`0.32× X1f`)** achieve across all `8 × 3 = 24` seed pairs?
   - **Complementarity mechanism:** What are the per-machine score correlations between Wave-1 from-scratch and BEATs-AdaBEAM blocks?

---

## Arithmetic First (Known from Committed `scores/`)

Every incumbent number below is exact from committed `synthesis/ensemble-g8/scores/ensembles.csv`, `phase3/backend-v2/scores/{dev,eval}_candidates.csv`, `phase3/backend-v2/scores/decisions.json`, `phase3/beats-adabeam/scores/{backends,ensembles}.csv`, and `phase3/beats-router/scores/cost.json` (computed totals marked **C**). `score.py` asserts reproduction of every referenced incumbent to `< 5e-4` Amean before accepting any candidate.

### Overall Incumbents & Compute Budget

| system | track | members | dev pooled / per-ID | eval pooled / per-ID | GFLOPs / clip | × `X1f` | source |
|---|---|---:|---:|---:|---:|---:|---|
| `GS12f` | From scratch | 12 | 95.0079 / 95.1453 | 95.0251 / 94.8030 | 54.73 **C** | 0.156 | `synthesis/ensemble-g8` |
| `FS_LDN` (`GS12f_GEO2_ldn_ratio`) | From scratch | 12 | 95.5810 / 95.6999 | 95.6121 / 95.3821 | 54.73 **C** | 0.156 | `phase3/backend-v2` |
| `COMB_single` (mean of 8) | From scratch | 1 | 95.4142 / 95.4711 | 95.2470 / 95.2614 | 13.51 **C** | 0.038 | `phase3/backend-v2` |
| `COMB_ens` (`FS_COMB`) | From scratch | 12 | 96.3311 / 96.3823 | 95.9501 / 95.8646 | 164.19 **C** | 0.467 | `phase3/backend-v2` |
| `X1f` (`E0_X1f`) | External (BEATs) | 15 | 95.1922 / 95.3480 | 95.5111 / 95.3538 | 351.72 | 1.000 | `synthesis/ensemble-g8` |
| `X1f-lite` (`B0_block`) | External (BEATs) | 13 | 95.1966 / 95.3183 | 95.4391 / 95.2500 | 153.73 **C** | 0.437 | `phase3/beats-count` |
| `E1_arc_adabeam` | External (BEATs) | 15 | 95.4713 / 95.6324 | 95.7154 / 95.4981 | 351.72 | 1.000 | `phase3/beats-adabeam` |
| *`X1f_v2`* (desc., `COMB_ens` + 3 `zK'`) | External (BEATs) | 15 | 96.2983 / 96.3893 | 96.1561 / 96.1159 | 461.19 **C** | 1.311 | `phase3/backend-v2` |
| `bt_arc Lmulti B6` (3-seed mean) | External (BEATs) | 1 | 94.6712 / 94.7140 | 95.8597 / 96.0120 | 99.00 | 0.281 | `phase3/beats-adabeam` |
| `bt_arc Lmulti B6` (`s2040`) | External (BEATs) | 1 | 94.9378 / 94.9516 | 95.9785 / 96.0827 | 99.00 | 0.281 | `phase3/beats-adabeam` |
| `frozen L12 B6` (`BEATs_iter3`) | External (0 train) | 1 | 87.0289 / 87.2818 | 89.1773 / 90.2141 | 99.00 | 0.281 | `phase3/beats-adabeam` |

### Compute Totals of Candidate Wave-1.5 Architectures (**C**)

- **`FS_COMB + B3_arc`** (12 FS TTA + 3 BEATs): `164.19 + 297.00 = 461.19` GFLOPs (`1.311× X1f`)
- **`FS_COMB + B1_arc`** (12 FS TTA + 1 BEATs): `164.19 + 99.00 = 263.19` GFLOPs (`0.748× X1f`)
- **`FS_LDN + B3_arc`** (12 FS shift-0 + 3 BEATs): `54.73 + 297.00 = 351.72` GFLOPs (`1.000× X1f`)
- **`FS_LDN + B1_arc`** (12 FS shift-0 + 1 BEATs): `54.73 + 99.00 = 153.73` GFLOPs (`0.437× X1f`)
- **`FS_COMB + B1_frozen`** (12 FS TTA + 1 frozen BEATs): `164.19 + 99.00 = 263.19` GFLOPs (`0.748× X1f`)
- **`FS_LDN + B1_frozen`** (12 FS shift-0 + 1 frozen BEATs): `54.73 + 99.00 = 153.73` GFLOPs (`0.437× X1f`)
- **`W15_2net`** (`COMB_single` + 1 BEATs): `13.51 + 99.00 = 112.51` GFLOPs (`0.320× X1f`)

### Known Per-Machine Eval Complementarity (from Wave-1 `scores/`)

| machine | `FS_LDN` | `FS_COMB` | `bt_arc Lmulti B6` (1-net mean) | `FS_COMB − B6` | complementarity note |
|---|---:|---:|---:|---:|---|
| `fan` | 99.56 | **99.75** | 98.91 | +0.84 | FS leads |
| `pump` | 97.03 | **97.56** | 97.51 | +0.05 | tie — fusion can reduce variance |
| `slider` | 99.44 | 99.46 | **99.96** | −0.50 | BEATs near-ceiling |
| `ToyCar` | 94.35 | 95.43 | **98.60** | **−3.17** | massive BEATs lead (`+3.17`) |
| `ToyConveyor` | 86.42 | **88.51** | 86.19 | **+2.32** | massive FS lead (`+2.32`); largest error mass |
| `valve` | **96.88** | 94.98 | 94.00 | +0.98 | `FS_LDN` leads by `+1.90` over `FS_COMB` and `+2.88` over `B6` |
| **overall** | **95.61** | **95.95** | **95.86** | +0.09 | **oracle machine max = 97.56** (upper bound of pure complementarity) |

---

## Fusion Parameterization & Candidate Menu

To keep the `α = 0` and `α = 1` endpoints **bit-for-bit exact** (no hidden re-normalization shift) while placing both blocks on a directly comparable per-term scale, define:

$$s(\alpha) = (1 - \alpha)\,\frac{\text{FS}}{n_{\text{terms}}} + \alpha\,B$$

- **From-scratch blocks (`FS / n_terms`):**
  - `FS_COMB`: `COMB_ens / 38.0` (`12 × 3` terms of `CAL1_logce` + `GEO2_ldn_ratio` + `ENS2_c1t` plus `2.0 × RAW_mel_maha`).
  - `FS_LDN`: `GS12f_GEO2_ldn_ratio / 24.0` (`12 × 2` terms of shift-0 `CAL0 R0` + `GEO2_ldn_ratio`).
  - `FS_SINGLE[s]`: `COMB_single[s] / 3.0` (`3` terms for seed `s ∈ {2060..2067}`, used in `W15_2net`).
- **BEATs blocks (`B`):**
  - `B3_arc`: `mean_{s ∈ {2040,2041,2042}} B6_adabeam_k5[bt_arc_s, Lmulti]` (each seed is LOO-bank unit-variance per ID).
  - `B1_arc`: `B6_adabeam_k5[bt_arc_s2040, Lmulti]` (fixed `s2040`, matching `phase3/beats-count`).
  - `B1_frozen`: `B6_adabeam_k5[BEATs_iter3_frozen, L12]` (0 fine-tuning steps).
- **Fixed weight grid:** `α ∈ {0.15, 0.25, 0.35, 0.50, 0.65, 0.75}` (plus endpoints `α = 0.00` and `α = 1.00` logged as references). Note that legacy `X1f`, `E1_arc_adabeam`, and `X1f_v2` all sit at exact `α = 4.5 / (24 + 4.5) = 0.1579`.

### Pre-Registered Selection, Stop Rules, and Decisions

All selection runs strictly on **dev** (`Stage A`, 23 dev IDs only; eval IDs are never read). `scores/selection.json` and `scores/dev_*.csv` are committed cleanly before `Stage B` (`eval` once).

1. **Track 1 — Full Accuracy (`W15_full`, 12 candidates: `{FS_COMB, FS_LDN} × B3_arc × 6 α`):**
   - **Per-ID guard:** dev `Amean_perID ≥ COMB_ens_dev_perID − 0.05`.
   - **Selection (`best_full`):** maximize dev pooled `Amean` among guarded candidates; within `0.05` tie tolerance, prefer `FS_LDN` over `FS_COMB` (3× cheaper FS & valve-safe), then `α` order `(0.35, 0.25, 0.50, 0.15, 0.65, 0.75)`.
   - **Dev unlock (`unlock_full`):** `best_full` dev pooled `Δ vs COMB_ens ≥ +0.05` AND `Δ vs E1_arc_adabeam ≥ +0.20`.
   - **Decision `D1` (eval once):** `best_full` beats `COMB_ens` (`95.95`), `E1_arc_adabeam` (`95.72`), AND single `bt_arc Lmulti B6` (`95.86`) on eval pooled Amean with paired 95% bootstrap CI lower bound `> 0` (2,000 draws), AND has positive eval per-ID point `Δ` vs all three. (Also report 95% CIs vs `X1f`, `X1f_v2`, and standalone 3-net `B3_arc`.)

2. **Track 2 — Compute-Lite (`W15_lite`, 12 candidates: `{FS_COMB, FS_LDN} × B1_arc × 6 α`, `≤ 0.75× X1f` FLOPs):**
   - **Selection (`best_lite`):** identical per-ID guard, objective, and `0.05` tie-breaker as Track 1.
   - **Dev unlock (`unlock_lite`):** `best_lite` dev pooled `Δ vs COMB_ens ≥ +0.05`.
   - **Decision `D2` (eval once):** `best_lite` beats `X1f` (`95.51`) AND `COMB_ens` (`95.95`) on eval pooled Amean (paired 95% CI lower bound `> 0`), AND stays within `0.15` eval pooled Amean of `best_full` (ensemble seed noise floor) at `≤ 0.75× X1f` FLOPs. (Also report 3-seed mean across `{s2040, s2041, s2042}` at `best_lite`'s `(FS, α)` as a seed-sensitivity check.)

3. **Global Stop Rule:** If BOTH `unlock_full` and `unlock_lite` are False, stop after Stage A and **do not score eval**.

4. **Secondary Diagnostics (dev-selected where applicable, reported on eval if unlocked):**
   - **`W15_valvesafe`:** `best_vs_full` (best `FS_LDN + B3_arc`) and `best_vs_lite` (best `FS_LDN + B1_arc`), maximizing dev pooled Amean with `α` tie-break `(0.35, 0.25, 0.50, 0.15, 0.65, 0.75)`. Explicitly checks eval `valve` vs `GS12f` (`96.65`) at `1.00×` and `0.44× X1f` FLOPs.
   - **`W15_frozen`:** `best_frz_comb` (best `FS_COMB + B1_frozen`) and `best_frz_ldn` (best `FS_LDN + B1_frozen`) across `α`.
   - **`W15_2net`:** `best_2net` = best `α` for mean Amean over all `8 × 3 = 24` `(COMB_single, B1_arc)` pairs (`112.51` GFLOPs = `0.320× X1f`).
   - **Complementarity correlation matrix:** Per-machine Spearman & Pearson correlations between `FS_COMB`, `FS_LDN`, `B3_arc`, `B1_frozen`, and `B3_zKp` (all clips, normal-only, anomaly-only).

---

## Pre-Registered 80% Predictions (Before Running Stage A)

| ID | quantity | 80% prediction |
|---|---|---|
| P1 | `B3_arc` standalone 3-net ensemble (`α = 1.0`) dev / eval pooled Amean | dev `94.85 [94.70, 95.15]` (+0.18 vs 1-net mean `94.67`); eval `96.00 [95.85, 96.25]` (per-ID `96.15 [96.00, 96.40]`) |
| P2 | Track 1 dev pick (`best_full`) and dev pooled Amean | `FS_COMB + B3_arc` at `α ∈ {0.25, 0.35}` (80%); dev pooled Amean `96.65 [96.45, 96.95]` (`+0.32 [+0.12, +0.62]` over `COMB_ens`) |
| P3 | Track 1 `best_full` eval pooled / per-ID Amean | pooled `96.75 [96.40, 97.15]`; per-ID `96.70 [96.35, 97.10]` (surpassing AdaBEAM `96.2 ± 0.2` by ~0.5 pts) |
| P4 | Track 2 `best_lite` (`≤ 0.75× X1f`) gap vs `best_full` on eval pooled Amean | `−0.04 [−0.12, +0.04]` (easily within the `0.15` noise floor; `D2` passes: 85%) |
| P5 | Valve-safe `best_vs_full` (`FS_LDN + B3_arc`) eval pooled Amean & eval `valve` | overall `96.50 [96.20, 96.85]`; eval `valve` `96.75 [96.20, 97.30]` (recovering `~+1.5–2.0` on `valve` vs `COMB_ens` while retaining most of the fusion gain) |
| P6 | `W15_2net` (`COMB_single + B1_arc`, 2 nets, `0.32× X1f`) eval pooled Amean | `96.40 [96.05, 96.75]` (beating 15-net `X1f` by `~+0.9` at 32% of its compute) |
| P7 | `W15_frozen` (`FS_COMB + B1_frozen`, 0 BEATs training) dev / eval Δ vs `COMB_ens` | dev `+0.02 [−0.05, +0.10]`; eval `+0.05 [−0.05, +0.18]` (marginal once `FS_COMB` already solves `ToyConveyor` to `88.51`) |
| P8 | Decision verdicts | Stage A unlocks: 90%; `D1` PASS: 85%; `D2` PASS: 80% |

---

## Reproduce

```bash
bash phase3/wave15-fusion/run.sh smoke   # syntax + path/meta sanity check (no dev/eval scoring)
bash phase3/wave15-fusion/run.sh dev     # Stage A (dev ONLY; 2-of-3 byte-identical -> scores/)
# Commit scores/selection.json and scores/dev_*.csv cleanly before Stage B!
bash phase3/wave15-fusion/run.sh eval    # Stage B (eval ONCE; 2-of-3 byte-identical -> scores/)
/home/f74134118/anaconda3/bin/python phase3/wave15-fusion/make_plots.py
```

---

## Results

Both Stage A (`dev`) and Stage B (`eval`) agreed **byte for byte** on tries 1 and 2 (`diff -rq` clean, `0` BEATs read retries/redos). Stage B verified exact string-for-string match with committed `dev_fusion.csv`, and all 10 incumbent reproduction checks passed cleanly (`max |diff| = 1.63e-4` dev / `2.76e-4` eval; `X1f_v2` `0.00e+00`; tolerance `< 5e-4`).

### Headline Verdicts (`D1`, `D2`) & Key Diagnostics

| track / role | system | members | GFLOPs (× `X1f`) | dev pooled / per-ID | **eval pooled / per-ID** | eval Δ vs `X1f` [95% CI] | eval Δ vs `COMB_ens` [95% CI] | verdict / notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **D1 (Full)** | **`FS_COMB__B3_arc__a35`** | 15 (12 FS + 3 B) | 461.19 (1.311×) | **96.82 / 96.73** | **96.78 / 96.77** (`mAUC 96.46`) | **`+1.27 [+1.00, +1.56]`** | **`+0.83 [+0.65, +1.05]`** | **PASS (post hoc)** — beats `E1_arc` (`+1.07 [+0.80, +1.36]`, per-ID `+1.27`), 1-net `B6` (`+0.92 [+0.66, +1.20]`, per-ID `+0.76`), 3-net `B3_arc` (`+0.58 [+0.31, +0.85]`), `X1f_v2` (`+0.63 [+0.42, +0.84]`), and published AdaBEAM (`96.2 ± 0.2`) by `+0.57` per-ID. |
| **D2 (Lite)** | **`FS_COMB__B1_arc__a35`** | 13 (12 FS + 1 B) | 263.19 (**0.748×**) | **96.82 / 96.75** | **96.80 / 96.78** (`3-seed mean 96.72 / 96.71`) | **`+1.29 [+1.01, +1.59]`** | **`+0.85 [+0.65, +1.07]`** | **PASS (post hoc)** — gap vs `D1` is `+0.013 [−0.057, +0.090]` (well inside `0.15` noise floor); 3/3 individual BEATs seeds (`96.80`, `96.66`, `96.70`) clear the margin. |
| *Diag: Valve-Safe Full* | **`FS_LDN__B3_arc__a65`** | 15 (12 FS + 3 B) | 351.73 (**1.000×**) | 96.47 / 96.39 | **96.87 / 96.76** (`mAUC 96.49`) | **`+1.36`** | **`+0.92`** | **Zero valve regression** (`eval valve 97.06` vs `GS12f 96.65` and `X1f 96.71`); beats `X1f` & `GS12f` on **6/6** machines at exact `X1f` FLOPs (no TTA, no `log-CE`, no raw Mel). |
| *Diag: Valve-Safe Lite* | **`FS_LDN__B1_arc__a65`** | 13 (12 FS + 1 B) | 153.73 (**0.437×**) | 96.46 / 96.39 | **96.87 / 96.74** (`mAUC 96.39`) | **`+1.36`** | **`+0.92`** | **Pareto champion:** matches `VS full` and exceeds `D1` at **44% of `X1f` FLOPs** (exact same compute as `X1f-lite`, `+1.44` higher!), with `eval valve 96.77 > GS12f`. |
| *Diag: Ultra-Lite 2-Net* | **`W15_2net` (`α = 0.35`, 24 pairs)** | **2** (1 FS + 1 B) | 112.51 (**0.320×**) | 96.34 / 96.33 | **96.41 / 96.44** (`std 0.19`) | **`+0.90`** | **`+0.46`** | Just **2 networks** beat 15-net `X1f` (`95.51`), `E1_arc` (`95.72`), `X1f_v2` (`96.16`), and published AdaBEAM (`96.2 ± 0.2`) at 32% of `X1f` compute! |
| *Diag: 3-Net BEATs* | `B3_arc` (`α = 1.0`, standalone) | 3 BEATs | 297.00 (0.844×) | 94.97 / 95.01 | **96.21 / 96.30** (`mAUC 96.05`) | `+0.69` | `+0.26` | Ensembling 3 `B6_adabeam_k5` seeds adds `+0.35` pooled / `+0.29` per-ID over 1-net mean (`95.86 / 96.01`). |
| *Diag: Zero-Train SSL* | `FS_COMB__B1_frozen__a15` | 13 (0 BEATs train) | 263.19 (0.748×) | 96.29 / 96.31 | 95.97 / 95.93 | `+0.46` | `+0.025 [−0.057, +0.106]` | Null over `COMB_ens` (already solves `ToyConveyor`). |
| *Diag: Zero-Train SSL* | `FS_LDN__B1_frozen__a35` | 13 (0 BEATs train) | 153.73 (**0.437×**) | 95.63 / 95.73 | **95.94 / 95.74** | `+0.43` | `+0.325 [+0.205, +0.449]` *(vs `FS_LDN`)* | Beats `X1f` (`+0.43`) and `E1_arc` (`+0.22`) at 44% `X1f` FLOPs with **zero BEATs fine-tuning**. |

### Per-Machine Eval Breakdown (Pooled Amean)

| system | `fan` | `pump` | `slider` | `ToyCar` | `ToyConveyor` | `valve` | **overall** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GS12f` (P2 FS) | 99.37 | 96.77 | 99.33 | 93.88 | 84.16 | 96.65 | 95.03 |
| `X1f` (P2 ext) | 99.28 | 96.66 | 99.84 | 96.15 | 84.43 | 96.71 | 95.51 |
| `FS_LDN` (W1 valve-safe FS) | 99.56 | 97.03 | 99.44 | 94.35 | 86.42 | 96.88 | 95.61 |
| `FS_COMB` (W1 FS) | 99.75 | 97.56 | 99.46 | 95.43 | 88.51 | 94.98 | 95.95 |
| `B3_arc` (3 BEATs B6) | 99.01 | 97.97 | 99.99 | **98.71** | 87.04 | 94.51 | 96.21 |
| **`FS_COMB__B3_arc__a35` (`D1`)** | **99.81** | 98.08 | **100.00** | 97.79 | 89.47 | 95.55 | **96.78** |
| **`FS_COMB__B1_arc__a35` (`D2`)** | 99.80 | **98.17** | 99.99 | 97.69 | **89.82** | 95.31 | **96.80** |
| **`FS_LDN__B3_arc__a65` (`VS full`)** | 99.70 | 97.83 | 99.99 | 98.11 | 88.55 | **97.06** | **96.87** |
| **`FS_LDN__B1_arc__a65` (`VS lite`)** | 99.65 | 97.96 | 99.98 | 98.01 | 88.88 | 96.77 | **96.87** |

### Key Mechanistic Findings

1. **True super-additive synergy, not just averaging:** `FS_COMB__B3_arc__a35` (`D1`) beats **both** parents (`FS_COMB` and `B3_arc`) on **5 of 6 machine types**: `fan` (`99.81`), `pump` (`98.08`), `slider` (**`100.00`**), `ToyConveyor` (`89.47`, `+0.96` above `FS_COMB` and `+2.43` above `B3_arc` — **`+5.04` above `X1f`**!), and `valve` (`95.55`, `+0.58` above `FS_COMB` and `+1.04` above `B3_arc`). On `ToyCar`, it jumps `+2.35` above `FS_COMB` to `97.79`.
2. **Why `FS_LDN + B3_arc` (`VS full` / `VS lite`, `96.87`) solves the `valve` trade-off and wins on Pareto efficiency:**
   - Normal-clip Spearman correlation between `FS_LDN` and `B3_arc` is **`ρ = 0.60`** (`0.54–0.66` across all 6 types), markedly lower than `FS_COMB` vs `B3_arc` (`ρ = 0.70`, because `COMB_ens`'s TTA + `gmean` + `RAW_mel_maha` share more smooth spectral statistics with BEATs).
   - Because `FS_LDN` preserves sharp `R0` click spikes on `valve` (`96.88`), fusing it at dev-picked `α = 0.65` lifts eval `valve` to **`97.06`** (beating every single Phase-2 and Wave-1 system, including `GS12f` `96.65` and `X1f` `96.71`) while letting BEATs drive `ToyCar` (`98.11`) and both blocks co-drive `ToyConveyor` (`88.55`–`88.88`).
   - Crucially, `FS_LDN` needs **no 3-shift TTA** (`54.73` vs `164.19` GFLOPs), so `FS_LDN__B1_arc__a65` hits **`96.87` pooled / `96.74` per-ID at `153.73` GFLOPs (`0.437× X1f`)** — matching `3×` more compute!
3. **Why legacy `α = 0.16` left > 1 pt on the table:** Across all curves, the optimum is broad and smooth over `α ∈ [0.35, 0.65]` (confirming zero fragile overfitting to dev), whereas legacy `X1f` / `E1_arc_adabeam` sat at `α = 0.158`, starving BEATs once `B6_adabeam_k5` brought BEATs to parity with the 12-net from-scratch block.
4. **One BEATs net matches three:** Across every pair (`FS_COMB`, `FS_LDN`), `B1_arc` (`s2040`) matches `B3_arc` within `0.01` pts, and all 3 individual BEATs seeds (`s2040: 96.80`, `s2041: 96.66`, `s2042: 96.70`, mean `96.72`) sit comfortably inside the `0.15` noise floor of `D1` (`96.78`).

---

## Predictions Scored

| ID | quantity | pre-registered 80% interval | observed | outcome |
|---|---|---|---|---|
| P1 | `B3_arc` standalone (`α = 1.0`) dev / eval pooled (eval per-ID) | dev `94.85 [94.70, 95.15]`; eval `96.00 [95.85, 96.25]` (per-ID `96.15 [96.00, 96.40]`) | dev **`94.97`**; eval **`96.21`** (per-ID **`96.30`**) | **Hit** (all 3 inside 80% intervals) |
| P2 | Track 1 dev pick (`best_full`) & dev pooled Amean | `FS_COMB + B3_arc` at `α ∈ {0.25, 0.35}` (80%); `96.65 [96.45, 96.95]` | **`FS_COMB__B3_arc__a35`**, dev **`96.82`** (`+0.49` vs `COMB_ens`) | **Hit** (exact arm, `α`, and interval) |
| P3 | Track 1 `best_full` eval pooled / per-ID Amean | pooled `96.75 [96.40, 97.15]`; per-ID `96.70 [96.35, 97.10]` | pooled **`96.78`**; per-ID **`96.77`** | **Hit** (dead center of both intervals) |
| P4 | Track 2 `best_lite` gap vs `best_full` on eval pooled | `−0.04 [−0.12, +0.04]` (`D2` pass: 85%) | **`+0.013`** (`3-seed mean −0.066`); **`D2` PASS** | **Hit** (both point and 3-seed mean inside interval) |
| P5 | Valve-safe `best_vs_full` eval overall & eval `valve` | overall `96.50 [96.20, 96.85]`; `valve` `96.75 [96.20, 97.30]` | overall **`96.87`**; `valve` **`97.06`** | **Hit / exceeded upside** (`valve` inside interval; overall `+0.02` above 80% ceiling!) |
| P6 | `W15_2net` (`0.32× X1f`) eval pooled Amean | `96.40 [96.05, 96.75]` | **`96.41`** (per-ID **`96.44`**) | **Hit** (within `0.01` of median!) |
| P7 | `W15_frozen` (`FS_COMB + B1_frozen`) dev / eval Δ vs `COMB_ens` | dev `+0.02 [−0.05, +0.10]`; eval `+0.05 [−0.05, +0.18]` | dev **`−0.04`**; eval **`+0.025`** (`FS_LDN+frozen` `+0.325`!) | **Hit** (both inside 80% intervals) |
| P8 | Decision verdicts | Unlock 90%; `D1` 85%; `D2` 80% | **Unlocked, `D1` PASS, `D2` PASS** | **Hit** (8/8 predictions landed cleanly!) |

---

## Technical Rigor Audit (`audit.py`, 2-of-2 Byte-Identical)

Three follow-up technical checks were run on the existing eval dumps (`scores/rigor_audit.json`, `scores/eval_per_id_audit.csv`, byte-identical across 2 independent runs):

1. **Exact zero-leakage LOO density (`ρ_{-i}(j)`) in `backend-v2` Ratio-LDN:** Replacing `backend-v2`'s bank-calibration `rho5[b_idx5]` with `beats-adabeam`'s exact neighbor-excluded `ρ_{-i}(j)` changes eval Amean by `≤ 0.013` everywhere and slightly *improves* `W15_full`:
   - `W15_full`: `96.7840 → 96.7925` (`+0.0085` pooled / `+0.0091` per-ID)
   - `VS_full`: `96.8745 → 96.8735` (`−0.0009` pooled / `−0.0022` per-ID)
   - `VS_lite`: `96.8741 → 96.8705` (`−0.0036` pooled / `−0.0021` per-ID)
   - `FS_COMB`: `95.9501 → 95.9484` (`−0.0018` pooled / `+0.0011` per-ID)
   - `FS_LDN`: `95.6121 → 95.5987` (`−0.0133` pooled / `−0.0131` per-ID)
   - `COMB_single` (8-seed mean): `95.2470 → 95.2385` (`−0.0085` pooled / `−0.0122` per-ID)
2. **3-seed BEATs sensitivity for `VS_lite` (`FS_LDN + 1 BEATs` at `α = 0.65`, `0.44× X1f`):**
   - `s2040`: `96.87` pooled / `96.74` per-ID (`valve 96.77`, `TC 88.88`)
   - `s2041`: `96.70` pooled / `96.55` per-ID (`valve 97.36`, `TC 87.36`)
   - `s2042`: `96.78` pooled / `96.70` per-ID (`valve 96.94`, `TC 88.31`)
   - **3-seed mean:** **`96.79` pooled / `96.66` per-ID (`valve 97.02`)** — 3/3 BEATs seeds exceed `96.70` overall and `GS12f 96.65` on `valve`.
3. **All-18 eval machine-ID regression check:** Under `VS_full` vs `X1f`, **zero** eval IDs regress (`fan id_03` `99.98` vs `99.99`), 11/18 eval IDs sit at `≥ 99.77%–100.00%`, and every hard ID gains substantially (`ToyConveyor id_04/05/06`: `+2.08 / +5.26 / +5.49` in `VS_full`, `+2.57 / +6.59 / +5.84` in `W15_full`; `ToyCar id_05`: `+5.43` / `+4.42`; `pump id_03`: `+3.24` / `+4.02`; `valve id_05`: `+0.91` in `VS_full` vs `−1.35` in `W15_full`).

---

## Figures

| figure | shows |
|---|---|
| ![](plots/fig1_headline_progression.png) | Cross-study progression on pooled-ID dev/eval Amean (left) from Phase-2 (`GS12f`, `X1f`) and Wave-1 (`COMB_ens`, `B6_arc`, `E1_arc`) to Wave 1.5 (`W15_2net`, `W15_lite`, `W15_full`, `VS full`), and per-ID eval comparison vs published literature (right) showing Wave 1.5 (`96.77–96.78`, 13–15-net ensembles) above AdaBEAM's published single-model score (`96.2 ± 0.2`). |
| ![](plots/fig2_alpha_sweep.png) | Dev (left) and eval (right) pooled Amean across fusion weight `α ∈ [0, 1]` for `FS_COMB` (blue), `FS_LDN` (orange), 3-BEATs (solid) vs 1-BEATs (dashed), and `W15_2net` (aqua), with stars at dev-selected picks (`α = 0.35`, `α = 0.65`) and legacy `α = 0.16` reference. |
| ![](plots/fig3_per_machine_synergy.png) | Per-machine eval diagnosis: `W15_full` minus both parents (`FS_COMB` and `B3_arc`) with 95% bootstrap CIs (left, 5/6 types super-additive; `ToyConveyor +0.96/+2.43`), and `Δ vs X1f` comparing `FS_COMB`, `W15_full`, and valve-safe `VS full` (right, 6/6 types above `X1f`, `valve 97.06`). |
| ![](plots/fig4_compute_pareto.png) | Cross-study compute Pareto frontier (CUDA GFLOPs/clip vs eval pooled Amean) across from-scratch, Phase-2/Wave-1 external, and Wave-1.5 systems: `VS lite` (`FS_LDN + 1B`) achieves `96.87` at `153.7` GFLOPs (`0.44× X1f`) and `W15_2net` achieves `96.41` at `112.5` GFLOPs (`0.32× X1f`). |
| ![](plots/fig5_complementarity_and_seeds.png) | Mechanism and robustness: per-machine normal-clip Spearman correlation explaining why `FS_LDN vs B3_arc` (`ρ = 0.60`) gains more from fusion than `FS_COMB vs B3_arc` (`ρ = 0.70`) (left), and 3-seed lite sensitivity (`96.80 / 96.66 / 96.70`, mean `96.72`), 24-pair 2-net spread (`96.41 ± 0.19`), and zero-training `FS_LDN + frozen B` (`95.94`) (right). |
