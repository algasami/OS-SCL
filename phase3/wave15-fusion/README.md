# phase3/wave15-fusion — Fusing Wave-1 From-Scratch & BEATs-AdaBEAM Winners

> **Status: PRE-REGISTERED (Stage 0).**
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

*(Results, Predictions Scored, and Figures will be populated after Stage A and Stage B complete.)*
