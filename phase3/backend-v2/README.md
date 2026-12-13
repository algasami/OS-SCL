# phase3/backend-v2 — Zero-Retraining Back-End Scoring Upgrades

> **Status: PRE-REGISTERED (Stage 0, before any scoring).**
>
> **Post-hoc disclosure:** This study re-scores the 12 existing fresh Phase-2 from-scratch networks (`8 × fc_nogain` seeds `2060–2067` and `4 × fc_spec` seeds `2060–2063` from `synthesis/ensemble-g8`). Their eval scores under `C1ᵀ` (`94.37` pooled / `94.39` per-ID) and `GS12f` (`95.03` pooled / `94.80` per-ID) have already been observed. All results here are therefore **post hoc**; a clean confirmation would require newly trained networks under frozen rules.
>
> **Track separation:** Primary candidates, selection, stop rules, and decisions (`D1`, `D2`) belong strictly to the **from-scratch track** (zero external pretraining, no BEATs). A secondary descriptive check (`D3`) adding the three BEATs members (`X1f`) is labeled **WITH EXTERNAL PRETRAINING** and never enters from-scratch tables or decisions.

## Research Question

Can we improve the Phase-2 from-scratch incumbents — single-network **`C1ᵀ`** (`94.11` dev / `94.37` eval pooled Amean; `94.23` / `94.39` per-ID) and 12-network ensemble **`GS12f`** (`95.01` dev / `95.03` eval pooled Amean; `95.15` / `94.80` per-ID) — with **zero GPU training** by fixing four concrete blind spots in the current back-end?

1. **Cross-ID score calibration (Axis A):** Current Gaussian `z`-scoring (`(x − mean) / std` on each ID's LOO bank) assumes symmetric normal tails, whereas `R0` (ArcFace cross-entropy) and `1-NN` cosine distances are strictly positive and heavily right-skewed. Mismatched tails across IDs create large pooling losses relative to per-ID Amean (e.g., dev `pump` `−1.89` on `C1ᵀ` and `−2.43` on `GS12f`; eval `valve` `−1.71` on `C1ᵀ` and `−0.81` on `GS12f`).
2. **Embedding distance geometry (Axis B):** Current kNN uses uncentered isotropic `1-NN` cosine distance (`k = 1`), which is vulnerable to single outlier bank clips, non-uniform local density across operating modes, non-zero per-ID centroids, and anisotropic within-class covariance. We test `k = 5`, ratio/difference Local Density Normalization (LDN), per-ID hypersphere centering, pooled within-class OAS-shrunk ZCA whitening across all 41 IDs (`34,468` bank clips → Mahalanobis distance and whitened 1-NN), and per-ID k-means sub-cluster cosine (`K = 16`).
3. **Ensemble feature upgrades (Axis C):** `GS12f` sums only unshifted `S1′ = zR0′ + zK′`, omitting both `zGmean` (the 512-d pooled pre-`linear7` feature) and 3-shift TTA (`C1ᵀ`), and computing each member's kNN independently rather than in a joint concatenated embedding space. All 12 fresh dumps (`fc_nogain` and `fc_spec`) already contain 3-shift TTA and 512-d `gmean`.
4. **Raw-audio non-ID ToyConveyor probe (Axis D, `tc-raw`):** `ToyConveyor` is by far the weakest machine (`81.12` dev / `83.28` eval for `C1ᵀ`; `83.54` / `84.16` for `GS12f`). Following Wilkinghoff's insight that machine-ID classifiers discard stationary spectral cues that do not aid ID classification, we extract purely raw-audio temporal mean and std of 128-bin log-Mel spectrograms (zero neural network), score per ID via OAS-shrunk Mahalanobis and centered ratio-LDN, and test fusing the best raw probe into `GS12f` at fixed small weights.

---

## Arithmetic First (Known from Committed `scores/`)

Every value below is exact arithmetic from `synthesis/fresh-confirm/scores/single*.csv` and `synthesis/ensemble-g8/scores/{single*,ensembles}.csv` (reproduced and asserted to `< 5e-4` Amean before any new candidate is accepted).

### Overall Incumbents (12 fresh Phase-2 networks)

| system | members | split | AUC | pAUC | mAUC | **Amean (pooled)** | AUC per-ID | pAUC per-ID | **Amean (per-ID)** | gap (pooled − per-ID) |
|---|---|---|---|---|---|---|---|---|---|---|
| `C1ᵀ` (mean of 8) | 8 `fc_nogain` (`2060–67`) | dev | 96.51 | 91.71 | 93.11 | **94.11** (`94.1096`) | 96.57 | 91.90 | **94.23** (`94.2350`) | −0.13 |
| `C1ᵀ` (mean of 8) | 8 `fc_nogain` (`2060–67`) | eval | 96.55 | 92.19 | 92.77 | **94.37** (`94.3686`) | 96.59 | 92.18 | **94.39** (`94.3861`) | −0.02 |
| `GS12f` | 8 `fc_nogain` + 4 `fc_spec` | dev | 97.28 | 92.74 | 94.38 | **95.01** (`95.0079`) | 97.32 | 92.97 | **95.15** (`95.1453`) | −0.14 |
| `GS12f` | 8 `fc_nogain` + 4 `fc_spec` | eval | 96.98 | 93.07 | 93.31 | **95.03** (`95.0251`) | 96.90 | 92.71 | **94.80** (`94.8030`) | +0.22 |
| *`X1f` [external]* | `GS12f` + 3 BEATs × 1.5 | dev | 97.40 | 92.98 | 94.84 | *95.19* (`95.1922`) | 97.44 | 93.25 | *95.35* (`95.3480`) | −0.16 |
| *`X1f` [external]* | `GS12f` + 3 BEATs × 1.5 | eval | 97.30 | 93.72 | 94.31 | *95.51* (`95.5111`) | 97.27 | 93.44 | *95.35* (`95.3538`) | +0.16 |

### Per-Machine Pooling Gaps (Pooled vs Per-ID Amean)

| machine | `C1ᵀ` dev (pooled / per-ID / gap) | `C1ᵀ` eval (pooled / per-ID / gap) | `GS12f` dev (pooled / per-ID / gap) | `GS12f` eval (pooled / per-ID / gap) |
|---|---|---|---|---|
| `fan` | 96.14 / 95.99 (`+0.15`) | 98.46 / 98.41 (`+0.06`) | 97.72 / 97.11 (`+0.61`) | 99.37 / 99.29 (`+0.08`) |
| `pump` | **92.42 / 94.31 (`−1.89`)** | 96.07 / 94.70 (`+1.37`) | **92.98 / 95.41 (`−2.43`)** | 96.77 / 95.36 (`+1.41`) |
| `slider` | 99.17 / 98.81 (`+0.36`) | 99.00 / 98.87 (`+0.13`) | 99.40 / 98.92 (`+0.48`) | 99.33 / 99.00 (`+0.33`) |
| `ToyCar` | 96.59 / 96.19 (`+0.40`) | 94.00 / 93.67 (`+0.33`) | 96.57 / 96.23 (`+0.34`) | 93.88 / 93.33 (`+0.55`) |
| `ToyConveyor` | **81.12 / 80.90 (`+0.22`)** | **83.28 / 83.55 (`−0.27`)** | **83.54 / 83.38 (`+0.16`)** | **84.16 / 84.38 (`−0.22`)** |
| `valve` | 99.22 / 99.20 (`+0.02`) | **95.41 / 97.12 (`−1.71`)** | 99.82 / 99.82 (`+0.01`) | **96.65 / 97.46 (`−0.81`)** |

**Arithmetic ceiling on pure cross-ID calibration (Axis A):**
- Any monotone per-ID calibration leaves per-ID rankings of a single term unchanged (though summing 2–3 calibrated terms can change per-ID rankings slightly via relative tail weighting).
- Fixing dev `pump`'s `−2.43` gap alone is worth at most `2.43 / 6 ≈ +0.41` overall dev Amean on `GS12f` (and `1.89 / 6 ≈ +0.32` on `C1ᵀ`). Fixing eval `valve`'s `−1.71` gap is worth at most `1.71 / 6 ≈ +0.29` on `C1ᵀ` (`0.81 / 6 ≈ +0.14` on `GS12f`). Conversely, notice eval `pump` currently has a **positive** pooling gap (`+1.37` / `+1.41`), so overly aggressive cross-ID equalization can trade away eval `pump` gain for eval `valve` gain.
- **Noise floors** (`run-study`): single-seed eval AUC `~1.0` pt (`> 4` on `ToyConveyor`), `mAUC < ~2.0` pts unresolvable, ensemble Amean `< ~0.15` pts is seed noise.

---

## Data & Inputs

- **Neural dumps (existing, read-only):** `/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb` (`meta.npz` + `train/`, `dev/`, `eval/` for all 8 `SCLTFSTgramMFN_fc_nogain_s{2060..2067}` and 4 `SCLTFSTgramMFN_fc_spec_s{2060..2063}`). All 12 networks have 3 TTA shifts `[0.0, 0.01, -0.01]`, `ce (N, 3)`, `pre (N, 3, 128)` (`fc_nogain`) or `(N, 3, 256)` (`fc_spec`), `gmean (N, 512)`, and `valid (36283,)` bool (34,468 bank clips per network across 41 IDs).
- **Raw log-Mel features (`tc_raw.py` → `results/raw_mel.npz`):** Extracted purely from 128-mel log spectrograms (`Wave2Mel`, `sr=16000, n_fft=2048, hop=512, n_mels=128`, 313 frames). Training clips (`36,283`) are read from `data/cache/train_mel.npy` (path-order verified against `meta.npz`, range-checked `isfinite & |mel| <= 200` with `Wave2Mel` fallback); dev clips (`10,868`) from `data/cache/devtest_mel.npy` mapped by relative path tail to `meta.npz` order; eval clips (`7,103`) computed via single-threaded `dataloader.Wave2Mel(load_wav(...))`. Saved with `save_verified` (`fsync` + page-cache eviction + zip CRC check).
- **All scoring arithmetic runs in `float64`** with single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) for exact determinism under `rep_score`.

---

## Factorized Candidate Menu

All calibration and distance statistics are fit strictly per machine ID `c` on that ID's normal training bank (`(tr_label == c) & ~valid` for per-network rules; all normal training clips `tr_label == c` for multi-network `ENS3_joint_knn` and network-free `RAW_*`, where no single checkpoint `valid` mask applies). Every bank clip is scored **leave-one-out (LOO)** before fitting calibration parameters.

### Incumbents

- **`C1T`** (single-network incumbent, mean over 8 `fc_nogain` seeds `2060–2067`): `zR0′ᵀ + zK′ᵀ + zGmean`, using `CAL0` and uncentered `1-NN` cosine distance (`GEO0_1nn`).
- **`GS12f`** (ensemble incumbent, 12 networks): `Σ_{12 nets} (zR0′ + zK′)` (shift 0, equal weight 1), using `CAL0` and `GEO0_1nn`.

### Axis A — Cross-ID Calibration (applied to `C1T` and `GS12f`)

Given raw query scores `x` and LOO bank scores `ref` (length `N`) for machine ID `c`:

| ID | name | definition |
|---|---|---|
| `CAL0` | Baseline Gaussian `z` | `(x − mean(ref)) / std(ref)` (population std, `ddof=0`). |
| `CAL1_logce` | Log-CE + Gaussian `z` | On CE term (`R0` / `R0ᵀ`) only: apply `log(max(x, 0) + 1e-6)` to query and bank before `CAL0`. kNN terms unchanged (`CAL0`). |
| `CAL2_robust` | Robust IQR scaling | On all terms: `(x − median(ref)) / max(IQR(ref) / 1.3489795, 1e-6)`. *(Uses the Gaussian-consistent σ-equivalent IQR scale `IQR / 1.349`, which is rank-identical to `1.349 * IQR` standalone while matching the unit-variance scale of `CAL0`, `CAL3_probit`, and `RAW_*` in combinations.)* |
| `CAL3_probit` | Tail-preserving empirical-CDF probit | On all terms: sort bank `r_(1) ≤ … ≤ r_(N)` with mid-rank Weibull plotting positions `p_i = rank_i / (N + 1)` and normal quantiles `q_i = Φ⁻¹(p_i)`. Collapse duplicate bank values by mid-rank to strictly increasing knots `(u_1 < … < u_M, q_1 < … < q_M)`. Let `s_rob = max(IQR(ref) / 1.3489795, 1e-6)` (fallback `max(std(ref), 1e-6)` if IQR `< 1e-6`). For `u_1 ≤ x ≤ u_M`, piecewise-linear `interp(x, u, q)`; for `x > u_M`, extrapolate linearly `q_M + (x − u_M) / s_rob`; for `x < u_1`, `q_1 + (x − u_1) / s_rob`. Continuous, strictly monotone, zero saturation/ties for extreme anomalies. |

### Axis B — Embedding Distance Geometry (replaces `1-NN` cosine under `CAL0`)

Applied to `preᵀ` and `gmean` in `C1T`, and to shift-0 `pre` in `GS12f` (keeping `zR0′ᵀ` / `zR0′` unchanged). All inputs are first L2-normalized per clip (`u = x / ||x||₂` in `float64`):

| ID | name | definition |
|---|---|---|
| `GEO1_k5` | `k = 5` cosine mean | Mean of the `k = 5` smallest cosine distances `1 − uᵀ b` to ID `c`'s bank (LOO on bank). |
| `GEO2_ldn_ratio` | Ratio LDN (`k = 5`) | `d_5(x) / max(mean_{j ∈ NN_5(x)} ρ_5(j), 1e-8)`, where `d_5(x)` is mean cosine distance to 5 nearest bank clips and `ρ_5(j)` is bank clip `j`'s LOO `d_5` within ID `c`. |
| `GEO3_ldn_diff` | Diff LDN (`k = 5`) | `d_5(x) − 0.5 · mean_{j ∈ NN_5(x)} ρ_5(j)`. |
| `GEO4_center` | Per-ID centered 1-NN cosine | Compute ID bank mean `μ_c = mean_{b ∈ B_c}(u_b)`, center and re-normalize `û = (u − μ_c) / max(||u − μ_c||₂, 1e-12)`, then 1-NN cosine distance. |
| `GEO5a_maha` | Pooled within-class OAS Mahalanobis | Stack centered bank residuals `u_i − μ_{c(i)}` across all 41 IDs (`34,468` bank clips), fit closed-form Oracle Approximating Shrinkage (`sklearn.covariance.OAS(assume_centered=True)`), eigendecompose `Σ_w = V diag(λ) Vᵀ` (clamp `λ ≥ 1e-10`), form ZCA whitener `W = V diag(λ⁻¹/²) Vᵀ`, and score `|| (u − μ_c) W ||₂`. Bank clips receive exact LOO mean-removal scaling `N_c / (N_c − 1)`. |
| `GEO5b_white_knn` | Pooled whitened 1-NN L2 | Using the same pooled OAS ZCA coordinates `w(x) = (u(x) − μ_c) W` as `GEO5a_maha`, score 1-NN Euclidean distance `min_{j ∈ B_c} ||w(x) − w(b_j)||₂` (LOO on bank). |
| `GEO6_subcluster` | Per-ID k-means sub-cluster cosine | Fit deterministic `KMeans(n_clusters=16, random_state=0, n_init=10, algorithm='lloyd')` on L2-normalized bank `B_c`, L2-normalize the 16 centroids, and score `min_k (1 − uᵀ ĉ_k)`. For bank clip `i` in cluster `k`, use exact LOO centroid `(S_k − u_i) / (n_k − 1)` (or exclude cluster `k` if `n_k = 1`). |

### Axis C — Ensemble Feature Upgrades (on `GS12f`, under `CAL0`)

| ID | name | definition |
|---|---|---|
| `ENS1_gmean` | Add `zGmean` to `GS12f` | `Σ_{12 nets} (zR0′ + zK′ + zGmean)` (shift 0, equal weight 1). |
| `ENS2_c1t` | Full `C1ᵀ` ensemble | `Σ_{12 nets} (zR0′ᵀ + zK′ᵀ + zGmean)` (3-shift TTA on `R0` and `K` + `zGmean` on all 12 members, equal weight 1). |
| `ENS3_joint_knn` | Joint concatenated-embedding kNN | Concatenate L2-normalized shift-0 `pre` across all 12 nets (`8×128 + 4×256 = 2048`-d), L2-normalize, compute 1-NN cosine distance `K_joint` to ID `c`'s full training bank (`tr_label == c`, LOO), and score `Σ_{12} zR0′ + 12 · z(K_joint)`. |

### Axis D — Raw-Audio Non-ID ToyConveyor Probe (`tc-raw`, zero neural network)

Features per clip from 128-bin log-Mel spectrogram (`(128, 313)`): `mel_mean (128,)` and `mel_std (128,)` over time frames. Bank = all training clips `tr_label == c` (LOO).

| ID | name | definition |
|---|---|---|
| `RAW_mel_maha` | Raw `mel_mean` OAS Mahalanobis | Per-ID OAS-shrunk Mahalanobis distance on `mel_mean (128-d)` (with exact `N_c / (N_c − 1)` LOO bank scaling), calibrated per ID with `CAL0`. |
| `RAW_mel_ms_maha` | Raw `[mel_mean, mel_std]` OAS Mahalanobis | Per-ID OAS-shrunk Mahalanobis distance on `[mel_mean, mel_std] (256-d)`, calibrated per ID with `CAL0`. |
| `RAW_mel_ldn` | Raw `mel_mean` centered ratio-LDN | Per-ID centered L2-normalized `mel_mean (128-d)` scored with `GEO2_ldn_ratio` (`k = 5`), calibrated per ID with `CAL0`. |
| `ENS_RAW_w{1,2,4}` | `GS12f + w · best_raw` | Select `best_raw` among `{RAW_mel_maha, RAW_mel_ms_maha, RAW_mel_ldn}` by **dev ToyConveyor pooled Amean** (tie within `0.05` prefers simpler: `RAW_mel_maha` > `RAW_mel_ms_maha` > `RAW_mel_ldn`). Fuse `GS12f + w · best_raw` for `w ∈ {1.0, 2.0, 4.0}`. |

### Combined Winners (`COMB_single`, `COMB_ens`) — Constructed Automatically on Dev

- **`COMB_single`:** Take the highest-dev-pooled-Amean passing candidate from Axis A (requires dev pooled `Δ > 0.0` AND dev per-ID `Δ ≥ −0.05` vs `C1T`) and the highest passing candidate from Axis B (same guard). If both axes pass, compose them into `COMB_single = C1T[best_A, best_B]` and evaluate on dev; otherwise `COMB_single` is redundant.
- **`COMB_ens`:** For each axis `X ∈ {A, B, C, D}`, take the highest-dev-pooled-Amean candidate satisfying dev pooled `Δ > 0.0` AND dev per-ID `Δ ≥ −0.05` vs `GS12f`. If at least 2 axes pass, compose them: start from the passing Axis C base (or `GS12f`), replace kNN distances with passing Axis B geometry, calibrate all terms with passing Axis A calibration, and add passing Axis D `w · cal(best_raw)`.

---

## Selection, Tie-Breakers, Stop Rules & Decision Rules

### Stage A (`dev` only — zero eval access)

1. **Incumbent check:** Assert exact reproduction (`max |diff| < 5e-4` Amean) of all 8 `C1T` seeds and `GS12f` on dev against committed `synthesis/fresh-confirm/scores/` and `synthesis/ensemble-g8/scores/`.
2. **Pick `best_single`:** Among `{C1T, Axis A (3), Axis B (7), COMB_single (if distinct)}`, retain only candidates with dev per-ID Amean `Δ ≥ −0.05` vs `C1T` (`94.2350`). Choose the candidate maximizing **dev pooled Amean**; any tie within `0.05` Amean selects the simpler rule in fixed simplicity order:
   `C1T` < `CAL1_logce` < `CAL2_robust` < `CAL3_probit` < `GEO1_k5` < `GEO4_center` < `GEO2_ldn_ratio` < `GEO3_ldn_diff` < `GEO5a_maha` < `GEO5b_white_knn` < `GEO6_subcluster` < `COMB_single`.
3. **Pick `best_ens`:** Among `{GS12f, Axis A (3), Axis B (7), Axis C (3), Axis D ENS_RAW_w{1,2,4}, COMB_ens (if distinct)}`, retain only candidates with dev per-ID Amean `Δ ≥ −0.05` vs `GS12f` (`95.1453`). Choose the candidate maximizing **dev pooled Amean**; any tie within `0.05` Amean selects the simpler rule in fixed simplicity order:
   `GS12f` < `CAL1_logce` < `CAL2_robust` < `CAL3_probit` < `GEO1_k5` < `GEO4_center` < `GEO2_ldn_ratio` < `GEO3_ldn_diff` < `GEO5a_maha` < `GEO5b_white_knn` < `GEO6_subcluster` < `ENS1_gmean` < `ENS2_c1t` < `ENS3_joint_knn` < `ENS_RAW_w1` < `ENS_RAW_w2` < `ENS_RAW_w4` < `COMB_ens`.
4. **Eval unlock / Stop rule:** Stage B (`eval`) unlocks if and only if **AT LEAST ONE** of:
   - `best_single` beats `C1T` (`94.11`) by **`≥ +0.10`** pooled dev Amean (per-ID `Δ ≥ −0.05`), **OR**
   - `best_ens` beats `GS12f` (`95.01`) by **`≥ +0.05`** pooled dev Amean (per-ID `Δ ≥ −0.05`), **OR**
   - Best `ENS_RAW_w*` beats `GS12f` dev **ToyConveyor** pooled Amean (`83.54`) by **`≥ +0.50`** with overall dev pooled Amean `Δ ≥ −0.05`.
   If none of the three holds, `stop = true` and **eval is never scored**.
5. **Commit gate:** Write `scores/dev_candidates.csv`, `scores/dev_machines.csv`, `scores/dev_raw.csv`, and `scores/selection.json` (recording SHA-256 hashes of all dev CSVs). Commit them cleanly before running Stage B.

### Stage B (`eval`, scored once after commit gate)

`score.py eval` refuses to run unless `scores/selection.json` and `scores/dev_candidates.csv` are tracked, unmodified in `HEAD`, match their SHA-256, and `stop == false`. It asserts dev reproduction against `dev_candidates.csv`, asserts eval incumbent reproduction (`< 5e-4` vs `synthesis/ensemble-g8/scores/`), and computes paired stratified clip-bootstrap 95% CIs (`2,000` draws, seed `0`, stratified on `(machine, id, y)`).

- **D1 (Single-net adoption — from-scratch track):** `best_single` replaces `C1T` (`94.37` pooled / `94.39` per-ID eval) iff ALL of:
  1. `best_single != C1T` and pooled eval Amean `Δ > 0`
  2. Paired clip-bootstrap 95% CI lower bound `> 0` on pooled eval Amean
  3. `≥ 6 / 8` fresh `fc_nogain` seeds positive on pooled eval Amean
  4. Per-ID eval Amean `Δ ≥ 0`
- **D2 (Ensemble adoption — from-scratch track):** `best_ens` replaces `GS12f` (`95.03` pooled / `94.80` per-ID eval) iff ALL of:
  1. `best_ens != GS12f` and pooled eval Amean `Δ > 0`
  2. Paired clip-bootstrap 95% CI lower bound `> 0` on pooled eval Amean
  3. Per-ID eval Amean `Δ ≥ 0`
- **D3 (Descriptive external-pretraining check — `X1f`, secondary only):** If Stage B runs and `best_ens != GS12f`, evaluate `X1f_v2 = best_ens + w_B · Σ_{3 BEATs} zK′` (with `w_B = 1.5 · (n_fs_terms / 24)` preserving `X1f`'s `r = 0.375` BEATs share; also reproducing `X1f` to `< 5e-4`). Reported strictly as **WITH EXTERNAL PRETRAINING**; does not affect D1 or D2.

---

## 80% Predictions (Written Before Any Scoring)

| quantity | 80% interval | reasoning |
|---|---|---|
| Axis A (`CAL3_probit` / `CAL2_robust`) dev `pump` pooling gap recovery on `GS12f` (from `−2.43`) | `[+0.80, +2.00]` pts on dev `pump` (`[+0.08, +0.30]` overall dev Amean) | Mapping each ID's skewed `R0` and `1-NN` bank onto a common normal body directly eliminates cross-ID scale/skew mismatch on dev `pump`. |
| Axis A (`CAL3_probit` / `CAL2_robust`) eval Δ on `C1T` / `GS12f` (if unlocked) | `C1T`: `[−0.05, +0.25]`; `GS12f`: `[−0.15, +0.15]` | Eval `valve` (`−1.71` / `−0.81`) should recover, but eval `pump` currently has a `+1.37` / `+1.41` positive pooling gap that equalizing IDs may partially give back. |
| Axis B best geometry Δ on dev pooled Amean (`C1T` / `GS12f`) | `C1T`: `[+0.05, +0.35]`; `GS12f`: `[+0.00, +0.20]` | Pooled OAS whitening (`GEO5a`/`GEO5b`) or `k=5`/LDN should reduce `1-NN` sensitivity to single normal outliers, with larger gains on single nets than on the 12-net ensemble. |
| Axis C (`ENS2_c1t` vs `GS12f`) dev pooled Amean Δ | `[+0.05, +0.25]` | Adding `zGmean` + 3-shift TTA helped single nets by `+0.5`–`+0.7`, though `pooled-knn` showed only ~10–25% of single-net `zGmean` gain survives in an 8-net ensemble. |
| Axis D standalone `RAW_mel_maha` dev Amean (all 6 machines / `ToyConveyor`) | all 6: `[72.0, 82.0]`; `ToyConveyor`: `[72.0, 83.0]` | Pure 128-d log-Mel mean Mahalanobis is weak on transient machines (`valve`, `slider`) but competitive on stationary broadband `ToyConveyor`. |
| Axis D `ENS_RAW` dev `ToyConveyor` Δ vs `GS12f` (`83.54`) | `[+0.10, +1.50]` (overall dev Δ `[−0.10, +0.25]`) | Even if raw spectral Mahalanobis trails `GS12f` standalone, its errors are nearly orthogonal to the 41-way ID classifier on `ToyConveyor`. |
| Eval unlock probability | ~85% (likely unlocked via Axis A dev `pump` + Axis C `ENS2_c1t`) | Multiple independent mechanisms target documented dev gaps, though eval generalization (D1/D2) is genuinely uncertain (`~40–60%`). |

---

## Reproduce

```bash
bash phase3/backend-v2/run.sh raw    # extract verified results/raw_mel.npz (CPU, ~1-2 min)
bash phase3/backend-v2/run.sh dev    # Stage A (dev only, replicated byte-identical -> scores/)
# Commit scores/selection.json and scores/dev_*.csv cleanly before Stage B
bash phase3/backend-v2/run.sh eval   # Stage B (eval once, replicated byte-identical -> scores/)
```

## Results

*(Pending Stage A and Stage B execution.)*

## Figures

*(To be generated via `make_plots.py` after scoring completes.)*
