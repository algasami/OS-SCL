# ablation/ — phase 1: single-question ablations

> **Status: closed (2026-11-08).** 25 single-question studies plus shared `baselines/` (26 directories total), run between 2026-09-09 and 2026-11-08. Combined and confirmed on fresh seeds in [`../synthesis/`](../synthesis/README.md); follow-up work lives in [`../phase3/`](../phase3/README.md). Project-level summary: [`../RESULTS.md`](../RESULTS.md).

Directories remain flat (`ablation/<study>/`) to preserve script and score-lookup paths (`scores_path.py`). Below, the studies are grouped into the **five chronological waves** in which they were executed.

---

## Wave 1A — Front-End & TFgram Diagnosis (`2026-09-09` – `2026-10-23`)

*Question: Is the paper's `TFgram` branch learning complementary waveform cues, and can raw-waveform branches replace Log-Mel?*
**Outcome:** Established single-seed noise floors (`~1 pt` eval AUC; `>4 pts` on `ToyConveyor`), showed `TFgram` is largely redundant at `n=4`, proved raw waveform branches cannot replace Log-Mel (`−4.9 / −3.3`), and identified an ArcFace margin-warmup optimization trap on single-branch runs (which still stay `−6.8 / −9.1` below Log-Mel).

| study | date | question | verdict / key number |
|---|---|---|---|
| [`baselines/`](baselines/README.md) | 2026-09-18 | Shared baseline runs (`SCLTFSTgramMFN_test`, etc.) | Shared reference CSVs resolved via `scores_path.py`. |
| [`gram-branch-redundancy/`](gram-branch-redundancy/README.md) | 2026-09-09 | Which learned gram branch carries the fusion gain? | Superseded in part by `seed-sweep` (`n=4`): no TFgram arm separates from full `f1`. |
| [`frozen-tfgram/`](frozen-tfgram/README.md) | 2026-09-12 | Is `TFgram` learned, or a fixed random projection? | Confirmed/refined by `seed-sweep` (`n=4`): frozen ties learned within seed noise. |
| [`tfgram-gradient/`](tfgram-gradient/README.md) | 2026-09-16 | Is `TFgram` gradient-starved or constrained? | Mechanism probe feeding `tfgram-redesign`. |
| [`seed-sweep/`](seed-sweep/README.md) | 2026-09-18 | How much of the `f1` / `f4` / frozen spread is seed noise? | Paper `f1` `92.33` dev / `93.32` eval Amean (`n=4`); single-seed noise `~1 pt` (`>4` on `ToyConveyor`). |
| [`tfgram-redesign/`](tfgram-redesign/README.md) | 2026-10-09 | Can a redesigned waveform branch learn what Log-Mel can't? | Mechanism holds; no statistically reliable gain (`+0.18` dev / `+0.28` eval AUC, `p = 0.057 / 0.19`). |
| [`tfgram-linear/`](tfgram-linear/README.md) | 2026-10-09 | Does a linear waveform branch (non-spectrogram) help? | Null — no gain over `f1`. |
| [`no-logmel/`](no-logmel/README.md) | 2026-10-19 | Can the raw-waveform branches replace Log-Mel? | **No:** dropping Log-Mel loses `−4.9` dev / `−3.3` eval. |
| [`margin-warmup/`](margin-warmup/README.md) | 2026-10-20 | Is single-branch mel-free failure an optimization trap? | **Yes (mechanism)**, but `TFgram` alone still trails Log-Mel by `−6.77` dev / `−9.08` eval. |

---

## Wave 1B — Back-End Scoring & Ensembling Foundations (`2026-10-11` – `2026-10-17`)

*Question: Can scoring rules, kNN backends, or ensembling/distillation push OS-SCL past the paper without changing training?*
**Outcome:** **Adopted `S1′ = zR0′ + zK′`** (`+0.65 [+0.53, +0.78]` eval on fresh seeds) and **`E2′ = Σ S1′`**; rejected alternate CE formulas, patch-level kNN, and ensemble distillation.

| study | date | question | verdict / key number |
|---|---|---|---|
| [`scoring-probe/`](scoring-probe/README.md) | 2026-10-11 | Is `eval.py`'s CE rule the right score function? | **Keep `eval.py` (`R0`)**: `R1` and `R3` lose in `16/16` cells. |
| [`ensemble-backend/`](ensemble-backend/README.md) | 2026-10-12 | Can kNN + ensembling take OS-SCL past the paper? | **Adopted `S1′` & `E2′`** (confirmed on fresh seeds in `confirm-seeds`). |
| [`confirm-seeds/`](confirm-seeds/README.md) | 2026-10-13 | Do `S1′` and `E2′` hold on 4 fresh paper-model seeds? | **Adopted:** `S1′` adds `+0.65 [+0.53, +0.78]` eval over `R0`; `E2′` replaces `E1`. |
| [`memory-bank/`](memory-bank/README.md) | 2026-10-13 | Does patch-level (PatchCore-style) kNN beat clip-level? | **No (null):** `−0.72` dev / `−0.22` eval vs `S1′` when fused. |
| [`distill/`](distill/README.md) | 2026-10-13 | Can one net distil the 4-seed ensemble? | **No (null):** mean dev `Δ = −0.05` (needed `≥ +0.30`). |

---

## Wave 1C — Fast Recipe, Waveform Augmentation & Ensembles (`2026-10-17` – `2026-11-04`)

*Question: How do we speed up training safely, and which published add-ons / waveform augmentations / ensemble mixes survive replication?*
**Outcome:** **Adopted `fast-recipe`** (`1.9×` faster, AMP + cached data + lean nets) and **`ao_nogain`** (`--wave_aug_ops noise,shift`, first single net to beat the paper on dev `R0` across `8/8` seeds); rejected `lit-arms` (`aug`, `gate`, `ECA`), `mixed-ensemble` diversity gain, and `trunk-soup`.

| study | date | question | verdict / key number |
|---|---|---|---|
| [`fast-recipe/`](fast-recipe/README.md) | 2026-10-17 | Does AMP + cached data + `--lean 1` preserve accuracy? | **Adopted:** `1.9×` faster, `+0.03` dev / `−0.13` eval AUC (neutral). |
| [`lit-arms/`](lit-arms/README.md) | 2026-10-17 | Do waveform `aug`, Mel gating, or ECA improve the fast recipe? | **None adopted:** `aug` `+0.90` dev failed on eval (`−0.03`); gate & ECA failed on dev. |
| [`aug-ops/`](aug-ops/README.md) | 2026-10-28 | Which waveform-aug op hurts `ToyCar id_05`? | **Adopted `ao_nogain` (`noise,shift`):** `8/8` seeds beat paper dev `R0` (`96.10` AUC). |
| [`mixed-ensemble/`](mixed-ensemble/README.md) | 2026-10-28 | Do mixed model types ensemble better than identical copies? | **No:** ties same-type ensembles at equal size (`+0.06 / +0.05`); `E2′[A8]` `94.78` eval. |
| [`nogain-ensemble/`](nogain-ensemble/README.md) | 2026-11-01 | Does 8× `ao_nogain` beat 8× `la_aug` (`E2′[A8]`)? | Ties on eval (`+0.09 [−0.05, +0.23]`, `94.87` eval); `G8` leads on dev (`94.97`). |
| [`trunk-soup/`](trunk-soup/README.md) | 2026-10-17 | Does weight-averaging forks of one trunk match an ensemble? | **No:** `+0.05` over independent seeds (needed `≥ +0.20`). |

---

## Wave 1D — Post-Processing & Architecture Add-Ons (`2026-11-03` – `2026-11-07`)

*Question: Which remaining scoring rules (TTA, pre-`linear7` pooled kNN) and architecture/loss additions (`spectrum-branch`, `permix`, `timepool-head`) improve on `ao_nogain` + `S1′`?*
**Outcome:** **Adopted `C1 = S1′ + zGmean`** (`+0.21 [+0.14, +0.28]` eval, `8/8` seeds) and **small 3-shift TTA** (`0, ±1%`) for single nets (not ensembles); rejected `permix`, `timepool-head`, and `spectrum-branch` as a single model (kept `sb_spec` only as an ensemble member type).

| study | date | question | verdict / key number |
|---|---|---|---|
| [`tta/`](tta/README.md) | 2026-11-03 | Does averaging time-shifted copies help? | **Adopted for single nets** (`0, ±1%` shifts); **no** on ensembles (`−0.01 / −0.05`). |
| [`pooled-knn/`](pooled-knn/README.md) | 2026-11-05 | Does kNN on the time-mean pre-`linear7` map add to `S1′`? | **Adopted `C1 = S1′ + zGmean`:** eval `+0.21 [+0.14, +0.28]`, `8/8` seeds (`94.09` eval). |
| [`spectrum-branch/`](spectrum-branch/README.md) | 2026-11-03 | Does a whole-clip `\|FFT\|` branch close the `pump` gap? | **No (single model):** dev `pump −0.65` under `R0`; kept `sb_spec` only for ensemble pool. |
| [`permix/`](permix/README.md) | 2026-11-05 | Does PerMix multi-sample perturbation loss beat OS-SCL? | **No:** `S1′` dev AUC `−1.41`, `0/4` seeds positive. |
| [`timepool-head/`](timepool-head/README.md) | 2026-11-06 | Does tying `linear7` over time help? | **No:** dev Amean `−0.21` under `C1`. |

---

## Wave 1E — External Pretraining Entry (`2026-11-06` – `2026-11-08`)

*Question: How does fine-tuned `BEATs_iter3` (AudioSet-2M SSL) perform alone and fused with the from-scratch ensemble?*
**Outcome:** Opened the separate **external-pretraining track**. Weak alone under `zK'` (`92.26` eval), but fusing 3 `bt_arc` nets added `+0.37` to `+0.47` eval (`95.25` in `F1k`).

| study | date | question | verdict / key number |
|---|---|---|---|
| [`beats/`](beats/README.md) | 2026-11-06 | Fine-tuned `BEATs_iter3` (`bt_arc`), alone and fused | **External track:** single `zK'` `92.26` eval (`−1.83` vs `C1`), but `E2′[A8] + ΣzK′[B3]` hits `95.25` eval (`+0.47`). |
