# beats-clean — fixing BEATs over-training collapse with differential LR and a shorter horizon

> **Fresh BEATs training (pre-registered before any training run).** The three `bt_clean` BEATs
> networks trained here are fresh; the from-scratch `GS12f` block (`8 fc_nogain + 4 fc_spec`) is the
> fixed Phase-2 ensemble whose eval scores are already seen (phase-3 rule 2).

## Question

The 2026-11-30 codebase audit found that `ablation/beats` (`bt_arc_s2040–42`) severely over-trained
its 90.35 M-parameter `BEATs_iter3` ViT: 10,000 *optimizer* steps × 256 clips (~74.3 epochs) at a
uniform `lr = 1e-4` with no mixup, EMA, or early stopping. By step 6500 `valid_loss` hit `0.00014`
(`valid_acc = 1.000`), collapsing `R0` to `77.49` eval, driving single-model `zK'` down to `92.26`
eval (vs AnoPatch `94.28` and PerMix-BEATs `95.58` at `lr = 1e-5`), and collapsing training-set CE
std to `~1e-7` so `zR0'` exploded to `1e8–1e9` (making `F1` numerically degenerate).

Does fine-tuning `BEATs_iter3` with a **10× gentler backbone LR (`1e-5`), `1e-4` head LR, and a
5× shorter cosine horizon (`2,000` optimizer steps ≈ 14.9 epochs)** — keeping the exact same
architecture (`BEATsASD`), data split, batch size (256), SpecAugment, and ArcFace loss (`s=30, m=0.4`) —
1. recover single-BEATs detection accuracy and eliminate `R0` / `zR0'` CE collapse; and
2. improve `X1f` (`GS12f + 1.5 · Σ BEATs`) when replacing the collapsed `bt_arc` members?

## Recipe (`bt_clean`)

`ablation/beats/train_beats.py`, identical to `ablation/beats` except `--backbone_lr`, `--steps`,
and `--warmup`:

- **Pretrained weights:** `data/pretrained/hf/BEATs_iter3.pt` (sha256 verified by `load_pretrained`).
- **Model:** `BEATsASD` (`ASP -> Linear(1536, 128) -> ArcMarginProduct(s=30, m=0.4)`), `--sdpa 1`,
  `--amp bf16`, `--grad_ckpt 0`.
- **Optimiser & schedule:** AdamW (`wd = 0.01`), `--backbone_lr 1e-5` (pretrained BEATs ViT) and
  `--lr 1e-4` (ASP + FC + ArcFace head), linear warm-up `--warmup 200` steps, cosine decay to `0`
  over `--steps 2000` optimizer steps (`16 × 16 = 256` clips/step ≈ 14.9 epochs; ~3.5–4.5 h/GPU).
  Final step-2000 weights saved as `model.pth` (no EMA, no early-stopping selection bias).
- **Augmentation:** SpecAugment (`--freq_mask 40 --time_mask 80`), training only.
- **Seeds:** `2040, 2041, 2042` (`BEATsASD_bt_clean_s2040..2042`), paired by 95/5 split with
  `bt_arc_s2040–42`.
- **Extraction:** `ablation/beats/extract.py` (fp32, eval mode, batch 32, CRC-verified `.npz`).

## Scoring & Selection (two stages, dev only before eval)

Every score is computed twice in independent processes until byte-identical (`smartlab1` RAM guard).
`GS12f` and incumbent `X1f` (`bt_arc`) are reproduced from the existing `ensemble-g8` dumps and
asserted within `5e-4` Amean of `synthesis/ensemble-g8/scores/ensembles.csv`.

- **Single-model rules** (per ID, 95% `~valid` bank, LOO z-scoring as `ablation/beats/score.py`):
  `S0` (`R0`), `K`, `zKp`, `S1p` (`zR0' + zK'`), `C1b` (`S1p + zGmean`).
- **Ensemble candidates** (replacing `X1f`'s 3 `bt_arc` members with the 3 `bt_clean` members):
  - `X1f_clean` = `GS12f + 1.5 · Σ zKp[bt_clean]` (direct swap into `X1f`'s exact formula)
  - `X1f_clean_S1p` = `GS12f + 1.5 · Σ S1p[bt_clean]` (tests whether uncollapsed BEATs CE now helps in fusion)
  - `X1f_clean_C1b` = `GS12f + 1.5 · Σ C1b[bt_clean]`
  - `X1f_clean_lite` = `GS12f + 4.5 · zKp[best dev bt_clean seed]` (1-BEATs lite analogue of `X1f-lite`)
- **Stage A (`score.py dev`):** Score all single rules and all ensemble candidates on **dev only**.
  Pick `best_single_rule` (highest 3-seed mean dev Amean among `K, zKp, S1p, C1b`), `best_ens`
  (highest dev Amean among `X1f_clean`, `X1f_clean_S1p`, `X1f_clean_C1b`; tie within `0.05` prefers
  simpler `X1f_clean`), and `lite_seed` (highest dev Amean of `GS12f + 4.5·zKp[s]`; tie within `0.05`
  prefers lower seed). Commit `scores/selection.json` and `scores/dev_systems.csv` before Stage B.
- **Stage B (`score.py eval`):** Score eval once with paired clip bootstrap (`2000` draws, seed `0`)
  for `best_ens − X1f`, `X1f_clean − X1f`, `best_ens − GS12f`, and `X1f_clean_lite − X1f`.

## Decision rules (pre-registered)

- **D1 (Single-BEATs recovery & CE health):** Passes if all three hold:
  - (a) 3-seed mean `bt_clean` `zKp` beats `bt_arc` (`90.80` dev / `92.26` eval) by ≥ `+0.50` Amean on both dev and eval;
  - (b) 3-seed mean `bt_clean` `R0` ≥ `88.0` on eval (vs `bt_arc`'s collapsed `77.49`);
  - (c) CE z-score degeneracy is eliminated: `max |zR0'| < 1e4` across all 3 seeds and all test clips (vs `1e9` in `bt_arc`).
- **D2 (Ensemble upgrade over X1f):** Passes if the dev-picked `best_ens` beats incumbent `X1f` (`95.51` eval) with paired 95% clip-bootstrap CI lower bound `> 0` (and beats `GS12f`).

## Predictions (written before training; 80 % intervals)

| ID | quantity | prediction |
|---|---|---|
| P1 | 3-seed mean `bt_clean` `R0` eval Amean | `91.5 [89.0, 93.5]` (vs `bt_arc` `77.49`) |
| P2 | 3-seed mean `bt_clean` `zKp` eval Amean | `93.8 [92.8, 94.8]` (vs `bt_arc` `92.26`) |
| P3 | `max |zR0'|` over all 3 seeds & test clips | `< 500` (eliminates `1e9` explosion: 95%) |
| P4 | `bt_clean` `S1p` beats `zKp` on dev (since `R0` is no longer collapsed) | yes (70%) |
| P5 | `X1f_clean − X1f` eval Amean | `+0.15 [-0.05, +0.35]` (D2 passes: 55%) |
| P6 | `X1f_clean_lite − X1f` eval Amean | `+0.05 [-0.15, +0.25]` |

## Results

> **Verdict: D1 fails (passes (b) only) and D2 fails. Incumbent `X1f` stays.**
> - Cutting the BEATs backbone LR 10× (`1e-5`) and training 5× shorter (`2,000` steps ≈ 14.9 epochs)
>   **rescued `R0` by +8.37 dev / +12.05 eval** (`77.69 → 86.06` dev, `77.49 → 89.54` eval; D1(b) passes)
>   and dropped training-set exact-zero CE 60× (`10–17% → 0.15–0.36%`, median per-ID CE std `~1e-7 → 0.12–0.16`).
> - However, on the easiest ID (`min_id_std = 4.3e-5`), unclipped `max |zR0'|` still reached `4.8e5–8.6e5`
>   (down $10^3\times$ from `1e9`, but failing D1(c) `< 1e4`).
> - Under `zK'`, `bt_clean` scored **89.53 dev / 91.79 eval** against `bt_arc`'s **90.80 / 92.26**
>   (`−1.27` dev / `−0.47` eval; D1(a) fails).
> - The dev-picked ensemble **`X1f_clean`** (`GS12f + 1.5 · ΣzK'`) scored **95.07 dev / 95.32 eval**,
>   **−0.20 [−0.31, −0.09]** below incumbent `X1f` (95.19 / 95.51; D2 fails), while still beating `GS12f`
>   (+0.29 [+0.22, +0.36]).
> - **What this refutes:** `bt_arc`'s uniform `lr = 1e-4` × 74-epoch over-training caused `R0` collapse and
>   `zR0'` explosion, **not** the ~3-point single-BEATs `zK'` gap to PerMix-BEATs (95.58) / AdaBEAM (96.2).
>   Closing that gap requires loss/architecture changes (e.g., PerMix perturbation loss + 100 epochs at `1e-5`,
>   or AdaBEAM sub-band training), not simply shortening `bt_arc`'s schedule.

Stage A (`960df99`) was committed before Stage B ran. Both stages replicated byte for byte across
independent processes; `GS12f` and `X1f` reproduced `synthesis/ensemble-g8` to `≤ 4.4e-5` Amean.

### Single BEATs (3-seed mean Amean, pooled; per-ID in parentheses)

| rule | `bt_arc` dev / eval | `bt_clean` dev / eval | Δ (`bt_clean − bt_arc`) |
|---|---|---|---|
| `S0` (`R0`, CE) | 77.69 / 77.49 | **86.06** (86.98) / **89.54** (89.93) | **+8.37 / +12.05** |
| `K` (raw 1-NN) | 90.30 / 91.97 | 88.37 (89.73) / 92.17 (92.32) | −1.93 / +0.20 |
| `zKp` | **90.80 / 92.26** | 89.53 (89.73) / 91.79 (92.32) | −1.27 / −0.47 |
| `S1p` (`zR0' + zK'`) | 89.38 / 91.69 | 89.18 (89.49) / 91.35 (91.91) | −0.20 / −0.34 |
| `C1b` (dev pick: `S1p + zGmean`) | 90.53 / 91.77 | 89.84 (89.96) / 92.07 (92.49) | −0.69 / +0.30 |

Per-seed `bt_clean` `zKp` / `C1b` eval Amean: `s2040` `91.36 / 91.62`, `s2041` `92.08 / 92.42`, `s2042` `91.93 / 92.16`.
On eval ToyConveyor, `bt_clean` `C1b` reaches `79.6–80.0` (vs `bt_arc` `74.2`, +5.6 pts).

### Ensembles (pooled Amean, per-ID in parentheses; paired 95% CI on eval)

| system | dev Amean | eval Amean | eval Δ vs `X1f` | eval Δ vs `GS12f` |
|---|---|---|---|---|
| `GS12f` (no BEATs) | 95.01 (95.15) | 95.03 (94.80) | −0.49 | — |
| `X1f` (incumbent, 3 `bt_arc` `zK'`) | **95.19** (95.35) | **95.51** (95.35) | — | +0.49 |
| **`X1f_clean`** (dev pick, 3 `bt_clean` `zK'`) | 95.07 (95.23) | 95.32 (95.12) | **−0.20 [−0.31, −0.09]** | +0.29 [+0.22, +0.36] |
| `X1f_clean_S1p` (descriptive) | 95.04 (95.09) | 95.40 (95.28) | −0.11 | +0.38 |
| `X1f_clean_C1b` (descriptive; tied dev at −0.0005) | 95.07 (95.12) | 95.54 (95.44) | +0.03 (within noise) | +0.52 |
| `X1f_clean_lite_B0` (dev pick, 1 `bt_clean` `zK'`) | 95.06 (95.22) | 95.30 (95.11) | −0.21 [−0.33, −0.10] | +0.27 [+0.21, +0.34] |

### Predictions scored

| ID | prediction | outcome | verdict |
|---|---|---|---|
| P1 | `bt_clean` `R0` eval `91.5 [89.0, 93.5]` | `89.54` | inside 80% |
| P2 | `bt_clean` `zKp` eval `93.8 [92.8, 94.8]` | `91.79` | below (over-predicted) |
| P3 | `max |zR0'| < 500` | `864,147` (`min_id_std = 4.3e-5`) | fails |
| P4 | `S1p` beats `zKp` on dev | `89.18` vs `89.53` (no) | fails |
| P5 | `X1f_clean − X1f` eval `+0.15 [-0.05, +0.35]` | `−0.20 [−0.31, −0.09]` | below (D2 fails) |
| P6 | `X1f_clean_lite − X1f` eval `+0.05 [-0.15, +0.25]` | `−0.21 [−0.33, −0.10]` | below |

### Figures

| figure | shows |
|---|---|
| `plots/fig1_single_rules.png` | 3-seed single BEATs pooled Amean bars and individual seed dots (`bt_arc` from `ablation/beats` vs `bt_clean`) across all 5 rules on dev and eval |
| `plots/fig2_ensembles.png` | `GS12f`, incumbent `X1f`, and `X1f_clean` variants (including dev-picked `X1f_clean*` and 1-BEATs `X1f_clean_lite`) on dev and eval |
| `plots/fig3_training_curves.png` | Validation ArcFace CE loss (log scale) and 41-class ID accuracy (with 95–100% zoom) across optimizer steps for `bt_arc` (10k) vs `bt_clean` (2k), showing `bt_arc` over-training collapse (`0.00014` loss / `100%` acc) vs `bt_clean` convergence |
| `plots/fig4_machine_breakdown.png` | Per-machine eval Δ Amean for single BEATs (`bt_clean − bt_arc`: `R0`, `zK'`, `C1b`) and ensembles (`system − X1f`: `zK'`, `S1'`, `C1b`), showing why ToyCar/slider drops drive `X1f_clean`'s loss while `C1b` recovers ToyCar and ToyConveyor |
| `plots/fig5_metric_cis_and_lite_compare.png` | Paired 95% eval bootstrap CIs decomposing `X1f_clean − X1f` across `AUC`, `pAUC` (~3.7× the `AUC` drop), `mAUC`, and `Amean`, alongside cross-study Phase-3 BEATs alternatives (`X1f_clean_lite`, `beats-count` `X1f-lite`, and `beats-router` `R*`) |

