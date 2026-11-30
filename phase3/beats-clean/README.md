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

*(Pending training, extraction, Stage A dev, and Stage B eval.)*
