# beats-band — does per-frequency-band kNN on BEATs' tokens improve the BEATs members of X1f?

> **Post hoc (phase-3 rule 2): no network is trained, and the three BEATs nets' eval scores under the
> incumbent rule zK′ have been seen.** The pooled token features scored here have never been scored on
> any set. Selection is on dev; eval is scored once, after `scores/selection.json` is committed.

## Question

X1f scores each BEATs member by zK′: the z-scored 1-NN cosine distance of its 128-d `pre` embedding
(the ASP head's output) to the clip's machine-ID bank. BEAM / AdaBEAM (arXiv 2603.13749, TASLP) keep a
fine-tuned BEATs fixed and change only the kNN back-end. They score kNN on the final token map pooled
over time, globally and **per frequency band**, with mean and max pooling, and fuse the scores. On
DCASE 2020 this raised their dev / eval Amean from 91.6 / 93.0 to 95.6 / 96.2. Most of their gain came
from this back-end.

We have tried only one piece of that back-end on BEATs: the global token mean, added to S1′ (C1b in
`../../ablation/beats`). We never tried it per band, with max pooling, or added to zK′, X1f's actual
BEATs rule. `../../ablation/pooled-knn` ran the same family on the from-scratch MFN's pre-`linear7` map.
There the global time mean won (+0.21 eval single-model), the per-band mean was positive but smaller,
and every max-pooled term hurt.

**Does any pooled-token kNN term, added to zK′, improve X1f?**

## Setup

- **Nets.** `BEATsASD_bt_arc_s2040–42`, final weights, unchanged. They are X1f's BEATs block.
- **Extraction (`extract.py`).**
  - Output: the final BEATs token grid, 62 time × 8 frequency patches × 768. Each frequency patch
    covers 16 of the 128 mel bins.
  - It is pooled four ways:
    - `gmean`: the mean over all 496 tokens;
    - `gmax`: the max over all 496 tokens;
    - `bmean` (8 × 768): per band, the mean over the 62 time patches;
    - `bmax` (8 × 768): per band, the max over the 62 time patches.
  - `ce`, `pre` and `gmean` are re-extracted and checked against `ablation/beats`' dumps (P0).
  - In-RAM checks: the band means average to `gmean`, and the band maxima max to `gmax`.
  - fp32 forward at batch 32, as in `ablation/beats`. Band vectors are stored as fp16.
  - **Integrity layer, added before any scoring (2026-11-27).**
    - Why: the first extraction wrote single `.npz` files of 1.7 GB each, and every whole-file read came
      back different. On three reads of one dump, a different training element was off by 0.09, 0.52 and
      0.002, and `te_bmean` failed its zip CRC every time (most likely a flipped page in the page cache).
      This is smartlab1's host RAM, at a file size no earlier study used.
    - Fix, part 1: every row's checksum (sum and weighted sum in float64 of the stored values) is
      computed **on the GPU** (ECC) and saved.
    - Part 2: rows go straight to disk. Every row is re-read from disk, with the page cache dropped,
      and checked against its checksum; failing rows are recomputed.
    - Part 3: the scorer reads one machine ID at a time and checks every row on read. After scoring, it
      re-checks that nothing changed in RAM during use.
    - The features and rules are unchanged; this changes only how bytes are moved and checked.
- **Feature z-scores**, per member and machine ID. These are the definitions of `../../ablation/pooled-knn/score.py`,
  whose `Bank` is imported, not rewritten:
  - The bank is the ID's training-part clips (`~valid`).
  - Distances are 1-NN cosine on L2-normalised, uncentred vectors.
  - z-statistics come from the bank, scored leave-one-out.
  - zGmean and zGmax are z of the global 1-NN distance.
  - zBmean = z(mean_b z(d_b)), where d_b is the band-b 1-NN distance. zBmax is defined the same way.
- **Candidate BEATs member rules.** Exactly six, fixed here. Every sum is **re-z-scored** on the bank
  (leave-one-out), so each candidate has unit bank variance like zK′. This keeps X1f's per-net weight
  of 1.5 meaning the same thing.

| rule | BEATs member score | what it tests |
|---|---|---|
| M0 | zK′ | incumbent (X1f as committed) |
| M1 | z(zK′ + zGmean) | global token mean (C1's analogue) |
| M2 | z(zK′ + zGmax) | global token max |
| M3 | z(zK′ + zBmean) | per-band kNN, time mean |
| M4 | z(zK′ + zBmax) | per-band kNN, time max |
| M5 | z(zK′ + zGmean + zGmax + zBmean + zBmax) | BEAM-style full back-end |

- **Systems.** X1f[Mi] = GS12f + 1.5 · Σ_B Mi(B). The from-scratch members are unchanged. X1f[M0]
  must reproduce X1f's committed dev and eval Amean (`synthesis/ensemble-g8/scores/ensembles.csv`) to
  ≤ 5e-4, and M0 must equal ensemble-g8's BEATs member vector. **[Amended before any metric was computed:**
  the tolerance on that vector was 1e-6. The re-extracted embeddings differ from `ablation/beats`' by
  up to 1.1e-4 (GPU fp32), and s2041's M0 then differs by 1.04e-5. The bound is 1e-4. All candidates,
  M0 included, are built from the new dumps.**]**
- **Metric.** Amean = mean of AUC and pAUC (%), averaged over the 6 machine types, as in `eval.py`.
  The paired clip bootstrap is `ge.paired_boot`: 2000 draws, seed 0, stratified by machine × ID × label.

## Protocol

1. **Stage dev (`score.py dev`).**
   - Score M0–M5 on dev only, both as BEATs single models (3 seeds) and inside X1f.
   - **Selection:** the candidate M1–M5 with the highest X1f[Mi] dev Amean. A tie within 0.05 goes to
     the lower index.
   - **Stop rule:** if the selected candidate's X1f dev Amean is not at least **+0.05** above X1f[M0],
     the study ends and eval is never scored.
   - Written to `scores/dev_rules.csv` and `scores/selection.json`. Both are **committed before**
     `score.py eval`, which refuses otherwise (git and sha256 check).
2. **Stage eval (`score.py eval`).** Scored once.
   - Every candidate is reported, single and in X1f.
   - **Decisions use only the selected candidate.**

### Decision rule D1 (adopt Mi as X1f's BEATs rule)

All three must hold for X1f[Mi] against X1f[M0]:

- (a) eval Δ Amean ≥ **+0.20**;
- (b) the paired-bootstrap 95 % CI on eval excludes 0 from above;
- (c) as a BEATs single model, Mi − M0 eval Amean > 0 on **≥ 2 of 3** seeds.

**If D1 passes:** X1f′ = X1f[Mi] becomes the best system with external pretraining. X1f-lite[Mi] (B0
alone at block weight 4.5) is reported beside it, descriptively. The from-scratch systems (C1ᵀ, GS12f)
cannot change in this study.

**Descriptive only:**
- per-machine Δ;
- BEATs single-model Mi against AdaBEAM's numbers;
- X1f-lite[Mi];
- every non-selected candidate on eval.

## Predictions (written before anything is computed; 80 % intervals)

**Arithmetic first.**
- **BEATs single, 3-seed mean.** zK′ is 90.80 dev / 92.26 eval. S1′ is 89.38 / 90.53, so BEATs' CE
  term hurts. C1b = S1′ + zGmean is 90.53 / 91.84, which is +1.15 / +1.31 over S1′, most of it on
  ToyConveyor (+4.4 dev). So the global mean does carry information beyond S1′. Some of that probably
  overlaps with what zK′ already has over S1′: zK′ beats C1b on dev by 0.27.
- **BEATs' share in X1f.** The BEATs block carries 4.5 of X1f's 16.5 total weight. Its whole
  contribution is X1f − GS12f = +0.18 dev / +0.48 eval.
- **How single-model gains pass into an ensemble.** In pooled-knn, a single-model gain of +0.21 eval
  became +0.08 in the G8 ensemble, about 40 %. A BEATs single gain of g should reach X1f at roughly
  0.3–0.5 · g.

| ID | quantity | prediction |
|---|---|---|
| B1 | BEATs single dev Δ vs M0, M1 (global mean) | +0.3 [−0.3, +0.9] |
| B2 | BEATs single dev Δ vs M0, M3 (band mean) | +0.4 [−0.4, +1.2] |
| B3 | BEATs single dev Δ vs M0, M2 and M4 (max-pooled) | −0.2 [−0.8, +0.4] each |
| B4 | selected candidate | M3 or M5 40 %, M1 35 %, M2 or M4 10 %; stop rule fires 25 % |
| B5 | X1f[selected] − X1f eval Δ Amean | +0.08 [−0.10, +0.25] |
| B6 | D1 passes | 20 % |
| B7 | best single BEATs rule, eval 3-seed mean Amean | 92.6 [91.8, 93.8]. AdaBEAM's 96.2 is not expected: their fine-tune and global baseline differ |

## Results

*(to be filled after the stages run)*

## Reproduce

```bash
bash phase3/beats-band/run.sh extract   # 3 GPUs, ~30 min; results/emb (scratch)
bash phase3/beats-band/run.sh dev       # -> scores/dev_rules.csv, selection.json; commit both
bash phase3/beats-band/run.sh eval      # -> scores/systems.csv, bootstrap.json, decisions.json
/home/f74134118/anaconda3/bin/python phase3/beats-band/make_plots.py
```
