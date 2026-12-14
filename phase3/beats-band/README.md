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

> **Verdict: the stop rule fires on dev. Eval was never scored, and X1f's BEATs rule stays zK′.**
> - **Inside X1f,** every candidate lands within ±0.02 of X1f's dev Amean (95.19). The best is M3 at
>   +0.021 and the selected M1 at +0.017. The pre-registered bar to continue was +0.05.
> - **As a single model,** the pooled-token terms do help one BEATs net. M3 (per-band time mean) is
>   **+0.42 dev** on 3 of 3 seeds (+0.41 to +0.43), most of it on ToyConveyor (+1.56).
> - **Why it doesn't carry over:** about 5 % of that single-model gain survives in the 15-member
>   ensemble. pooled-knn's analogue kept about 40 %.

Dev only, replicated byte for byte across two independent processes. No eval metric of any candidate
exists. `score.py eval` refuses to run while `selection.json` says `stop`.

**Checks.**
- GS12f and X1f reproduce ensemble-g8's committed dev Amean to 4.4e-5.
- X1f[M0], built from the new dumps, equals X1f's dev Amean exactly.
- M0 against ensemble-g8's zK′ vector: s2040 2.1e-11, s2041 1.0e-5, s2042 9.8e-6. This is the amended
  1e-4 bound.
- **Extraction.** Every row of the three dumps matched its GPU checksum on the first verification
  round. P0 (ce, pre, gmean against `ablation/beats`) passed, with a max |Δ| of 1.1e-4.
- **Scoring reads.** No row needed a re-read and no ID needed a redo.
- **Two crashes,** both counted as hardware:
  - in the first extraction, the P0 gate failed on 2 of 3 first tries (te_ce off by up to 0.84);
  - s2042 segfaulted after writing its `DONE` marker.

| candidate | single BEATs, dev Δ vs M0 (3-seed mean; per seed) | X1f[Mi] − X1f, dev | X1f-lite[Mi] − X1f-lite, dev |
|---|---|---|---|
| M1 z(zK′ + zGmean) | +0.20 (+0.23, +0.19, +0.17) | +0.017 (selected by the tie rule) | +0.010 |
| M2 z(zK′ + zGmax) | +0.25 (+0.21, +0.31, +0.23) | +0.017 | +0.008 |
| M3 z(zK′ + zBmean) | **+0.42** (+0.42, +0.41, +0.43) | +0.021 | +0.003 |
| M4 z(zK′ + zBmax) | +0.07 (+0.01, +0.13, +0.06) | −0.007 | −0.022 |
| M5 all four | +0.37 (+0.35, +0.42, +0.34) | +0.009 | +0.001 |

- **Single-model dev Amean:** M0 90.80, best M3 91.22. Per machine, M3 − M0 is:
  - fan +0.36;
  - pump +0.33;
  - slider +0.07;
  - ToyCar +0.13;
  - ToyConveyor **+1.56**;
  - valve +0.10.
- **Inside X1f, M3 − M0 per machine** stays within ±0.1: slider +0.09, ToyConveyor +0.04, the rest within ±0.02.
- **Why the gain vanishes, an interpretation not tested here.**
  - The BEATs block's whole contribution to X1f is +0.18 dev.
  - On ToyConveyor, where the single-model gain sits, one BEATs net scores 69.3 against X1f's 83.3.
  - Raising it to 70.9 still leaves it far below the 12 from-scratch members it is summed with, so it
    barely reorders the ensemble's scores.
- **Compared with AdaBEAM.** Its back-end added +4 points over its own global-kNN baseline; ours adds
  +0.42 over zK′. A likely reason, also untested: our zK′ already sits on a trained ASP + ArcFace head,
  while AdaBEAM's baseline is plain token pooling. So most of what their back-end recovers is already
  in our embedding.

| ID | predicted | got | |
|---|---|---|---|
| B1 | M1 single dev Δ +0.3 [−0.3, +0.9] | +0.20 | hit |
| B2 | M3 single dev Δ +0.4 [−0.4, +1.2] | +0.42 | hit |
| B3 | M2, M4 single dev Δ −0.2 [−0.8, +0.4] each | M2 +0.25, M4 +0.07 | inside the interval, but the sign is wrong. Unlike on the MFN (pooled-knn), max pooling does not hurt BEATs |
| B4 | stop rule fires 25 % | fired | happened, though I had put it at 1 in 4 |
| B5 | X1f eval Δ +0.08 [−0.10, +0.25] | not computed. Dev Δ is +0.02 | — |
| B6 | D1 passes 20 % | not reached | — |
| B7 | best single eval 92.6 [91.8, 93.8] | not computed | — |

**What this means.**
- AdaBEAM's back-end does not improve X1f. The improvement it brings to one BEATs net is real on dev
  (+0.42, every seed) but nearly vanishes inside the ensemble.
- With this, every BEATs-side change tried in phase 3 has come up empty for X1f: routing, gating, and
  scoring. The exception is shrinking the block (X1f-lite).
- **One untested use:** if a *single* BEATs model were ever reported, M3 would be the rule to
  pre-register for it. Its eval number does not exist yet.

## Figures

| file | shows |
|---|---|
| `plots/fig1_single_vs_x1f.png` | headline per candidate (`M1–M5`): dev Δ for one BEATs net (3-seed mean + seed dots) against `X1f[Mi]` and `X1f-lite[Mi]`, with the +0.05 stop line |
| `plots/fig2_machine_m3.png` | headline per machine for `M3`: single-net Δ (3-seed mean + seed dots; ToyConveyor +1.56) against `X1f[M3] − X1f` (all within ±0.1) |
| `plots/fig3_dilution_and_all_rules_by_machine.png` | diagnostic: (A) absolute dev Amean showing `single[M0] → single[M3]` vs `GS12f` and `X1f[M0]` (ToyConveyor still −12.7 pts below `GS12f`; ToyCar leads by +1.0 pt but M3 adds +0.13); (B) single-net dev Δ across all 5 rules (`M1–M5`) per machine, exposing trade-offs (`M4` −0.41 on ToyConveyor, `M2`/`M5` +0.89/+0.84 on pump with `X1f[M5]` −0.02) |
| `plots/fig4_beats_vs_mfn_pooled_knn.png` | cross-study vs `ablation/pooled-knn`: (A) pooling-rule dev Δ on BEATs (`M1–M5`) vs MFN (`C1/C2/C4/C5/C6`), showing max pooling hurts MFN yet helps BEATs while `Bmean` wins on BEATs; (B) single-to-ensemble transfer retention comparing MFN `C1 → G8` (37.4% eval / 7.6% dev) against `BEATs M3 → X1f` (5.0%) and `X1f-lite` (0.7%) vs the 30–50% pre-registered expectation |

## Reproduce

```bash
bash phase3/beats-band/run.sh extract   # 3 GPUs, ~30 min; results/emb (scratch)
bash phase3/beats-band/run.sh dev       # -> scores/dev_rules.csv, selection.json; commit both
bash phase3/beats-band/run.sh eval      # -> scores/systems.csv, bootstrap.json, decisions.json
/home/f74134118/anaconda3/bin/python phase3/beats-band/make_plots.py
```
