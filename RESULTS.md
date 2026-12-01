# Results — OS-SCL reproduction and what came after

The project-level summary. Each number here is copied from the committed `scores/` file or README that
the row names. Arithmetic on those numbers is marked **C**. Detail, pre-registrations and figures live in
the per-study directories: `ablation/` (phase 1), `synthesis/` (phase 2), `phase3/` (after
2026-11-12).

**Metric.** Amean = (AUC + pAUC) / 2, with pAUC at max FPR 0.1, averaged over the 6 machine types of
DCASE 2020 Task 2.
- `eval.py` pools a type's machine IDs into **one** AUC.
- The literature computes AUC per ID and then averages; that is the "per-ID" column.
- The two conventions differ, so compare our numbers to papers on the per-ID column only.

**Compute.** Forward GFLOPs per 10 s clip use `torch.utils.flop_counter` at 2 per MAC and leave out
the feature front end. Params count the modules that run. All of it comes from
`phase3/beats-router/scores/cost.json`, and the per-system totals are **C** sums over members.
- One from-scratch net (`fc_nogain`) is 4.50 GFLOPs and 1.38 M params.
- `fc_spec` is 4.67 GFLOPs and 2.96 M params.
- A BEATs net is 99.00 GFLOPs and 90.91 M params (corrected 2026-11-30 from 89.93 GFLOPs: CPU `FlopCounterMode` silently dropped 9.07 GFLOPs of `sdpa=1` self-attention).

## Headline

| system | external pretraining | members | dev AUC / pAUC | dev Amean | eval AUC / pAUC | eval Amean | per-ID Amean dev / eval | GFLOPs / clip | params | source |
|---|---|---|---|---|---|---|---|---|---|---|
| OS-SCL paper | no | 1 (one reported run) | 95.71 / 90.23 | 92.97 (paper prints 92.96) | — | 93.22 | — (convention not stated) | — | — | `synthesis/final/PUBLISHED.md` |
| Our reproduction, paper recipe (`f1`), R0 | no | 1, mean of 4 seeds | 94.90 / 89.76 | 92.33 **C** | 95.53 / 91.11 | 93.32 **C** | — | 4.50 | 1.38 M (the checkpoint also holds ~80 M unused) | `ablation/seed-sweep/scores/summary.csv` |
| `ao_nogain`, R0 (`eval.py`'s score) | no | 1, mean of 8 seeds | 96.10 / 91.08 | 93.59 | 95.30 / 90.97 | 93.14 | — | 4.50 | 1.38 M | `synthesis/final/scores/summary.csv` (from `ablation/aug-ops`) |
| **Single net, C1ᵀ** (fresh seeds 2060–67) | no | 1, mean of 8 seeds | 96.51 / 91.71 | **94.11** | 96.55 / 92.19 | **94.37** | 94.23 / 94.39 | 13.51 **C** (3 TTA passes) | 1.38 M | `synthesis/final/scores/summary.csv` (from `synthesis/ensemble-g8`) |
| **GS12f** (8 `ao_nogain` + 4 `sb_spec`) — reported from-scratch ensemble | no | 12 | 97.28 / 92.74 | **95.01** | 96.98 / 93.07 | **95.03** | 95.15 / 94.80 | 54.73 **C** | 22.86 M **C** | `synthesis/final/scores/summary.csv` |
| **X1f** = GS12f + 1.5 · ΣzK′ [3 BEATs] — reported system with external pretraining | **yes** (BEATs_iter3, AudioSet-2M SSL) | 15 | 97.40 / 92.98 | **95.19** | 97.30 / 93.72 | **95.51** | 95.35 / 95.35 | 351.72 | 295.58 M **C** | `synthesis/final/scores/summary.csv`; FLOPs `cost.json` (`x1f.flops_total`) |
| **X1f-lite** = GS12f + 4.5 · zK′ [BEATs s2040] (post hoc) | **yes** | 13 | 97.38 / 93.01 | 95.20 | 97.27 / 93.61 | 95.44 | 95.32 / 95.25 | 153.73 **C** (0.437 of X1f) | 113.77 M **C** | `phase3/beats-count/scores/systems.csv` (row `B0_block`) |

**Reading the table.**
- One from-scratch network under the C1ᵀ score beats the paper's eval Amean by +1.15 **C** at the
  mean of 8 fresh seeds, and beats its dev AUC and pAUC.
- The from-scratch ensemble adds +0.66 **C** more on eval. External pretraining (BEATs) adds +0.49 on
  top of that (`synthesis/ensemble-g8`, E7, CI +0.36 to +0.63).
- X1f-lite keeps X1f's eval score within the ~0.15 noise floor at 44 % of its compute.
- **On compute.** BEATs is 84 % of X1f's FLOPs (`cost.json`, `beats_share_flops` 0.844), while the
  12-network from-scratch ensemble costs 0.55 of one BEATs net **C**.

## Published numbers (per-ID convention)

These are copied from `synthesis/final/PUBLISHED.md`, which was checked against the sources on
2026-11-10. Read its caveats first:
- the literature computes per-ID AUC;
- only PerMix, AdaBEAM and ASDKit report several runs;
- scoring rules differ;
- none of the papers states how its checkpoint was chosen.

| system | external pretraining | dev Amean | eval Amean | runs |
|---|---|---|---|---|
| PerMix, TFSTgram-MFN, kNN score (arXiv 2610.31434, unrefereed) | no | 93.44 | 93.97 | 3 seeds |
| OS-SCL as rerun by PerMix (kNN score) | no | 91.75 | 93.16 | 3 seeds |
| OS-SCL paper | no | 92.97 | 93.22 | not stated |
| **ours: C1ᵀ single net, per-ID** | no | **94.23** | **94.39** | 8 seeds |
| **ours: GS12f, per-ID** | no | **95.15** | **94.80** | 1 build of 12 nets |
| PerMix, BEATs_iter3 fine-tuned | yes | 94.49 | 95.58 | 3 seeds |
| AdaBEAM (BEATs + sub-band kNN; TASLP) | yes | 95.6 ± 0.1 | 96.2 ± 0.2 | 5 trials |
| BEATs + multi-branch LoRA (Han et al., TASLP) | yes | 91.08 | 95.01 | not stated |
| AnoPatch (BEATs full fine-tune) | yes | 90.93 | 94.28 | not stated |
| **ours: X1f, per-ID** | yes | **95.35** | **95.35** | 1 build of 15 nets |

**Where we stand.**
- **From scratch.** Our single net and our ensemble are both above every published from-scratch
  number, on both sets.
- **With external pretraining, we are not state of the art.** AdaBEAM is +0.85 on eval **C**, and
  PerMix-BEATs is +0.23 on eval **C**. Both use one fine-tuned BEATs, not an ensemble.
- **Our single BEATs net is weak.** It scores eval 92.26 pooled (`ablation/beats`), about 3 below
  PerMix-BEATs. Follow-up `phase3/beats-clean` tested whether `bt_arc`'s uniform `lr=1e-4` × 74-epoch
  schedule caused this by training 3 fresh seeds at `backbone_lr=1e-5`, head `1e-4`, 2,000 steps (~15 epochs):
  that rescued `R0` (+12.1 eval: 77.49 → 89.54) and cut zero-CE clips 60×, but single `zK'` scored 91.79
  (−0.47 vs `bt_arc`) and `X1f_clean` lost −0.20 [−0.31, −0.09] vs `X1f`. So the ~3-point gap to PerMix-BEATs /
  AdaBEAM is not simply over-training. AdaBEAM's gain comes
  mostly from its sub-band kNN back-end. `phase3/beats-band` added that back-end to
  our BEATs nets. On one net it is +0.42 dev (M3, band mean, 3/3 seeds), but inside X1f it is only
  +0.02, so eval was never scored.

## The MoE question (phase 3)

The suggestion was to make X1f a mixture of experts: run or weight the expensive BEATs expert only
where it helps.
- In this setup, a gate has nothing to learn from. Anomaly labels exist only on the dev test set, and
  dev and eval hold **disjoint machine IDs**.
- So a gate fitted on dev must transfer across machine IDs it has never seen, and a gate fitted on
  normal data has no anomalies to calibrate on.
- Both routes failed, and so did an AdaBEAM-style scoring rule for BEATs (beats-band). What does work is the dense alternative: one BEATs net at the full block weight
  instead of three.

| study | question | verdict | key number |
|---|---|---|---|
| `phase3/beats-router` | Run BEATs only on the machine types where dev says it helps? | **No** (D1, D2, D3 fail) | Dev pick R\* = {pump, ToyCar, valve} keeps 0.578 of X1f's FLOPs but loses on eval, −0.11 [−0.22, −0.03]. Dev and eval disagree on the sign of BEATs' effect on 3 of 6 types. |
| `phase3/beats-count` | Keep X1f's accuracy with 1 or 2 BEATs nets instead of 3? | **Yes, within margin** (post hoc) | X1f-lite: 0.437 of FLOPs, eval 95.44, −0.07 [−0.15, +0.01] vs X1f. Averaged over seed subsets, a second and a third BEATs net add +0.05 and +0.02 eval. |
| `phase3/id-gate` | Can a normal-only proxy (other IDs as stand-in anomalies) tell per ID where BEATs helps? | **No** (D0 fails, stage 1) | proxyAUC = 1.0 on all 41 IDs under every system, so the proxy carries no signal. True per-ID dev Δ spans −0.71 to +2.26. |
| `phase3/beats-band` | Does AdaBEAM-style per-band kNN on BEATs tokens improve X1f? | **No** (stop rule on dev; eval not scored) | Every candidate is within +0.02 of X1f on dev (needs +0.05). On a single BEATs net, band mean is +0.42 dev, +1.56 on ToyConveyor; about 5 % survives in the ensemble. |

## What was adopted

| what | study | effect |
|---|---|---|
| Fast training recipe (AMP, cached data, lean nets) | `ablation/fast-recipe` | 1.9× faster for the paper model, no accuracy change (+0.03 dev / −0.13 eval AUC) |
| S1′ score = zR0′ + zK′ (CE plus 1-NN cosine kNN, z-scored per ID) | `ablation/ensemble-backend`, `ablation/confirm-seeds` | single net eval +0.65 [+0.53, +0.78] over R0 on fresh seeds |
| E2′ ensemble = Σ S1′ over members | `ablation/confirm-seeds` | replaced E1 (sum of R0) as the ensemble rule |
| `ao_nogain` (waveform aug: noise + shift) | `ablation/aug-ops` | first single net to beat the paper's dev numbers under R0, on 8/8 seeds (dev AUC 96.10) |
| C1 = S1′ + zGmean (kNN on the time-mean of the pre-`linear7` map) | `ablation/pooled-knn` | eval +0.21 [+0.14, +0.28], 8/8 seeds |
| C1ᵀ = C1 + small TTA (shifts 0, ±1 %) | `ablation/tta`, `synthesis/single-final` | the final single-net rule; dev +0.10 [+0.01, +0.21] over C1, eval +0.014 [−0.024, +0.051] (unresolved) |
| GS12f, X1f (fixed recipes, scored once on fresh seeds) | `synthesis/grand-ensemble`, `synthesis/ensemble-g8` | the reported systems above |

## What did not work

| study | what | verdict |
|---|---|---|
| `ablation/scoring-probe` | other CE-based score functions (no margin, own machine type only, …) | keep `eval.py`'s rule; R1 and R3 lose in 16/16 cells |
| `ablation/gram-branch-redundancy`, `frozen-tfgram`, `seed-sweep` | is the paper's TFgram branch needed? | at n=4 no TFgram variant separates from the full model; without ToyConveyor every arm is within 0.09 AUC |
| `ablation/tfgram-redesign`, `tfgram-linear` | a waveform branch that is not a spectrogram | mechanism holds, no gain (dev +0.18, eval +0.28 AUC, p = 0.057 / 0.19) |
| `ablation/no-logmel` | drop Log-Mel | −4.9 dev / −3.3 eval |
| `ablation/margin-warmup` | is single-branch failure an optimisation trap? | yes, but TFgram alone stays −6.77 dev / −9.08 eval below Log-Mel alone |
| `ablation/memory-bank` | patch-level (PatchCore-style) kNN | −0.72 dev, −0.22 eval vs S1′ when fused |
| `ablation/distill` | distil the 4-seed ensemble into one net | mean dev Δ −0.05 (needed ≥ +0.30) |
| `ablation/lit-arms` | waveform `aug`, gating, ECA | `aug` +0.90 dev replicates, but eval −0.03 does not; gate and ECA fail on dev |
| `ablation/mixed-ensemble` | mix model types in an ensemble | ties same-type ensembles at equal size (+0.06 / +0.05) |
| `ablation/nogain-ensemble` | 8 `ao_nogain` vs 8 `aug` | eval +0.09 [−0.05, +0.23]; not a new best |
| `ablation/trunk-soup` | weight-average forks of one trunk | +0.05 over independent seeds (needed +0.20) |
| `ablation/tta` (ensembles) | TTA on ensembles | E2′[A8] −0.01, E2′[G8] −0.05 on eval |
| `ablation/spectrum-branch` | whole-clip \|FFT\| branch for pump | dev pump −0.65 under R0 (gate ≥ +0.40); kept only as an ensemble member type (`sb_spec`) |
| `ablation/permix` | PerMix loss on our base | S1′ dev AUC −1.41, 0/4 seeds positive |
| `ablation/timepool-head` | tie `linear7` over time | dev Amean −0.21 under C1 |
| `ablation/beats` (single) | a fine-tuned BEATs as a single model | eval 92.26, −1.83 vs C1 (it helps only in the ensemble: +0.37 eval) |
| `phase3/beats-router`, `phase3/id-gate` | MoE-style routing and gating of BEATs | see the table above |
| `phase3/beats-band` | AdaBEAM-style pooled and per-band token kNN for the BEATs members | X1f +0.02 dev (stop rule); single BEATs +0.42 dev |
| `phase3/beats-clean` | Gentler BEATs fine-tune (`backbone_lr 1e-5`, head `1e-4`, 2k steps) | D1/D2 fail: rescues `R0` (+12.1 eval → 89.54), but single `zK'` −0.47 (91.79) and `X1f_clean` −0.20 [−0.31, −0.09] vs `X1f` |

## Caveats

- **Post hoc systems.**
  - X1f-lite (`phase3/beats-count`) recombines networks whose eval scores had already been seen.
  - X1f's recipe was fixed on dev before its fresh from-scratch members were scored (E7 in
    `synthesis/ensemble-g8`). Its 3 BEATs networks, though, are the ones from `ablation/beats`, whose
    eval scores were seen before X1f existed. Only the from-scratch part of X1f is fresh.
  - A clean X1f-lite claim needs new BEATs seeds.
- **Noise.**
  - Ensemble deltas under ~0.15 Amean are seed noise (`synthesis/ensemble-g8`).
  - A single seed moves by about 1 point of eval AUC, and more than 4 on ToyConveyor
    (`ablation/seed-sweep`).
  - mAUC is a minimum, so deltas under ~2 points are unresolvable.
- **Hardware.**
  - smartlab1's host RAM flips bits. Every phase-2 and phase-3 score was computed by independent
    processes until two agreed byte for byte, and cached float data is range-checked.
  - Full training runs are not bit-reproducible on that host.
- **Metric convention.** Pooled and per-ID Amean differ by up to 0.23 in the headline table (GS12f
  eval: 95.03 pooled, 94.80 per-ID). Only the per-ID column is comparable to the literature.
- **Error mass.** ToyConveyor is the weakest type in every system: X1f Amean 83.26 dev / 84.43 eval,
  against ≥ 93.75 for every other type, and 58 % **C** of X1f's (100 − Amean) on both sets
  (`synthesis/final/scores/machines.csv`).
  - Of the changes that survived replication, the only one made to training was waveform
    augmentation (`ao_nogain`). Everything else is a scoring change or an ensemble.
  - No change to the architecture or the loss survived replication.
