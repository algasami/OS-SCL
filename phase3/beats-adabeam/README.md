# beats-adabeam — intermediate BEATs layers, Local-Density Normalization, and standalone AdaBEAM + DMM

> **External-pretraining track only.** Every model and ensemble in this study uses `BEATs_iter3`
> (AudioSet-2M SSL pretraining) and stays strictly on the external-pretraining track; from-scratch
> headline systems (`C1ᵀ`, `GS12f`) cannot change here.
>
> **Post-hoc / freshness disclosure (phase-3 rule 2):**
> - The six fine-tuned BEATs checkpoints (`bt_arc_s2040–42`, `bt_clean_s2040–42`) and the 12
>   from-scratch `GS12f` members have already had their eval scores observed under earlier rules
>   (**post hoc**).
> - **Frozen `BEATs_iter3`** (`data/pretrained/hf/BEATs_iter3.pt`, 0 training steps) has **never**
>   been evaluated on dev or eval in this repository (fresh zero-shot external-pretraining model), and
>   none of the intermediate-layer (`L6, L8, L10`) features or LDN/DMM scoring rules have been scored
>   on any split. All candidate selection is strictly dev-only; eval is scored at most once after
>   committing `scores/selection.json` and `scores/dev_*.csv`.

## Question

In `phase3/beats-band`, adding layer-12 per-band kNN (`zBmean`) to `zK'` gained only **+0.42** dev
Amean on a single `bt_arc` BEATs net (`90.80 → 91.22` pooled dev; ToyConveyor `+1.56`) and only
**+0.021** inside `X1f` (firing the `+0.05` dev stop rule). By contrast, AdaBEAM
(`arXiv:2603.13749`, TASLP) jumped from **91.6 / 93.0** (global kNN+LDN) to **95.6 / 96.2** per-ID
dev / eval Amean (`+4.0` dev / `+3.2` eval) using a single BEATs backbone and a training-free
sub-band kNN back-end.

Why was our `beats-band` gain `10×` smaller? `beats-band` omitted three key ingredients:
1. **Frozen & intermediate BEATs layers `{6, 8, 10, 12}`:** `bt_arc` and `bt_clean` were fine-tuned
   for 41-way machine-ID classification, which collapses layer-12 intra-ID acoustic structure
   (especially on `ToyConveyor`, where IDs share near-identical acoustics). Earlier transformer layers
   and the frozen pretrained `BEATs_iter3` backbone preserve general spectro-temporal structure.
2. **Local-Density Normalization (LDN):** raw cosine 1-NN distance ignores non-uniform density across
   normal operating modes within an ID. Normalizing each query's $k$-NN distance by its neighbors'
   local reference density $\rho$ (`ratio` $d / (\rho + \varepsilon)$ and `diff` $d - 0.5\rho$,
   with $K_{\text{ldn}}=5$) corrects dense-vs-sparse sub-cluster bias.
3. **Standalone sub-band BEAM + Dynamic Mean-Max (DMM) fusion:** `beats-band` always added band kNN
   at 50% weight to `zK'` (an over-trained ArcFace head embedding) instead of scoring standalone
   sub-band mean + max pooling (`B2..B8`) and DMM fusion (`mean` and elementwise `max` of
   standardized mean/max sub-band views).

**Can combining (a) frozen/intermediate BEATs layers, (b) exact LOO LDN, and (c) standalone BEAM +
DMM fusion substantially improve single-BEATs detection and/or upgrade `X1f`?**

## Setup

### Models (7 total)

| family | checkpoints | training | reference bank |
|---|---|---|---|
| `frozen` | `data/pretrained/hf/BEATs_iter3.pt` (SHA-256 verified) | 0 steps (zero-shot) | **100%** of ID's training clips (never trained or validated on any clip, matching `ablation/memory-bank`'s `imagenet_mel` convention; a descriptive 95%-bank check using `seed=2040` `~valid` is also logged) |
| `bt_arc` | `BEATsASD_bt_arc_s204{0,1,2}` (`/home/f74134118/OS-SCL-beats/check_points/`) | 10k steps, `lr=1e-4` | 95% `~valid` training split (replayed from `config.json`) |
| `bt_clean` | `BEATsASD_bt_clean_s204{0,1,2}` (`check_points/`) | 2k steps, `backbone_lr=1e-5`, `lr=1e-4` | 95% `~valid` training split (replayed from `config.json`) |

### Multi-Layer Feature Extraction (`extract.py`)

- **Single forward pass per clip:** `BEATs_iter3` uses `layer_norm_first=False` (DeepNorm post-LN,
  12 encoder layers, `sdpa=1`). Calling `b.encoder(x, padding_mask=None, layer=11)` returns all 12
  layer outputs in `layer_results[1..12]` in one pass (verified at startup: `layer_results[12]`
  matches `b.encoder(x, padding_mask=None, layer=None)` to `< 1e-5`).
- **Extracted layers:** 1-indexed transformer layers **`L6, L8, L10, L12`** (token grid
  `62 time × 8 freq × 768`, 16 mel bins per band). Per layer, store:
  - `L{L}_gmean` `(n, 768)` fp32 — global mean over all 496 tokens
  - `L{L}_gmax` `(n, 768)` fp32 — global max over all 496 tokens
  - `L{L}_bmean` `(n, 8, 768)` fp16 — per-band mean over the 62 time patches
  - `L{L}_bmax` `(n, 8, 768)` fp16 — per-band max over the 62 time patches
- **Fine-tuned head outputs:** for `bt_arc` and `bt_clean`, also extract `ce` `(n,)` fp32 and `pre`
  `(n, 128)` fp32 from `L12`.
- **P0 verification:**
  - `bt_arc`: assert `ce`, `pre`, `L12_gmean` match `/home/f74134118/OS-SCL-beats/ablation/beats/results/emb`
    to `< 1e-3` max abs diff, and `zK'` matches `ensemble-g8`'s BEATs vector to `< 1e-4`.
  - `bt_clean`: assert `S0` and `zK'` Amean match `phase3/beats-clean/scores/singles.csv` to
    `< 5e-4` (and raw dump `< 1e-3` if present).
- **`smartlab1` RAM integrity:** exact ECC-GPU float64 row-checksum layer from
  `phase3/beats-band/extract.py` — memmap straight to disk, periodic `fsync` + `POSIX_FADV_DONTNEED`,
  full disk verification with up to 4 recompute rounds, and per-ID checksum verification before and
  after scoring in `score.py`, wrapped by 2-of-3 byte-identical replicated scoring (`run.sh`).

### Exact Zero-Leakage LOO kNN & LDN Definitions

Per checkpoint and machine ID $c$, let $B = \{b_1, \dots, b_M\}$ be the reference bank (L2-normalized
vectors; for `B8_adabeam_center`, the bank mean $\mu_B = \frac{1}{M}\sum_j b_j$ is subtracted from
both $B$ and test queries before L2 normalization). Cosine distance is
$\delta(u, v) = \max(0, 1 - \langle \hat{u}, \hat{v}\rangle)$ in `float64` (per-band dot products in
`float32` matching `ablation/pooled-knn`, converted to `float64` before LDN and z-scoring).

- **$k$-NN distance:** $d_k(q) = \frac{1}{k}\sum_{j \in N_k(q)} \delta(q, b_j)$.
- **Local density ($K_{\text{ldn}} = 5$):** for a test query $q$, each bank clip $j$'s local density
  is $\rho(j) = \frac{1}{K_{\text{ldn}}}\sum_{m \in N_{K_{\text{ldn}}}(b_j; B\setminus\{j\})} \delta(b_j, b_m)$,
  and $\bar{\rho}_k(q) = \frac{1}{k}\sum_{j \in N_k(q)} \rho(j)$.
- **Exact zero-leakage LOO on the bank:** when scoring bank clip $i \in B$ to fit per-ID z-score
  statistics $(\mu, \sigma)$, clip $i$ is excluded from **both** its own $k$-NN neighborhood
  $N_k^{\text{LOO}}(i) \subset B \setminus \{i\}$ **and** every neighbor $j$'s $K_{\text{ldn}}$-NN
  density neighborhood $\rho_{-i}(j)$ (computed exactly via the top $K_{\text{ldn}}+1$ bank
  neighbors of $j$).
- **LDN transforms:**
  - `none`: $r(q) = d_k(q)$
  - `ratio`: $r(q) = d_k(q) / (\bar{\rho}_k(q) + 10^{-6})$
  - `diff`: $r(q) = d_k(q) - 0.5\,\bar{\rho}_k(q)$
- **Band & multi-layer standardization:** every sub-band score is z-scored per band on the LOO bank,
  averaged over the 8 bands, and re-z-scored on the LOO bank:
  $z_{\text{band}} = z(\frac{1}{8}\sum_{b=0}^{7} z(r_b))$. Every multi-term fusion (`B4..B9`,
  `Lmulti`) is likewise re-z-scored on the LOO bank so every candidate has unit bank variance.
  For `Lmulti`, a rule is evaluated on each of `L6, L8, L10, L12`, averaged, and re-z-scored on the
  LOO bank.

## Factorized Candidate Menu & Dev-Only Selection (Stage A)

All metrics are reported under **both pooled** (`eval.py`) and **per-ID** (DCASE literature)
conventions (`AUC, pAUC, mAUC, Amean, AUC_perID, pAUC_perID, Amean_perID`). In Stage A (`score.py dev`),
only the 23 dev machine IDs are read and scored; the 18 eval IDs are never touched.

### Part 1 — Model × Layer Scan

Fixed rule: `BEAM_mean_LDN` (`B2_beam_mean`: per-band `bmean`, $k=1$ cosine + ratio LDN
$K_{\text{ldn}}=5$). Evaluate `L6, L8, L10, L12, Lmulti` for each family (`frozen`, 3-seed mean
`bt_arc`, 3-seed mean `bt_clean`).

- **Pick `best_layer[fam]`:** highest pooled dev Amean per family.
- **Tie-breaker (within `0.05` pooled dev Amean):** prefer a single layer over `Lmulti`; among
  single layers, prefer the higher layer index (`L12 > L10 > L8 > L6 > Lmulti`).

### Part 2 — AdaBEAM Backend Progression

Evaluate on `(fam, best_layer[fam])` for `frozen`, `bt_arc`, and `bt_clean`, plus `(bt_arc, L12)`
as a direct `beats-band` baseline comparison:

| rule | definition (each re-z-scored on LOO bank) | what it tests |
|---|---|---|
| `B0_global` | Global `gmean`, 1-NN cosine (`none`) | plain global token kNN baseline |
| `B1_global_ldn` | Global `gmean`, 1-NN cosine + ratio LDN ($K_{\text{ldn}}=5$) | effect of LDN alone |
| `B2_beam_mean` | Sub-band `bmean`, 1-NN cosine + ratio LDN | sub-band BEAM (mean pooling) |
| `B3_beam_max` | Sub-band `bmax`, 1-NN cosine + ratio LDN | sub-band BEAM (max pooling) |
| `B4_dmm_mean` | `z(B2_beam_mean + B3_beam_max)` | AdaBEAM mean-fusion DMM |
| `B5_dmm_max` | `z(max(B2_beam_mean, B3_beam_max))` | AdaBEAM elementwise max-fusion DMM |
| `B6_adabeam_k5` | `B4_dmm_mean` with $k=5$ kNN + ratio LDN ($K_{\text{ldn}}=5$) | $k=5$ vs $k=1$ neighborhood |
| `B7_adabeam_diff` | `B4_dmm_mean` with diff LDN ($d - 0.5\rho$, $k=1$) | additive vs ratio LDN |
| `B8_adabeam_center` | `B4_dmm_mean` with per-ID bank-mean centering before L2 norm | centering effect |
| `B9_adabeam_plus_zKp` | *(fine-tuned `bt_arc`, `bt_clean` only)* `z(best_of(B2..B8) + zKp)` | adding ArcFace `zK'` back to best AdaBEAM |

- **Per-family `best_rule[fam]`:** highest pooled dev Amean among `B0..B8` (`frozen`) or `B0..B9`
  (`bt_arc`, `bt_clean`) at `best_layer[fam]`; tie within `0.05` prefers lower rule index
  (`B0 < B1 < ... < B9`). (For `B9`, `best_of(B2..B8)` uses the same `0.05` lower-index tie rule.)
- **Overall `best_single`:** across all `(fam, best_layer[fam], rule)` candidates, highest pooled
  dev Amean subject to **no per-ID dev regression vs `bt_arc zK'`** (`per-ID dev Amean ≥ 91.10`,
  using the exact recomputed `bt_arc zK'` baseline). Tie within `0.05` pooled dev Amean among
  eligible candidates prefers simpler rule (lower index `B0..B9`), then `frozen` over 3-seed
  fine-tuned (`frozen < bt_clean < bt_arc`).

### Part 3 — Ensemble Integration (`X1f` Upgrade)

Reproduce `GS12f` and incumbent `X1f` from `/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb`
(assert `≤ 5e-4` pooled Amean vs `synthesis/ensemble-g8/scores/ensembles.csv`). Every BEATs term is
LOO-z-scored per ID (unit bank variance), keeping the per-member weight `1.5` / block weight `4.5`
commensurate with `X1f`:

| ensemble | formula | BEATs nets | GFLOPs / clip (**C**) | % of `X1f` FLOPs |
|---|---|---:|---:|---:|
| `E0_X1f` | `GS12f + 1.5 · Σ zKp[bt_arc]` (incumbent) | 3 | 351.72 | 100.0 % |
| `E1_arc_adabeam` | `GS12f + 1.5 · Σ best_rule[bt_arc]` | 3 | 351.72 | 100.0 % |
| `E2_clean_adabeam` | `GS12f + 1.5 · Σ best_rule[bt_clean]` | 3 | 351.72 | 100.0 % |
| `E3_frozen_adabeam` | `GS12f + 4.5 · best_rule[frozen]` (0 training!) | 1 | 153.73 | 43.7 % |
| `E4_hybrid_arc_frozen` | `GS12f + 1.5 · Σ zKp[bt_arc] + 2.25 · best_rule[frozen]` | 4 | 450.72 | 128.1 % |
| `E5_hybrid_lite` | `GS12f + 2.25 · zKp[bt_arc_s2040] + 2.25 · best_rule[frozen]` | 2 | 252.73 | 71.9 % |

- **Pick `best_ens`** among `E1..E5`: highest pooled dev Amean subject to **per-ID dev Δ ≥ `−0.05`
  vs `E0_X1f`** (`95.35` per-ID dev).
- **Tie-breaker (within `0.05` pooled dev Amean among eligible candidates):** prefer fewer BEATs nets
  (`E3 [1] < E5 [2] < E1 [3] = E2 [3] < E4 [4]`), then simpler BEATs rule (lower `B` index), then
  lower `E` index.

## Stop Rules, Commit Gate & Eval Decision Rules

- **Stage A → Stage B Unlock (Stop Rule):** Stage B (`eval`, scored once) runs **if and only if**
  at least one of the two gates clears on dev:
  1. **Single gate:** `best_single` beats `bt_arc zK'` (`90.80` pooled / `91.10` per-ID dev) by
     **≥ `+0.50` pooled dev Amean** AND **≥ `+0.45` per-ID dev Amean**; **OR**
  2. **Ensemble gate:** `best_ens` beats `E0_X1f` (`95.19` pooled / `95.35` per-ID dev) by
     **≥ `+0.05` pooled dev Amean** AND **≥ `−0.05` per-ID dev Amean**.
  Otherwise `selection.json` sets `stop = true`, the study ends on dev, and `score.py eval` refuses
  to run.
- **Commit Gate:** before `score.py eval` runs, `scores/selection.json`, `scores/dev_layers.csv`,
  `scores/dev_backends.csv`, and `scores/dev_ensembles.csv` must be cleanly committed in git, and
  `score.py eval` verifies clean git status + matching SHA-256 hashes.
- **Stage B Evaluation & Paired Bootstrap:** score eval once with paired stratified clip bootstrap
  (`2,000` draws, seed `0`, stratified by `machine × id × label`) for both pooled and per-ID Amean.
- **Decision Rule D1 (Single BEATs Adoption):** passes if `best_single` beats `bt_arc zK'` on eval
  by **≥ `+0.50` pooled Amean** AND **≥ `+0.50` per-ID Amean**, with paired clip-bootstrap 95% CI
  lower bound `> 0` on pooled eval Amean.
- **Decision Rule D2 (Ensemble Adoption):** passes if `best_ens` beats `E0_X1f` (`95.51` pooled /
  `95.35` per-ID eval) with paired clip-bootstrap 95% CI lower bound `> 0` on pooled eval Amean
  AND per-ID eval Δ **≥ `0.00`** (and beats `GS12f`).

## Predictions (written before any extraction or scoring; 80% intervals)

**Arithmetic first (from committed `scores/`):**
- `bt_arc zK'` (3-seed mean): pooled `90.80` dev / `92.26` eval (`ablation/beats`, `phase3/beats-band`);
  per-ID `91.10` dev (`phase3/beats-band/scores/dev_rules.csv`).
- `bt_arc` + `beats-band` `M3` (`L12`, no LDN): pooled `91.22` dev (`+0.42`), per-ID `91.51` dev
  (`+0.41`); `X1f[M3]` only `+0.021` dev.
- `bt_clean zK'` (3-seed mean): pooled `89.53` dev / `91.79` eval; per-ID `89.73` dev / `92.32` eval
  (`phase3/beats-clean/scores/singles.csv`). `bt_clean C1b` gained `+5.6` on eval `ToyConveyor`
  (`74.2 → 79.8`) over `bt_arc`.
- `GS12f`: pooled `95.01` dev / `95.03` eval; per-ID `95.15` dev / `94.80` eval.
- `X1f` (`E0_X1f`): pooled `95.19` dev / `95.51` eval; per-ID `95.35` dev / `95.35` eval
  (`X1f − GS12f = +0.18` dev / `+0.49` eval).
- In `beats-band`, only ~5% of a single-BEATs gain (`+0.42 → +0.02`) transferred into `X1f` when
  all three BEATs nets shared the same fine-tuned `bt_arc` failure mode on `ToyConveyor`. A frozen
  or intermediate-layer BEATs representation with genuinely different errors (or a `+2..+4` pt single
  gain) could transfer `10–25%` into `X1f`, i.e., `+0.10` to `+0.50` ensemble Amean.

| ID | quantity | 80% prediction |
|---|---|---|
| A1 | `best_layer` for `frozen` / `bt_arc` / `bt_clean` | `frozen`: `L8` or `L10` (70%); `bt_arc`: `L8` or `L10` or `Lmulti` (75%, beating `L12` by `+1.0 [+0.2, +2.5]` dev); `bt_clean`: `L10` or `Lmulti` (70%) |
| A2 | `frozen` `BEATs_iter3` best single dev Amean (pooled) | `89.5 [86.5, 92.5]` (stronger than `bt_arc` on `ToyConveyor`, weaker on `valve`/`slider` without ID fine-tuning) |
| A3 | LDN gain (`B1_global_ldn − B0_global`) on dev pooled Amean | `+0.6 [+0.1, +1.4]` across families |
| A4 | Sub-band + DMM gain (`best(B2..B5) − B1_global_ldn`) on dev pooled Amean | `+1.2 [+0.4, +2.4]` |
| A5 | `best_single` pooled dev Amean (and Δ vs `bt_arc zK'` `90.80`) | `93.0 [91.6, 94.6]` (`+2.2 [+0.8, +3.8]`; single eval gate clears: 85%) |
| A6 | `best_ens` pooled dev Δ vs `E0_X1f` (`95.19`) | `+0.10 [-0.02, +0.28]` (`E1` or `E4` picked: 75%; ensemble gate clears: 65%) |
| A7 | `E3_frozen_adabeam − GS12f` pooled dev Δ (0-training BEATs at 44% FLOPs) | `+0.14 [+0.02, +0.30]` (recovers most of `X1f`'s `+0.18` dev gain with zero BEATs training) |
| A8 | Eval decision verdicts (if unlocked) | `D1` passes: 75%; `D2` passes: 40% |

## Results

*(Pending Stage A extraction & dev scoring.)*

## Figures

*(Pending Stage A / Stage B completion.)*

## Reproduce

```bash
bash phase3/beats-adabeam/run.sh extract   # 7 models across GPUs 0, 2, 1 -> results/emb/ (scratch)
bash phase3/beats-adabeam/run.sh dev       # Stage A (dev only; replicated byte-identical) -> scores/
# Commit scores/selection.json and scores/dev_*.csv before Stage B!
bash phase3/beats-adabeam/run.sh eval      # Stage B (eval once; replicated byte-identical) -> scores/
```
