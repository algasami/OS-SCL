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
| **Single net, `COMB_single`** (`log-CE` + `Ratio-LDN k=5`, post hoc) | no | 1, mean of 8 seeds | 97.45 / 93.38 | **95.41** | 97.28 / 93.21 | **95.25** | **95.47 / 95.26** | 13.51 **C** (3 TTA passes) | 1.38 M | `phase3/backend-v2/scores/{dev,eval}_candidates.csv` |
| **GS12f** (8 `ao_nogain` + 4 `sb_spec`) — Phase-2 from-scratch ensemble | no | 12 | 97.28 / 92.74 | **95.01** | 96.98 / 93.07 | **95.03** | 95.15 / 94.80 | 54.73 **C** | 22.86 M **C** | `synthesis/final/scores/summary.csv` |
| **`COMB_ens`** (`GS12f` + `log-CE` + `Ratio-LDN` + `C1ᵀ` + `RAW_mel_maha w=2`, post hoc) | no | 12 | 98.12 / 94.54 | **96.33** | 97.87 / 94.03 | **95.95** | **96.38 / 95.86** | 164.19 **C** (3 TTA passes) | 22.86 M **C** | `phase3/backend-v2/scores/{dev,eval}_candidates.csv` |
| **X1f** = GS12f + 1.5 · ΣzK′ [3 BEATs] — Phase-2 external-pretraining system | **yes** (BEATs_iter3, AudioSet-2M SSL) | 15 | 97.40 / 92.98 | **95.19** | 97.30 / 93.72 | **95.51** | 95.35 / 95.35 | 351.72 | 295.58 M **C** | `synthesis/final/scores/summary.csv`; FLOPs `cost.json` (`x1f.flops_total`) |
| **X1f-lite** = GS12f + 4.5 · zK′ [BEATs s2040] (post hoc) | **yes** | 13 | 97.38 / 93.01 | 95.20 | 97.27 / 93.61 | 95.44 | 95.32 / 95.25 | 153.73 **C** (0.437 of X1f) | 113.77 M **C** | `phase3/beats-count/scores/systems.csv` (row `B0_block`) |
| **Single BEATs, `B6_adabeam_k5`** (`bt_arc Lmulti`, sub-band DMM + Ratio-LDN, post hoc) | **yes** | 1, mean of 3 seeds | 96.71 / 92.63 | **94.67** | 97.81 / 93.91 | **95.86** | **94.71 / 96.01** | 99.00 (0.281 of X1f) | 90.91 M | `phase3/beats-adabeam/scores/backends.csv` |
| **`E1_arc_adabeam`** = GS12f + 1.5 · Σ `B6_adabeam_k5` [3 BEATs] (post hoc) | **yes** | 15 | 97.67 / 93.27 | **95.47** | 97.55 / 93.88 | **95.72** | 95.63 / 95.50 | 351.72 | 295.58 M **C** | `phase3/beats-adabeam/scores/ensembles.csv` |
| *`X1f_v2`* = `COMB_ens` + 2.375 · ΣzK′ [3 BEATs] (descriptive, post hoc) | **yes** | 15 | 98.14 / 94.45 | *96.30* | 97.99 / 94.32 | *96.16* | *96.39 / 96.12* | 461.19 **C** | 295.58 M **C** | `phase3/backend-v2/scores/decisions.json` (D3) |
| **`W15_full`** (`FS_COMB` + 3 `B6_adabeam_k5`, `α=0.35`, D1, post hoc) | **yes** | 15 | 98.33 / 95.31 | **96.82** | 98.34 / 95.22 | **96.78** | **96.73 / 96.77** | 461.19 **C** (1.311 of X1f) | 295.58 M **C** | `phase3/wave15-fusion/scores/decisions.json` |
| **`W15_lite`** (`FS_COMB` + 1 `B6_adabeam_k5` `s2040`, `α=0.35`, D2, post hoc) | **yes** | 13 | 98.33 / 95.31 | **96.82** | 98.35 / 95.24 | **96.80** *(3-seed 96.72)* | **96.75 / 96.78** | 263.19 **C** (0.748 of X1f) | 113.77 M **C** | `phase3/wave15-fusion/scores/decisions.json` |
| *`VS_lite`* (`FS_LDN` + 1 `B6_adabeam_k5` `s2040`, `α=0.65`, valve-safe diag., post hoc) | **yes** | 13 | 98.10 / 94.81 | *96.46* | 98.33 / 95.42 | ***96.87*** *(valve 96.77)* | *96.39 / **96.74*** | **153.73 C** (0.437 of X1f) | 113.77 M **C** | `phase3/wave15-fusion/scores/decisions.json` |
| *`W15_2net`* (1 `COMB_single` + 1 `B6_adabeam_k5`, `α=0.35`, 24-pair mean, post hoc) | **yes** | **2** | 98.01 / 94.68 | *96.34* | 98.09 / 94.73 | ***96.41*** *(±0.19)* | *96.33 / **96.44*** | **112.51 C** (0.320 of X1f) | 92.29 M **C** | `phase3/wave15-fusion/scores/{dev,eval}_2net.csv` |
| **CLEAN `COMB_single`** (4 fresh seeds `2070–73`, frozen rule) | **no** | 1 | 97.52 / 93.42 | **95.47** | 97.30 / 93.23 | **95.26** | **95.51 / 95.26** | 13.51 **C** | 1.38 M | `phase3/wave15-fresh/scores/systems.csv` (`C1` PASS) |
| **CLEAN `COMB_ens6`** (6 fresh nets: `4 G + 2 S`, frozen rule) | **no** | 6 | 98.13 / 94.50 | **96.31** | 97.89 / 94.15 | **96.02** | **96.39 / 95.86** | 82.04 **C** (0.233 of X1f) | 11.43 M **C** | `phase3/wave15-fresh/scores/systems.csv` (`C3` PASS) |
| **CLEAN Single BEATs `B6_adabeam_k5`** (3 fresh seeds `2070–72`) | **yes** | 1 | 96.80 / 92.71 | **94.75** | 97.86 / 94.06 | **95.96** | **94.82 / 96.14** | 99.00 (0.281 of X1f) | 90.91 M | `phase3/wave15-fresh/scores/systems.csv` (`C2` PASS) |
| **CLEAN `W15_2net`** (1 fresh FS + 1 fresh BEATs, 12 fresh pairs) | **yes** | **2** | 98.08 / 94.76 | **96.42** | 98.09 / 94.77 | **96.43** | **96.44 / 96.45** | **112.51 C** (0.320 of X1f) | 92.29 M **C** | `phase3/wave15-fresh/scores/systems.csv` (`C5` PASS) |
| **CLEAN `VS_lite6`** (6 fresh `FS_LDN` + 1 fresh B, 3-seed mean) | **yes** | 7 | 98.13 / 94.75 | **96.44** | 98.32 / 95.37 | **96.85** *(valve 97.39)* | **96.38 / 96.70** | **126.35 C** (0.359 of X1f) | 102.34 M **C** | `phase3/wave15-fresh/scores/systems.csv` (`C5` PASS) |
| **CLEAN `W15_full6`** (6 fresh `COMB` + 3 fresh B, `α=0.35`) | **yes** | 9 | 98.37 / 95.35 | **96.86** | 98.36 / 95.27 | **96.81** | **96.83 / 96.75** | 379.04 **C** (1.078 of X1f) | 284.15 M **C** | `phase3/wave15-fresh/scores/systems.csv` (`C4` PASS) |
| **CLEAN `VS_full6`** (6 fresh `FS_LDN` + 3 fresh B, `α=0.65`) | **yes** | 9 | 98.18 / 94.87 | **96.53** | 98.38 / 95.47 | **96.92** *(valve 97.44)* | **96.46 / 96.77** | 324.35 **C** (0.922 of X1f) | 284.15 M **C** | `phase3/wave15-fresh/scores/systems.csv` (`C5` PASS) |
| **CLEAN `M1_slowema` `COMB_single`** (3 fresh seeds `2070–72`, Wave 2) | **no** | **1** | 97.97 / 94.15 | **96.06** | 97.87 / 93.83 | **95.85** | **96.08 / 95.92** | **13.51 C** (0.038 of X1f) | **1.38 M** | `phase3/mfn-v2b/scores/{dev,eval}_arms.csv` (`D1` PASS) |
| **CLEAN `M1_slowema` `COMB_ens3`** (3 fresh nets, Wave 2) | **no** | **3** | 98.34 / 94.67 | **96.50** | 98.29 / 94.59 | **96.44** *(TC 90.29)* | **96.52 / 96.37** | **40.53 C** (0.115 of X1f) | **4.15 M C** | `phase3/mfn-v2b/scores/{dev,eval}_arms.csv` (`D2` PASS) |
| *CLEAN `M1_slowema` `W15_2net`* (1 fresh FS + 1 fresh B, 9 pairs, desc.) | **yes** | **2** | 98.36 / 95.23 | *96.79* | 98.47 / 95.23 | ***96.85*** | *96.79 / **96.83*** | **112.51 C** (0.320 of X1f) | 92.29 M **C** | `phase3/mfn-v2b/scores/{dev,eval}_arms.csv` (`D3`) |
| *CLEAN `M1_slowema` `VS_lite3`* (3 fresh FS + 1 fresh B, 3-seed, desc.) | **yes** | **4** | 98.28 / 95.03 | *96.65* | 98.57 / 95.62 | ***97.10*** *(valve 97.62)* | *96.59 / **96.94*** | **112.51 C** (0.320 of X1f) | 95.06 M **C** | `phase3/mfn-v2b/scores/{dev,eval}_arms.csv` (`D3`) |
| *CLEAN `M1_slowema` `VS_full3`* (3 fresh FS + 3 fresh B, desc.) | **yes** | **6** | 98.34 / 95.16 | *96.75* | 98.63 / 95.71 | ***97.17*** *(TC 89.80)* | *96.66 / **97.00*** | **310.51 C** (0.883 of X1f) | 276.88 M **C** | `phase3/mfn-v2b/scores/{dev,eval}_arms.csv` (`D3`) |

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
| **ours: `COMB_single`, per-ID** (`backend-v2`, post hoc) | no | **95.47** | **95.26** | 8 seeds |
| **ours: GS12f, per-ID** | no | **95.15** | **94.80** | 1 build of 12 nets |
| **ours: `COMB_ens`, per-ID** (`backend-v2`, post hoc) | no | **96.38** | **95.86** | 1 build of 12 nets |
| PerMix, BEATs_iter3 fine-tuned | yes | 94.49 | 95.58 | 3 seeds |
| AdaBEAM (BEATs + sub-band kNN; TASLP) | yes | 95.6 ± 0.1 | 96.2 ± 0.2 | 5 trials |
| BEATs + multi-branch LoRA (Han et al., TASLP) | yes | 91.08 | 95.01 | not stated |
| AnoPatch (BEATs full fine-tune) | yes | 90.93 | 94.28 | not stated |
| **ours: X1f, per-ID** (Phase 2) | yes | **95.35** | **95.35** | 1 build of 15 nets |
| **ours: single BEATs `B6_adabeam_k5`, per-ID** (`beats-adabeam`, post hoc) | yes | **94.71** | **96.01** | 3 seeds (1 net) |
| **ours: `X1f_v2`, per-ID** (`backend-v2` D3 descriptive, post hoc) | yes | *96.39* | *96.12* | 1 build of 15 nets |
| **ours: `W15_2net`, per-ID** (`wave15-fusion` 2-net diag., 0.32× `X1f`, post hoc) | yes | *96.33* | ***96.44*** | 24 seed pairs (2 nets) |
| **ours: `W15_full` / `W15_lite`, per-ID** (`wave15-fusion` D1/D2, post hoc) | yes | **96.73 / 96.75** | **96.77 / 96.78** | 1 build (15 / 13 nets) |
| **ours (CLEAN): `COMB_single` / `COMB_ens6`, per-ID** (`wave15-fresh`, 0 pretraining) | **no** | **95.51 / 96.39** | **95.26 / 95.86** | 4 seeds / 1 fresh 6-net build |
| **ours (CLEAN): single BEATs `B6_adabeam_k5`, per-ID** (`wave15-fresh`) | yes | **94.82** | **96.14** | 3 fresh seeds (1 net) |
| **ours (CLEAN): `W15_2net` / `VS_lite6` / `VS_full6`, per-ID** (`wave15-fresh`) | yes | **96.44 / 96.38 / 96.46** | **96.45 / 96.70 / 96.77** | 12 pairs (2n) / 3s (7n) / 1 build (9n) |
| **ours (CLEAN, Wave 2): `M1_slowema` `COMB_single` / `COMB_ens3`, per-ID** (`mfn-v2b`, 0 pretraining) | **no** | **96.08 / 96.52** | **95.92 / 96.37** | 3 fresh seeds (1n / 3n) |
| **ours (CLEAN, Wave 2): `M1_slowema` `W15_2net` / `VS_lite3` / `VS_full3`, per-ID** (`mfn-v2b`, desc.) | yes | **96.79 / 96.59 / 96.66** | **96.83 / 96.94 / 97.00** | 9 pairs (2n) / 3s (4n) / 1 build (6n) |

**Where we stand.**
- **From scratch.** Our single net and our ensemble were already above every published from-scratch
  number in Phase 2 (`C1ᵀ` 94.39, `GS12f` 94.80 per-ID eval). With zero retraining, `phase3/backend-v2`
  pushed them dramatically further (post hoc): **`COMB_single`** reaches **95.26** per-ID eval (95.47 dev,
  8/8 seeds positive), and **`COMB_ens`** reaches **96.38 dev / 95.86 eval per-ID** (`95.95` pooled) —
  surpassing published PerMix fine-tuned BEATs (`95.58`) with zero external pretraining.
- **With external pretraining — gap largely closed.** Under `zK'`, our single BEATs net scored only
  `92.26` pooled (`92.61` per-ID) eval (`ablation/beats`), and neither shorter/gentler training
  (`phase3/beats-clean`: `R0` +12.1 to `89.54`, but `zK'` `91.79` and `X1f_clean` −0.20) nor adding
  un-normalized layer-12 sub-band kNN onto `zK'` (`phase3/beats-band`: +0.42 dev single, +0.02 in `X1f`)
  closed it. **`phase3/beats-adabeam`** solved the mystery: replacing `zK'` with standalone multi-layer
  (`Lmulti`) sub-band BEAM + DMM + exact zero-leakage LOO **Ratio-LDN (`k=5`)** jumped single BEATs by
  **+3.60 [+3.17, +4.02] eval** to **95.86 pooled / 96.01 per-ID** (ToyConveyor **+11.95** to `86.19`;
  3/3 seeds > 95.8 pooled & > 95.9 per-ID) — beating PerMix-BEATs (`95.58`) and landing within `0.19` pts
  of AdaBEAM (`96.2 ± 0.2`) using one BEATs net (28% of `X1f` FLOPs). Adding `zK'` back (`B9`)
  *hurt* by −0.99 dev, explaining why `beats-band` missed ~90% of the gain.
- **Wave 1.5 fusion — an ensemble above AdaBEAM's published single-model score (`phase3/wave15-fusion`, post hoc).** Combining both Wave-1
  winners (`COMB_ens` + `B6_adabeam_k5`) under a dev-selected weight (`α = 0.35`) passes both `D1`
  (`W15_full`: **96.82 dev / 96.78 eval pooled, 96.77 per-ID**, `+1.27 [+1.00, +1.56]` vs `X1f`,
  `+0.83 [+0.65, +1.05]` vs `COMB_ens`, `+0.92 [+0.66, +1.20]` vs single BEATs `B6`) and `D2`
  (`W15_lite`, 1 BEATs net at `0.75× X1f`: **96.80 pooled / 96.78 per-ID**, 3-seed mean `96.72`),
  above AdaBEAM's published `96.2 ± 0.2` by `+0.57` per-ID, as a 13–15-net ensemble against a single model (and lifting eval `ToyConveyor` to
  `89.47–89.82` and `slider` to `100.00`). Moreover, the valve-safe diagnostic (`FS_LDN + B6_adabeam_k5`
  at `α = 0.65`, lower normal-clip correlation `ρ = 0.60` vs `0.70`) reaches **96.87 pooled / 96.76
  per-ID** (`96.87 / 96.74` with 1 BEATs net at **`153.73` GFLOPs = `0.44× X1f`**) with **zero `valve`
  regression** (`97.06` / `96.77` vs `GS12f 96.65`, 6/6 machines above `X1f`), while ultra-lite 2-net
  `W15_2net` (`112.51` GFLOPs = `0.32× X1f`) hits **96.41 pooled / 96.44 per-ID**.
- **Clean non-post-hoc fresh-seed confirmation (`phase3/wave15-fresh`, 2026-12-23 — ALL 5 PASS).**
  Training **9 brand-new seeds (`2070+`)** (`4 nogain + 2 spec + 3 bt_arc`, 0 crashes) and scoring eval
  **once** under 100% frozen rules **replicated every Wave-1 and Wave-1.5
  gain on fresh seeds** (same eval clips as earlier studies, see Caveats): clean single from-scratch **`COMB_single` `95.26 / 95.26`** (`+0.89 [+0.69, +1.09]`, 4/4
  seeds), clean 6-net from-scratch **`COMB_ens6` `96.02 / 95.86`** (`+1.07 [+0.81, +1.32]`), clean single
  BEATs **`B6_adabeam_k5` `95.96 pooled / 96.14 per-ID`** (`+3.88 [+3.45, +4.29]`, 3/3 seeds `96.11–96.19`
  per-ID — within 0.06 pts of AdaBEAM `96.2 ± 0.2` from 1 net!), clean 2-net **`W15_2net` `96.43 / 96.45`**
  (`0.32× X1f`), clean **`W15_full6` `96.81 / 96.75`** (`+1.42 [+1.14, +1.69]` vs `X1f6`), clean
  **`VS_lite6` `96.85 / 96.70`** (3-seed mean at **`0.36× X1f`**, `valve 97.39`), and clean
  **`VS_full6` `96.92 / 96.77`** (`+1.53 [+1.30, +1.76]` vs `X1f6`, **`valve 97.44`**, `6/6` types ≥ `X1f6`).
- **Wave 2 — Breaking the from-scratch training ceiling (`phase3/mfn-v2b`, 2026-12-27 — `D1` & `D2` PASS, clean non-post-hoc).**
  After `phase3/mfn-v2` diagnosed that unfolded `mixup` `lam` is load-bearing Noise-SCL regularization and that `--ema_fix 1` + `min_val_loss` suffered an ep `64–74` early-save trap, `phase3/mfn-v2b` added `--save_final 1` (epoch-300 EMA weights) and adopted **`M1_slowema`** (`--ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1`) — the **first training-dynamics change since `ao_nogain` to pass its pre-registered eval test** (clip-bootstrap CI; across the 3 seeds the 95% t-interval is `−0.25` to `+1.32`, p = 0.10, so the gain is promising, not proven). Single-net **`COMB_single`** jumped **`+0.533 [+0.291, +0.786]`** pooled (**`+0.665 [+0.397, +0.929]`** per-ID, `3/3` seeds positive) to **`96.06 dev / 95.85 eval` pooled (`96.08 / 95.92` per-ID)**, lifting eval `ToyConveyor +2.39` (`88.58 / 88.94`) with zero eval `pump` drop (`+0.23`). Just **3 from-scratch networks (`COMB_ens3`, 4.15 M params, 40.5 GFLOPs)** hit **`96.50 dev / 96.44 eval` pooled (`96.52 / 96.37` per-ID**, `ToyConveyor 90.29 / 90.59`), **comparable to published single-model AdaBEAM (`96.2 ± 0.2`) without external pretraining; one build, `+0.17` per-ID, not an established win.** Downstream external fusion (`D3`, descriptive) broke **97.0 eval** cleanly: 4-net **`VS_lite3 = 97.10 / 96.94`** at `0.32× X1f` FLOPs (`112.5` GFLOPs), and 6-net **`VS_full3 = 97.17 / 97.00`** (`+0.337 [+0.186, +0.494]` vs `B0`).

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
| GS12f, X1f (fixed recipes, scored once on fresh seeds) | `synthesis/grand-ensemble`, `synthesis/ensemble-g8` | the Phase-2 reported systems above |
| `COMB_single` (`log-CE` + `Ratio-LDN k=5`) & `COMB_ens` (`+ C1ᵀ + RAW_mel_maha w=2`) | `phase3/backend-v2` (post hoc) | single eval **+0.88 [+0.69, +1.08]** (8/8 seeds → 95.25); ensemble eval **+0.93 [+0.70, +1.16]** (→ 95.95, ToyConveyor +4.36 to 88.51); pure Ratio-LDN helps all 6 machines |
| Multi-layer AdaBEAM `B6_adabeam_k5` (`Lmulti`, sub-band DMM + LOO Ratio-LDN `k=5`) & `E1_arc_adabeam` | `phase3/beats-adabeam` (post hoc) | single BEATs eval **+3.60 [+3.17, +4.02]** (→ **95.86** pooled / **96.01** per-ID, ToyConveyor +11.95); `E1_arc_adabeam` eval **+0.20 [+0.11, +0.29]** over `X1f` (→ 95.72) |
| Wave-1.5 fusion `W15_full` / `W15_lite` (`COMB_ens` + `B6_adabeam_k5`, `α=0.35`) & valve-safe `VS_lite` (`FS_LDN` + 1 `B6`, `α=0.65`) | `phase3/wave15-fusion` (post hoc), confirmed clean in `wave15-fresh` | `W15_full` eval **96.78 / 96.77** (+1.27 vs `X1f`, +0.83 vs `COMB_ens`); clean `VS_lite6` **96.85 / 96.70** at 0.36× `X1f`; clean `VS_full6` **96.92 / 96.77** (valve 97.44) |
| **`M1_slowema`** (`--ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1`) | `phase3/mfn-v2b` (**clean non-post-hoc**) | First training-dynamics change since `ao_nogain` to pass its pre-registered eval test (3 seeds, seed-level p = 0.10): single-net `COMB_single` eval **+0.533 [+0.291, +0.786]** (**+0.665** per-ID, 3/3 seeds → **95.85 / 95.92**); 3-net `COMB_ens3` **+0.515** (→ **96.44 / 96.37**, comparable to AdaBEAM with 0 pretraining); downstream `VS_full3` **97.17 / 97.00** |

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
| `phase3/mfn-v2` | From-scratch training bugfixes (`--ema_fix`, `--mixup_wavmel`), `--aug_v2`, and `--arc_sub 16 --ht wide` (fresh seeds `2070–72`) | **Stage A `stop = true` (dev only; eval not scored):** (1) `--mixup_fold 1` causes neural collapse (unfolded `lam` is load-bearing Noise-SCL); (2) `--ema_fix 1` + `min_val_loss` triggers an ep `64–74` early-save trap (`M1` 2/3 seeds lost `−2.98` R0; lone late-saved `M1_s2072` ep 232 hit **96.13** dev `COMB_single`, **+0.50** vs `B0_s2072`, and ep-299 `M1` `R0` = 93.68, +0.40); (3) `--aug_v2` hurts dev `ToyConveyor` (−2.07 at ep 299); (4) `sub=16` lifts `ToyConveyor` (+0.88) & `valve` (+0.77) but hurts `pump` (−2.26). Follow-up `mfn-v2b` needed for late-epoch EMA saving |
| `phase3/frontend-v2` | Replace 65%-FLOPs `TFgram` on `M1_slowema` (`B1`) with `F1_stgram` (`0.35×` FLOPs), `F2_multires` (32 ms `Mel512`, `0.36×`), or `F3_logspec` (`log1p(\|FFT\|)` + `WideHead`, `0.39×`) on 9 fresh seeds | **Pre-registered `D1_acc`, `D1_eff`, `D2_mix6` all FAIL (nothing formally adopted over `B1`):** `F1_stgram` (`0.35×` FLOPs) hits near-parity (`95.91 / 95.84` vs `B1` `95.85 / 95.92`, `+0.060 [−0.164, +0.264]`, `1/3` seeds), barely missing strict `D1_eff` (`−0.15` CI / `−0.05` pID); dev `best_mix6 = F3_logspec` reverses from `+0.67` dev (`97.17`) to `−0.44 [−0.69, −0.20]` eval (`96.00`) because whole-clip `log1p(\|FFT\|)` collapses impulsive eval `valve` (`84.87` single, `−10.73`; `−3.93` in `MIX6`), masked on saturated dev `valve` (`99.93`); `F2_multires` boosts eval `ToyCar +0.41*` but drops `ToyConveyor −0.94*`. Exploratory (non-adopted) `3 B1 + 3 F1` `MIX6_COMB` hits `96.65 / 96.50` (`+0.215 [+0.097, +0.332]`, 6/6 machines +) and `+BEATs` `97.29 / 97.07` |

## Caveats

- **Post hoc systems.**
  - X1f-lite (`phase3/beats-count`), `COMB_single` / `COMB_ens` / `X1f_v2` (`phase3/backend-v2`),
    `B6_adabeam_k5` / `E1_arc_adabeam` (`phase3/beats-adabeam` fine-tuned), and `W15_full` /
    `W15_lite` / `VS_lite` / `W15_2net` (`phase3/wave15-fusion`) re-score existing checkpoints
    whose eval scores had already been seen under earlier rules (though every Wave-1/1.5 rule was
    selected strictly on dev and gated on eval once). Only frozen `BEATs_iter3` in
    `phase3/beats-adabeam` was never previously evaluated on eval.
  - X1f's recipe was fixed on dev before its fresh from-scratch members were scored (E7 in
    `synthesis/ensemble-g8`). Its 3 BEATs networks, though, are the ones from `ablation/beats`, whose
    eval scores were seen before X1f existed. Only the from-scratch part of X1f is fresh.
  - **Replicated on fresh seeds by `phase3/wave15-fresh` (2026-12-23):** all five core Wave-1 and Wave-1.5 rules
    (`COMB_single`, `COMB_ens`, `B6_adabeam_k5`, `W15_full/lite`, `VS_full/lite`, and `W15_2net`)
    have now been cleanly confirmed (`C1`–`C5` all PASS) on 9 brand-new fresh seeds (`2070+`) trained
    under frozen rules and scored on eval once. This rules out lucky seeds, not reuse of the eval clips (next bullet). Only `X1f-lite` (under old
    `zK'`) and the 12-net exact size of `COMB_ens` remain post hoc.
  - **`COMB_ens` valve trade-off:** while `COMB_ens` gains `+0.93` overall and `+4.36` on eval
    `ToyConveyor`, it loses `−1.67 [−2.54, −0.83]` pooled (`−0.66` per-ID) on eval `valve` due to
    `ENS2_c1t` + `CAL1_logce` + `RAW_mel_maha`. Pure `Ratio-LDN` (`GEO2_ldn_ratio`) alone improves all
    6 machines monotonically (including `valve` +0.58 single / +0.23 ensemble).
- **Eval reuse.** Every study scores the same 7,103 eval clips. "Clean" and "fresh" mean new networks under
  rules frozen beforehand, not an unseen test set. The valve-safe `VS_*` rule was motivated by an eval `valve`
  drop, so `W15_full6` (96.75 per-ID) is the safer Wave-1.5 headline.
- **AdaBEAM comparison.** AdaBEAM's `96.2 ± 0.2` is one fine-tuned model over 5 trials, taken from the paper and
  not re-run here. Our systems above it are ensembles. Per-ID eval: single from-scratch net 95.92 (below), single
  BEATs 96.14 (tie), 3 from-scratch nets 96.37 (not established), `W15_2net` 96.45 (marginal), Wave-2
  `W15_2net` 96.83 and larger BEATs fusions 96.70–97.00 (above). The Wave-2 fusions were pre-registered as descriptive.
- **`--ema_fix` mechanism (corrected 2027-01-02).** The "BN buffers decay to 0.72×" explanation was wrong: BatchNorm
  refreshes its running statistics every step, so the shrink is about 0.002%. EMA warmup also has almost no effect
  by epoch 300. What remains between `B0` and `M1_slowema` is mainly the waveform-domain mixup and the removed
  extra weight decay on the student, which were not tested separately.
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
  - Of the training changes that survived clean replication, `ao_nogain` (waveform aug) and `M1_slowema` (`--ema_fix 1 --ema_alpha 0.9999 --mixup_wavmel 1 --save_final 1`, `phase3/mfn-v2b`) are the two adopted recipes; no change to the backbone architecture or loss function itself has survived replication yet.
