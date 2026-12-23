# phase3/ — studies after synthesis

`ablation/` (phase 1, 26 studies, closed 2026-11-08) asked one question per study.
`synthesis/` (phase 2, closed 2026-11-12) combined the adopted findings and confirmed them on fresh
seeds. **Every study started after 2026-11-12 lives here**, one directory per study, with the same
layout as the earlier phases (`README.md`, `run.sh`, `make_plots.py`, `plots/`, `scores/`,
gitignored `results/`).

## Where phase 2 ended (the incumbents)

Amean = mean(AUC, pAUC), each pooled per machine as `eval.py` does, averaged over the 6 machines.
Paper: dev AUC / pAUC / mAUC 95.71 / 90.23 / 91.23, eval mean 93.22.

| track | system | dev Amean | eval Amean | source |
|---|---|---|---|---|
| single network | `ao_nogain` under C1ᵀ, 8 fresh seeds (2060–67) | 94.11 | 94.37 | `synthesis/ensemble-g8` |
| from-scratch ensemble | **GS12f** = 8 `ao_nogain` + 4 `sb_spec`, equal weights (reported) | 95.01 | 95.03 | `synthesis/ensemble-g8` |
| from-scratch ensemble | G8f = 8 `ao_nogain` (recipe for a new build) | 94.76 | 95.00 | `synthesis/ensemble-g8` |
| with external pretraining | **X1f** = GS12f + 3 BEATs × 1.5 | 95.19 | 95.51 | `synthesis/ensemble-g8` |

The project-level summary of all three phases (headline table, MoE answer, what did not work) is
[`../RESULTS.md`](../RESULTS.md).

## Studies

| study | question | compute | branch / worktree |
|---|---|---|---|
| `beats-router/` | Can X1f run its BEATs block only on some machine types, chosen on dev, and keep its accuracy at a fraction of the inference cost? **Done 2026-11-22: no.** The dev pick R\* saves 42 % of FLOPs but loses 0.11 [−0.22, −0.03] eval Amean to X1f; dev and eval disagree on where BEATs helps. X1f stays. | CPU (existing dumps) + a short GPU timing | `phase3/beats-router` / `../OS-SCL-p3-router` |
| `beats-count/` | Does X1f keep its eval accuracy with 1 or 2 BEATs networks instead of 3 (0.44 / 0.72 of its FLOPs)? **Done 2026-11-23: yes, within margin.** X1f-lite = GS12f + 1 BEATs at block weight 4.5: 0.44 of FLOPs (0.437, corrected from 0.446), eval 95.44, −0.07 [−0.15, +0.01] vs X1f (post hoc). X1f stays the accuracy number. | CPU (existing dumps) | `phase3/beats-count` / `../OS-SCL-p3-bcount` |
| `id-gate/` | Can a normal-only proxy (other IDs' training clips as stand-in anomalies) tell per machine ID where BEATs helps, so a per-ID gate works on eval IDs? Stage 1 = dev diagnostic, fits nothing. **Done 2026-11-24: no.** The proxy saturates (proxyAUC 1.0 on all 41 IDs), so D0 fails and the study ends at stage 1. | CPU (existing dumps) | `phase3/id-gate` / `../OS-SCL-p3-idgate` |
| `beats-band/` | Does per-frequency-band (and global mean/max) kNN on BEATs' final tokens, added to zK′, improve X1f's BEATs members (AdaBEAM-style back-end)? Six fixed candidates, selected on dev, eval once. **Done 2026-11-27: no.** The stop rule fired on dev: inside X1f, every candidate is within +0.02 (needs +0.05), so eval was never scored. On a single BEATs net, band mean (M3) is +0.42 dev on 3/3 seeds, but about 5 % of that survives in the ensemble. | 3 GPUs inference (~30 min), then CPU | `phase3/beats-band` / `../OS-SCL-p3-band` |
| `beats-clean/` | Does fixing `ablation/beats` over-training with differential LR (`backbone_lr 1e-5`, head `1e-4`, `2,000` steps ≈ 15 epochs) recover single BEATs `zK'` and beat `X1f`? **Done 2026-11-30: no (D1, D2 fail).** Rescues `R0` (+8.4 dev / +12.1 eval → 89.54), but single `zK'` is 89.53 / 91.79 (vs `bt_arc` 90.80 / 92.26) and dev-picked `X1f_clean` loses −0.20 [−0.31, −0.09] eval vs `X1f`. `X1f` stays. | 3 GPUs × ~3.7 h train + 50 min extract | `main` |
| `backend-v2/` | Can zero-retraining back-end upgrades (calibration, Ratio-LDN / Mahalanobis / sub-cluster geometry, `C1ᵀ` in ensembles, raw log-Mel Mahalanobis `ToyConveyor` probe) improve from-scratch `C1ᵀ` and `GS12f`? **Done 2026-12-14: yes — D1 & D2 pass (post hoc).** `COMB_single` (`log-CE` + `Ratio-LDN k=5`): **95.41 / 95.25** pooled (**95.47 / 95.26** per-ID, +0.88 [+0.69, +1.08] eval, 8/8 seeds). `COMB_ens` (`log-CE` + `Ratio-LDN` + `C1ᵀ` + `RAW_mel_maha w=2`): **96.33 / 95.95** pooled (**96.38 / 95.86** per-ID, +0.93 [+0.70, +1.16] eval; ToyConveyor +4.36 to 88.51; caveat: eval valve −1.67 pooled / −0.66 per-ID). Descriptive `X1f_v2`: 96.30 / **96.16** pooled (96.39 / **96.12** per-ID). | CPU only (existing dumps + raw mel) | `main` |
| `beats-adabeam/` | Do frozen/intermediate BEATs layers (`L6, L8, L10, L12`), exact zero-leakage LOO LDN, and standalone sub-band BEAM + DMM close the single-BEATs gap to AdaBEAM (`96.2`) and upgrade `X1f`? **Done 2026-12-14: yes — D1 & D2 pass (post hoc for fine-tuned; fresh zero-shot for frozen).** Single `bt_arc Lmulti B6_adabeam_k5` (1 net, 28% `X1f` FLOPs): **94.67 / 95.86** pooled (**94.71 / 96.01** per-ID, +3.60 [+3.17, +4.02] eval over `zK'`; ToyConveyor +11.95 to 86.19; 3/3 seeds > 95.8). `E1_arc_adabeam`: **95.47 / 95.72** pooled (95.63 / 95.50 per-ID, +0.20 [+0.11, +0.29] eval vs `X1f`). Fresh zero-shot frozen `BEATs_iter3`: 87.03 / 89.18 pooled (87.28 / 90.21 per-ID; `E3_frozen_adabeam` 95.30 eval at 44% FLOPs). | 3 GPUs extraction (~60 min) + CPU | `main` |
| `wave15-fusion/` | Does fusing Wave-1 winners (`COMB_ens` / valve-safe `FS_LDN` + `bt_arc Lmulti B6_adabeam_k5`, 3-net & 1-net lite) under dev-selected `α` surpass all Phase-2/Wave-1 incumbents and AdaBEAM (`96.2 ± 0.2`)? **Done 2026-12-19: yes — D1 & D2 pass (post hoc, external track).** `W15_full` (`FS_COMB + 3 B6`, `α=0.35`): **96.82 / 96.78** pooled (**96.73 / 96.77** per-ID, +1.27 [+1.00, +1.56] vs `X1f`, +0.83 vs `COMB_ens`; `ToyConveyor 89.47`, `slider 100.00`). `W15_lite` (`0.75× X1f`): **96.82 / 96.80** pooled (**96.75 / 96.78** per-ID, 3-seed mean 96.72). Valve-safe diagnostic `VS_full`/`VS_lite` (`FS_LDN + 3/1 B6`, `α=0.65`): **96.87** eval pooled (`96.76 / 96.74` per-ID; 3-seed `VS_lite` mean `96.79 / 96.66`, `valve 97.02`) at `1.00× / 0.44× X1f` with **zero valve regression** (`97.06 / 96.77` vs `GS12f 96.65`, 6/6 types ≥ `X1f`). Ultra-lite 2-net (`0.32× X1f`): **96.41 / 96.44** eval. CPU rigor audit passed (exact LOO `≤ 0.013`, 0/18 eval ID regressions). | CPU only (existing dumps) | `main` |
| `wave15-fresh/` | Clean non-post-hoc fresh-seed confirmation of frozen Wave 1 & Wave 1.5 rules (`COMB_single`, `FS_LDN`, `COMB_ens`, `B6_adabeam_k5`, `W15_full/lite`, `VS_full/lite`, `W15_2net`) on **9 brand-new networks** (`4 × nogain s2070–73` + `2 × spec s2070–71` + `3 × bt_arc s2070–72`, zero tuning, eval scored once). **Done 2026-12-23: ALL 5 PASS (`C1`–`C5`, 0 post-hoc inflation).** Clean eval pooled / per-ID: `COMB_single` **95.26 / 95.26** (+0.89, 4/4 seeds); `COMB_ens6` **96.02 / 95.86** (+1.07); single BEATs `B6_adabeam_k5` **95.96 / 96.14** (+3.88, 3/3 seeds `96.11–96.19` per-ID); `W15_2net` **96.43 / 96.45** (`0.32× X1f`); `W15_full6` **96.81 / 96.75** (+1.42 vs `X1f6`); `W15_lite6` 3-seed **96.76 / 96.72** (`0.51× X1f`); `VS_lite6` 3-seed **96.85 / 96.70** (`0.36× X1f`, `valve 97.39`); `VS_full6` **96.92 / 96.77** (`0.92× X1f`, `valve 97.44`, 6/6 types ≥ `X1f6`). | 3 GPUs × 45.3 h train (0 crashes) + extract + CPU | `main` |

## Rules of this phase (not optional)

1. **Everything in phase 2's rules still holds** (`synthesis/README.md`, *Rules*): dev-only
   selection, rules and predictions committed before scoring, eval scored once, the phase-1 noise
   floors, external pretraining as a separate track, layout and commit format per CLAUDE.md.
2. **Every existing network's eval scores have been seen**, including the fresh seeds 2060–67.
   A study that only re-combines existing networks is **post hoc** and says so in its first lines.
   A clean claim needs networks trained for it, under a pre-registration written before training.
3. **Say what is arithmetic before predicting it.** If a quantity already follows from committed
   numbers, state it as such; predictions are reserved for quantities that are genuinely unknown.
4. Ensemble deltas under ~0.15 Amean are seed noise (`synthesis/ensemble-g8`); don't read them.
5. Studies run on their own branch (`phase3/<study>`) in their own worktree, branched from
   `phase3/base`. Merging `phase3/base` into `main` waits for the user.
