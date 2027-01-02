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

## Studies (Organized by Wave)

Directories remain flat (`phase3/<study>/`) to preserve script, score-lookup (`ablation/scores_path.py`), and local `results/` dump paths.

---

### Wave 0 — MoE Compute-Gating & Initial BEATs Diagnostics (`2026-11-22` – `2026-11-30`, closed)

*Theme: Can we gate/route expensive BEATs only where it helps, reduce BEATs count, or close the AdaBEAM gap via gentler fine-tuning / `+zK'` band-kNN?*
**Takeaway:** Routing/gating fails under disjoint dev/eval machine IDs; dense 1-BEATs (`X1f-lite`) keeps accuracy at 44% FLOPs; `beats-band` and `beats-clean` failed to close the single-BEATs gap (later diagnosed and solved in Wave 1).

| study | question & verdict | compute | branch / worktree |
|---|---|---|---|
| [`beats-router/`](beats-router/README.md) | Run `X1f`'s BEATs block only on dev-selected machine types? **Done 2026-11-22: No (D1–D3 fail).** Dev pick `R*` saves 42% FLOPs but loses `−0.11 [−0.22, −0.03]` eval; dev and eval disagree on sign for 3/6 types. | CPU + short GPU timing | `phase3/beats-router` / `../OS-SCL-p3-router` |
| [`beats-count/`](beats-count/README.md) | Keep `X1f` accuracy with 1 or 2 BEATs nets instead of 3? **Done 2026-11-23: Yes, within margin (post hoc).** `X1f-lite` (`0.437×` FLOPs): `95.44` eval (`−0.07 [−0.15, +0.01]` vs `X1f`). | CPU (existing dumps) | `phase3/beats-count` / `../OS-SCL-p3-bcount` |
| [`id-gate/`](id-gate/README.md) | Can a normal-only proxy (other IDs as anomalies) gate BEATs per ID? **Done 2026-11-24: No (D0 fails, Stage 1).** `proxyAUC = 1.0` on all 41 IDs (zero signal); true per-ID dev Δ spans `−0.71` to `+2.26`. | CPU (existing dumps) | `phase3/id-gate` / `../OS-SCL-p3-idgate` |
| [`beats-band/`](beats-band/README.md) | Does layer-12 per-band token kNN added onto `zK'` improve `X1f`? **Done 2026-11-27: No (dev stop rule; eval not scored).** Within `+0.02` of `X1f` on dev (needed `+0.05`); single BEATs `+0.42` dev. | 3 GPUs inference (~30 min) + CPU | `phase3/beats-band` / `../OS-SCL-p3-band` |
| [`beats-clean/`](beats-clean/README.md) | Does gentler BEATs fine-tuning (`backbone_lr 1e-5`, 2k steps) recover single `zK'` and beat `X1f`? **Done 2026-11-30: No (D1, D2 fail).** Rescues `R0` (`+12.1` → `89.54`), but `zK'` `91.79` and `X1f_clean` `−0.20 [−0.31, −0.09]` vs `X1f`. | 3 GPUs × ~3.7 h train + extract | `main` |

---

### Wave 1 — Zero-Retraining Back-End Breakthroughs (`2026-12-14`, done — ALL PASS)

*Theme: Replace raw isotropic 1-NN cosine distance with Ratio Local-Density Normalization (`k=5`), log-CE / raw spectral statistics (from scratch), and standalone multi-layer sub-band AdaBEAM + DMM (BEATs).*
**Takeaway:** Huge zero-retraining jumps on both tracks (`COMB_single` `95.25`, `COMB_ens` `95.95`, single BEATs `95.86 / 96.01` per-ID); fully solved why `beats-band` had failed (`+zK'` hurt `−0.99` dev).

| study | question & verdict | compute | branch / worktree |
|---|---|---|---|
| [`backend-v2/`](backend-v2/README.md) | Zero-retraining back-end upgrades (calibration, Ratio-LDN / Mahalanobis / sub-clusters, `C1ᵀ` in ensembles, zero-NN raw log-Mel `ToyConveyor` probe) on from-scratch `C1ᵀ` & `GS12f`? **Done 2026-12-14: Yes — D1 & D2 PASS (post hoc).** `COMB_single`: **95.41 / 95.25** pooled (**95.47 / 95.26** per-ID, `+0.88`, `8/8` seeds). `COMB_ens`: **96.33 / 95.95** pooled (**96.38 / 95.86** per-ID, `+0.93`; `ToyConveyor +4.36` → `88.51`; caveat: eval `valve −1.67`, whereas pure `FS_LDN` `95.61` improves 6/6 types). Descriptive `X1f_v2`: `96.16 / 96.12`. | CPU only (existing dumps + raw mel) | `main` |
| [`beats-adabeam/`](beats-adabeam/README.md) | Do frozen/intermediate BEATs layers (`L6,8,10,12`), exact LOO Ratio-LDN, and standalone sub-band BEAM + DMM close the single-BEATs gap to AdaBEAM (`96.2`)? **Done 2026-12-14: Yes — D1 & D2 PASS (post hoc fine-tuned; fresh zero-shot frozen).** Single `bt_arc Lmulti B6_adabeam_k5` (`0.28× X1f`): **94.67 / 95.86** pooled (**94.71 / 96.01** per-ID, `+3.60`; `ToyConveyor +11.95` → `86.19`). `E1_arc_adabeam`: `95.72 / 95.50` (`+0.20` vs `X1f`). Fresh frozen `BEATs_iter3`: `89.18 / 90.21` (`E3_frozen` `95.30` at `0.44× X1f`). | 3 GPUs extraction (~60 min) + CPU | `main` |

---

### Wave 1.5 — Cross-Track Fusion, Rigor Audit & Clean Fresh-Seed Confirmation (`2026-12-19` – `2026-12-23`, done — ALL PASS)

*Theme: Fuse both Wave-1 winners under dev-selected `α`, verify technical rigor (exact LOO, 3-seed lite sensitivity, all-18 eval IDs), and cleanly replicate every Wave-1 & Wave-1.5 claim on 9 brand-new seeds (`2070+`) with zero tuning.*
**Takeaway:** All gains replicated on fresh seeds (`5/5` confirmations PASS, `9/9` predictions hit; same eval clips as earlier studies). The BEATs fusions score above AdaBEAM's published single-model `96.2 ± 0.2` as ensembles, solve the `valve` trade-off (`97.44` eval `valve`), and hit **`96.85` at `0.36× X1f` FLOPs** (`VS_lite6`) and **`96.43` with just 2 nets** (`W15_2net`).

| study | question & verdict | compute | branch / worktree |
|---|---|---|---|
| [`wave15-fusion/`](wave15-fusion/README.md) | Fuse Wave-1 winners (`COMB_ens` / valve-safe `FS_LDN` + `bt_arc Lmulti B6_adabeam_k5`) under dev-selected `α` + CPU rigor audit? **Done 2026-12-19 (+ audit 12-21): Yes — D1 & D2 PASS (post hoc, external track).** `W15_full` (`α=0.35`): **96.82 / 96.78** pooled (**96.73 / 96.77** per-ID, `+1.27` vs `X1f`; `ToyConveyor 89.47`, `slider 100.00`). `W15_lite` (`0.75× X1f`): **96.80 / 96.78** (3-seed `96.72`). Valve-safe `VS_full` / `VS_lite` (`α=0.65`, `1.00× / 0.44× X1f`): **96.87** pooled (`96.76 / 96.74` per-ID; 3-seed `VS_lite` `96.79 / 96.66`, `valve 97.02`). 2-net `W15_2net` (`0.32× X1f`): `96.41 / 96.44`. Rigor audit: exact LOO `≤ 0.013`, `0/18` eval ID regressions. | CPU only (existing dumps) | `main` |
| [`wave15-fresh/`](wave15-fresh/README.md) | Clean non-post-hoc confirmation of frozen Wave-1 & Wave-1.5 rules on **9 brand-new seeds (`2070+`)** (`4 nogain + 2 spec + 3 bt_arc`, eval scored once)? **Done 2026-12-23: ALL 5 PASS (`C1`–`C5`, replicated on fresh seeds).** Clean eval pooled / per-ID: `COMB_single` **95.26 / 95.26** (`+0.89`, 4/4 seeds); `COMB_ens6` **96.02 / 95.86** (`+1.07`); single BEATs `B6_adabeam_k5` **95.96 / 96.14** (`+3.88`, 3/3 seeds `96.11–96.19` pID); `W15_2net` **96.43 / 96.45** (`0.32× X1f`); `W15_full6` **96.81 / 96.75** (`+1.42` vs `X1f6`); `W15_lite6` 3-seed **96.76 / 96.72** (`0.51× X1f`); `VS_lite6` 3-seed **96.85 / 96.70** (`0.36× X1f`, `valve 97.39`); `VS_full6` **96.92 / 96.77** (`0.92× X1f`, `valve 97.44`, `6/6` types ≥ `X1f6`). | 3 GPUs × 45.3 h train (0 crashes) + extract + CPU | `main` |

---

### Wave 2 — Breaking the From-Scratch Training Ceiling (`2026-12-23` – active)

*Theme: Change the from-scratch training pipeline (`WeightEMA` extra weight decay + warmup, dB-space Mel mixing, augmentation), upgrade the objective (`ArcMarginProduct(sub=16)` + BNNeck `WideHead`), replace redundant 60%-compute `TFgram` / fix `SpecNet`, and explore genuinely orthogonal from-scratch families.*

| study | question & verdict | compute | branch / worktree |
|---|---|---|---|
| [`mfn-v2/`](mfn-v2/README.md) | Change `WeightEMA` (`--ema_fix`: no extra weight decay, plus warmup; the original "BN decay" rationale was wrong), GPU waveform Log-Mel mixup (`--mixup_wavmel`), `--aug_v2`, and Sub-Cluster ArcFace `sub=16` + BNNeck (`--ht wide`) on 9 fresh seeds (`2070–72`)? **Done 2026-12-25: Stage A `stop = true` (`best_arm = B0`, eval NOT scored); two mechanistic bugs diagnosed.** (1) Pre-launch 20-ep isolation proved folding `mixup` `lam` (`--mixup_fold`) causes neural collapse (`ToyConveyor −13.5`) — unfolded `lam` is load-bearing Noise-SCL regularization. (2) Under `--ema_fix 1` (`alpha=0.9995`), `argmin valid_loss` hit an **early-save trap at ep `64–74`** on 2/3 `M1` seeds (`−2.98` R0 lost) and 3/3 `M2` seeds (`−2.39` lost), whereas the lone late-saved `M1_s2072` (ep 232) hit **`96.13` dev `COMB_single` (`+0.50` over `B0_s2072`)** and ep-299 `M1` averaged `93.68` dev `R0` (`+0.40` over `B0`, 5/6 types up, `pump −3.38`). `M2` (`--aug_v2`) also genuinely hurt `ToyConveyor` at ep 299 (`−2.07`); `M3` (`sub=16`) lifted `C1ᵀ+LDN` (`+0.11 / +0.19` pID) and `ToyConveyor` (`+0.88/+1.00`) but hurt `pump` (`−2.26`). Motivates clean late-checkpoint follow-up `mfn-v2b/`. | 9 × 300-ep runs on GPUs `0` & `2` (0 crashes) + extract + CPU | `main` |
| [`mfn-v2b/`](mfn-v2b/README.md) | Eliminate the `min_val_loss` early-save trap with `--save_final 1` (epoch-300 EMA weights) and compare `M1_final` (`α=0.9995`) vs `M1_slowema` (`α=0.9999`) on 6 fresh seeds (`2070–72`)? **Done 2026-12-27: YES — `D1` & `D2` PASS (`M1_slowema` ADOPTED, clean non-post-hoc!).** First training-dynamics change since `ao_nogain` to pass its pre-registered eval test (3 seeds, seed-level p = 0.10): clean single-net **`COMB_single` `96.06 / 95.85` pooled (`96.08 / 95.92` per-ID, `+0.533 [+0.291, +0.786]`, `3/3` seeds positive; `ToyConveyor +2.39`, `pump +0.23`)**; 3-net from-scratch **`COMB_ens3` `96.50 / 96.44` pooled (`96.52 / 96.37` per-ID, `+0.515`, `ToyConveyor 90.29/90.59`, comparable to single-model AdaBEAM `96.2 ± 0.2` with 0 pretraining & 4.15 M params; one build)**; **`FS_LDN3` `96.00`** (`+0.533`). Descriptive external fusion (`D3`): 2-net `W15_2net` **`96.85 / 96.83`** (`+0.402`), 4-net `VS_lite3` **`97.10 / 96.94`** (`0.32× X1f`), 6-net `VS_full3` **`97.17 / 97.00`** (`+0.337`, first `> 97.0` clean eval!). | 6 × 300-ep runs on GPUs `0` & `2` (33.9 h, 0 crashes, GPU 1 free) + extract + CPU | `main` |
| [`frontend-v2/`](frontend-v2/README.md) | Replace redundant 65%-FLOPs `TFgram` (`2.93 / 4.50` GFLOPs) on top of `M1_slowema` (`B1`) with `F1_stgram` (`--fussion 4`, `0.35×` FLOPs), `F2_multires` (`--fussion 8`, 32 ms `Mel512`, `0.36×`), or `F3_logspec` (`log1p(\|FFT\|)` + `WideHead`, `0.39×`) on 9 fresh seeds (`2070–72`)? **Done 2026-12-29: Pre-registered `D1_acc`, `D1_eff`, and `D2_mix6` all FAIL (nothing formally adopted over `B1`).** (1) Dev `best_single = F1_stgram` (`+0.41` dev) achieves near-exact eval parity at **2.87× fewer FLOPs** (`95.91 / 95.84` vs `B1` `95.85 / 95.92`, `+0.060 [−0.164, +0.264]`, `1/3` seeds), barely missing strict `D1_eff` (`−0.15` CI / `−0.05` pID); pure 3-net `COMB_ens3` ties `B1` (`96.45` vs `96.44` at `14.1` vs `40.5` GFLOPs). (2) Dev `best_mix6 = F3_logspec` suffers a textbook **dev→eval reversal** (`+0.67` dev `97.17` → `−0.44 [−0.69, −0.20]` eval `96.00`): whole-clip `log1p(\|FFT\|)` lifts eval `fan` (`99.87`) and `pump` (`98.11`) but destroys impulsive eval `valve` (`84.87` single, `−10.73`; `−3.93` in `MIX6`), masked on saturated dev `valve` (`99.93`). (3) `F2_multires` lifts eval `ToyCar +0.41*` (`95.89`) at the cost of `ToyConveyor −0.94*`. (4) **Exploratory (non-adopted):** `3 B1 + 3 F1` `MIX6_COMB` reaches `96.65 / 96.50` (`+0.215 [+0.097, +0.332]`, 6/6 eval machines positive; `MIX6_FS_LDN +0.237*`), and `+BEATs` `EXT_VS_mix6_full` reaches `97.29 / 97.07` (`+0.117 [+0.045, +0.182]`). | 9 × 300-ep runs on GPUs `0` & `2` (32.2 h, 0 crashes, GPU 1 free) + extract + CPU | `main` |

*(Next Wave-2 options if desired: clean confirmation of `F1_stgram` / `3 B1 + 3 F1`, orthogonal from-scratch backbone; or advance to Wave 3.)*

---

### Wave 3 — External-Pretraining Next Leap (Planned)

*Theme: Proper BEATs fine-tuning (`LoRA + LLRD` / `PerMix` scored under `B6_adabeam_k5`) and a second continuous-spectrogram audio SSL foundation model (`EAT` / `Dasheng` + `B6_adabeam_k5`, starting with a fast frozen probe).*

*(Planned studies: `beats-lora-permix/`, `ssl-backbone-v2/`.)*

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
