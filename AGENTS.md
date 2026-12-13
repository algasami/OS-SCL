# AGENTS.md

Official code and follow-up studies for **"Noise Supervised Contrastive Learning and Feature-Perturbed for Anomalous Sound Detection"** (ICASSP 2025, arXiv:2509.13853). Unsupervised ASD on DCASE 2020 Task 2, trained on normal audio only.

- Project-level headline metrics, adopted/rejected findings, and caveats live in `RESULTS.md`.
- Detailed procedures live in `.agents/skills/run-study/SKILL.md` (study protocol, `smartlab1` RAM mitigations, GPU scheduling, scoring) and `.agents/skills/plot-study/SKILL.md` (`make_plots.py` conventions).

## Environments

- **`smartlab1` (this host — CentOS 7, glibc 2.17, 3× RTX A4000):** conda env `os-scl-cu124` (`/home/f74134118/anaconda3/envs/os-scl-cu124/bin/python`, `environment-cu124.yml`, `torch`/`torchaudio==2.6.0+cu124`, no `matplotlib`).
- **Modern CUDA 12.8 hosts:** conda env `os-scl` (`environment.yml`, Python 3.11). `torch`/`torchaudio` are pinned to `2.8.0+cu128` (`<2.9`) because `2.9+` routes `torchaudio.load()` through TorchCodec/FFmpeg and breaks `dataloader.py`.
- **Plotting (`matplotlib`):** use `base` conda Python (`/home/f74134118/anaconda3/bin/python`).

## Commands

Run all commands from the repository root (`data/dataset`, `config.yaml`, etc. are relative). There is no test suite, linter, or formatter.

```bash
# Data setup (split.py renames eval test wavs in place; run once inside data/eval_dataset)
bash datadownload.sh
cp Preparation/{*.csv,split.py} data/eval_dataset/ && (cd data/eval_dataset && python split.py)
python cache_data.py --verify                            # build & bit-verify data/cache (~37 GB)

# Core training & evaluation
python train.py --m 0.4 --gpu_num 0 --fussion 1 --ht basic --desc main
python train.py ... --amp fp16 --cudnn_bench 1 --lean 1 --cache_dir data/cache [--probe_every 5]
python train.py ... --state_every 10 [--crash_resume check_points/<run>/state_last.pth]
python train.py ... --seed <trunk> --resume_state <trunk>/state_e150.pth --fork_seed N
ablation/train_one.sh <study> <desc> <epochs> <train.py args...>  # GPU-locked, crash-retrying runner

# BEATs (external-pretraining track; separate trainer/extractor)
python ablation/beats/train_beats.py --gpu_num 0 ...     # see phase3/beats-clean/run.sh

# Post-processing & evaluation
python model_prune.py --input check_points/<name>/model.pth [--overwrite]
python soup.py --out <name> check_points/<fork1> ...     # weight-average forks (use --force across trunks)
python eval.py --m 0.4 --gpu_num 0 --fussion 1 --ht basic --model_path <ckpt> --d   # --d dev, --e eval
python eval.py ... --d --csv <path>                      # write eval CSV straight to scores/
```

## Config & Architecture

`config.yaml` supplies defaults; non-`None` CLI args override. `trainer.py` writes the merged config to `check_points/<model_name>/config.json`, where `model_name = "SCLTFSTgramMFN"` + `_<desc>` unless `desc == 'None'`.

- **`SCLTFSTgramMFN` (`model/net.py`):** 41-way machine-ID classifier; anomaly score is per-sample CE of ArcFace logits against the clip's own ID (`ASDLoss(reduction=False)` in `eval.py`).
  - Three `128 × 313` branches concatenated as channels → `MobileFaceNet` → 128-d embedding → `head` (`basic|leaky_relu`) → L2-norm → `ArcMarginProduct`:
    - Log-Mel: `Wave2Mel` (`dataloader.py`, `n_fft=2048`, `hop=512`, 128 mels)
    - Tgram: `TgramNet` (`model/net.py`), 1-D conv on raw waveform
    - TFgram: `TFgram` (`model/waveq.py`), deeper 1-D conv stack
  - `--fussion`: `1` = Mel+Tgram+TFgram (paper model), `2` = Mel only, `3` = Mel+TFgram, `4` = Mel+Tgram, `5` = Tgram+TFgram, `6` = TFgram, `7` = Tgram.
  - Merged optional flags on `main`: `--wave_aug` / `--wave_aug_ops`, `--spec_branch`, `--tpool`, `--mel_gate`, `--eca`, `--tf_act`, `--tf_pool`, `--freeze_tfgram`, `--permix`, `--m_warmup`, `--kd_*`, `--state_snapshots`.
  - Loss (`utils.os_scl`): mixup-interpolated ArcFace CE + `SupConLoss` using unmixed `y_a`; `net.forward` receives unmixed `labels` for the margin.
  - **EMA net is the deliverable:** `WeightEMA` (`losses.py`, `alpha=0.9999`) tracks `ema_net`; `trainer.py` validates and saves `ema_net.state_dict()` on each new min validation loss.
- **`BEATsASD` (`model/beats_asd.py`, vendored `model/beats/`):** Kaldi fbank → SpecAugment → BEATs ViT (`BEATs_iter3.pt`, SHA-256 verified; supports `grad_ckpt` and `sdpa`) → `ASP` → Linear(1536, 128) → `ArcMarginProduct`. External-pretraining track only.

## Traps

### Code & Evaluation
- `TFgram.forward(x, train)` reshapes by flag: `train=True` calls `squeeze()` (breaks on batch size 1); `train=False` calls `squeeze().unsqueeze(0)` (requires batch size 1, as in `eval.py`).
- Shapes assume 10 s @ 16 kHz: `LayerNorm(313)` (`TgramNet`), `adaptive_max_pool1d(626/313)` (`waveq.py`), and `MobileFaceNet.linear7`'s `(8, 20)` kernel.
- Class IDs depend on `name_list = ['fan','pump','slider','ToyCar','ToyConveyor','valve']` order and per-machine ID ranges (`ToyConveyor` 01–06, `ToyCar` 01–07, others 00–06). Reordering invalidates all checkpoints.
- `WeightEMA.__init__` copies `ema_net → net` (`losses.py`), discarding `net`'s initial weights.
- Unpruned `--lean 0` checkpoints are ~310 MB due to ~80 M unused `TFgram` params. `model_prune.py` strips them; pruned checkpoints require `eval.py --no-strict`. `--lean 1` omits unused modules altogether (incompatible keys and different RNG init order vs `--lean 0`).
- `eval.py` auto-loads `lean`, `mel_gate`, `eca`, `spec_branch`, and `tpool` from the checkpoint's `config.json`, and asserts exact CLI match on `tf_act`, `tf_pool`, `fussion`, `ht`, and `m`.
- `--amp` autocasts training steps only; `valid()` and `probe()` stay fp32 because early EMA BatchNorm stats overflow fp16. Non-finite losses skip both optimizer and EMA updates (`skip |` log lines).
- `--num_workers` changes the run at a fixed seed (`persistent_workers=nw>0` shifts the global torch RNG from epoch 1). Never compare runs trained at different `nw`.
- `eval.py` pools machine IDs per machine type (`mAUC` = mean over types of minimum per-ID AUC; deltas `< ~2` pts are unresolvable). Published papers report per-ID mean AUC — compare against literature on per-ID numbers only. `--csv` columns: `model,dataset,machine,id,scope,AUC,pAUC,mAUC` (`scope`: `id|machine|overall`).
- PyTorch's CPU `FlopCounterMode` silently drops `sdpa=1` attention FLOPs on BEATs; always profile FLOPs on CUDA.

### Hardware (`smartlab1`) & Worktrees
- **Faulty non-ECC host RAM** (GPU VRAM is ECC-clean): causes sporadic segfaults and silent bit-flips in host-RAM buffers/caches. Treat segfaults as hardware first and rerun before debugging. Mitigate via `--state_every` + `--crash_resume` (`ablation/train_one.sh`), `cache_data.py --verify` + `dataloader.cached_item_ok`, verified disk writes, and byte-identical replicated scoring (see `run-study` skill).
- **Host-dependent determinism:** full runs on `smartlab1` (`torch 2.6`) are not bit-reproducible at a fixed seed. Reuse archived checkpoints as paired baselines; never gate on bit-exact reruns.
- **GPU PCIe & utilization:** GPU 0 is PCIe x16, GPU 2 is x4, GPU 1 is x1 (20–40% slower). Assign GPUs in `0 2 1` order, put longest jobs on GPU 0, and never compare wall-clock across GPUs. Training is GPU-bound — run one job per GPU.
- **Sibling worktrees hold live gitignored artifacts:** all 34 branches are merged into `main`, but scripts on `main` hardcode paths to gitignored `check_points/` and `results/emb/*.npz` inside sibling worktrees (`/home/f74134118/OS-SCL-*`, e.g., `OS-SCL-syn-fresh`, `OS-SCL-beats`, `OS-SCL-augops`). Do not remove sibling worktrees without migrating those artifacts first.

## Studies & Artifact Durability

Phases share one per-study layout: `ablation/` (phase 1, closed), `synthesis/` (phase 2, closed), and `phase3/` (active; charter in `phase3/README.md`).

```text
<phase>/<study>/
  README.md          question, pre-registration, results, Figures table
  run.sh             end-to-end resumable driver
  make_plots.py      reads scores/ only; degrades gracefully if inputs missing
  plots/*.png        committed figures
  scores/            COMMITTED RECORD (<model_name>/eval_{dev,eval}.csv, config.json, curve.csv; study CSVs/JSONs)
  results/           scratch logs & dumps — NEVER track anything under results/
```

- **Nothing under `results/` may be committed** (`.gitignore` excludes `*.log`, `*.pth`, `*.npz`, `*.pyc`, not `results/*.json` or `results/*.csv`).
- **`check_points/` is gitignored scratch** (weights, `config.json`, `done`, resume states); never read it from plot scripts or treat it as durable.
- Write eval CSVs straight to `scores/` via `eval.py --csv <path>`, resolve cross-study scores with `ablation/scores_path.py` (covers `ablation/`, `synthesis/`, and `phase3/`), distill curves before log cleanup, ship comprehensive figures (both concise headline and explanatory/diagnostic plots, interconnecting other studies where pertinent — see `plot-study` skill), and supersede earlier findings by annotation rather than rewriting prior numbers.

## Commits

- Keep the entire commit message to **one subject line ≤ 120 characters** — no body, no attribution or session trailers.
- State what changed and why in a single clause; put full details in the study `README.md`.

## Working Style

- Launch long-running jobs (training, eval sweeps, downloads) asynchronously and monitor them; interrupt only for decisions that require user input.
- Delegate freely to subagents whenever it fits, matching model tier to task complexity.
