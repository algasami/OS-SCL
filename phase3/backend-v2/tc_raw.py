#!/usr/bin/env python
"""Extract raw log-Mel temporal statistics for Axis D (tc-raw, zero neural network).

    python phase3/backend-v2/tc_raw.py [--out phase3/backend-v2/results/raw_mel.npz] [--workers 8]
    python phase3/backend-v2/tc_raw.py --smoke    # verify Wave2Mel vs data/cache on 5 clips (no full extract)

Extracts per-clip 128-bin log-Mel temporal mean/std (and 8-band summaries) in exact
`ensemble-g8/results/emb/meta.npz` clip order:
  - train (36,283): from data/cache/train_mel.npy (path-order verified, range-checked with Wave2Mel fallback)
  - dev   (10,868): from data/cache/devtest_mel.npy (mapped by path tail, range-checked with Wave2Mel fallback)
  - eval   (7,103): computed from meta['te_paths'] wavs via single-threaded dataloader.Wave2Mel

Saves verified float32 arrays via ablation/pooled-knn/extract.py::save_verified (fsync + page-cache drop + CRC).
"""
import argparse
import csv
import importlib.util
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from dataloader import Wave2Mel, load_wav  # noqa: E402

EMB_META = '/home/f74134118/OS-SCL-syn-fresh/synthesis/ensemble-g8/results/emb/meta.npz'
CACHE_DIR = os.path.join(REPO, 'data', 'cache')
DEFAULT_OUT = os.path.join(HERE, 'results', 'raw_mel.npz')

_spec = importlib.util.spec_from_file_location(
    'pk_extract_save', os.path.join(REPO, 'ablation', 'pooled-knn', 'extract.py')
)
_pk_ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pk_ex)
save_verified = _pk_ex.save_verified

_WORKER_MEL = None


def tail_below_data(path):
    """Relative path below data/ (handles both absolute /.../data/... and relative data/...)."""
    if '/data/' in path:
        return path.split('/data/', 1)[1]
    if path.startswith('data/'):
        return path[len('data/'):]
    raise ValueError(f'unexpected path without data/: {path}')


def mel_ok(m):
    return bool(m.shape == (1, 128, 313) and np.isfinite(m).all() and np.abs(m).max() <= 200.0)


def stats_from_mel(m):
    """m: (1, 128, 313) or (128, 313) -> (mel_mean(128,), mel_std(128,), band8_mean(8,), band8_std(8,)) fp32."""
    x = np.asarray(m, dtype=np.float64)
    if x.ndim == 3:
        x = x[0]
    assert x.shape == (128, 313), x.shape
    mm = x.mean(axis=1)
    ms = x.std(axis=1)
    b = x.reshape(8, 16, 313)
    bm = b.mean(axis=(1, 2))
    bs = b.std(axis=(1, 2))
    return mm.astype(np.float32), ms.astype(np.float32), bm.astype(np.float32), bs.astype(np.float32)


def compute_wav_mel(path, w2m=None):
    if w2m is None:
        torch.set_num_threads(1)
        w2m = Wave2Mel()
    y, sr = load_wav(path)
    assert sr == 16000 and y.shape == (1, 160000), (path, sr, y.shape)
    m = w2m(y).numpy()
    assert mel_ok(m), (path, m.shape, float(np.nanmax(np.abs(m))))
    return m


def _eval_worker(path):
    global _WORKER_MEL
    if _WORKER_MEL is None:
        torch.set_num_threads(1)
        _WORKER_MEL = Wave2Mel()
    m = compute_wav_mel(path, _WORKER_MEL)
    return stats_from_mel(m)


def verify_cache_vs_wav(meta, n_check=5):
    """Assert exact agreement between cached .npy mels and single-threaded dataloader.Wave2Mel."""
    torch.set_num_threads(1)
    w2m = Wave2Mel()

    with open(os.path.join(CACHE_DIR, 'train_files.txt'), encoding='UTF-8') as f:
        tr_files = f.read().split()
    assert [tail_below_data(p) for p in tr_files] == [tail_below_data(p) for p in meta['tr_paths']], \
        'train_files.txt does not match meta tr_paths order'
    tr_mel = np.load(os.path.join(CACHE_DIR, 'train_mel.npy'), mmap_mode='r')
    assert tr_mel.shape == (len(meta['tr_paths']), 1, 128, 313), tr_mel.shape

    idxs = np.linspace(0, len(tr_files) - 1, n_check, dtype=int)
    max_tr_mel, max_tr_stat = 0.0, 0.0
    for i in idxs:
        m_ref = compute_wav_mel(meta['tr_paths'][i], w2m)
        m_c = np.array(tr_mel[i])
        assert mel_ok(m_c), f'cached train mel {i} out of range'
        max_tr_mel = max(max_tr_mel, float(np.abs(m_ref - m_c).max()))
        s_ref, s_c = stats_from_mel(m_ref), stats_from_mel(m_c)
        max_tr_stat = max(max_tr_stat, max(float(np.abs(a - b).max()) for a, b in zip(s_ref, s_c)))
    print(f'verify train ({n_check} clips): max |mel diff|={max_tr_mel:.2e}, max |stat diff|={max_tr_stat:.2e}', flush=True)
    assert max_tr_mel < 1e-4 and max_tr_stat < 1e-5, (max_tr_mel, max_tr_stat)

    with open(os.path.join(CACHE_DIR, 'devtest_meta.csv'), encoding='UTF-8') as f:
        dt_rows = list(csv.DictReader(f))
    dt_map = {tail_below_data(r['file']): idx for idx, r in enumerate(dt_rows)}
    dev_sel = np.where(meta['te_dataset'] == 'dev')[0]
    assert len(dt_map) == len(dev_sel), (len(dt_map), len(dev_sel))
    dev_tails = [tail_below_data(p) for p in meta['te_paths'][dev_sel]]
    assert set(dev_tails) == set(dt_map), 'devtest_meta.csv does not match meta dev paths'
    dt_mel = np.load(os.path.join(CACHE_DIR, 'devtest_mel.npy'), mmap_mode='r')
    assert dt_mel.shape == (len(dev_sel), 1, 128, 313), dt_mel.shape

    didxs = np.linspace(0, len(dev_sel) - 1, n_check, dtype=int)
    max_dv_mel, max_dv_stat = 0.0, 0.0
    for j in didxs:
        gi = dev_sel[j]
        ci = dt_map[tail_below_data(meta['te_paths'][gi])]
        m_ref = compute_wav_mel(meta['te_paths'][gi], w2m)
        m_c = np.array(dt_mel[ci])
        assert mel_ok(m_c), f'cached dev mel {ci} out of range'
        max_dv_mel = max(max_dv_mel, float(np.abs(m_ref - m_c).max()))
        s_ref, s_c = stats_from_mel(m_ref), stats_from_mel(m_c)
        max_dv_stat = max(max_dv_stat, max(float(np.abs(a - b).max()) for a, b in zip(s_ref, s_c)))
    print(f'verify dev   ({n_check} clips): max |mel diff|={max_dv_mel:.2e}, max |stat diff|={max_dv_stat:.2e}', flush=True)
    assert max_dv_mel < 1e-4 and max_dv_stat < 1e-5, (max_dv_mel, max_dv_stat)

    ev_sel = np.where(meta['te_dataset'] == 'eval')[0]
    for j in (0, len(ev_sel) - 1):
        m_ev = compute_wav_mel(meta['te_paths'][ev_sel[j]], w2m)
        s_ev = stats_from_mel(m_ev)
        assert all(np.isfinite(x).all() for x in s_ev)
    print(f'verify eval  (2 sample clips): ok (total eval clips={len(ev_sel)})', flush=True)


def check_existing(path, ntr, nte):
    if not os.path.exists(path):
        return False
    try:
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                return False
        with np.load(path) as a:
            for k, shp in (('tr_mel_mean', (ntr, 128)), ('tr_mel_std', (ntr, 128)),
                           ('tr_band8_mean', (ntr, 8)), ('tr_band8_std', (ntr, 8)),
                           ('te_mel_mean', (nte, 128)), ('te_mel_std', (nte, 128)),
                           ('te_band8_mean', (nte, 8)), ('te_band8_std', (nte, 8))):
                v = a[k]
                if v.shape != shp or not np.isfinite(v).all() or np.abs(v).max() > 200.0:
                    return False
        return True
    except Exception:
        return False


def extract_all(meta, out_path, workers):
    torch.set_num_threads(1)
    w2m = Wave2Mel()
    ntr, nte = len(meta['tr_paths']), len(meta['te_paths'])

    # ---- train (from verified data/cache/train_mel.npy)
    with open(os.path.join(CACHE_DIR, 'train_files.txt'), encoding='UTF-8') as f:
        tr_files = f.read().split()
    assert [tail_below_data(p) for p in tr_files] == [tail_below_data(p) for p in meta['tr_paths']]
    tr_mel = np.load(os.path.join(CACHE_DIR, 'train_mel.npy'), mmap_mode='r')
    tr_mm = np.empty((ntr, 128), np.float32)
    tr_ms = np.empty((ntr, 128), np.float32)
    tr_bm = np.empty((ntr, 8), np.float32)
    tr_bs = np.empty((ntr, 8), np.float32)
    repaired_tr = 0
    for i in range(ntr):
        m = np.array(tr_mel[i])
        if not mel_ok(m):
            m = compute_wav_mel(meta['tr_paths'][i], w2m)
            repaired_tr += 1
        tr_mm[i], tr_ms[i], tr_bm[i], tr_bs[i] = stats_from_mel(m)
        if (i + 1) % 10000 == 0 or i + 1 == ntr:
            print(f'train: {i + 1}/{ntr} (repaired={repaired_tr})', flush=True)

    # ---- dev (from verified data/cache/devtest_mel.npy mapped to meta order)
    te_mm = np.full((nte, 128), np.nan, np.float32)
    te_ms = np.full((nte, 128), np.nan, np.float32)
    te_bm = np.full((nte, 8), np.nan, np.float32)
    te_bs = np.full((nte, 8), np.nan, np.float32)

    with open(os.path.join(CACHE_DIR, 'devtest_meta.csv'), encoding='UTF-8') as f:
        dt_rows = list(csv.DictReader(f))
    dt_map = {tail_below_data(r['file']): idx for idx, r in enumerate(dt_rows)}
    dev_sel = np.where(meta['te_dataset'] == 'dev')[0]
    dt_mel = np.load(os.path.join(CACHE_DIR, 'devtest_mel.npy'), mmap_mode='r')
    repaired_dev = 0
    for j, gi in enumerate(dev_sel):
        ci = dt_map[tail_below_data(meta['te_paths'][gi])]
        m = np.array(dt_mel[ci])
        if not mel_ok(m):
            m = compute_wav_mel(meta['te_paths'][gi], w2m)
            repaired_dev += 1
        te_mm[gi], te_ms[gi], te_bm[gi], te_bs[gi] = stats_from_mel(m)
        if (j + 1) % 5000 == 0 or j + 1 == len(dev_sel):
            print(f'dev:   {j + 1}/{len(dev_sel)} (repaired={repaired_dev})', flush=True)

    # ---- eval (computed from wavs via single-threaded Wave2Mel in worker pool)
    ev_sel = np.where(meta['te_dataset'] == 'eval')[0]
    ev_paths = [str(meta['te_paths'][gi]) for gi in ev_sel]
    with Pool(workers) as pool:
        for j, (mm, ms, bm, bs) in enumerate(pool.imap(_eval_worker, ev_paths, chunksize=32)):
            gi = ev_sel[j]
            te_mm[gi], te_ms[gi], te_bm[gi], te_bs[gi] = mm, ms, bm, bs
            if (j + 1) % 2000 == 0 or j + 1 == len(ev_sel):
                print(f'eval:  {j + 1}/{len(ev_sel)}', flush=True)

    # ---- range & completeness checks
    arrays = dict(
        tr_mel_mean=tr_mm, tr_mel_std=tr_ms, tr_band8_mean=tr_bm, tr_band8_std=tr_bs,
        te_mel_mean=te_mm, te_mel_std=te_ms, te_band8_mean=te_bm, te_band8_std=te_bs,
        tr_tails=np.array([tail_below_data(p) for p in meta['tr_paths']]),
        te_tails=np.array([tail_below_data(p) for p in meta['te_paths']]),
    )
    for k, v in arrays.items():
        if k.endswith('tails'):
            continue
        assert np.isfinite(v).all() and np.abs(v).max() <= 200.0, (k, float(np.nanmax(np.abs(v))))
        if k.endswith('_std'):
            assert v.min() >= 0.0, (k, float(v.min()))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_verified(out_path, **arrays)
    print(f'wrote verified {out_path} (train={ntr}, dev={len(dev_sel)}, eval={len(ev_sel)})', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--smoke', action='store_true', help='verify Wave2Mel vs data/cache on 5 clips and exit')
    ap.add_argument('--force', action='store_true', help='re-extract even if verified output exists')
    args = ap.parse_args()

    with np.load(EMB_META) as z:
        meta = {k: z[k] for k in z.files}
    verify_cache_vs_wav(meta, n_check=5)
    if args.smoke:
        print('SMOKE PASSED', flush=True)
        return
    if not args.force and check_existing(args.out, len(meta['tr_paths']), len(meta['te_paths'])):
        print(f'verified {args.out} already exists; skipping (pass --force to rebuild)', flush=True)
        return
    extract_all(meta, args.out, args.workers)


if __name__ == '__main__':
    main()
