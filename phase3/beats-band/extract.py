#!/usr/bin/env python
"""beats-band: dump BEATs' final token map pooled per frequency band, plus what X1f already uses.

    python phase3/beats-band/extract.py --gpu 0 --run BEATsASD_bt_arc_s2040 [--out phase3/beats-band/results/emb]

One process per run (one GPU each). For all 36,283 training clips and every dev and eval test clip
(meta.npz order of ../../ablation/beats), one .npy per split and key in <out>/<run>/:
  ce, pre, gmean   as ../../ablation/beats/extract.py (checked against its dumps, P0)
  gmax   (n, 768)        fp32  max over all 496 final tokens
  bmean  (n, 8, 768)     fp16  per frequency band (16 mel bins each), mean over the 62 time patches
  bmax   (n, 8, 768)     fp16  per frequency band, max over the 62 time patches
plus meta.npz (valid, valid_order, seed) and chk.npz. The token map is (B, 62 time, 8 freq, 768): BEATs'
patch embedding is a 16x16 conv on the (time, mel) fbank, flattened time-major, so token t*8 + f is time
patch t, band f.

Integrity (smartlab1's host RAM flips bits; a 1.7 GB dump read back differently on every read). Every row's
checksum -- (sum, weighted sum) in float64 of exactly the values stored -- is computed ON THE GPU (ECC) and
saved in chk.npz. Rows go straight to disk through open_memmap, flushed and dropped from the page cache every
64 batches. Afterwards every row is re-read from disk (page cache dropped first) and checked against its GPU
checksum; failing rows are recomputed on the GPU and rewritten, up to 4 rounds. Eval mode, fp32, batch 32.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = '/home/f74134118/OS-SCL/data'                       # gitignored; lives in the main checkout
CKPT = '/home/f74134118/OS-SCL-beats/check_points'
OLD_EMB = '/home/f74134118/OS-SCL-beats/ablation/beats/results/emb'
sys.path.insert(0, REPO)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bx = _load('bt_extract', os.path.join(REPO, 'ablation', 'beats', 'extract.py'))   # ex, pk, tb, TestClips, build
from dataloader import train_dataset     # noqa: E402

KEYS = ('ce', 'pre', 'gmean', 'gmax', 'bmean', 'bmax')
SHAPE = {'ce': (), 'pre': (128,), 'gmean': (768,), 'gmax': (768,), 'bmean': (8, 768), 'bmax': (8, 768)}
DTYPE = {k: (np.float16 if k.startswith('b') else np.float32) for k in KEYS}


def weights(d, xp):
    w = (np.arange(d) % 97 + 1).astype(np.float64)
    return torch.from_numpy(w) if xp == 'torch' else w


def row_chk(x):
    """(n, 2) float64: per-row sum and weighted sum of the stored values. Numpy, for verification."""
    x = np.asarray(x).reshape(len(x), -1).astype(np.float64)
    return np.stack([x.sum(1), x @ weights(x.shape[1], 'np')], 1)


def chk_ok(x, c):
    """Row mask: stored rows x agree with their GPU checksums c (relative 1e-11 of the row's weighted L1 mass)."""
    x64 = np.asarray(x).reshape(len(x), -1).astype(np.float64)
    tol = 1e-11 * (np.abs(x64).sum(1) * 97 + 1)
    return (np.abs(row_chk(x) - c) <= tol[:, None]).all(1)


def forward(net, w, lab):
    """net.forward's computation plus the pooled token grid; every value as stored, with GPU checksums."""
    fb = net.fbank(w)                                     # (B, T, 128)
    tok = net.tokens(fb)                                  # (B, 496, 768)
    tp, fp = fb.shape[1] // 16, fb.shape[2] // 16
    assert tp * fp == tok.shape[1] and fp == 8, (fb.shape, tok.shape)
    pre = net.fc(net.pool(tok.transpose(1, 2)))
    logits = net.arcface(pre.float(), lab)
    grid = tok.reshape(tok.shape[0], tp, fp, tok.shape[2])  # time-major: token t*fp + f
    o = dict(ce=torch.nn.functional.cross_entropy(logits.float(), lab, reduction='none'), pre=pre.float(),
             gmean=tok.mean(1).float(), gmax=tok.amax(1).float(),
             bmean=grid.mean(1).half(), bmax=grid.amax(1).half())
    c = {}
    for k, v in o.items():
        x = v.reshape(v.shape[0], -1).double()
        c[k] = torch.stack([x.sum(1), x @ weights(x.shape[1], 'torch').to(x.device)], 1)
    return o, c


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def run_pass(net, ds, idx, device, mm, chk, desc, bs):
    """Forward the clips `idx` of ds; write rows idx of every memmap in mm, checksums into chk."""
    loader = DataLoader(Subset(ds, list(map(int, idx))), batch_size=bs, num_workers=6, pin_memory=True)
    pos = 0
    with torch.no_grad():
        for b, (w, lab) in enumerate(tqdm(loader, desc=desc, dynamic_ncols=True, mininterval=60)):
            o, c = forward(net, w.to(device, non_blocking=True), lab.to(device))
            rows = idx[pos:pos + len(lab)]
            for k in KEYS:
                mm[k][rows] = o[k].cpu().numpy()
                chk[k][rows] = c[k].cpu().numpy()
            pos += len(lab)
            if b % 64 == 63:
                for k in KEYS:
                    mm[k].flush()
                    drop(mm[k].filename)
    for k in KEYS:
        mm[k].flush()
        drop(mm[k].filename)


def verify(paths, chk):
    """Re-read every row from disk (page cache dropped) -> {key: indices of rows failing their checksum}."""
    bad = {}
    for k, p in paths.items():
        drop(p)
        a = np.load(p, mmap_mode='r')
        fail = []
        for s in range(0, len(a), 2048):
            x = np.array(a[s:s + 2048])
            fail.append(s + np.flatnonzero(~chk_ok(x, chk[k][s:s + 2048])))
        del a
        drop(p)
        bad[k] = np.concatenate(fail)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'emb'))
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: first N clips of each set only')
    args = ap.parse_args()
    r = args.run
    od = os.path.join(args.out, r)
    if os.path.exists(os.path.join(od, 'DONE')):
        print('exists', od)
        return
    os.makedirs(od, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}')

    ref = train_dataset(os.path.join(DATA, 'dataset'), bx.ex.NAME_LIST, {})
    tr_paths, tr_labels = list(ref.unrolled_files_list), ref.labels.numpy()
    te = bx.ex.test_table(DATA)
    meta = dict(np.load(os.path.join(OLD_EMB, 'meta.npz')))
    below = lambda a: np.array([p.split('/data/', 1)[1] for p in a])   # noqa: E731
    assert np.array_equal(below(meta['tr_paths']), below(np.array(tr_paths))), 'train order != ablation/beats'
    assert np.array_equal(below(meta['te_paths']), below(np.array([t[0] for t in te]))), 'test order != ablation/beats'

    with open(os.path.join(CKPT, r, 'config.json'), encoding='UTF-8') as f:
        cfg = json.load(f)
    mask, vidx = bx.ex.replay_valid(DATA, cfg['seed'], len(tr_paths))
    assert int(vidx.sum()) == cfg['valid_idx_sum'] and len(vidx) == cfg['n_valid'], r
    net, _ = bx.build(cfg, pretrained=False)
    net.load_state_dict(torch.load(os.path.join(CKPT, r, 'model.pth'), map_location='cpu', weights_only=True),
                        strict=True)
    net = net.to(device).eval()

    sets = {'tr': bx.tb.Waves(tr_paths, torch.as_tensor(tr_labels), os.path.join(DATA, 'cache')),
            'te': bx.TestClips([t[0] for t in te], torch.as_tensor([t[1] for t in te]))}
    rounds = {}
    for s, ds in sets.items():
        n = args.limit or len(ds)
        paths = {k: os.path.join(od, f'{s}_{k}.npy') for k in KEYS}
        mm = {k: np.lib.format.open_memmap(paths[k], mode='w+', dtype=DTYPE[k], shape=(n,) + SHAPE[k]) for k in KEYS}
        chk = {k: np.zeros((n, 2), np.float64) for k in KEYS}
        run_pass(net, ds, np.arange(n), device, mm, chk, f'{s} {r}', args.bs)
        del mm
        for rnd in range(5):
            bad = verify(paths, chk)
            nbad = {k: int(len(v)) for k, v in bad.items()}
            rounds.setdefault(s, []).append(nbad)
            print(f'{s} verify round {rnd}: failing rows {nbad}', flush=True)
            rows = np.unique(np.concatenate(list(bad.values()))) if any(nbad.values()) else np.array([], int)
            if not len(rows):
                break
            assert rnd < 4, f'ABORT: rows still failing after 4 recompute rounds: {nbad}'
            mm = {k: np.load(paths[k], mmap_mode='r+') for k in KEYS}
            run_pass(net, ds, rows, device, mm, chk, f'{s} recompute {len(rows)}', args.bs)
            del mm
        bx.pk.save_verified(os.path.join(od, f'chk_{s}.npz'), **chk)
        c2 = dict(np.load(os.path.join(od, f'chk_{s}.npz')))
        assert all(np.array_equal(c2[k], chk[k]) for k in KEYS), 'checksum file read back differently'

    # P0: same net, same clips, same numbers as ablation/beats (rows verified on disk above)
    for t in range(3):          # both sides pass through host RAM: a read-side flip gets 3 tries
        old = dict(np.load(os.path.join(OLD_EMB, f'{r}.npz')))
        p0 = {}
        for s in ('tr', 'te'):
            for k in ('ce', 'pre', 'gmean'):
                a = np.load(os.path.join(od, f'{s}_{k}.npy'))
                p0[f'{s}_{k}'] = float(np.abs(a - old[f'{s}_{k}'][:len(a)]).max())
        if max(p0.values()) < 1e-3:
            break
        print('P0 try', t, 'failed', p0, flush=True)
    assert np.array_equal(mask, old['valid']) and np.array_equal(vidx, old['valid_order']), r
    print('P0 max |new - ablation/beats|:', json.dumps(p0), flush=True)
    assert max(p0.values()) < 1e-3, f'ABORT P0: {p0}'
    bx.pk.save_verified(os.path.join(od, 'meta.npz'), valid=mask, valid_order=vidx, seed=cfg['seed'])
    with open(os.path.join(od, 'extract.json'), 'w') as f:
        json.dump(dict(p0=p0, verify_rounds=rounds), f, indent=1)
    open(os.path.join(od, 'DONE'), 'w').close()
    print('wrote', od, flush=True)


if __name__ == '__main__':
    main()
