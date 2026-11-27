#!/usr/bin/env python
"""beats-band: dump BEATs' final token map pooled per frequency band, plus what X1f already uses.

    python phase3/beats-band/extract.py --gpu 0 --run BEATsASD_bt_arc_s2040 [--out phase3/beats-band/results/emb]

One process per run (one GPU each). For all 36,283 training clips and every dev and eval test clip
(meta.npz order of ../../ablation/beats), keys tr_* / te_*:
  ce, pre, gmean   as ../../ablation/beats/extract.py (checked against its dumps, P0)
  gmax   (n, 768)        fp32  max over all 496 final tokens
  bmean  (n, 8, 768)     fp16  per frequency band (16 mel bins each), mean over the 62 time patches
  bmax   (n, 8, 768)     fp16  per frequency band, max over the 62 time patches
plus valid, valid_order, seed. The token map is (B, 62 time, 8 freq, 768): BEATs' patch embedding is a
16x16 conv on the (time, mel) fbank, flattened time-major, so token t*8 + f is time patch t, band f.

Eval mode, final weights, fp32, batch 32 -- ablation/beats's extraction settings. Training clips from
data/cache (range-checked, re-decoded if bad), test clips from the wavs. In-RAM checks before writing:
every array finite and in range; mean over bands of bmean == gmean and max over bands of bmax == gmax
(fp16 tolerance). Written with pooled-knn's save_verified (fsync, page-cache drop, CRC re-read).
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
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


def forward(net, w, lab):
    """net.forward's computation, also returning the token grid pooled globally and per band."""
    fb = net.fbank(w)                                     # (B, T, 128)
    tok = net.tokens(fb)                                  # (B, 496, 768)
    tp, fp = fb.shape[1] // 16, fb.shape[2] // 16
    assert tp * fp == tok.shape[1] and fp == 8, (fb.shape, tok.shape)
    pre = net.fc(net.pool(tok.transpose(1, 2)))
    logits = net.arcface(pre.float(), lab)
    grid = tok.reshape(tok.shape[0], tp, fp, tok.shape[2])  # time-major: token t*fp + f
    ce = torch.nn.functional.cross_entropy(logits.float(), lab, reduction='none')
    return dict(ce=ce, pre=pre, gmean=tok.mean(1), gmax=tok.amax(1),
                bmean=grid.mean(1).half(), bmax=grid.amax(1).half())


def check(a, tag):
    for k in KEYS:
        v = a[k].astype(np.float32)
        assert np.isfinite(v).all(), (tag, k)
        assert np.abs(v).max() < (1e3 if k == 'ce' else 1e4), (tag, k, float(np.abs(v).max()))
    assert a['ce'].min() >= 0, tag
    # bands tile the token grid: their means average to the global mean, their maxima max to the global max
    dm = np.abs(a['bmean'].astype(np.float32).mean(1) - a['gmean']).max()
    dx = np.abs(a['bmax'].astype(np.float32).max(1) - a['gmax']).max()
    tol = 2e-3 * max(1.0, float(np.abs(a['gmax']).max()))
    assert dm < tol and dx < tol, (tag, float(dm), float(dx), tol)
    return float(dm), float(dx)


def run_pass(net, loader, device, desc):
    acc = {k: [] for k in KEYS}
    with torch.no_grad():
        for w, lab in tqdm(loader, desc=desc, dynamic_ncols=True, mininterval=60):
            o = forward(net, w.to(device, non_blocking=True), lab.to(device))
            for k in KEYS:
                acc[k].append(o[k].cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'emb'))
    ap.add_argument('--bs', type=int, default=32)
    args = ap.parse_args()
    r = args.run
    dst = os.path.join(args.out, f'{r}.npz')
    if os.path.exists(dst):
        print('exists', dst)
        return
    os.makedirs(args.out, exist_ok=True)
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

    trl = DataLoader(bx.tb.Waves(tr_paths, torch.as_tensor(tr_labels), os.path.join(DATA, 'cache')),
                     batch_size=args.bs, num_workers=6, pin_memory=True)
    tel = DataLoader(bx.TestClips([t[0] for t in te], torch.as_tensor([t[1] for t in te])),
                     batch_size=args.bs, num_workers=6, pin_memory=True)
    tr = run_pass(net, trl, device, f'train {r}')
    tst = run_pass(net, tel, device, f'test {r}')
    cm = {'train': check(tr, 'train'), 'test': check(tst, 'test')}

    old = dict(np.load(os.path.join(OLD_EMB, f'{r}.npz')))      # P0: same net, same clips, same numbers
    p0 = {}
    for k in ('ce', 'pre', 'gmean'):
        for s, a in (('tr', tr), ('te', tst)):
            p0[f'{s}_{k}'] = float(np.abs(a[k] - old[f'{s}_{k}']).max())
    assert np.array_equal(mask, old['valid']) and np.array_equal(vidx, old['valid_order']), r
    print('P0 max |new - ablation/beats|:', json.dumps(p0), 'band checks:', json.dumps(cm), flush=True)
    assert max(p0.values()) < 1e-3, f'ABORT P0: {p0}'

    bx.pk.save_verified(dst, **{f'tr_{k}': v for k, v in tr.items()}, **{f'te_{k}': v for k, v in tst.items()},
                        valid=mask, valid_order=vidx, seed=cfg['seed'])
    with open(os.path.join(args.out, f'{r}.p0.json'), 'w') as f:
        json.dump(dict(p0=p0, band_checks=cm), f, indent=1)
    print('wrote', dst, flush=True)


if __name__ == '__main__':
    main()
