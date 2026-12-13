#!/usr/bin/env python
"""phase3/beats-adabeam: extract multi-layer BEATs token features (L6, L8, L10, L12) in one pass.

    # Frozen pretrained BEATs_iter3 (zero-shot, 100% training bank):
    python phase3/beats-adabeam/extract.py --gpu 0 --mode frozen \
        --beats_ckpt data/pretrained/hf/BEATs_iter3.pt --run BEATs_iter3_frozen

    # Fine-tuned BEATsASD (bt_arc or bt_clean; 95% ~valid bank + P0 checks):
    python phase3/beats-adabeam/extract.py --gpu 0 --mode finetuned \
        --ckpt_dir /home/f74134118/OS-SCL-beats/check_points \
        --old_emb /home/f74134118/OS-SCL-beats/ablation/beats/results/emb \
        --run BEATsASD_bt_arc_s2040

One process per run (one GPU each). In a SINGLE encoder forward pass (`layer=11`), captures
1-indexed transformer layers {6, 8, 10, 12} from `layer_results` (asserting `layer_norm_first=False`
and `layer_results[12] == final x` to < 1e-5). For each layer L in {6, 8, 10, 12}:
  L{L}_gmean  (n, 768)     fp32  mean over all 496 tokens
  L{L}_gmax   (n, 768)     fp32  max over all 496 tokens
  L{L}_bmean  (n, 8, 768)  fp16  per frequency band (16 mel bins), mean over 62 time patches
  L{L}_bmax   (n, 8, 768)  fp16  per frequency band (16 mel bins), max over 62 time patches
Fine-tuned runs additionally store `ce` (n,) fp32 and `pre` (n, 128) fp32 from L12.

Integrity (smartlab1 faulty non-ECC host RAM): exact ECC-GPU float64 row-checksum layer from
phase3/beats-band/extract.py -- memmap directly to disk, periodic fsync + POSIX_FADV_DONTNEED,
full disk re-read verification + up to 4 recompute rounds, verified chk_{tr,te}.npz, DONE sentinel.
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
DATA = '/home/f74134118/OS-SCL/data'
OLD_META = '/home/f74134118/OS-SCL-beats/ablation/beats/results/emb/meta.npz'
sys.path.insert(0, REPO)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bx = _load('bt_extract', os.path.join(REPO, 'ablation', 'beats', 'extract.py'))
from dataloader import train_dataset                                    # noqa: E402
from model.beats import BEATs, BEATsConfig                              # noqa: E402
from model.beats_asd import BEATsASD, load_pretrained                   # noqa: E402

LAYERS = (6, 8, 10, 12)
LAYER_KEYS = tuple(
    f'L{L}_{stat}' for L in LAYERS for stat in ('gmean', 'gmax', 'bmean', 'bmax')
)
HEAD_KEYS = ('ce', 'pre')
ALL_KEYS = HEAD_KEYS + LAYER_KEYS

SHAPE = {
    'ce': (),
    'pre': (128,),
    **{f'L{L}_gmean': (768,) for L in LAYERS},
    **{f'L{L}_gmax': (768,) for L in LAYERS},
    **{f'L{L}_bmean': (8, 768) for L in LAYERS},
    **{f'L{L}_bmax': (8, 768) for L in LAYERS},
}
DTYPE = {k: (np.float16 if k.endswith(('bmean', 'bmax')) else np.float32) for k in ALL_KEYS}


def keys_for_mode(mode):
    return ALL_KEYS if mode == 'finetuned' else LAYER_KEYS


def weights(d, xp):
    w = (np.arange(d) % 97 + 1).astype(np.float64)
    return torch.from_numpy(w) if xp == 'torch' else w


def row_chk(x):
    """(n, 2) float64: per-row sum and weighted sum of the stored values (numpy verification)."""
    x = np.asarray(x).reshape(len(x), -1).astype(np.float64)
    return np.stack([x.sum(1), x @ weights(x.shape[1], 'np')], 1)


def chk_ok(x, c):
    """Row mask: stored rows x agree with GPU checksums c (rel 1e-11 of weighted L1 mass)."""
    x64 = np.asarray(x).reshape(len(x), -1).astype(np.float64)
    tol = 1e-11 * (np.abs(x64).sum(1) * 97 + 1)
    return (np.abs(row_chk(x) - c) <= tol[:, None]).all(1)


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def _encode_multilayer(backbone, fb, check_equiv=False):
    """Run BEATs patch embed + 12-layer encoder once; return dict {L: (B, 496, 768)} and x_final."""
    b = backbone
    assert not b.encoder.layer_norm_first, 'layer_norm_first=True would skip final LN when layer is set'
    n_layers = len(b.encoder.layers)
    assert n_layers == 12, f'expected 12 BEATs layers, got {n_layers}'

    x = b.patch_embedding(fb.unsqueeze(1))
    x = x.reshape(x.shape[0], x.shape[1], -1).transpose(1, 2)
    x = b.layer_norm(x)
    if b.post_extract_proj is not None:
        x = b.post_extract_proj(x)
    x = b.dropout_input(x)
    x_in = x

    x_final, layer_results = b.encoder(x_in, padding_mask=None, layer=n_layers - 1)
    assert len(layer_results) == n_layers + 1, f'expected {n_layers + 1} layer_results, got {len(layer_results)}'

    out = {}
    for L in LAYERS:
        # layer_results[0] is pre-layer-0 input; layer_results[L][0] is (T, B, C) after 1-indexed layer L
        tok = layer_results[L][0].transpose(0, 1).contiguous()
        assert tok.shape == x_final.shape, (L, tok.shape, x_final.shape)
        out[L] = tok

    diff_12 = float((out[12] - x_final).abs().max().item())
    assert diff_12 < 1e-5, f'layer_results[12] != x_final: max_abs={diff_12}'

    if check_equiv:
        x_plain, _ = b.encoder(x_in, padding_mask=None, layer=None)
        diff_plain = float((out[12] - x_plain).abs().max().item())
        assert diff_plain < 1e-5, f'layer_results[12] != encoder(layer=None): max_abs={diff_plain}'
        print(f'verify layer_results[12]: diff_x_final={diff_12:.2e} diff_layer_none={diff_plain:.2e}', flush=True)

    return out, x_final


_WEIGHT_CACHE = {}


def _gpu_weights(d, device):
    key = (d, device)
    w = _WEIGHT_CACHE.get(key)
    if w is None:
        w = weights(d, 'torch').to(device)
        _WEIGHT_CACHE[key] = w
    return w


def forward_batch(model, mode, w, lab, check_equiv=False):
    """Single forward pass -> (stored-dtype outputs dict, GPU float64 checksums dict)."""
    fb = BEATsASD.fbank(w)                                # (B, 998, 128) fp32
    backbone = model.beats if mode == 'finetuned' else model
    layers_tok, tok12 = _encode_multilayer(backbone, fb, check_equiv=check_equiv)
    tp, fp = fb.shape[1] // 16, fb.shape[2] // 16
    assert tp * fp == tok12.shape[1] and fp == 8, (fb.shape, tok12.shape)

    o = {}
    if mode == 'finetuned':
        pre = model.fc(model.pool(tok12.transpose(1, 2)))
        logits = model.arcface(pre.float(), lab)
        o['ce'] = torch.nn.functional.cross_entropy(logits.float(), lab, reduction='none')
        o['pre'] = pre.float()

    for L in LAYERS:
        tok = layers_tok[L]
        grid = tok.reshape(tok.shape[0], tp, fp, tok.shape[2])   # time-major: token t*fp + f
        o[f'L{L}_gmean'] = tok.mean(1).float()
        o[f'L{L}_gmax'] = tok.amax(1).float()
        o[f'L{L}_bmean'] = grid.mean(1).half()
        o[f'L{L}_bmax'] = grid.amax(1).half()

    c = {}
    for k, v in o.items():
        x = v.reshape(v.shape[0], -1).double()
        c[k] = torch.stack([x.sum(1), x @ _gpu_weights(x.shape[1], x.device)], 1)
    return o, c


def run_pass(model, mode, keys, ds, idx, device, mm, chk, desc, bs, check_first=False):
    """Forward clips `idx` of ds; write rows into memmaps `mm` and GPU checksums into `chk`."""
    loader = DataLoader(Subset(ds, list(map(int, idx))), batch_size=bs, num_workers=6, pin_memory=True)
    pos = 0
    with torch.no_grad():
        for b, (w, lab) in enumerate(tqdm(loader, desc=desc, dynamic_ncols=True, mininterval=60)):
            o, c = forward_batch(model, mode, w.to(device, non_blocking=True), lab.to(device),
                                 check_equiv=(check_first and b == 0))
            rows = idx[pos:pos + len(lab)]
            for k in keys:
                mm[k][rows] = o[k].cpu().numpy()
                chk[k][rows] = c[k].cpu().numpy()
            pos += len(lab)
            if b % 64 == 63:
                for k in keys:
                    mm[k].flush()
                    drop(mm[k].filename)
    for k in keys:
        mm[k].flush()
        drop(mm[k].filename)


def verify(paths, chk):
    """Re-read every row from disk (page cache dropped) -> {key: failing row indices}."""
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


def build_model(args, device):
    if args.mode == 'frozen':
        bcfg, state = load_pretrained(args.beats_ckpt, check_hash=True)
        model = BEATs(BEATsConfig(bcfg))
        for layer in model.encoder.layers:
            layer.self_attn.sdpa = True
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        return model.to(device).eval(), dict(mode='frozen', beats_ckpt=args.beats_ckpt, seed=0)

    ckpt_run = os.path.join(args.ckpt_dir, args.run)
    with open(os.path.join(ckpt_run, 'config.json'), encoding='UTF-8') as f:
        cfg = json.load(f)
    net, _ = bx.build(cfg, pretrained=False)
    net.load_state_dict(
        torch.load(os.path.join(ckpt_run, 'model.pth'), map_location='cpu', weights_only=True),
        strict=True,
    )
    return net.to(device).eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--mode', choices=['frozen', 'finetuned'], required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--beats_ckpt', default=os.path.join(REPO, 'data', 'pretrained', 'hf', 'BEATs_iter3.pt'))
    ap.add_argument('--ckpt_dir', default=os.path.join(REPO, 'check_points'))
    ap.add_argument('--old_emb', default='', help='optional dir with <run>.npz for P0 check (ce, pre, gmean)')
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'emb'))
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: first N clips of each split only')
    args = ap.parse_args()

    od = os.path.join(args.out, args.run)
    if os.path.exists(os.path.join(od, 'DONE')):
        print('exists', od)
        return
    os.makedirs(od, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}')
    keys = keys_for_mode(args.mode)

    ref = train_dataset(os.path.join(DATA, 'dataset'), bx.ex.NAME_LIST, {})
    tr_paths, tr_labels = list(ref.unrolled_files_list), ref.labels.numpy()
    te = bx.ex.test_table(DATA)
    meta = dict(np.load(OLD_META))
    below = lambda a: np.array([p.split('/data/', 1)[1] for p in a])  # noqa: E731
    assert np.array_equal(below(meta['tr_paths']), below(np.array(tr_paths))), 'train order != ablation/beats'
    assert np.array_equal(below(meta['te_paths']), below(np.array([t[0] for t in te]))), 'test order != ablation/beats'

    model, cfg = build_model(args, device)
    if args.mode == 'finetuned':
        mask, vidx = bx.ex.replay_valid(DATA, cfg['seed'], len(tr_paths))
        assert int(vidx.sum()) == cfg['valid_idx_sum'] and len(vidx) == cfg['n_valid'], args.run
        meta_save = dict(valid=mask, valid_order=vidx, seed=cfg['seed'], mode='finetuned')
    else:
        mask = np.zeros(len(tr_paths), dtype=bool)
        mask_2040, _ = bx.ex.replay_valid(DATA, 2040, len(tr_paths))
        meta_save = dict(valid=mask, valid_order=np.array([], dtype=np.int64),
                         valid_s2040=mask_2040, seed=0, mode='frozen')

    sets = {
        'tr': bx.tb.Waves(tr_paths, torch.as_tensor(tr_labels), os.path.join(DATA, 'cache')),
        'te': bx.TestClips([t[0] for t in te], torch.as_tensor([t[1] for t in te])),
    }
    rounds = {}
    first = True
    for s, ds in sets.items():
        n = args.limit or len(ds)
        paths = {k: os.path.join(od, f'{s}_{k}.npy') for k in keys}
        mm = {k: np.lib.format.open_memmap(paths[k], mode='w+', dtype=DTYPE[k], shape=(n,) + SHAPE[k]) for k in keys}
        chk = {k: np.zeros((n, 2), np.float64) for k in keys}
        run_pass(model, args.mode, keys, ds, np.arange(n), device, mm, chk, f'{s} {args.run}', args.bs,
                 check_first=first)
        first = False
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
            mm = {k: np.load(paths[k], mmap_mode='r+') for k in keys}
            run_pass(model, args.mode, keys, ds, rows, device, mm, chk, f'{s} recompute {len(rows)}', args.bs)
            del mm
        bx.pk.save_verified(os.path.join(od, f'chk_{s}.npz'), **chk)
        c2 = dict(np.load(os.path.join(od, f'chk_{s}.npz')))
        assert all(np.array_equal(c2[k], chk[k]) for k in keys), 'checksum file read back differently'

    # In-RAM pooling consistency spot-check on first min(64, n) test rows
    pool_chk = {}
    for L in LAYERS:
        gm = np.load(os.path.join(od, f'te_L{L}_gmean.npy'), mmap_mode='r')[:64].astype(np.float64)
        gx = np.load(os.path.join(od, f'te_L{L}_gmax.npy'), mmap_mode='r')[:64].astype(np.float64)
        bm = np.load(os.path.join(od, f'te_L{L}_bmean.npy'), mmap_mode='r')[:64].astype(np.float64)
        bx_arr = np.load(os.path.join(od, f'te_L{L}_bmax.npy'), mmap_mode='r')[:64].astype(np.float64)
        dm = float(np.abs(gm - bm.mean(1)).max())
        dx = float(np.abs(gx - bx_arr.max(1)).max())
        pool_chk[f'L{L}'] = dict(mean_diff=dm, max_diff=dx)
        assert dm < 5e-2 and dx < 5e-2, f'band vs global mismatch L{L}: {dm}, {dx}'

    # Optional P0 check against existing single-layer dump (ce, pre, L12_gmean)
    p0 = None
    old_path = os.path.join(args.old_emb, f'{args.run}.npz') if args.old_emb else ''
    if args.mode == 'finetuned' and old_path and os.path.exists(old_path):
        for t in range(3):
            old = dict(np.load(old_path))
            p0 = {}
            for s in ('tr', 'te'):
                for k_new, k_old in (('ce', 'ce'), ('pre', 'pre'), ('L12_gmean', 'gmean')):
                    a = np.load(os.path.join(od, f'{s}_{k_new}.npy'))
                    p0[f'{s}_{k_new}'] = float(np.abs(a - old[f'{s}_{k_old}'][:len(a)]).max())
            if max(p0.values()) < 1e-3:
                break
            print('P0 try', t, 'failed', p0, flush=True)
        assert np.array_equal(meta_save['valid'], old['valid']), args.run
        assert np.array_equal(meta_save['valid_order'], old['valid_order']), args.run
        print('P0 max |new - old_emb|:', json.dumps(p0), flush=True)
        assert max(p0.values()) < 1e-3, f'ABORT P0: {p0}'

    bx.pk.save_verified(os.path.join(od, 'meta.npz'), **meta_save)
    with open(os.path.join(od, 'extract.json'), 'w') as f:
        json.dump(dict(run=args.run, mode=args.mode, layers=list(LAYERS), limit=args.limit,
                       p0=p0, pool_chk=pool_chk, verify_rounds=rounds), f, indent=1)
    open(os.path.join(od, 'DONE'), 'w').close()
    print('wrote', od, flush=True)


if __name__ == '__main__':
    main()
