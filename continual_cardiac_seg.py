#!/usr/bin/env python3
"""Unified, reproducible continual-segmentation protocol for the BBR revision (EAAI-26-27622).

One script for every experiment in the revised paper, so that every table comes from the same code,
the same splits and the same evaluation:

  prepare   read CAMUS / CardiacNet / EchoNet-Dynamic once, harmonise labels, fix patient-level
            train/val/test splits, and cache everything as .npz (no per-slice NIfTI reads in training)
  check     overlay the harmonised labels on random frames of every dataset and split (verify labels
            and orientation BEFORE training: this is where the old CardiacNet mapping went wrong)
  stats     dataset table (patients / annotated frames per split), label codebook, distributions of the
            boundary-density and class-presence scores, S_b versus CAMUS image quality, and example
            frames with the highest and lowest S_b
  run       train a task sequence with one or more methods and seeds; every stage is evaluated on the
            held-out TEST split of every task (accuracy matrix R[i][j]), and per-frame metrics are saved
  analyze   tables over seeds plus paired, patient-level comparisons (bootstrap CI, Wilcoxon)
  selftest  synthetic end-to-end run on CPU (no data needed)

Label space (as in nnunet_bridge.py): 0 background, 1 LV cavity, 2 LV myocardium, 3 left atrium.
Each dataset declares which of these structures it ANNOTATES:
  CAMUS        LV, MYO, LA         (manual ED/ES frames; half-sequence frames optional, training only)
  CardiacNet   LV, LA              (RV and RA are not in the shared space; myocardium is not annotated)
  EchoNet      LV                  (ED/ES tracings)
A pixel labelled 0 therefore means "background or a structure this dataset does not annotate". The
segmentation loss is a marginal (partial-label) loss: for each sample the probabilities of the classes
that its dataset does not annotate are merged into background before cross-entropy and Dice, so a
dataset is never asked to call an unannotated structure background. Evaluation uses only the classes
annotated in each dataset.

Protocol decisions (state them in the paper):
  * Model selection for every stage uses the CURRENT task's validation split only; all reported
    numbers come from the test splits, which are never used for selection, tuning or buffer building.
  * The replay buffer is built from the task that has just been learned, AFTER training on it, and is
    never updated with data from later tasks (no online insertion). With more than two tasks the
    capacity is split evenly over the tasks seen so far; older tasks keep their highest-ranked samples.
  * Stage 1 (first task) is identical for every method of a seed and is trained once and reused.
  * Images are padded to square (no aspect distortion) and resized to --size; intensity min-max per frame.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit('needs OpenCV: pip install opencv-python')

LABELS = {'background': 0, 'LV': 1, 'MYO': 2, 'LA': 3}
CLASS_NAMES = ['BG', 'LV', 'MYO', 'LA']
NUM_CLASSES = 4
IGNORE = -1

# Structures annotated by each dataset (foreground class IDs in the shared space).
ANNOTATED = {'camus': (1, 2, 3), 'cardiacnet': (1, 3), 'echonet': (1,)}

# Raw label ID -> shared class ID. Anything not listed becomes 0.
CAMUS_MAP = {0: 0, 1: 1, 2: 2, 3: 3}                 # CAMUS: 1 LV endo (cavity), 2 myocardium, 3 LA
# CardiacNet A4C masks have four chambers. Geometry of the released masks (apex at the bottom of the
# stored image; left-heart chambers larger in Non-ASD cases) indicates 4 = LV, 3 = LA, 1 = RV, 2 = RA.
# CONFIRM with the dataset authors' answer before training (override with --cardiacnet-map).
CARDIACNET_MAP = {0: 0, 1: 0, 2: 0, 3: 3, 4: 1}

# Orientation that brings each dataset to the CAMUS convention (apex at the top of the image).
# Verify with `check`. Options: none, flipud, fliplr, rot180, T
ORIENT = {'camus': 'none', 'cardiacnet': 'flipud', 'echonet': 'none'}


# ======================================================================================
# Small utilities
# ======================================================================================
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def stable_rng(*keys):
    h = hashlib.sha256('|'.join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], 'little'))


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def orient(x, mode):
    if mode == 'none':
        return x
    if mode == 'flipud':
        return x[..., ::-1, :]
    if mode == 'fliplr':
        return x[..., :, ::-1]
    if mode == 'rot180':
        return x[..., ::-1, ::-1]
    if mode == 'T':
        return np.swapaxes(x, -1, -2)
    raise ValueError(mode)


def to_square(img, mask, size):
    """Pad to square (centred, zeros / label 0), then resize: image INTER_AREA, mask nearest."""
    h, w = img.shape
    s = max(h, w)
    py, px = (s - h) // 2, (s - w) // 2
    im = np.zeros((s, s), np.float32)
    im[py:py + h, px:px + w] = img
    mk = np.zeros((s, s), np.int16)
    mk[py:py + h, px:px + w] = mask
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(mk.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(np.int8)
    return im, mk


def minmax_u8(x):
    x = x.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-8:
        return np.zeros(x.shape, np.uint8)
    return np.round(255 * (x - lo) / (hi - lo)).astype(np.uint8)


def remap(mask, table):
    out = np.zeros(mask.shape, np.int16)
    for raw, new in table.items():
        out[mask == raw] = new
    return out


def parse_map(s):
    return {int(a): int(b) for a, b in (kv.split(':') for kv in s.split(','))}


# ======================================================================================
# Dataset preparation
# ======================================================================================
def read_nii(path):
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def read_cfg(path):
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if ':' in line:
                k, v = line.split(':', 1)
                out[k.strip()] = v.strip()
    return out


def _stack(imgs, masks, size):
    if imgs:
        return np.stack(imgs), np.stack(masks)
    return np.zeros((0, size, size), np.uint8), np.zeros((0, size, size), np.int8)


def prep_camus(root, size, use_half_seq):
    """CAMUS: official split (database_split/subgroup_*.txt). Manual ED/ES frames for every split;
    half-sequence frames (if requested) are added to TRAIN only and flagged as non-manual."""
    root = Path(root)
    splits = {}
    for sp, fn in (('train', 'subgroup_training.txt'), ('val', 'subgroup_validation.txt'), ('test', 'subgroup_testing.txt')):
        f = root / 'database_split' / fn
        if not f.exists():
            sys.exit(f'missing {f}')
        splits[sp] = [l.strip() for l in f.read_text().split() if l.strip()]
    out = {}
    for sp, pids in splits.items():
        imgs, masks, meta = [], [], []
        for pid in pids:
            pdir = root / 'database_nifti' / pid
            for view in ('2CH', '4CH'):
                cfg = read_cfg(pdir / f'Info_{view}.cfg')
                for phase in ('ED', 'ES'):
                    fi, fm = pdir / f'{pid}_{view}_{phase}.nii.gz', pdir / f'{pid}_{view}_{phase}_gt.nii.gz'
                    if not (fi.exists() and fm.exists()):
                        continue
                    im, mk = np.squeeze(read_nii(fi)), np.squeeze(read_nii(fm))
                    im, mk = to_square(minmax_u8(orient(im, ORIENT['camus'])).astype(np.float32),
                                       remap(orient(mk, ORIENT['camus']), CAMUS_MAP), size)
                    imgs.append(im.astype(np.uint8)); masks.append(mk)
                    meta.append(dict(pid=pid, view=view, phase=phase, manual=1,
                                     quality=cfg.get('ImageQuality', ''), frame=-1))
                if use_half_seq and sp == 'train':
                    fi, fm = pdir / f'{pid}_{view}_half_sequence.nii.gz', pdir / f'{pid}_{view}_half_sequence_gt.nii.gz'
                    if fi.exists() and fm.exists():
                        vi, vm = read_nii(fi), read_nii(fm)
                        ed, es = int(cfg.get('ED', 1)) - 1, int(cfg.get('ES', len(vi))) - 1
                        for t in range(len(vi)):
                            if t in (ed, es):        # already included as manual ED/ES frames
                                continue
                            im, mk = to_square(minmax_u8(orient(vi[t], ORIENT['camus'])).astype(np.float32),
                                               remap(orient(vm[t], ORIENT['camus']), CAMUS_MAP), size)
                            imgs.append(im.astype(np.uint8)); masks.append(mk)
                            meta.append(dict(pid=pid, view=view, phase='seq', manual=0,
                                             quality=cfg.get('ImageQuality', ''), frame=t))
        out[sp] = (*_stack(imgs, masks, size), meta)
        log(f'CAMUS {sp}: {len(pids)} patients, {len(imgs)} frames')
    return out


def sector_box(video, thr=8, margin=4):
    """Bounding box of the largest bright connected region of the temporal-max image (the scan sector)."""
    mx = video.max(0).astype(np.uint8) if video.ndim == 3 else video.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats((mx > thr).astype(np.uint8), 8)
    if n <= 1:
        return 0, mx.shape[0], 0, mx.shape[1]
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[k, :4]
    return max(0, y - margin), min(mx.shape[0], y + h + margin), max(0, x - margin), min(mx.shape[1], x + w + margin)


def prep_cardiacnet(root, size, cmap, split_seed, ratios=(0.7, 0.1, 0.2), min_fg=0.002):
    """CardiacNet-ASD: only frames that carry a label are used (about 5-7 per video). Label files with
    no annotation at all are skipped and listed. Patient-level split stratified by cohort (ASD / Non-ASD),
    fixed by split_seed and written to the split manifest."""
    root = Path(root) / 'CardiacNet' / 'CardiacNet-ASD'
    cases, empty = [], []
    for cohort in ('ASD', 'Non-ASD'):
        for fl in sorted((root / cohort).glob('*_label.nii*')):
            key = fl.name.split('_label')[0]
            fi = next(iter(sorted((root / cohort).glob(f'{key}_image.nii*'))), None)
            if fi is None:
                continue
            cases.append((cohort, key, fi, fl))
    rng = stable_rng('cardiacnet_split', split_seed)
    assign = {}
    for cohort in ('ASD', 'Non-ASD'):
        ids = [f'{c}_{k}' for c, k, _, _ in cases if c == cohort]
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = int(round(ratios[0] * n)), int(round(ratios[1] * n))
        for i, pid in enumerate(ids):
            assign[pid] = 'train' if i < n_tr else ('val' if i < n_tr + n_va else 'test')
    acc = {sp: ([], [], []) for sp in ('train', 'val', 'test')}
    dropped = []
    for cohort, key, fi, fl in cases:
        pid = f'{cohort}_{key}'
        vm = read_nii(fl)
        if vm.ndim == 2:
            vm = vm[None]
        lab_t = [t for t in range(vm.shape[0]) if vm[t].max() > 0]
        if not lab_t:
            empty.append(pid)
            continue
        vi = read_nii(fi)
        if vi.ndim == 4:                      # (T, H, W, C) colour video
            vi = vi[..., 0]
        y0, y1, x0, x1 = sector_box(vi)       # crop to the ultrasound sector (drops ECG trace / text margins)
        for t in lab_t:
            mk_raw = remap(vm[t], cmap)
            fg = (mk_raw > 0).mean()
            if fg < min_fg:                   # stray or RV/RA-only annotation: nothing of the shared space
                dropped.append((pid, t, round(float(fg), 5)))
                continue
            im, mk = to_square(minmax_u8(orient(vi[t, y0:y1, x0:x1], ORIENT['cardiacnet'])).astype(np.float32),
                               orient(mk_raw[y0:y1, x0:x1], ORIENT['cardiacnet']), size)
            a = acc[assign[pid]]
            a[0].append(im.astype(np.uint8)); a[1].append(mk)
            a[2].append(dict(pid=pid, view='A4C', phase='annot', manual=1, quality=cohort, frame=t))
    out = {}
    for sp, (i, m, meta) in acc.items():
        out[sp] = (*_stack(i, m, size), meta)
        log(f'CardiacNet {sp}: {len(set(x["pid"] for x in meta))} patients, {len(i)} annotated frames')
    if empty:
        log(f'CardiacNet: {len(empty)} label files without any annotation skipped: {empty}')
    if dropped:
        log(f'CardiacNet: {len(dropped)} labelled frames dropped (<{min_fg:.1%} LV/LA pixels): {dropped[:20]}')
    return out, dict(empty_label_files=empty, dropped_frames=dropped)


def _echonet_mask(rows, size0=112):
    from skimage.draw import polygon
    x1, y1, x2, y2 = (np.array([r[k] for r in rows], np.float64) for k in range(4))
    x = np.concatenate((x1[1:], np.flip(x2[1:])))
    y = np.concatenate((y1[1:], np.flip(y2[1:])))
    rr, cc = polygon(np.rint(y).astype(int), np.rint(x).astype(int), (size0, size0))
    m = np.zeros((size0, size0), np.int16)
    m[rr, cc] = 1
    return m


def prep_echonet(root, size, n_per_split, split_seed):
    """EchoNet-Dynamic: official TRAIN/VAL/TEST split, subsampled to n_per_split videos per split
    (fixed by split_seed). Uses the two traced frames (ED, ES) of each video; LV only."""
    root = Path(root) / 'EchoNet-Dynamic'
    files = {}
    with open(root / 'FileList.csv', newline='') as f:
        for r in csv.DictReader(f):
            name = r['FileName'] if r['FileName'].endswith('.avi') else r['FileName'] + '.avi'
            files[name] = r['Split'].strip().lower()
    trace = defaultdict(lambda: defaultdict(list))
    with open(root / 'VolumeTracings.csv', newline='') as f:
        for r in csv.DictReader(f):
            trace[r['FileName']][int(r['Frame'])].append((float(r['X1']), float(r['Y1']), float(r['X2']), float(r['Y2'])))
    out = {}
    for sp, n in zip(('train', 'val', 'test'), n_per_split):
        names = sorted(v for v, s in files.items() if s == sp and v in trace and len(trace[v]) >= 2
                       and (root / 'Videos' / v).exists())
        rng = stable_rng('echonet_split', split_seed, sp)
        if n and n < len(names):
            names = sorted(rng.choice(names, n, replace=False).tolist())
        imgs, masks, meta = [], [], []
        for v in names:
            cap = cv2.VideoCapture(str(root / 'Videos' / v))
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            cap.release()
            fts = sorted(trace[v])
            vols = {}
            for t in fts:
                if t < len(frames):
                    vols[t] = _echonet_mask(trace[v][t], frames[t].shape[0])
            if len(vols) < 1:
                continue
            areas = {t: m.sum() for t, m in vols.items()}
            ed = max(areas, key=areas.get)
            for t, m in vols.items():
                im, mk = to_square(minmax_u8(orient(frames[t], ORIENT['echonet'])).astype(np.float32),
                                   orient(m, ORIENT['echonet']), size)
                imgs.append(im.astype(np.uint8)); masks.append(mk)
                meta.append(dict(pid=v[:-4], view='A4C', phase='ED' if t == ed else 'ES', manual=1, quality='', frame=t))
        out[sp] = (*_stack(imgs, masks, size), meta)
        log(f'EchoNet {sp}: {len(names)} videos, {len(imgs)} traced frames')
    return out


def cmd_prepare(a):
    global CARDIACNET_MAP
    if a.cardiacnet_map:
        CARDIACNET_MAP = parse_map(a.cardiacnet_map)
    for k in ('camus', 'cardiacnet', 'echonet'):
        v = getattr(a, f'orient_{k}')
        if v:
            ORIENT[k] = v
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    manifest = dict(size=a.size, orient=ORIENT, cardiacnet_map=CARDIACNET_MAP, camus_map=CAMUS_MAP,
                    annotated=ANNOTATED, split_seed=a.split_seed, datasets={})
    for ds in a.datasets.split(','):
        t0 = time.time()
        if ds == 'camus':
            res = prep_camus(a.root, a.size, a.camus_half_seq)
        elif ds == 'cardiacnet':
            res, excl = prep_cardiacnet(a.root, a.size, CARDIACNET_MAP, a.split_seed)
            manifest['cardiacnet_exclusions'] = excl
        elif ds == 'echonet':
            res = prep_echonet(a.root, a.size, [int(x) for x in a.echonet_videos.split(',')], a.split_seed)
        else:
            sys.exit(f'unknown dataset {ds}')
        manifest['datasets'][ds] = {}
        for sp, (im, mk, meta) in res.items():
            np.savez_compressed(cache / f'{ds}_{sp}.npz', images=im, masks=mk,
                                meta=np.array(json.dumps(meta)))
            manifest['datasets'][ds][sp] = dict(frames=len(im), patients=sorted(set(m['pid'] for m in meta)))
        log(f'{ds}: cached in {time.time() - t0:.0f}s')
    old = cache / 'manifest.json'
    if old.exists():
        prev = json.loads(old.read_text())
        prev['datasets'].update(manifest['datasets'])
        manifest['datasets'] = prev['datasets']
    save_json(manifest, old)
    log(f'manifest (split patient lists, label maps, orientation) -> {old}')


def load_split(cache, ds, sp):
    d = np.load(Path(cache) / f'{ds}_{sp}.npz')
    return dict(images=d['images'], masks=d['masks'], meta=json.loads(str(d['meta'])), name=ds)


# ======================================================================================
# check / stats
# ======================================================================================
COLORS = {1: (0, 0, 255), 2: (0, 255, 0), 3: (255, 0, 0)}


def overlay(img, mask, txt=''):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ov = rgb.copy()
    for c, col in COLORS.items():
        ov[mask == c] = col
    out = cv2.addWeighted(rgb, 0.6, ov, 0.4, 0)
    if txt:
        cv2.putText(out, txt, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return out


def cmd_check(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets.split(','):
        rows = []
        for sp in ('train', 'val', 'test'):
            d = load_split(a.cache, ds, sp)
            if not len(d['images']):
                continue
            idx = stable_rng('check', ds, sp).choice(len(d['images']), min(6, len(d['images'])), replace=False)
            rows.append(np.hstack([overlay(d['images'][i], d['masks'][i], f"{sp} {d['meta'][i]['pid']} {d['meta'][i]['phase']}")
                                   for i in idx]))
        w = max(r.shape[1] for r in rows)
        grid = np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows])
        cv2.putText(grid, f'{ds}: red=LV green=MYO blue=LA', (3, grid.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imwrite(str(out / f'check_{ds}.png'), grid)
        log(f'wrote {out / f"check_{ds}.png"}')


def boundary_map_np(m):
    from scipy.ndimage import maximum_filter, minimum_filter
    m = m.astype(np.int16)
    return (maximum_filter(m, 3, mode='nearest') != minimum_filter(m, 3, mode='nearest'))


def boundary_density(masks):
    """S_b: fraction of pixels whose 3x3 (8-connected) neighbourhood contains more than one label.
    Class-agnostic; includes boundaries with background; computed at the training resolution."""
    return np.array([boundary_map_np(m).mean() for m in masks], np.float64)


def class_score(masks, ds, mode='presence', ref_masks=None):
    """S_c. presence: sum_c w_c * 1[c present], w_c = 1 / (#frames of the pool containing c), c over the
    classes annotated by the dataset (background excluded); smoothing +1 avoids division by zero.
    pixel: sum_c w_c * area_c / HW, w_c = 1 / (mean area fraction of c over the pool)."""
    cls = ANNOTATED[ds]
    ref = masks if ref_masks is None else ref_masks
    if mode == 'presence':
        pres = np.stack([(masks == c).any(axis=(1, 2)) for c in cls], 1).astype(np.float64)
        n_c = np.stack([(ref == c).any(axis=(1, 2)) for c in cls], 1).sum(0) + 1.0
        return (pres / n_c).sum(1)
    frac = np.stack([(masks == c).mean(axis=(1, 2)) for c in cls], 1)
    ref_frac = np.stack([(ref == c).mean(axis=(1, 2)) for c in cls], 1).mean(0) + 1e-6
    return (frac / ref_frac).sum(1)


def minmax01(x):
    x = np.asarray(x, np.float64)
    r = x.max() - x.min()
    return np.zeros_like(x) if r < 1e-12 else (x - x.min()) / r


def cmd_stats(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table, summary = [], {}
    for ds in a.datasets.split(','):
        summary[ds] = {}
        for sp in ('train', 'val', 'test'):
            d = load_split(a.cache, ds, sp)
            m, meta = d['masks'], d['meta']
            if not len(m):
                table.append(dict(dataset=ds, split=sp, patients=0, frames=0, manual_frames=0, frames_per_patient=0))
                continue
            sb, scp, scx = boundary_density(m), class_score(m, ds, 'presence'), class_score(m, ds, 'pixel')
            pres = {CLASS_NAMES[c]: float((m == c).any(axis=(1, 2)).mean()) for c in ANNOTATED[ds]}
            area = {CLASS_NAMES[c]: float((m == c).mean()) for c in ANNOTATED[ds]}
            pids = [x['pid'] for x in meta]
            table.append(dict(dataset=ds, split=sp, patients=len(set(pids)), frames=len(m),
                              manual_frames=sum(x['manual'] for x in meta),
                              frames_per_patient=round(len(m) / max(1, len(set(pids))), 2)))
            summary[ds][sp] = dict(
                class_presence=pres, class_area_fraction=area,
                S_b=dict(zip(('mean', 'sd', 'min', 'p10', 'p50', 'p90', 'max'),
                             [sb.mean(), sb.std(), sb.min(), *np.percentile(sb, [10, 50, 90]), sb.max()])),
                S_c_presence_unique_values=sorted(set(np.round(scp, 6).tolist()))[:20],
                S_c_presence_sd=float(scp.std()), S_c_pixel_sd=float(scx.std()))
            if ds == 'camus':
                q = defaultdict(list)
                for v, x in zip(sb, meta):
                    q[x['quality'] or 'NA'].append(v)
                summary[ds][sp]['S_b_by_image_quality'] = {k: dict(n=len(v), mean=float(np.mean(v)), sd=float(np.std(v)))
                                                           for k, v in q.items()}
            if sp == 'train':
                order = np.argsort(sb)
                k = min(6, len(order))
                top = np.hstack([overlay(d['images'][i], m[i], f'Sb={sb[i]:.3f}') for i in order[-k:][::-1]])
                bot = np.hstack([overlay(d['images'][i], m[i], f'Sb={sb[i]:.3f}') for i in order[:k]])
                cv2.imwrite(str(out / f'sb_extremes_{ds}.png'), np.vstack([top, bot]))   # row 1 highest, row 2 lowest
    with open(out / 'dataset_table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    man = json.loads((Path(a.cache) / 'manifest.json').read_text())
    codebook = [
        dict(dataset='CAMUS', raw=k, structure={0: 'background', 1: 'LV endocardium (cavity)', 2: 'LV myocardium', 3: 'left atrium'}[int(k)],
             shared=CLASS_NAMES[v]) for k, v in man['camus_map'].items()] + [
        dict(dataset='CardiacNet', raw=k, structure={0: 'background', 1: 'RV', 2: 'RA', 3: 'LA', 4: 'LV'}.get(int(k), '?'),
             shared=CLASS_NAMES[v] if v else 'background / not in shared space') for k, v in man['cardiacnet_map'].items()] + [
        dict(dataset='EchoNet-Dynamic', raw='trace', structure='LV endocardial tracing', shared='LV')]
    save_json(dict(table=table, scores=summary, codebook=codebook, annotated={k: [CLASS_NAMES[c] for c in v] for k, v in ANNOTATED.items()}),
              out / 'dataset_stats.json')
    for r in table:
        print(r)
    log(f'wrote {out}/dataset_table.csv, dataset_stats.json, sb_extremes_*.png')


# ======================================================================================
# Model, losses, metrics
# ======================================================================================
def build_model(base, boundary_head):
    import torch.nn as nn
    import torch.nn.functional as F
    import torch

    class DoubleConv(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                     nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        def forward(self, x):
            return self.net(x)

    class Up(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.up = nn.ConvTranspose2d(i, i // 2, 2, 2)
            self.conv = DoubleConv(i, o)

        def forward(self, x1, x2):
            x1 = self.up(x1)
            dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
            x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
            return self.conv(torch.cat([x2, x1], 1))

    class BoundaryUNet(nn.Module):
        """Same U-Net as the submitted paper: 4 down / 4 up stages, channels base*(1,2,4,8,16),
        3x3 conv + BN + ReLU (x2), 2x2 max-pool, 2x2 transposed-conv upsampling, 1x1 segmentation head
        (softmax over 4 classes) and 1x1 boundary head (sigmoid). PyTorch default initialisation."""

        def __init__(self):
            super().__init__()
            b = base
            self.inc = DoubleConv(1, b)
            self.downs = nn.ModuleList([nn.Sequential(nn.MaxPool2d(2), DoubleConv(b * 2 ** k, b * 2 ** (k + 1))) for k in range(4)])
            self.ups = nn.ModuleList([Up(b * 2 ** (k + 1), b * 2 ** k) for k in (3, 2, 1, 0)])
            self.seg_head = nn.Conv2d(b, NUM_CLASSES, 1)
            self.boundary_head = nn.Conv2d(b, 1, 1) if boundary_head else None

        def forward(self, x, return_feat=False, return_all=False):
            xs = [self.inc(x)]
            for d in self.downs:
                xs.append(d(xs[-1]))
            h = xs[-1]
            hs = []
            for u, skip in zip(self.ups, xs[-2::-1]):
                h = u(h, skip)
                hs.append(h)
            out = {'seg': self.seg_head(h), 'boundary': self.boundary_head(h) if self.boundary_head is not None else None}
            if return_feat:
                out['feat'] = xs[-1].mean(dim=(2, 3))
            if return_all:
                out['feats'] = xs + hs          # encoder and decoder feature maps (for POD distillation)
            return out

    return BoundaryUNet()


def marginal_probs(logits, ann):
    """Merge the probabilities of classes not annotated by a sample's dataset into background.
    logits (B,C,H,W); ann (B,C) bool with ann[:,0] = True. Returns reduced probabilities q (B,C,H,W)
    (unannotated channels zero)."""
    import torch
    p = torch.softmax(logits.float(), 1)
    m = ann[:, :, None, None].float()
    q = p * m
    q[:, 0] = q[:, 0] + (p * (1 - m)).sum(1)
    return q


def seg_loss(logits, target, ann, eps=1e-6):
    """Marginal cross-entropy (mean over valid pixels) + soft Dice averaged over foreground classes;
    for class c the Dice is computed over the samples of the batch whose dataset annotates c."""
    import torch
    q = marginal_probs(logits, ann).clamp_min(1e-7)
    valid = target >= 0
    t = target.clamp_min(0)
    ce = -(torch.log(q.gather(1, t[:, None]))[:, 0])[valid].mean()
    dices = []
    for c in range(1, NUM_CLASSES):
        sel = ann[:, c]
        if not bool(sel.any()):
            continue
        pc = q[sel, c] * valid[sel]
        tc = ((target[sel] == c) & valid[sel]).float()
        dices.append((2 * (pc * tc).sum() + eps) / (pc.sum() + tc.sum() + eps))
    dice = 1 - torch.stack(dices).mean() if dices else torch.zeros((), device=logits.device)
    return ce + dice


def pod_loss(fs, ft):
    """Pooled-output distillation (POD; Douillard et al., PODNet 2020 / PLOP 2021): for every feature map,
    sum over width and over height, concatenate, L2-normalise per sample, and penalise the Euclidean distance
    between student and teacher; averaged over layers."""
    import torch
    tot = 0.0
    for a, b in zip(fs, ft):
        a, b = a.float(), b.float()
        pa = torch.cat([a.sum(2).flatten(1), a.sum(3).flatten(1)], 1)
        pb = torch.cat([b.sum(2).flatten(1), b.sum(3).flatten(1)], 1)
        pa = torch.nn.functional.normalize(pa, dim=1)
        pb = torch.nn.functional.normalize(pb, dim=1)
        tot = tot + (pa - pb).norm(dim=1).mean()
    return tot / len(fs)


def boundary_target(target):
    import torch.nn.functional as F
    x = target.float().unsqueeze(1)
    return (F.max_pool2d(x, 3, 1, 1) != -F.max_pool2d(-x, 3, 1, 1)).float()


def total_task_loss(out, y, ann, lam_b):
    import torch.nn.functional as F
    loss = seg_loss(out['seg'], y, ann)
    if out['boundary'] is not None and lam_b > 0:
        loss = loss + lam_b * F.binary_cross_entropy_with_logits(out['boundary'].float(), boundary_target(y))
    return loss


def surface_distances(a, b):
    """Symmetric surface distances (pixels) between binary masks a and b (both non-empty)."""
    from scipy.ndimage import distance_transform_edt
    sa = a & ~cv2.erode(a.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    sb = b & ~cv2.erode(b.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    da = distance_transform_edt(~sb)[sa]
    db = distance_transform_edt(~sa)[sb]
    return np.concatenate([da, db])


NSD_TOL = 2.0          # surface-Dice tolerance in pixels at the cached resolution (set by --nsd-tol)


def _border(m):
    return m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def surface_dice(p, g, tol):
    """Normalised surface Dice (Nikolov et al., 2021): fraction of both boundaries lying within tol
    pixels of the other boundary."""
    from scipy.ndimage import distance_transform_edt
    bp, bg = _border(p), _border(g)
    if not bp.any() or not bg.any():
        return 0.0
    dp = distance_transform_edt(~bg)[bp]
    dg = distance_transform_edt(~bp)[bg]
    return float(((dp <= tol).sum() + (dg <= tol).sum()) / (len(dp) + len(dg)))


def n_components(m):
    return int(cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1) if m.any() else 0


def n_holes(m):
    """Background regions fully enclosed by m (4-connected background, 8-connected foreground)."""
    if not m.any():
        return 0
    inv = np.pad(~m, 1, constant_values=True).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    outside = lab[0, 0]
    return int(n - 1 - (1 if outside > 0 else 0))


def frame_metrics(pred, gt, classes):
    """Per annotated class: (Dice, HD95, ASSD, surface Dice, #components, #holes) in pixels at the cached
    resolution (padded square). Empty-reference classes are skipped; an empty prediction for a
    non-empty reference gets Dice 0, surface Dice 0 and distances equal to the image diagonal."""
    diag = math.hypot(*gt.shape)
    res = {}
    for c in classes:
        g, p = gt == c, pred == c
        if not g.any():
            continue
        inter = (g & p).sum()
        dice = 2 * inter / (g.sum() + p.sum())
        if p.any():
            d = surface_distances(p, g)
            hd95, assd, nsd = float(np.percentile(d, 95)), float(d.mean()), surface_dice(p, g, NSD_TOL)
        else:
            hd95 = assd = diag
            nsd = 0.0
        res[CLASS_NAMES[c]] = (float(dice), hd95, assd, nsd, n_components(p), n_holes(p))
    return res


def anatomical_checks(m, ds, present):
    """Frame-level plausibility of a label map (in the spirit of Painchaud et al., 2020), restricted to
    the structures annotated by the dataset and present in the reference frame:
      single   every structure is one connected component
      noholes  LV and LA have no holes; in CAMUS, LV+MYO together have no holes
      lv_la    CAMUS only: LV and LA touch (CardiacNet annotations leave a gap at the mitral valve)
      lv_wall  CAMUS only: at most 5% of the LV boundary touches background (MYO wraps the LV)
    Returns dict of booleans; 'plausible' = all checks pass."""
    out = {}
    out['single'] = all(n_components(m == c) == 1 for c in present)
    hole_free = [c for c in present if c in (1, 3)]
    ok = all(n_holes(m == c) == 0 for c in hole_free)
    if ds == 'camus' and 2 in present:
        ok = ok and n_holes((m == 1) | (m == 2)) == 0
    out['noholes'] = ok
    if ds == 'camus' and 1 in present and 3 in present:     # CardiacNet leaves a gap at the mitral valve
        lv = m == 1
        out['lv_la'] = bool((cv2.dilate(lv.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (m == 3)).any())
    if ds == 'camus' and 1 in present and 2 in present:
        lv = m == 1
        b = _border(lv)
        bgd = cv2.dilate((m == 0).astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)).astype(bool)
        out['lv_wall'] = bool(b.sum() == 0 or (b & bgd).sum() / b.sum() <= 0.05)
    out['plausible'] = all(out.values())
    return out


# ======================================================================================
# Corruption of replay masks (controlled perturbation experiment)
# ======================================================================================
def corrupt_mask(mask, level, kind, rng, ds, p_apply=0.7):
    """Structural: with probability p_apply per foreground class, translate the class region by up to
    2*level pixels (uniform in each axis) and then erode or dilate it (50/50) with a square kernel of
    size 2*level+1; classes are repainted in the order MYO, LV, LA, and pixels left uncovered become 0.
    Pixel: flip a fraction 0.04*level of the pixels to a random annotated label (non-structural control).
    level 0 returns the mask unchanged."""
    if level <= 0:
        return mask.copy()
    if kind == 'pixel':
        out = mask.copy()
        flip = rng.random(mask.shape) < 0.04 * level
        labs = np.array((0,) + ANNOTATED[ds])
        out[flip] = rng.choice(labs, int(flip.sum()))
        return out
    h, w = mask.shape
    out = np.zeros_like(mask)
    k = np.ones((2 * level + 1, 2 * level + 1), np.uint8)
    for c in sorted(ANNOTATED[ds], key=lambda c: {2: 0, 1: 1, 3: 2}[c]):
        reg = (mask == c).astype(np.uint8)
        if not reg.any():
            continue
        if rng.random() < p_apply:
            dy, dx = rng.integers(-2 * level, 2 * level + 1, 2)
            reg = cv2.warpAffine(reg, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_NEAREST)
            reg = cv2.erode(reg, k) if rng.random() < 0.5 else cv2.dilate(reg, k)
        out[reg.astype(bool)] = c
    return out


# ======================================================================================
# Replay-buffer selection
# ======================================================================================
def rank_by(score, pids, k, cap, descending=True):
    order = np.argsort(-score if descending else score, kind='stable')
    chosen, per = [], Counter()
    for i in order:
        if cap and per[pids[i]] >= cap:
            continue
        chosen.append(int(i))
        per[pids[i]] += 1
        if len(chosen) == k:
            break
    return chosen


def random_patient_stratified(pids, k, cap, rng):
    """Round-robin over shuffled patients, one random frame per patient per round."""
    by = defaultdict(list)
    for i, p in enumerate(pids):
        by[p].append(i)
    for v in by.values():
        rng.shuffle(v)
    pats = list(by)
    rng.shuffle(pats)
    chosen, r = [], 0
    while len(chosen) < k and any(by.values()):
        for p in pats:
            if by[p] and (not cap or r < cap):
                chosen.append(by[p].pop())
                if len(chosen) == k:
                    break
        r += 1
        if cap and r >= cap:
            break
    return chosen


def kcenter_greedy(feat, k, rng):
    import torch
    n = len(feat)
    k = min(k, n)
    first = int(rng.integers(n))
    chosen = [first]
    dist = torch.cdist(feat, feat[first:first + 1])[:, 0]
    for _ in range(k - 1):
        i = int(torch.argmax(dist))
        chosen.append(i)
        dist = torch.minimum(dist, torch.cdist(feat, feat[i:i + 1])[:, 0])
    return chosen


def herding(feat, k):
    import torch
    mu = feat.mean(0)
    chosen, acc = [], torch.zeros_like(mu)
    avail = torch.ones(len(feat), dtype=torch.bool, device=feat.device)
    for t in range(1, min(k, len(feat)) + 1):
        cand = ((mu[None] - (acc[None] + feat) / t) ** 2).sum(1)
        cand[~avail] = float('inf')
        i = int(torch.argmin(cand))
        chosen.append(i)
        acc += feat[i]
        avail[i] = False
    return chosen


# Methods. sel = buffer selection rule; samp = replay sampling; ws = weighted current-task sampler.
METHODS = {
    'finetune': dict(),
    'ewc': dict(reg='ewc'),
    'lwf': dict(reg='lwf'),
    'pod': dict(reg='pod'),                                                 # PLOP/PODNet feature distillation
    'replay_random': dict(sel='random', samp='uniform'),
    'replay_random_ws': dict(sel='random', samp='uniform', ws=True),       # = "Weighted Sampler Replay"
    'replay_boundary': dict(sel='boundary', samp='priority'),
    'replay_boundary_bottom': dict(sel='boundary_bottom', samp='uniform'),  # diagnostic
    'replay_class': dict(sel='class', samp='priority'),
    'bbr': dict(sel='bbr', samp='priority'),                                # the paper's method
    'bbr_ws': dict(sel='bbr', samp='priority', ws=True),
    'replay_loss': dict(sel='loss', samp='uniform'),
    'replay_kcenter': dict(sel='kcenter', samp='uniform'),
    'replay_herding': dict(sel='herding', samp='uniform'),                 # iCaRL-style exemplar selection
    'joint': dict(joint=True),
}


# ======================================================================================
# Training
# ======================================================================================
class Task:
    def __init__(self, cache, name, device, gpu_cache):
        import torch
        self.name = name
        self.splits = {}
        for sp in ('train', 'val', 'test'):
            d = load_split(cache, name, sp)
            x = torch.from_numpy(d['images'])
            y = torch.from_numpy(d['masks'].astype(np.int64))
            if gpu_cache:
                x, y = x.to(device), y.to(device)
            self.splits[sp] = dict(x=x, y=y, meta=d['meta'], masks_np=d['masks'],
                                   pids=[m['pid'] for m in d['meta']])
        ann = torch.zeros(NUM_CLASSES, dtype=torch.bool)
        ann[0] = True
        ann[list(ANNOTATED[name])] = True
        self.ann = ann.to(device)


def batch_from(task, sp, idx, device, y_override=None):
    s = task.splits[sp]
    ii = idx if not hasattr(idx, 'to') else idx.to(s['x'].device)
    x = s['x'][ii].to(device, non_blocking=True).float().div_(255).unsqueeze(1)
    y = (s['y'][ii] if y_override is None else y_override).to(device, non_blocking=True)
    return x, y, task.ann[None].expand(len(x), -1)


def evaluate(model, task, sp, device, bs=32, with_distances=True, return_frames=False):
    import torch
    model.eval()
    s = task.splits[sp]
    n = len(s['x'])
    rows, dices = [], []
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = torch.arange(i, min(n, i + bs))
            x, _, _ = batch_from(task, sp, idx, device)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                logits = model(x)['seg']
            q = marginal_probs(logits, task.ann[None].expand(len(x), -1))
            pred = q.argmax(1).cpu().numpy()
            for j, k in enumerate(idx.tolist()):
                gt = s['masks_np'][k]
                if with_distances:
                    met = frame_metrics(pred[j], gt, ANNOTATED[task.name])
                    present = [c for c in ANNOTATED[task.name] if (gt == c).any()]
                    chk = anatomical_checks(pred[j], task.name, present)
                    chk_gt = anatomical_checks(gt, task.name, present)
                else:
                    met, chk, chk_gt = {}, {}, {}
                    for c in ANNOTATED[task.name]:
                        g, p = gt == c, pred[j] == c
                        if g.any():
                            met[CLASS_NAMES[c]] = (float(2 * (g & p).sum() / (g.sum() + p.sum())), np.nan, np.nan,
                                                   np.nan, 0, 0)
                if met:
                    dices.append(np.mean([v[0] for v in met.values()]))
                if return_frames:
                    m = s['meta'][k]
                    for cname, (dc, hd, asd, nsd, ncc, nh) in met.items():
                        rows.append(dict(index=k, pid=m['pid'], phase=m['phase'], view=m['view'], quality=m['quality'],
                                         structure=cname, dice=dc, hd95=hd, assd=asd, nsd=nsd, n_cc=ncc, holes=nh,
                                         **{f'chk_{a}': int(b) for a, b in chk.items()},
                                         **{f'gtchk_{a}': int(b) for a, b in chk_gt.items()}))
    model.train()
    res = dict(dice=float(np.mean(dices)) if dices else float('nan'))
    if return_frames and rows:
        for metric in ('dice', 'hd95', 'assd', 'nsd'):
            res[metric] = float(np.mean([r[metric] for r in rows]))
            for cname in sorted(set(r['structure'] for r in rows)):
                res[f'{metric}_{cname}'] = float(np.mean([r[metric] for r in rows if r['structure'] == cname]))
        # per-frame mean Dice over structures, then per-patient mean (the unit for paired statistics)
        per_frame = defaultdict(list)
        for r in rows:
            per_frame[(r['pid'], r['index'])].append(r['dice'])
        per_pat = defaultdict(list)
        for (pid, _), v in per_frame.items():
            per_pat[pid].append(np.mean(v))
        res['dice_frame_mean'] = float(np.mean([np.mean(v) for v in per_frame.values()]))
        # topology: structure-level error rates and frame-level plausibility (unique frames)
        res['cc_error_rate'] = float(np.mean([r['n_cc'] != 1 for r in rows]))
        res['hole_error_rate'] = float(np.mean([r['holes'] > 0 for r in rows if r['structure'] in ('LV', 'LA')] or [0]))
        frames = {}
        for r in rows:
            frames[r['index']] = r
        for key in [k_ for k_ in rows[0] if k_.startswith('chk_') or k_.startswith('gtchk_')]:
            vals = [fr[key] for fr in frames.values() if key in fr]
            if vals:
                res[key + '_rate'] = float(np.mean(vals))
        res['dice_patient_mean'] = float(np.mean([np.mean(v) for v in per_pat.values()]))
    return (res, rows) if return_frames else res


class Buffer:
    """Per-task stores of (task, index, target mask, priority). Targets are copies of the stored masks
    (they may be corrupted in the perturbation experiment); images are referenced by index."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.store = {}      # task name -> dict(idx=list, y=tensor, prio=np.array)

    def add_task(self, task, idx, y, prio):
        self.store[task.name] = dict(task=task, idx=list(idx), y=y, prio=np.asarray(prio, np.float64))
        quota = self.capacity // len(self.store)
        for v in self.store.values():                       # older tasks keep their highest-ranked items
            if len(v['idx']) > quota:
                v['idx'], v['y'], v['prio'] = v['idx'][:quota], v['y'][:quota], v['prio'][:quota]

    def __len__(self):
        return sum(len(v['idx']) for v in self.store.values())

    def sample(self, n, mode, tau, rng, device):
        import torch
        items = [(name, j) for name, v in self.store.items() for j in range(len(v['idx']))]
        if mode == 'priority':
            p = np.concatenate([np.power(v['prio'] + 1e-6, tau) for v in self.store.values()])
            p = p / p.sum()
            pick = rng.choice(len(items), min(n, len(items)), replace=False, p=p)
        else:
            pick = rng.choice(len(items), min(n, len(items)), replace=False)
        xs, ys, anns = [], [], []
        by = defaultdict(list)
        for k in pick:
            by[items[k][0]].append(items[k][1])
        for name, js in by.items():
            v = self.store[name]
            idx = torch.tensor([v['idx'][j] for j in js])
            x, _, ann = batch_from(v['task'], 'train', idx, device)
            xs.append(x); ys.append(v['y'][js].to(device)); anns.append(ann)
        return torch.cat(xs), torch.cat(ys), torch.cat(anns)

    def composition(self):
        out = {}
        for name, v in self.store.items():
            pids = [v['task'].splits['train']['pids'][i] for i in v['idx']]
            meta = [v['task'].splits['train']['meta'][i] for i in v['idx']]
            pc = Counter(pids)
            out[name] = dict(n=len(v['idx']), unique_patients=len(pc), max_per_patient=max(pc.values()) if pc else 0,
                             pool_fraction=len(v['idx']) / len(v['task'].splits['train']['pids']),
                             phases=dict(Counter(m['phase'] for m in meta)), views=dict(Counter(m['view'] for m in meta)),
                             quality=dict(Counter(m['quality'] for m in meta)),
                             prio=dict(zip(('min', 'p25', 'p50', 'p75', 'max'),
                                           np.percentile(v['prio'], [0, 25, 50, 75, 100]).tolist())) if len(v['prio']) else {})
        return out


def build_buffer_entries(method, task, model, cfg, device, seed):
    """Select replay samples from task's training set. Returns (indices, target masks, priorities).
    The priority used for sampling is P = alpha*norm(S_c) + beta*norm(S_b) (min-max over the pool),
    computed on the masks given to the selector (clean, or corrupted for the perturbation experiment)."""
    import torch
    spec = METHODS[method]
    s = task.splits['train']
    clean = s['masks_np']
    n = len(clean)
    rng = stable_rng('buffer', seed, task.name, method)
    # masks used to compute priorities and masks stored as replay targets (factorial perturbation design)
    corr = None
    if cfg.corrupt_level > 0 and task.name == cfg.order[0]:
        corr = np.stack([corrupt_mask(clean[i], cfg.corrupt_level, cfg.corrupt_kind,
                                      stable_rng('corrupt', seed, task.name, i), task.name) for i in range(n)])
    prio_masks = corr if (corr is not None and cfg.corrupt_priority) else clean
    target_masks = corr if (corr is not None and cfg.corrupt_target) else clean
    sb = boundary_density(prio_masks)
    sc = class_score(prio_masks, task.name, cfg.class_score)
    P = cfg.alpha * minmax01(sc) + cfg.beta * minmax01(sb)
    k, cap, pids = cfg.memory, cfg.patient_cap, s['pids']
    sel = spec['sel']
    if sel == 'random':
        idx = random_patient_stratified(pids, k, cap, rng)
    elif sel == 'boundary':
        idx = rank_by(sb, pids, k, cap)
    elif sel == 'boundary_bottom':
        idx = rank_by(sb, pids, k, cap, descending=False)
    elif sel == 'class':
        idx = rank_by(sc + 1e-9 * sb, pids, k, cap)       # S_b only breaks ties (S_c is often constant)
    elif sel == 'bbr':
        idx = rank_by(P, pids, k, cap)
    elif sel in ('loss', 'kcenter', 'herding'):
        model.eval()
        losses, feats = [], []
        with torch.no_grad():
            for i in range(0, n, 32):
                ii = torch.arange(i, min(n, i + 32))
                x, y, ann = batch_from(task, 'train', ii, device)
                with torch.autocast(device.type, enabled=device.type == 'cuda'):
                    out = model(x, return_feat=True)
                feats.append(out['feat'].float())
                for j in range(len(x)):
                    losses.append(float(seg_loss(out['seg'][j:j + 1], y[j:j + 1], ann[j:j + 1])))
        model.train()
        feats = torch.nn.functional.normalize(torch.cat(feats), dim=1)
        if sel == 'loss':
            idx = rank_by(np.array(losses), pids, k, cap)
        elif sel == 'kcenter':
            idx = kcenter_greedy(feats, k, rng)
        else:
            idx = herding(feats, k)
    else:
        raise ValueError(sel)
    # sampling priority stored with each item (used only by methods with samp='priority')
    prio = {'bbr': P, 'boundary': minmax01(sb), 'class': minmax01(sc)}.get(sel, np.ones(n))[idx]
    y = torch.from_numpy(target_masks[idx].astype(np.int64))
    info = {}
    if corr is not None:
        d = [frame_metrics(corr[i], clean[i], ANNOTATED[task.name]) for i in idx[:200]]
        info = dict(corrupted_vs_clean_dice=float(np.mean([np.mean([v[0] for v in m.values()]) for m in d if m])),
                    corrupted_vs_clean_hd95=float(np.mean([np.mean([v[1] for v in m.values()]) for m in d if m])))
    info.update(S_b=dict(mean=float(sb.mean()), selected_mean=float(sb[idx].mean())),
                S_c=dict(sd=float(sc.std()), unique=len(set(np.round(sc, 9)))))
    return idx, y, prio, info


def weighted_sampler_weights(task, cfg):
    m = task.splits['train']['masks_np']
    w = cfg.alpha * minmax01(class_score(m, task.name, cfg.class_score)) + cfg.beta * minmax01(boundary_density(m))
    return np.power(w + 1e-6, cfg.tau)


def fisher_information(model, task, device, n_batches, bs, lam_b):
    import torch
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    rng = np.random.default_rng(0)
    n = len(task.splits['train']['pids'])
    model.eval()
    for _ in range(n_batches):
        idx = torch.from_numpy(rng.choice(n, min(bs, n), replace=False))
        x, y, ann = batch_from(task, 'train', idx, device)
        model.zero_grad(set_to_none=True)
        total_task_loss(model(x), y, ann, lam_b).backward()
        for k, p in model.named_parameters():
            if p.grad is not None:
                fisher[k] += p.grad.detach() ** 2 / n_batches
    model.train()
    return fisher


def train_stage(model, tasks_now, cfg, device, seed, stage_name, buffer=None, method_spec=None,
                ewc=None, teacher=None, val_tasks=None, log_path=None):
    """Train on the union of tasks_now (one task for continual stages; several for joint training).
    Selection: best mean validation Dice over val_tasks (current task only for continual stages)."""
    import torch
    method_spec = method_spec or {}
    rng = stable_rng('train', seed, stage_name)
    torch.manual_seed(int(rng.integers(2 ** 31)))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    pools = []
    for t in tasks_now:
        n = len(t.splits['train']['pids'])
        w = weighted_sampler_weights(t, cfg) if method_spec.get('ws') else None
        pools.append((t, n, None if w is None else w / w.sum()))
    sizes = np.array([p[1] for p in pools], np.float64)
    best, best_state, bad, hist = -1.0, None, 0, []
    iters = cfg.iters * (len(tasks_now) if cfg.joint_scale_iters else 1)
    t0 = time.time()
    for it in range(1, iters + 1):
        # current-task batch (joint: tasks drawn in proportion to their size)
        k = int(rng.choice(len(pools), p=sizes / sizes.sum())) if len(pools) > 1 else 0
        t, n, w = pools[k]
        idx = torch.from_numpy(rng.choice(n, cfg.batch, replace=True, p=w) if w is not None
                               else rng.choice(n, min(cfg.batch, n), replace=False))
        x, y, ann = batch_from(t, 'train', idx, device)
        use_pod = teacher is not None and method_spec.get('reg') == 'pod'
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            out = model(x, return_all=use_pod)
            loss = total_task_loss(out, y, ann, cfg.lambda_b)
            if buffer is not None and len(buffer):
                rx, ry, rann = buffer.sample(cfg.replay_batch, method_spec.get('samp', 'uniform'), cfg.tau, rng, device)
                rout = model(rx)
                loss = loss + cfg.lambda_r * total_task_loss(rout, ry, rann, cfg.lambda_b)
            if ewc is not None:
                pen = sum((ewc['F'][k_] * (p - ewc['theta'][k_]) ** 2).sum() for k_, p in model.named_parameters() if k_ in ewc['F'])
                loss = loss + cfg.lambda_ewc * pen
            if use_pod:
                with torch.no_grad():
                    tf = teacher(x, return_all=True)['feats']
                loss = loss + cfg.lambda_pod * pod_loss(out['feats'], tf)
            elif teacher is not None:
                with torch.no_grad():
                    tl = teacher(x)['seg'].float()
                T = cfg.lwf_t
                kd = torch.nn.functional.kl_div(torch.log_softmax(out['seg'].float() / T, 1), torch.softmax(tl / T, 1),
                                                reduction='none').sum(1).mean() * T * T
                loss = loss + cfg.lambda_lwf * kd
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if it % cfg.val_every == 0 or it == iters:
            vt = val_tasks or tasks_now
            v = float(np.mean([evaluate(model, t_, 'val', device, with_distances=False)['dice'] for t_ in vt]))
            hist.append(dict(stage=stage_name, iter=it, loss=float(loss.detach()), val_dice=v, sec=round(time.time() - t0, 1)))
            if v > best:
                best, bad = v, 0
                best_state = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
            else:
                bad += 1
            if cfg.patience and bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    if log_path:
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            if f.tell() == 0:
                w.writeheader()
            w.writerows(hist)
    return dict(best_val=best, iters=it, sec=round(time.time() - t0, 1))


def config_hash(cfg, keys):
    return hashlib.sha1(json.dumps({k: getattr(cfg, k) for k in keys}, sort_keys=True).encode()).hexdigest()[:10]


def run_one(method, seed, tasks, cfg, device, out_root):
    import torch
    spec = METHODS[method]
    tag = cfg.tag + (f'_corr{cfg.corrupt_kind}{cfg.corrupt_level}_p{int(cfg.corrupt_priority)}t{int(cfg.corrupt_target)}'
                     if cfg.corrupt_level > 0 else '')
    out = Path(out_root) / ('-'.join(cfg.order) + (f'_{tag}' if tag else '')) / method / f'seed_{seed}'
    if (out / 'results.json').exists() and not cfg.overwrite:
        log(f'skip {out} (exists)')
        return
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = build_model(cfg.base, cfg.lambda_b > 0).to(device)
    T = len(tasks)
    R = np.full((T, T), np.nan)
    per_frame, stages, buf_log = [], [], []
    hist_path = out / 'history.csv'
    if hist_path.exists():
        hist_path.unlink()

    def eval_all(stage_i):
        for j, tj in enumerate(tasks):
            res, rows = evaluate(model, tj, 'test', device, return_frames=True)
            R[stage_i, j] = res['dice']
            for r in rows:
                r.update(method=method, seed=seed, stage=stage_i, after_task=tasks[stage_i].name if stage_i < T else 'joint',
                         eval_task=tj.name)
            per_frame.extend(rows)
            stages.append(dict(stage=stage_i, eval_task=tj.name, **res))

    if spec.get('joint'):
        info = train_stage(model, tasks, cfg, device, seed, 'joint', val_tasks=tasks, log_path=hist_path)
        for j, tj in enumerate(tasks):
            res, rows = evaluate(model, tj, 'test', device, return_frames=True)
            R[T - 1, j] = res['dice']
            for r in rows:
                r.update(method=method, seed=seed, stage=T - 1, after_task='joint', eval_task=tj.name)
            per_frame.extend(rows)
            stages.append(dict(stage=T - 1, eval_task=tj.name, **res))
        stage_info = [info]
    else:
        stage_info = []
        buffer = Buffer(cfg.memory) if 'sel' in spec else None
        ewc, teacher = None, None
        for i, t in enumerate(tasks):
            if i == 0:
                # stage 1 is shared by all methods of this seed: train once, reuse
                h = config_hash(cfg, ['first_task', 'iters', 'batch', 'lr', 'weight_decay', 'lambda_b', 'base', 'val_every',
                                      'patience', 'cache_id'])
                ck = Path(out_root) / '_stage1' / f'{t.name}_seed{seed}_{h}.pt'
                if ck.exists():
                    model.load_state_dict(torch.load(ck, map_location=device))
                    info = dict(reused=str(ck))
                else:
                    info = train_stage(model, [t], cfg, device, seed, f'stage1_{t.name}', log_path=hist_path)
                    ck.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), ck)
            else:
                info = train_stage(model, [t], cfg, device, seed, f'stage{i + 1}_{t.name}', buffer=buffer,
                                   method_spec=spec, ewc=ewc, teacher=teacher, log_path=hist_path)
            stage_info.append(info)
            log(f'{method} seed {seed}: stage {i + 1}/{T} ({t.name}) done {info}')
            eval_all(i)
            if i < T - 1:
                if buffer is not None:
                    idx, y, prio, binfo = build_buffer_entries(method, t, model, cfg, device, seed)
                    buffer.add_task(t, idx, y, prio)
                    buf_log.append(dict(after=t.name, selection=binfo, composition=buffer.composition()))
                if spec.get('reg') == 'ewc':
                    F_new = fisher_information(model, t, device, cfg.fisher_batches, cfg.batch, cfg.lambda_b)
                    F_acc = F_new if ewc is None else {k: ewc['F'][k] + F_new[k] for k in F_new}
                    ewc = dict(F=F_acc, theta={k: p.detach().clone() for k, p in model.named_parameters()})
                if spec.get('reg') in ('lwf', 'pod'):
                    teacher = copy.deepcopy(model).eval()
                    for p in teacher.parameters():
                        p.requires_grad_(False)
    # validation Dice of the final model on every task: used ONLY to choose baseline hyperparameters
    val_final = {t.name: evaluate(model, t, 'val', device, with_distances=False)['dice'] for t in tasks}
    final = R[T - 1]
    diag = np.array([R[j, j] for j in range(T)])
    res = dict(method=method, seed=seed, order=[t.name for t in tasks], R=R,
               final_dice={t.name: final[j] for j, t in enumerate(tasks)},
               val_final=val_final, val_ACC=float(np.mean(list(val_final.values()))),
               ACC=float(np.nanmean(final)),
               BWT=float(np.mean([final[j] - diag[j] for j in range(T - 1)])) if T > 1 and not spec.get('joint') else None,
               forgetting={tasks[j].name: float(np.nanmax(R[j:T - 1, j]) - final[j]) for j in range(T - 1)}
               if not spec.get('joint') else None,
               stages=stages, stage_info=stage_info, buffer=buf_log, config=vars(cfg))
    if cfg.save_model:
        torch.save(model.state_dict(), out / 'final_model.pt')
    save_json(res, out / 'results.json')
    with open(out / 'per_frame.csv', 'w', newline='') as f:
        keys = list(dict.fromkeys(k for r in per_frame for k in r))      # rows of different datasets differ
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(per_frame)
    log(f'{method} seed {seed}: ACC={res["ACC"]:.4f} final={ {k: round(v, 4) for k, v in res["final_dice"].items()} } '
        f'forgetting={res["forgetting"]} -> {out}')


def cmd_run(a):
    import torch
    global ANNOTATED
    device = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    global NSD_TOL
    NSD_TOL = a.nsd_tol
    a.order = a.order.split(',')
    a.first_task = a.order[0]
    man = json.loads((Path(a.cache) / 'manifest.json').read_text())
    a.cache_id = hashlib.sha1(json.dumps(man, sort_keys=True).encode()).hexdigest()[:10]
    if 'annotated' in man:
        ANNOTATED = {k: tuple(v) for k, v in man['annotated'].items()}
    tasks = [Task(a.cache, n, device, gpu_cache=device.type == 'cuda' and not a.no_gpu_cache) for n in a.order]
    log(f'device={device}; tasks: ' + ', '.join(f'{t.name}(train {len(t.splits["train"]["pids"])}, '
                                                f'val {len(t.splits["val"]["pids"])}, test {len(t.splits["test"]["pids"])})' for t in tasks))
    for seed in [int(s) for s in a.seeds.split(',')]:
        for m in a.methods.split(','):
            if m not in METHODS:
                sys.exit(f'unknown method {m}; choose from {list(METHODS)}')
            t0 = time.time()
            run_one(m, seed, tasks, a, device, a.out)
            log(f'== {m} seed {seed} finished in {(time.time() - t0) / 60:.1f} min')


# ======================================================================================
# Analysis
# ======================================================================================
def bootstrap_ci(x, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, np.float64)
    bs = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cmd_analyze(a):
    root = Path(a.results)
    res = defaultdict(list)
    for f in root.glob('*/seed_*/results.json'):
        r = json.loads(f.read_text())
        res[r['method']].append((r, f.parent))
    if not res:
        sys.exit(f'no results under {root}')
    order = next(iter(res.values()))[0][0]['order']
    rows = []
    for m, lst in sorted(res.items()):
        row = dict(method=m, seeds=len(lst))
        for t in order:
            v = [r['final_dice'][t] for r, _ in lst]
            row[f'{t}_dice'] = f'{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}'
            sv = [s for r, _ in lst for s in r['stages'] if s['stage'] == len(order) - 1 and s['eval_task'] == t]
            for met in ('hd95', 'assd', 'nsd', 'chk_plausible_rate', 'cc_error_rate'):
                vals = [s.get(met, np.nan) for s in sv]
                if np.all(np.isnan(vals)):
                    continue
                nd = 2 if met in ('hd95', 'assd') else 3
                row[f'{t}_{met.replace("chk_", "").replace("_rate", "")}'] = \
                    f'{np.nanmean(vals):.{nd}f} ± {np.nanstd(vals, ddof=1) if len(vals) > 1 else 0:.{nd}f}'
            gt_ok = [s.get('gtchk_plausible_rate', np.nan) for s in sv]
            if not np.all(np.isnan(gt_ok)):
                row[f'{t}_plausible_reference'] = f'{np.nanmean(gt_ok):.3f}'
        acc = [r['ACC'] for r, _ in lst]
        row['ACC'] = f'{np.mean(acc):.3f} ± {np.std(acc, ddof=1) if len(acc) > 1 else 0:.3f}'
        if lst[0][0]['forgetting']:
            for t in order[:-1]:
                v = [r['forgetting'][t] for r, _ in lst]
                row[f'forget_{t}'] = f'{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}'
            row['BWT'] = f'{np.mean([r["BWT"] for r, _ in lst]):.3f}'
        rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'method', k != 'seeds', k))
    with open(root / 'summary_table.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # paired, patient-level comparisons against a reference method (final model, Dice averaged over seeds)
    T = len(order)

    def patient_means(method):
        d = defaultdict(lambda: defaultdict(list))
        for _, folder in res[method]:
            with open(folder / 'per_frame.csv', newline='') as f:
                for r in csv.DictReader(f):
                    if int(r['stage']) == T - 1:
                        d[r['eval_task']][(r['pid'], r['index'])].append(float(r['dice']))
        out = {}
        for t, frames in d.items():
            pp = defaultdict(list)
            for (pid, _), v in frames.items():
                pp[pid].append(np.mean(v))
            out[t] = {p: float(np.mean(v)) for p, v in pp.items()}
        return out

    comp = []
    if a.reference in res:
        ref = patient_means(a.reference)
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            wilcoxon = None
        for m in sorted(res):
            if m == a.reference:
                continue
            other = patient_means(m)
            for t in order:
                common = sorted(set(ref.get(t, {})) & set(other.get(t, {})))
                if len(common) < 3:
                    continue
                diff = np.array([other[t][p] - ref[t][p] for p in common])
                lo, hi = bootstrap_ci(diff)
                p = float(wilcoxon(diff).pvalue) if wilcoxon and np.any(diff != 0) else float('nan')
                comp.append(dict(method=m, reference=a.reference, task=t, patients=len(common),
                                 mean_diff=round(float(diff.mean()), 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4),
                                 wilcoxon_p=p))
        if comp:
            with open(root / 'paired_vs_reference.csv', 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=list(comp[0]))
                w.writeheader()
                w.writerows(comp)
    for r in rows:
        print(r)
    for c in comp:
        print(c)
    log(f'wrote {root / "summary_table.csv"}' + (f' and {root / "paired_vs_reference.csv"}' if comp else ''))


# ======================================================================================
# Self-test on synthetic data
# ======================================================================================
def _synthetic(cache, size=48, seed=0):
    rng = np.random.default_rng(seed)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    man = dict(size=size, orient=ORIENT, cardiacnet_map=CARDIACNET_MAP, camus_map=CAMUS_MAP, annotated=ANNOTATED,
               split_seed=0, datasets={})
    for ds, noise in (('camus', 0.1), ('cardiacnet', 0.3), ('echonet', 0.2)):
        man['datasets'][ds] = {}
        for sp, n_pat in (('train', 8), ('val', 3), ('test', 3)):
            imgs, masks, meta = [], [], []
            for p in range(n_pat):
                for f in range(4):
                    yy, xx = np.mgrid[:size, :size]
                    cy, cx = size * 0.4 + rng.normal(0, 2), size * 0.5 + rng.normal(0, 2)
                    a_, b_ = size * 0.18 * (1 + 0.1 * rng.normal()), size * 0.12
                    lv = ((yy - cy) / a_) ** 2 + ((xx - cx) / b_) ** 2 < 1
                    myo = (((yy - cy) / (a_ + 3)) ** 2 + ((xx - cx) / (b_ + 3)) ** 2 < 1) & ~lv
                    la = ((yy - (cy + a_ + 6)) / 5) ** 2 + ((xx - cx) / 6) ** 2 < 1
                    m = np.zeros((size, size), np.int8)
                    m[myo] = 2; m[lv] = 1; m[la & ~myo] = 3
                    full = m.copy()
                    m = np.where(np.isin(m, ANNOTATED[ds]), m, 0).astype(np.int8)
                    img = 0.2 + 0.5 * (full == 2) + 0.15 * (full == 3) + noise * rng.normal(size=(size, size))
                    imgs.append(minmax_u8(img)); masks.append(m)
                    meta.append(dict(pid=f'{ds}{sp}{p}', view='A4C', phase='ED', manual=1, quality='Good', frame=f))
            np.savez_compressed(cache / f'{ds}_{sp}.npz', images=np.stack(imgs), masks=np.stack(masks),
                                meta=np.array(json.dumps(meta)))
            man['datasets'][ds][sp] = dict(frames=len(imgs), patients=sorted(set(m_['pid'] for m_ in meta)))
    save_json(man, cache / 'manifest.json')


def cmd_selftest(a):
    out = Path(a.out)
    _synthetic(out / 'cache')
    p = build_parser()
    # unit checks
    import torch
    lg = torch.randn(2, 4, 8, 8)
    ann = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    q = marginal_probs(lg, ann)
    assert torch.allclose(q.sum(1), torch.ones(2, 8, 8), atol=1e-5) and (q[1, 2:] == 0).all()
    m = np.zeros((32, 32), np.int8); m[8:20, 8:20] = 1
    for kind in ('structural', 'pixel'):
        c = corrupt_mask(m, 3, kind, np.random.default_rng(0), 'camus')
        assert c.shape == m.shape
    assert corrupt_mask(m, 0, 'structural', np.random.default_rng(0), 'camus').tolist() == m.tolist()
    f1 = [torch.randn(2, 4, 8, 8), torch.randn(2, 8, 4, 4)]
    assert float(pod_loss(f1, f1)) < 1e-6 and float(pod_loss(f1, [t + 1 for t in f1])) > 0
    # topology / surface metrics on known shapes
    sq = np.zeros((40, 40), bool); sq[10:30, 10:30] = True
    assert n_components(sq) == 1 and n_holes(sq) == 0
    ring = sq.copy(); ring[15:25, 15:25] = False
    assert n_holes(ring) == 1
    two = sq.copy(); two[:, 19:21] = False
    assert n_components(two) == 2
    assert abs(surface_dice(sq, sq, 2) - 1) < 1e-9
    sh = np.roll(sq, 5, 0)
    assert 0 < surface_dice(sh, sq, 2) < 1 and surface_dice(sh, sq, 6) == 1.0
    cam = np.zeros((40, 40), np.int8); cam[8:26, 12:28] = 2; cam[10:24, 14:26] = 1; cam[24:34, 14:26] = 3
    ok = anatomical_checks(cam, 'camus', [1, 2, 3])
    assert ok['plausible'], ok
    bad = cam.copy(); bad[10:24, 12:14] = 0            # LV touches background on one side
    assert not anatomical_checks(bad, 'camus', [1, 2, 3])['lv_wall']
    hol = cam.copy(); hol[15:17, 18:20] = 0             # hole inside LV
    assert not anatomical_checks(hol, 'camus', [1, 2, 3])['noholes']
    cmd_stats(p.parse_args(['stats', '--cache', str(out / 'cache'), '--out', str(out / 'stats')]))
    cmd_check(p.parse_args(['check', '--cache', str(out / 'cache'), '--out', str(out / 'stats')]))
    common = ['--cache', str(out / 'cache'), '--out', str(out / 'runs'), '--seeds', '1', '--iters', '6', '--save-model',
              '--val-every', '3', '--memory', '8', '--base', '4', '--batch', '4', '--replay-batch', '2', '--cpu',
              '--fisher-batches', '2']
    cmd_run(p.parse_args(['run', '--order', 'camus,cardiacnet,echonet', '--methods', ','.join(METHODS)] + common))
    cmd_run(p.parse_args(['run', '--order', 'camus,cardiacnet', '--methods', 'bbr,replay_random', '--corrupt-level', '3',
                          '--corrupt-priority', '--corrupt-target'] + common))
    r = json.loads((out / 'runs' / 'camus-cardiacnet-echonet' / 'bbr' / 'seed_1' / 'results.json').read_text())
    comp = r['buffer'][-1]['composition']
    assert set(comp) == {'camus', 'cardiacnet'} and comp['camus']['n'] == 4 and comp['cardiacnet']['n'] == 4, comp
    assert np.isfinite(np.array(r['R'], dtype=float)).sum() == 9          # every stage evaluated on every task
    # learning check: a short real training must reach a useful Dice on the synthetic shapes
    cmd_run(p.parse_args(['run', '--order', 'camus,echonet', '--methods', 'finetune,replay_random,pod', '--tag', 'learn',
                          '--cache', str(out / 'cache'), '--out', str(out / 'runs'), '--seeds', '0', '--iters', '250',
                          '--val-every', '50', '--memory', '16', '--base', '8', '--batch', '8', '--cpu', '--lr', '3e-3']))
    for m_, lo in (('finetune', 0.5), ('replay_random', 0.5), ('pod', 0.5)):
        rr = json.loads((out / 'runs' / 'camus-echonet_learn' / m_ / 'seed_0' / 'results.json').read_text())
        R_ = np.array(rr['R'], dtype=float)
        print(m_, 'R =', np.round(R_, 3).tolist(), 'val_ACC =', round(rr['val_ACC'], 3))
        assert R_[0, 0] > lo and R_[1, 1] > lo, (m_, R_)
    cmd_analyze(p.parse_args(['analyze', '--results', str(out / 'runs' / 'camus-cardiacnet-echonet'), '--reference', 'bbr']))
    print('\nSELFTEST OK')


# ======================================================================================
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('prepare')
    s.add_argument('--root', default='.', help='folder containing database_nifti, database_split, CardiacNet and EchoNet-Dynamic')
    s.add_argument('--cache', default='cl_cache')
    s.add_argument('--datasets', default='camus,cardiacnet,echonet')
    s.add_argument('--size', type=int, default=256)
    s.add_argument('--split-seed', type=int, default=2026)
    s.add_argument('--camus-half-seq', action='store_true', help='add non-ED/ES half-sequence frames to CAMUS train')
    s.add_argument('--echonet-videos', default='1000,200,400', help='videos used from TRAIN,VAL,TEST (0 = all)')
    s.add_argument('--cardiacnet-map', default='', help='raw:shared pairs, e.g. 0:0,1:0,2:0,3:3,4:1')
    for k in ('camus', 'cardiacnet', 'echonet'):
        s.add_argument(f'--orient-{k}', default='', help='none|flipud|fliplr|rot180|T')
    for name in ('check', 'stats'):
        s = sub.add_parser(name)
        s.add_argument('--cache', default='cl_cache')
        s.add_argument('--out', default='cl_check')
        s.add_argument('--datasets', default='camus,cardiacnet,echonet')
    s = sub.add_parser('run')
    s.add_argument('--cache', default='cl_cache')
    s.add_argument('--out', default='cl_runs')
    s.add_argument('--order', required=True, help='comma-separated task order, e.g. camus,cardiacnet,echonet')
    s.add_argument('--methods', default='finetune,replay_random,replay_random_ws,bbr,joint')
    s.add_argument('--seeds', default='0,1,2,3,4')
    s.add_argument('--tag', default='')
    s.add_argument('--iters', type=int, default=6000, help='iterations per task')
    s.add_argument('--joint-scale-iters', type=int, default=1, help='joint training uses iters x number of tasks')
    s.add_argument('--val-every', type=int, default=300)
    s.add_argument('--patience', type=int, default=8, help='validations without improvement (0 = off)')
    s.add_argument('--batch', type=int, default=8)
    s.add_argument('--replay-batch', type=int, default=4)
    s.add_argument('--lr', type=float, default=1e-4)
    s.add_argument('--weight-decay', type=float, default=1e-5)
    s.add_argument('--base', type=int, default=32)
    s.add_argument('--lambda-b', type=float, default=0.3, help='boundary loss weight (0 = no boundary head)')
    s.add_argument('--lambda-r', type=float, default=0.7)
    s.add_argument('--memory', type=int, default=800)
    s.add_argument('--patient-cap', type=int, default=0, help='max buffer frames per patient (0 = off)')
    s.add_argument('--alpha', type=float, default=0.4)
    s.add_argument('--beta', type=float, default=0.6)
    s.add_argument('--tau', type=float, default=1.0, help='priority exponent: p_i ~ P_i^tau')
    s.add_argument('--class-score', choices=('presence', 'pixel'), default='presence')
    s.add_argument('--lambda-ewc', type=float, default=1000.0)
    s.add_argument('--fisher-batches', type=int, default=100)
    s.add_argument('--lambda-lwf', type=float, default=1.0)
    s.add_argument('--lwf-t', type=float, default=2.0)
    s.add_argument('--lambda-pod', type=float, default=1.0)
    s.add_argument('--corrupt-level', type=int, default=0)
    s.add_argument('--corrupt-kind', choices=('structural', 'pixel'), default='structural')
    s.add_argument('--corrupt-priority', action='store_true', help='priorities computed on corrupted masks')
    s.add_argument('--corrupt-target', action='store_true', help='corrupted masks stored as replay targets')
    s.add_argument('--nsd-tol', type=float, default=2.0, help='surface-Dice tolerance (pixels)')
    s.add_argument('--save-model', action='store_true', help='keep the final model of every run (final_model.pt)')
    s.add_argument('--overwrite', action='store_true')
    s.add_argument('--cpu', action='store_true')
    s.add_argument('--no-gpu-cache', action='store_true')
    s = sub.add_parser('analyze')
    s.add_argument('--results', required=True, help='cl_runs/<order folder>')
    s.add_argument('--reference', default='bbr')
    s = sub.add_parser('selftest')
    s.add_argument('--out', default='cl_selftest')
    return p


def main():
    a = build_parser().parse_args()
    {'prepare': cmd_prepare, 'check': cmd_check, 'stats': cmd_stats, 'run': cmd_run, 'analyze': cmd_analyze,
     'selftest': cmd_selftest}[a.command](a)


if __name__ == '__main__':
    main()
