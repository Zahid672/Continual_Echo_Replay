#!/usr/bin/env python3
"""Qualitative figures for the revised manuscript (EAAI-26-27622), rendered from the saved final models.

    python make_figures.py --runs cl_runs --cache cl_cache --out figures_revised

Case selection rule (state it in the caption): for each task of each order, the test frames whose
per-frame Dice under patient-stratified random replay (seed 0) is closest to the 10th, 50th and 90th
percentile of that method's per-frame Dice distribution, i.e. a difficult, a typical and an easy case,
chosen by a method that is not the one under study. Every method is shown on the same frames.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ccs', HERE / 'continual_cardiac_seg.py')
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

METHODS = [('finetune', 'Fine-tuning'), ('replay_random', 'Random replay'), ('bbr', 'BBR'),
           ('bbr_ws', 'BBR + w. sampler'), ('joint', 'Joint (reference)')]
COL = {1: (60, 60, 255), 2: (60, 220, 60), 3: (255, 140, 40)}       # BGR: LV red, MYO green, LA blue
TASK = {'camus': 'CAMUS', 'cardiacnet': 'CardiacNet', 'echonet': 'EchoNet'}


def load_model(folder, device):
    import torch
    r = json.load(open(folder / 'results.json'))
    cfg = r['config']
    m = C.build_model(cfg['base'], cfg['lambda_b'] > 0).to(device)
    m.load_state_dict(torch.load(folder / 'final_model.pt', map_location=device))
    return m.eval()


def predict(model, task, idx, device):
    import torch
    with torch.no_grad():
        x, _, ann = C.batch_from(task, 'test', torch.tensor(idx), device)
        q = C.marginal_probs(model(x)['seg'], ann)
    return q.argmax(1).cpu().numpy()


def panel(img, mask, txt, classes, size):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for c in sorted(classes, key=lambda c: {2: 0, 1: 1, 3: 2}[c]):    # myocardium first, so the LV contour stays visible
        m = (mask == c).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, COL[c], 2, lineType=cv2.LINE_AA)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    if txt:
        cv2.rectangle(rgb, (0, size - 22), (size, size), (0, 0, 0), -1)
        cv2.putText(rgb, txt, (5, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return rgb


def label(text, w, h=30, fs=0.55):
    im = np.full((h, w, 3), 255, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    cv2.putText(im, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return im


def frame_dice(pred, gt, classes):
    v = [2 * ((pred == c) & (gt == c)).sum() / ((pred == c).sum() + (gt == c).sum()) for c in classes if (gt == c).any()]
    return float(np.mean(v)) if v else np.nan


def figure(runs, cache, order, seed, out, device, size=220):
    folder = Path(runs) / '-'.join(order)
    tasks = {n: C.Task(cache, n, device, gpu_cache=False) for n in order}
    models = {}
    for m, _ in METHODS:
        f = folder / m / f'seed_{seed}'
        if (f / 'final_model.pt').exists():
            models[m] = load_model(f, device)
    if 'replay_random' not in models:
        print(f'{folder}: no saved models (run with --save-model)')
        return
    rows, selection = [], {}
    for tname in order:
        task = tasks[tname]
        cls = C.ANNOTATED[tname]
        n = len(task.splits['test']['pids'])
        gts = task.splits['test']['masks_np']
        preds = {m: np.concatenate([predict(models[m], task, list(range(i, min(n, i + 32))), device)
                                    for i in range(0, n, 32)]) for m in models}
        d_ref = np.array([frame_dice(preds['replay_random'][i], gts[i], cls) for i in range(n)])
        picks = []
        for q in (10, 50, 90):
            target = np.nanpercentile(d_ref, q)
            picks.append(int(np.nanargmin(np.abs(d_ref - target))))
        selection[tname] = [dict(percentile=q, index=i, pid=task.splits['test']['meta'][i]['pid'],
                                 view=task.splits['test']['meta'][i]['view'], phase=task.splits['test']['meta'][i]['phase'],
                                 dice={m: round(frame_dice(preds[m][i], gts[i], cls), 4) for m in preds})
                            for q, i in zip((10, 50, 90), picks)]
        for q, i in zip((10, 50, 90), picks):
            img = task.splits['test']['x'][i].numpy() if hasattr(task.splits['test']['x'][i], 'numpy') else task.splits['test']['x'][i]
            img = np.asarray(img, np.uint8)
            cells = [panel(img, np.zeros_like(gts[i]), f'{TASK[tname]} P{q}', cls, size),
                     panel(img, gts[i], 'Reference', cls, size)]
            for m, _ in METHODS:
                if m in preds:
                    cells.append(panel(img, preds[m][i], f'Dice {frame_dice(preds[m][i], gts[i], cls):.3f}', cls, size))
            rows.append(np.hstack(cells))
    heads = ['Image', 'Reference'] + [name for m, name in METHODS if m in models]
    header = np.hstack([label(h, size) for h in heads])
    grid = np.vstack([header] + [np.vstack([r, np.full((4, r.shape[1], 3), 255, np.uint8)]) for r in rows])
    title = ' -> '.join(TASK[t] for t in order)
    legend = label(f'{title}, seed {seed}. Contours: LV red, myocardium green, LA blue. Rows: 10th / 50th / 90th '
                   f'percentile of random-replay Dice per task.', grid.shape[1], 34, 0.5)
    grid = np.vstack([grid, legend])
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f'qualitative_{"-".join(order)}'
    cv2.imwrite(str(stem) + '.png', grid)
    try:
        from PIL import Image
        Image.fromarray(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)).save(str(stem) + '.pdf', resolution=300)
    except Exception as e:
        print('PDF not written:', e)
    json.dump(selection, open(str(stem) + '_cases.json', 'w'), indent=1)
    print(f'wrote {stem}.png/.pdf and the case list {stem}_cases.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='cl_runs')
    ap.add_argument('--cache', default='cl_cache')
    ap.add_argument('--out', default='figures_revised')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--orders', default='camus,cardiacnet;cardiacnet,camus')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    man = json.loads((Path(a.cache) / 'manifest.json').read_text())
    if 'annotated' in man:
        C.ANNOTATED = {k: tuple(v) for k, v in man['annotated'].items()}
    for o in a.orders.split(';'):
        figure(a.runs, a.cache, o.split(','), a.seed, Path(a.out), device)


if __name__ == '__main__':
    main()
