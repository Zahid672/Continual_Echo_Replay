#!/usr/bin/env python3
"""Export the individual panels needed to redraw Figure 2 (training workflow) by hand.

For a chosen frame it writes, as separate PNGs at 512x512:
  input.png            the preprocessed echo frame (as the network sees it)
  gt_mask.png          reference mask, filled colours on black (LV red, MYO green, LA blue)
  gt_overlay.png       reference contours on the image
  gt_boundary.png      reference boundary map B(y) (white on black)
  gt_boundary_overlay.png  boundary map in yellow on the image
  pred_mask.png        predicted mask of a trained model (filled colours)
  pred_overlay.png     predicted contours on the image
  pred_boundary.png    output of the model's boundary head (sigmoid, grey scale)
  pred_boundary_overlay.png
  info.json            dataset, split, index, patient, Dice of the prediction

Run from the repository root, for example:

  # a CAMUS training frame, prediction of the stage-1 model is not saved, so use a final model:
  python export_fig2_panels.py --dataset camus --split train --index 0 ^
         --model cl_runs\\camus-cardiacnet\\bbr\\seed_0 --out fig2_panels\\camus

  # a CardiacNet frame (the current Figure 2 uses cardiacnet train index 169):
  python export_fig2_panels.py --dataset cardiacnet --split train --index 169 ^
         --model cl_runs\\camus-cardiacnet\\bbr\\seed_0 --out fig2_panels\\cardiacnet

  # list candidate frames (patient, view, phase) without exporting:
  python export_fig2_panels.py --dataset camus --split train --list 20

--model can also be a stage-1 checkpoint (.pt file), e.g. cl_runs\\_stage1\\camus_seed0_ec6b1bc46c.pt,
which gives the prediction of the model after Stage 1 only. --model is optional; without it only the image and reference panels are written.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ccs', HERE / 'continual_cardiac_seg.py')
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

COL = {1: (60, 60, 255), 2: (60, 220, 60), 3: (255, 140, 40)}   # BGR: LV red, MYO green, LA blue
YELLOW = (0, 230, 255)


def fill(mask):
    out = np.zeros(mask.shape + (3,), np.uint8)
    for c, col in COL.items():
        out[mask == c] = col
    return out


LW = 2
SIZE = 512


def contours(img, mask, classes):
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    mask = cv2.resize(mask.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for c in sorted(classes, key=lambda c: {2: 0, 1: 1, 3: 2}[c]):    # MYO first so the LV contour stays visible
        cs, _ = cv2.findContours((mask == c).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, COL[c], LW, lineType=cv2.LINE_AA)
    return rgb


def boundary_overlay(img, bnd):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rgb[bnd > 0.5] = YELLOW
    return rgb


def save(out, name, im, size):
    interp = cv2.INTER_NEAREST if name.endswith('mask.png') or 'boundary' in name else cv2.INTER_CUBIC
    cv2.imwrite(str(out / name), cv2.resize(im, (size, size), interpolation=interp))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default='cl_cache')
    ap.add_argument('--dataset', choices=('camus', 'cardiacnet', 'echonet'), required=True)
    ap.add_argument('--split', choices=('train', 'val', 'test'), default='train')
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--model', help='run folder containing final_model.pt and results.json')
    ap.add_argument('--out', default='fig2_panels')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--line-width', type=int, default=2, help='contour width in pixels at the output size')
    ap.add_argument('--list', type=int, default=0, help='print the first N frames of the split and exit')
    a = ap.parse_args()

    global LW, SIZE
    LW, SIZE = a.line_width, a.size
    d = C.load_split(a.cache, a.dataset, a.split)
    if a.list:
        for i, m in enumerate(d['meta'][:a.list]):
            print(i, m.get('pid'), m.get('view'), m.get('phase'), m.get('quality'))
        return
    img = np.asarray(d['images'][a.index], np.uint8)
    gt = np.asarray(d['masks'][a.index]).astype(np.int16)
    cls = C.ANNOTATED[a.dataset]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    gt_b = C.boundary_map_np(gt).astype(np.uint8)
    save(out, 'input.png', img, a.size)
    save(out, 'gt_mask.png', fill(gt), a.size)
    save(out, 'gt_overlay.png', contours(img, gt, cls), a.size)
    save(out, 'gt_boundary.png', gt_b * 255, a.size)
    save(out, 'gt_boundary_overlay.png', boundary_overlay(img, gt_b), a.size)
    info = dict(dataset=a.dataset, split=a.split, index=a.index, meta=d['meta'][a.index])

    if a.model:
        import torch
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        folder = Path(a.model)
        if folder.suffix == '.pt':          # a checkpoint file, e.g. cl_runs\_stage1\camus_seed0_<hash>.pt
            ck, base, bh = folder, 32, True
        else:                               # a run folder with final_model.pt and results.json
            cfg = json.load(open(folder / 'results.json'))['config']
            ck, base, bh = folder / 'final_model.pt', cfg['base'], cfg['lambda_b'] > 0
        state = torch.load(ck, map_location=dev)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        bh = any(k.startswith('boundary_head') for k in state)      # checkpoints of the no-boundary ablation lack it
        if not bh:
            print('note: this checkpoint has no boundary head (no-boundary ablation); pred_boundary panels are skipped')
        model = C.build_model(base, bh).to(dev)
        model.load_state_dict(state)
        model.eval()
        ann = torch.zeros(1, C.NUM_CLASSES, dtype=torch.bool, device=dev)
        ann[0, 0] = True
        ann[0, list(cls)] = True
        x = torch.from_numpy(img).float().div(255)[None, None].to(dev)
        with torch.no_grad():
            o = model(x)
            pred = C.marginal_probs(o['seg'], ann).argmax(1)[0].cpu().numpy().astype(np.int16)
            pb = torch.sigmoid(o['boundary'])[0, 0].cpu().numpy() if o['boundary'] is not None else None
        save(out, 'pred_mask.png', fill(pred), a.size)
        save(out, 'pred_overlay.png', contours(img, pred, cls), a.size)
        if pb is not None:
            pbs = pb / max(float(pb.max()), 1e-6)            # stretch: the raw sigmoid output is faint
            save(out, 'pred_boundary.png', (pbs * 255).astype(np.uint8), a.size)
            save(out, 'pred_boundary_overlay.png', boundary_overlay(img, pbs), a.size)
        dice = [2 * ((pred == c) & (gt == c)).sum() / ((pred == c).sum() + (gt == c).sum())
                for c in cls if (gt == c).any()]
        info.update(model=str(folder), dice=float(np.mean(dice)) if dice else None)

    json.dump(info, open(out / 'info.json', 'w'), indent=1, default=str)
    print('wrote panels to', out.resolve(), '|', info.get('meta'), '| Dice', info.get('dice'))


if __name__ == '__main__':
    main()
