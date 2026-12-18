#!/usr/bin/env python3
"""Build every LaTeX table of the revised manuscript (EAAI-26-27622) from the experiment outputs.

    python make_latex_tables.py --runs cl_runs --check cl_check --out revised_tables.tex

Reads cl_runs/<folder>/summary_table.csv, paired_vs_reference.csv and */seed_*/results.json (written by
continual_cardiac_seg.py) and cl_check/dataset_table.csv. Re-run it after any new experiment: the
surface-Dice / anatomical-plausibility table is filled automatically once those columns exist.
Tables use booktabs (\\usepackage{booktabs}); wide tables use table*.
"""
import argparse
import csv
import glob
import io
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

NAMES = {
    'finetune': 'Fine-tuning',
    'ewc': 'EWC',
    'lwf': 'LwF',
    'pod': 'POD distillation (PLOP-style)',
    'replay_random': 'Random (patient-stratified)',
    'replay_random_ws': 'Random + weighted sampler',
    'replay_herding': 'Herding (iCaRL-style)',
    'replay_kcenter': '$k$-center coreset',
    'replay_loss': 'Highest loss',
    'replay_class': 'Class presence ($S_c$ only)',
    'replay_boundary': 'Boundary only (top $S_b$)',
    'replay_boundary_bottom': 'Lowest $S_b$ (control)',
    'bbr': 'BBR (top $P$)',
    'bbr_ws': 'BBR + weighted sampler',
    'joint': 'Joint training (offline reference)',
}
TASK = {'camus': 'CAMUS', 'cardiacnet': 'CardiacNet', 'echonet': 'EchoNet'}
NO_MEMORY = ['finetune', 'ewc', 'lwf', 'pod']
# hyperparameter grids of the regularisation baselines: tag suffix -> value (default runs live in the main folder)
TUNE = {'ewc': ('\\lambda_{\\mathrm{EWC}}', {'': 1e3, '_tune_ewc1e2': 1e2, '_tune_ewc1e4': 1e4, '_tune_ewc1e5': 1e5,
                                               '_tune_ewc1e6': 1e6, '_tune_ewc1e7': 1e7}),
        'lwf': ('\\lambda_{\\mathrm{LwF}}', {'': 1.0, '_tune_lwf0.3': 0.3, '_tune_lwf3': 3.0, '_tune_lwf10': 10.0}),
        'pod': ('\\lambda_{\\mathrm{POD}}', {'': 1.0, '_tune_pod0.3': 0.3, '_tune_pod3': 3.0, '_tune_pod10': 10.0})}
REPLAY = ['replay_random', 'replay_random_ws', 'replay_herding', 'replay_kcenter', 'replay_loss', 'replay_class',
          'replay_boundary_bottom', 'bbr', 'bbr_ws']


# ----------------------------------------------------------------------------------------------
def read_csv(path):
    if not os.path.exists(path):
        return []
    b = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'cp949', 'cp1252', 'latin-1'):
        try:
            t = b.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    t = re.sub(r'\s*(±|짹|Â±|�+)\s*', ' ± ', t)          # repair the plus-minus sign whatever the codepage
    return list(csv.DictReader(io.StringIO(t)))


def parse(v):
    """'0.881 ± 0.003' -> (0.881, 0.003); '' -> None."""
    if v is None or v == '':
        return None
    m = re.match(r'\s*(-?[\d.]+(?:e-?\d+)?)\s*(?:±\s*(-?[\d.]+(?:e-?\d+)?))?', v)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)) if m.group(2) else None


class Folder:
    def __init__(self, runs, name):
        self.name = name
        self.rows = {r['method']: r for r in read_csv(os.path.join(runs, name, 'summary_table.csv'))}
        self.paired = read_csv(os.path.join(runs, name, 'paired_vs_reference.csv'))
        self.path = os.path.join(runs, name)

    def get(self, method, col):
        r = self.rows.get(method)
        return parse(r.get(col)) if r else None

    def has(self, method):
        return method in self.rows

    def use_tuned(self, runs):
        """Replace EWC/LwF/POD rows by the setting with the best mean VALIDATION ACC (never test data)."""
        self.chosen = {}
        for m, (sym, grid) in TUNE.items():
            best = None
            for suf, val in grid.items():
                fol = self.name + suf
                vals = [json.load(open(p)).get('val_ACC') for p in glob.glob(os.path.join(runs, fol, m, 'seed_*', 'results.json'))]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                score = round(float(np.mean(vals)), 6)
                if best is None or score > best[0]:      # grid lists the default first: ties keep the default
                    best = (score, fol, val)
            if best and best[1] != self.name:
                row = {r['method']: r for r in read_csv(os.path.join(runs, best[1], 'summary_table.csv'))}.get(m)
                if row:
                    self.rows[m] = row
            if best:
                self.chosen[m] = (sym, best[2])
        return self


def fmt(x, nd=3, bold=False):
    if x is None:
        return '--'
    m, s = x
    body = f'{m:.{nd}f}' + (f'\\pm{s:.{nd}f}' if s is not None else '')
    return f'$\\mathbf{{{body}}}$' if bold else f'${body}$'


def best_index(vals, higher):
    ok = [(i, v[0]) for i, v in enumerate(vals) if v is not None]
    if not ok:
        return None
    return (max if higher else min)(ok, key=lambda t: t[1])[0]


def table(caption, label, colspec, header, body, notes='', wide=True, size='\\footnotesize'):
    env = 'table*' if wide else 'table'
    out = [f'\\begin{{{env}}}[!t]', '\\centering', size, '\\setlength{\\tabcolsep}{3.5pt}', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
           f'\\begin{{tabular}}{{{colspec}}}', '\\toprule', header, '\\midrule'] + body + ['\\bottomrule', '\\end{tabular}']
    if notes:
        out += ['\\par\\smallskip', f'\\parbox{{\\linewidth}}{{\\scriptsize {notes}}}']
    out += [f'\\end{{{env}}}', '']
    return '\n'.join(out)


def method_block(folder, methods, cols, best_spec, group_rows):
    """cols: list of (column name, decimals). best_spec: list of 'max'/'min'/None per column, judged over
    continual methods (joint excluded). group_rows: list of (title or None, [methods])."""
    present = [m for _, ms in group_rows for m in ms if folder.has(m)]
    cl = [m for m in present if m != 'joint']
    bests = []
    for (c, nd), how in zip(cols, best_spec):
        if how is None:
            bests.append(None)
            continue
        vals = [folder.get(m, c) for m in cl]
        i = best_index(vals, how == 'max')
        bests.append(cl[i] if i is not None else None)
    body = []
    ncol = len(cols) + 1
    for title, ms in group_rows:
        ms = [m for m in ms if folder.has(m)]
        if not ms:
            continue
        if title:
            if body:
                body.append('\\midrule')
            body.append(f'\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\')
        for m in ms:
            cells = [NAMES.get(m, m)]
            for (c, nd), b in zip(cols, bests):
                cells.append(fmt(folder.get(m, c), nd, bold=(b == m)))
            body.append(' & '.join(cells) + ' \\\\')
    return body


# ----------------------------------------------------------------------------------------------
def t_config():
    return r"""% REPLACES Table 2 (training and replay configuration)
\begin{table*}[!t]
\centering
\footnotesize
\caption{Unified training, replay and baseline configuration. All methods share the network, losses, optimiser, schedule, data and stage-1 model of a seed; they differ only in how the second (and third) task is learned.}
\label{tab:config}
\begin{tabular}{@{}llp{0.58\textwidth}@{}}
\toprule
Category & Parameter & Value \\
\midrule
Network & Architecture & U-Net (4 levels, 32--512 channels), segmentation + boundary head \\
 & Output classes & background, LV cavity, LV myocardium, LA (shared label space) \\
Input & Resolution & $256\times256$ (zero-padded to square, no distortion), min--max per frame \\
Training & Optimiser & Adam, learning rate $10^{-4}$, weight decay $10^{-5}$ \\
 & Iterations per task & 6000 (joint training: $6000\times$ number of tasks) \\
 & Batch size (current / replay) & 8 / 4 \\
 & Model selection & best current-task validation Dice, evaluated every 100 iterations \\
 & Early stopping & 8 validations without improvement \\
 & Mixed precision & enabled \\
Losses & Segmentation & marginal cross-entropy + soft Dice over annotated classes \\
 & Boundary loss weight $\lambda_b$ & 0.3 (0 in the no-boundary-head ablation) \\
 & Replay loss weight $\lambda_r$ & 0.7 \\
Replay & Memory capacity $K$ & 800 frames (25--1600 in the memory study) \\
 & Priority & $P=\alpha\,\hat S_c+\beta\,\hat S_b$, min--max normalised, $\alpha=0.4$, $\beta=0.6$ \\
 & Sampling & $p_i\propto P_i^{\tau}$, $\tau=1$ \\
 & Buffer update & built once after each task from that task only; never updated with later data \\
Baselines & EWC & $\lambda=1000$, Fisher from 100 batches, accumulated over tasks \\
 & LwF & distillation weight 1.0, temperature 2 \\
 & Herding / $k$-center / loss & bottleneck features or per-sample loss of the model after the task \\
Evaluation & Seeds & 5 (0--4); data split fixed and independent of the seed \\
 & Metrics & Dice, HD95, ASSD, surface Dice (2 px), anatomical plausibility, forgetting, ACC, BWT \\
\bottomrule
\end{tabular}
\end{table*}
"""


def t_protocol():
    return r"""% REPLACES Table 3 (experimental protocol)
\begin{table}[!t]
\centering
\footnotesize
\caption{Experimental protocol.}
\label{tab:protocol}
\begin{tabular}{@{}p{0.27\linewidth}p{0.67\linewidth}@{}}
\toprule
Aspect & Setting \\
\midrule
Two-task sequences & CAMUS $\rightarrow$ CardiacNet; CardiacNet $\rightarrow$ CAMUS \\
Three-task sequences & CAMUS $\rightarrow$ CardiacNet $\rightarrow$ EchoNet; EchoNet $\rightarrow$ CardiacNet $\rightarrow$ CAMUS \\
Setting & domain-incremental segmentation, shared label space \\
Splits & patient-level train / validation / test, fixed for all runs (lists released) \\
Model selection & current-task validation split only \\
Reported data & held-out test splits of all tasks after every stage \\
Seeds & 5 (0, 1, 2, 3, 4) \\
Statistics & mean $\pm$ SD over seeds; paired per-patient bootstrap 95\% CI and Wilcoxon test \\
\bottomrule
\end{tabular}
\end{table}
"""


def t_datasets(check):
    rows = read_csv(os.path.join(check, 'dataset_table.csv'))
    d = defaultdict(dict)
    for r in rows:
        d[r['dataset']][r['split']] = (int(r['patients']), int(r['frames']))
    info = {'camus': ('CAMUS', 'manual ED/ES, 2CH + 4CH', 'LV, MYO, LA', 'official 400/50/50'),
            'cardiacnet': ('CardiacNet-ASD', 'annotated frames (random phase), A4C', 'LV, LA', '70/10/20, stratified ASD/non-ASD'),
            'echonet': ('EchoNet-Dynamic', 'traced ED/ES, A4C', 'LV', 'official, subsampled')}
    body = []
    for k, (n, frames, ann, split) in info.items():
        if k not in d:
            continue
        cells = [n] + [f'{d[k].get(s, (0, 0))[0]} / {d[k].get(s, (0, 0))[1]}' for s in ('train', 'val', 'test')] + [frames, ann, split]
        body.append(' & '.join(cells) + ' \\\\')
    return '% REPLACES Table 4 (dataset statistics)\n' + table(
        'Datasets used in the revised experiments (patients / annotated frames). Only frames with a reference '
        'annotation are used; no labels are propagated to other frames.',
        'tab:datasets', '@{}lcccp{0.2\\textwidth}p{0.13\\textwidth}p{0.17\\textwidth}@{}',
        'Dataset & Train & Validation & Test & Frames & Annotated structures & Split \\\\', body,
        'CardiacNet: label files without any LV or LA annotation were excluded (one empty file; 155 frames whose '
        'only labels are RV/RA or a few stray pixels). EchoNet-Dynamic: 1000/200/400 videos drawn with a fixed seed '
        'from the official TRAIN/VAL/TEST partitions. LV: left-ventricular cavity; MYO: myocardium; LA: left atrium.')


def t_codebook():
    return r"""% NEW table (label harmonisation; answers the label-semantics comments)
\begin{table}[!t]
\centering
\footnotesize
\caption{Mask codebook and mapping to the shared label space. Structures without a counterpart are not
assigned to background in the loss: for each dataset, the probabilities of the classes it does not annotate
are merged with background (marginal loss), and evaluation uses only the annotated classes.}
\label{tab:codebook}
\begin{tabular}{@{}p{0.2\linewidth}p{0.1\linewidth}p{0.32\linewidth}p{0.24\linewidth}@{}}
\toprule
Dataset & Raw label & Structure & Shared class \\
\midrule
CAMUS & 1 & LV endocardium (cavity) & LV \\
 & 2 & LV myocardium & MYO \\
 & 3 & left atrium & LA \\
CardiacNet-ASD$^{a}$ & 4 & left ventricle & LV \\
 & 3 & left atrium & LA \\
 & 1 / 2 & right ventricle / right atrium & none (outside shared space) \\
EchoNet-Dynamic & tracing & LV endocardial border & LV \\
\bottomrule
\end{tabular}
\par\smallskip
\parbox{\linewidth}{\scriptsize $^{a}$Label identities confirmed by the dataset authors (personal communication).
CardiacNet images are stored apex-down and were flipped vertically to the CAMUS orientation and cropped to the scan sector.}
\end{table}
"""


def t_main(f, order_title, label, src, tgt, replaces):
    if not f.rows:
        return f'% {label}: no results found\n'
    cols = [(f'{src}_dice', 3), (f'{src}_hd95', 2), (f'{tgt}_dice', 3), (f'{tgt}_hd95', 2), (f'forget_{src}', 3), ('ACC', 3)]
    best = ['max', 'min', 'max', 'min', 'min', 'max']
    groups = [('No memory', NO_MEMORY), (f'Replay, $K=800$, selection rule', REPLAY), ('Reference', ['joint'])]
    body = method_block(f, None, cols, best, groups)
    header = (f'Method & {TASK[src]} Dice$\\uparrow$ & {TASK[src]} HD95$\\downarrow$ & {TASK[tgt]} Dice$\\uparrow$ & '
              f'{TASK[tgt]} HD95$\\downarrow$ & Forgetting$\\downarrow$ & ACC$\\uparrow$ \\\\')
    same = (f.has('replay_boundary') and f.has('bbr') and
            f.rows['replay_boundary'].get(f'{src}_dice') == f.rows['bbr'].get(f'{src}_dice'))
    notes = (f'Test-set results of the final model after learning {TASK[tgt]} (mean $\\pm$ SD over 5 seeds). '
             f'Forgetting = best earlier Dice on {TASK[src]} minus final Dice. ACC = mean final Dice over both tasks. '
             'HD95 in pixels at $256\\times256$. Bold: best continual-learning method per column (joint training excluded).')
    if same:
        notes += (' Boundary-only replay gives results identical to BBR because the class-presence score $S_c$ is '
                  'constant in every dataset, so $P$ reduces to a rescaled $S_b$.')
    if getattr(f, 'chosen', None):
        notes += (' Regularisation strengths selected on validation data: ' +
                  ', '.join(f'${sym}={lam(v)}$' for sym, v in f.chosen.values()) + '.')
    if src == 'cardiacnet':
        notes += (' In this order the CardiacNet training set (473 frames) is smaller than $K$, so every replay '
                  'method stores all of it; methods differ only in how buffer items are sampled.')
    return f'% REPLACES {replaces}\n' + table(f'{order_title}: comparison of continual-learning methods.', label,
                                             '@{}lcccccc@{}', header, body, notes)


def t_structure(fwd, rev):
    blocks = []
    for f, src, tgt in ((fwd, 'camus', 'cardiacnet'), (rev, 'cardiacnet', 'camus')):
        if not f.rows or not any(f'{src}_nsd' in r for r in f.rows.values()):
            continue
        blocks.append((f, src, tgt))
    if not blocks:
        return ('% NEW table (boundary and topology metrics): generated automatically after\n'
                '% rerun_main_with_metrics.bat has produced surface-Dice and plausibility columns.\n')
    body = []
    methods = ['finetune', 'ewc', 'lwf', 'pod', 'replay_random', 'replay_herding', 'replay_class', 'bbr', 'bbr_ws', 'joint']
    for f, src, tgt in blocks:
        if body:
            body.append('\\midrule')
        body.append(f'\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{TASK[src]} $\\rightarrow$ {TASK[tgt]}}}}} \\\\')
        for m in methods:
            if not f.has(m):
                continue
            cells = [NAMES[m]]
            for t in (src, tgt):
                for c, nd in ((f'{t}_assd', 2), (f'{t}_nsd', 3), (f'{t}_plausible', 3)):
                    cells.append(fmt(f.get(m, c), nd))
            body.append(' & '.join(cells[:7]) + ' \\\\')
        refs = []
        for t in (src, tgt):
            r = next((rr.get(f'{t}_plausible_reference') for rr in f.rows.values() if rr.get(f'{t}_plausible_reference')), None)
            if r:
                refs.append(f'{TASK[t]} {float(r):.3f}')
        if refs:
            body.append(f'\\multicolumn{{7}}{{@{{}}l}}{{\\scriptsize Plausibility of the reference annotations: {", ".join(refs)}}} \\\\')
    header = ('Method & \\multicolumn{3}{c}{Source task} & \\multicolumn{3}{c}{Target task} \\\\\n'
              '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n'
              ' & ASSD$\\downarrow$ & Surface Dice$\\uparrow$ & Plausible$\\uparrow$ & ASSD$\\downarrow$ & Surface Dice$\\uparrow$ & Plausible$\\uparrow$ \\\\')
    return '% NEW table (boundary and topology metrics, requested by the reviewers)\n' + table(
        'Boundary and topology metrics of the final models (test sets, mean $\\pm$ SD over 5 seeds).', 'tab:structure',
        '@{}lcccccc@{}', header, body,
        'Surface Dice: fraction of predicted and reference boundary pixels within 2 pixels of the other boundary. '
        'Plausible: fraction of test frames whose prediction passes all anatomical checks (every structure one '
        'connected component; no holes in LV or LA; in CAMUS, LV adjacent to LA and enclosed by the myocardium with '
        'at most 5\\% of the LV border touching background).')


def t_three(f1, f2):
    body = []
    methods = ['finetune', 'ewc', 'lwf', 'pod', 'replay_random', 'replay_random_ws', 'bbr', 'joint']
    for f in (f1, f2):
        if not f.rows:
            continue
        order = f.name.split('_')[0].split('-')
        if body:
            body.append('\\midrule')
        body.append('\\multicolumn{6}{@{}l}{\\textit{' + ' $\\rightarrow$ '.join(TASK[t] for t in order) + '}} \\\\')
        cols = [(f'{t}_dice', 3) for t in order] + [('ACC', 3), ('BWT', 3)]
        cl = [m for m in methods if f.has(m) and m != 'joint']
        bests = []
        for c, _ in cols:
            vals = [f.get(m, c) for m in cl]
            i = best_index(vals, True)
            bests.append(cl[i] if i is not None else None)
        for m in methods:
            if not f.has(m):
                continue
            cells = [NAMES[m]] + [fmt(f.get(m, c), nd, bold=(b == m)) for (c, nd), b in zip(cols, bests)]
            body.append(' & '.join(cells) + ' \\\\')
    header = 'Method & Task 1 Dice$\\uparrow$ & Task 2 Dice$\\uparrow$ & Task 3 Dice$\\uparrow$ & ACC$\\uparrow$ & BWT$\\uparrow$ \\\\'
    return '% NEW table (third dataset, EchoNet-Dynamic)\n' + table(
        'Three-task sequences including EchoNet-Dynamic: final test Dice on every task.', 'tab:three',
        '@{}lccccc@{}', header, body,
        'EWC, LwF and POD use their default strengths ($10^3$, 1, 1) in the three-task runs. Columns follow the task order of each block. ACC = mean final Dice over the three tasks; '
        'BWT = mean change of earlier tasks between the end of their own stage and the end of the sequence '
        '(negative = forgetting). Joint training has no BWT. Mean $\\pm$ SD over 5 seeds.')


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, prev = [None] * len(ps), 0.0
    for r, i in enumerate(idx):
        v = min(1.0, (len(ps) - r) * ps[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


def t_paired(fwd, rev):
    methods = ['replay_random', 'replay_random_ws', 'replay_herding', 'replay_kcenter', 'replay_loss', 'replay_class',
               'replay_boundary_bottom', 'bbr_ws', 'finetune', 'joint']
    rows = {}
    for key, f in (('fwd', fwd), ('rev', rev)):
        recs = [r for r in f.paired if r['method'] in methods and r['wilcoxon_p'] not in ('', 'nan')]
        for t in set(r['task'] for r in recs):
            sub = [r for r in recs if r['task'] == t]
            adj = holm([float(r['wilcoxon_p']) for r in sub])
            for r, a in zip(sub, adj):
                rows[(key, r['method'], t)] = (float(r['mean_diff']), float(r['ci95_low']), float(r['ci95_high']), a)
    if not rows:
        return '% paired table: no paired_vs_reference.csv found\n'

    def cell(k):
        if k not in rows:
            return '--'
        d, lo, hi, p = rows[k]
        star = '$^{*}$' if p < 0.05 else ''
        return f'${d:+.3f}$ [{lo:+.3f}, {hi:+.3f}]{star}'
    body = []
    for m in methods:
        if not any((k, m, t) in rows for k in ('fwd', 'rev') for t in ('camus', 'cardiacnet')):
            continue
        body.append(' & '.join([NAMES[m], cell(('fwd', m, 'camus')), cell(('fwd', m, 'cardiacnet')),
                                cell(('rev', m, 'cardiacnet')), cell(('rev', m, 'camus'))]) + ' \\\\')
    header = ('Method & \\multicolumn{2}{c}{CAMUS $\\rightarrow$ CardiacNet} & \\multicolumn{2}{c}{CardiacNet $\\rightarrow$ CAMUS} \\\\\n'
              '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n'
              ' & CAMUS & CardiacNet & CardiacNet & CAMUS \\\\')
    return '% NEW table (paired statistics against BBR)\n' + table(
        'Paired per-patient comparison with BBR: difference in final test Dice (method minus BBR) with bootstrap 95\\% CI.',
        'tab:paired', '@{}lcccc@{}', header, body,
        'Per-patient Dice averaged over the 5 seeds (CAMUS 50 test patients, CardiacNet 27). Positive values favour the '
        'listed method. $^{*}$Wilcoxon signed-rank $p<0.05$ after Holm correction within each task and order.')


def seed_mean(runs, folder, method, key):
    vals = []
    for p in glob.glob(os.path.join(runs, folder, method, 'seed_*', 'results.json')):
        r = json.load(open(p))
        sel = r['buffer'][0]['selection'] if r.get('buffer') else {}
        if key in sel:
            vals.append(sel[key])
    return (float(np.mean(vals)), None) if vals else None


def t_corruption(runs):
    conds = [('Clean', None, 'both', None),
             ('Priority only', 'structural', 'p1t0', 'bbr'),
             ('Targets only', 'structural', 'p0t1', None),
             ('Priority + targets', 'structural', 'p1t1', None),
             ('Pixel noise, priority + targets', 'pixel', 'p1t1', None)]
    body = []
    for src, tgt, prefix in (('camus', 'cardiacnet', 'camus-cardiacnet'), ('cardiacnet', 'camus', 'cardiacnet-camus')):
        clean = Folder(runs, prefix)
        if not clean.rows:
            continue
        if body:
            body.append('\\midrule')
        body.append(f'\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{Source {TASK[src]} $\\rightarrow$ target {TASK[tgt]}}}}} \\\\')
        for title, kind, code, only in conds:
            shown = False
            for level in ((0,) if kind is None else (3, 5)):
                fname = prefix if kind is None else f'{prefix}_corr_corr{kind}{level}_{code}'
                f = Folder(runs, fname)
                if not f.rows:
                    continue
                for m in ('bbr', 'replay_random'):
                    if only and m != only or not f.has(m):
                        continue
                    md = seed_mean(runs, fname, m, 'corrupted_vs_clean_dice') if kind else (1.0, None)
                    mh = seed_mean(runs, fname, m, 'corrupted_vs_clean_hd95') if kind else (0.0, None)
                    cells = ['' if shown else title, str(level), NAMES[m].split(' (')[0],
                             fmt(md, 3), fmt(mh, 1), fmt(f.get(m, f'{src}_dice')), fmt(f.get(m, f'{tgt}_dice')),
                             fmt(f.get(m, f'forget_{src}'))]
                    body.append(' & '.join(cells) + ' \\\\')
                    shown = True
    header = ('Condition & Level & Replay & Mask Dice & Mask HD95 & Source Dice$\\uparrow$ & Target Dice$\\uparrow$ & Forgetting$\\downarrow$ \\\\')
    return '% REPLACES Table 6 (controlled perturbation) -- now a factorial design with controls\n' + table(
        'Controlled perturbation of the source-task replay masks. Corruption is applied either to the masks used to '
        'compute priorities, to the masks stored as replay targets, or to both; plain random replay is run under the '
        'same perturbations, and pixel-wise label noise serves as a non-structural control.',
        'tab:corruption', '@{}lclccccc@{}', header, body,
        'Mask Dice / HD95: agreement between corrupted and clean replay masks (severity of the perturbation; HD95 in '
        'pixels). Structural corruption: each structure is translated by up to $2\\ell$ pixels and eroded or dilated '
        'with a $(2\\ell+1)$-pixel kernel with probability 0.7 ($\\ell$ = level). Pixel noise: a fraction $0.04\\ell$ of '
        'pixels receives a random annotated label. "Priority only" does not apply to random replay, which ignores '
        'priorities. Under pixel noise, HD95 is dominated by isolated mislabelled pixels far from the structures, so mask Dice '
        'is the more meaningful severity measure there. Mean $\\pm$ SD over 5 seeds; mask agreement averaged over seeds.')


def lam(v):
    """Format a hyperparameter value: powers of ten from 10^3 up, plain numbers below."""
    if v >= 1000 and abs(math.log10(v) - round(math.log10(v))) < 1e-9:
        return f'10^{{{int(round(math.log10(v)))}}}'
    return f'{v:g}'


def grid_default(m):
    return TUNE[m][1]['']


def t_tuning(runs):
    body = []
    for prefix, src in (('camus-cardiacnet', 'camus'), ('cardiacnet-camus', 'cardiacnet')):
        tgt = 'cardiacnet' if src == 'camus' else 'camus'
        rows = []
        for m, (sym, grid) in TUNE.items():
            for suf, val in sorted(grid.items(), key=lambda kv: kv[1]):
                fol = prefix + suf
                res = [json.load(open(p)) for p in glob.glob(os.path.join(runs, fol, m, 'seed_*', 'results.json'))]
                res = [r for r in res if r.get('val_ACC') is not None]
                if not res:
                    continue
                v = np.mean([r['val_ACC'] for r in res])
                te = [np.mean(list(r['final_dice'].values())) for r in res]
                fs = [r['forgetting'][src] for r in res]
                rows.append((m, sym, val, v, (float(np.mean(te)), float(np.std(te, ddof=1)) if len(te) > 1 else None),
                             (float(np.mean(fs)), float(np.std(fs, ddof=1)) if len(fs) > 1 else None), len(res)))
        if not rows:
            continue
        if body:
            body.append('\\midrule')
        body.append(f'\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{TASK[src]} $\\rightarrow$ {TASK[tgt]}}}}} \\\\')
        for m in TUNE:
            mr = [r for r in rows if r[0] == m]
            if not mr:
                continue
            default = grid_default(m)
            bi = max(range(len(mr)), key=lambda i: (round(mr[i][3], 6), mr[i][2] == default))
            for i, (m_, sym, val, v, te, fg, n) in enumerate(mr):
                mark = '$^{\\dagger}$' if i == bi else ''
                body.append(' & '.join([NAMES[m_] if i == 0 else '', f'${sym}={lam(val)}${mark}', f'${v:.3f}$', fmt(te), fmt(fg), str(n)]) + ' \\\\')
    if not body:
        return '% tuning table: no validation results yet (run run_final_experiments.bat)\n'
    header = 'Method & Setting & Validation ACC & Test ACC$\\uparrow$ & Forgetting$\\downarrow$ & Seeds \\\\'
    return '% NEW table (baseline tuning; answers the comment on untuned EWC/LwF)\n' + table(
        'Hyperparameter selection for the regularisation and distillation baselines. The setting with the highest '
        'validation ACC (mean final validation Dice over both tasks) is used in the main tables.',
        'tab:tuning', '@{}llcccc@{}', header, body,
        '$^{\\dagger}$Selected setting. Selection uses validation splits only; test values are shown for transparency.')


def t_memory(runs):
    sizes = [25, 50, 100, 200, 400, 800, 1600]
    methods = ['replay_random', 'replay_random_ws', 'bbr']
    body = []
    for k in sizes:
        f = Folder(runs, 'camus-cardiacnet' if k == 800 else f'camus-cardiacnet_mem{k}')
        if not f.rows:
            continue
        cells = [str(k)]
        dice = [f.get(m, 'camus_dice') for m in methods]
        bi = best_index(dice, True)
        for j, m in enumerate(methods):
            cells += [fmt(f.get(m, 'camus_dice'), bold=(j == bi)), fmt(f.get(m, 'forget_camus'))]
        body.append(' & '.join(cells) + ' \\\\')
    header = ('$K$ & \\multicolumn{2}{c}{Random (patient-stratified)} & \\multicolumn{2}{c}{Random + weighted sampler} & '
              '\\multicolumn{2}{c}{BBR} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n'
              ' & CAMUS Dice$\\uparrow$ & Forgetting$\\downarrow$ & CAMUS Dice$\\uparrow$ & Forgetting$\\downarrow$ & '
              'CAMUS Dice$\\uparrow$ & Forgetting$\\downarrow$ \\\\')
    return '% REPLACES Table 8 (memory size) -- now including small buffers\n' + table(
        'Effect of buffer size $K$ (CAMUS $\\rightarrow$ CardiacNet): final CAMUS test Dice and forgetting.',
        'tab:memory', '@{}lcccccc@{}', header, body,
        'The CAMUS training set has 1600 frames from 400 patients. Bold: best method at each buffer size. Mean $\\pm$ SD over 5 seeds.')


def t_ablation(runs):
    rows = [  # (label, folder, method)
        ('BBR, default ($S_c$ presence, $\\alpha{=}0.4$, $\\beta{=}0.6$, $\\tau{=}1$)', 'camus-cardiacnet', 'bbr'),
        ('\\quad $\\alpha{=}0$, $\\beta{=}1$ (boundary only)', 'camus-cardiacnet_a0b1', 'bbr'),
        ('\\quad $\\alpha{=}0.25$, $\\beta{=}0.75$', 'camus-cardiacnet_a25b75', 'bbr'),
        ('\\quad $\\alpha{=}0.5$, $\\beta{=}0.5$', 'camus-cardiacnet_a50b50', 'bbr'),
        ('\\quad $\\alpha{=}0.75$, $\\beta{=}0.25$', 'camus-cardiacnet_a75b25', 'bbr'),
        ('\\quad $\\tau{=}0$ (uniform sampling of the top-$K$ buffer)', 'camus-cardiacnet_tau0', 'bbr'),
        ('\\quad $\\tau{=}2$', 'camus-cardiacnet_tau2', 'bbr'),
        ('\\quad per-patient cap of 4 frames', 'camus-cardiacnet_cap4', 'bbr'),
        ('BBR with pixel-level $S_c$', 'camus-cardiacnet_pixel', 'bbr'),
        ('\\quad + weighted sampler', 'camus-cardiacnet_pixel', 'bbr_ws'),
        ('\\quad class only, pixel-level $S_c$ ($\\alpha{=}1$, $\\beta{=}0$)', 'camus-cardiacnet_a1b0pixel', 'bbr'),
        ('Lowest $S_b$ (control)', 'camus-cardiacnet', 'replay_boundary_bottom'),
        ('Random (patient-stratified)', 'camus-cardiacnet', 'replay_random'),
        ('Without boundary head ($\\lambda_b{=}0$): BBR', 'camus-cardiacnet_noboundary', 'bbr'),
        ('\\quad random replay', 'camus-cardiacnet_noboundary', 'replay_random'),
        ('\\quad fine-tuning', 'camus-cardiacnet_noboundary', 'finetune'),
    ]
    body = []
    for lab, fol, m in rows:
        f = Folder(runs, fol)
        if not f.has(m):
            continue
        if lab.startswith('BBR with pixel') or lab.startswith('Lowest') or lab.startswith('Without'):
            body.append('\\midrule')
        body.append(' & '.join([lab, fmt(f.get(m, 'camus_dice')), fmt(f.get(m, 'cardiacnet_dice')),
                                fmt(f.get(m, 'forget_camus')), fmt(f.get(m, 'ACC'))]) + ' \\\\')
    header = 'Variant & CAMUS Dice$\\uparrow$ & CardiacNet Dice$\\uparrow$ & Forgetting$\\downarrow$ & ACC$\\uparrow$ \\\\'
    return '% REPLACES Table 7 (ablation)\n' + table(
        'Ablation of the priority score, sampling and auxiliary boundary head (CAMUS $\\rightarrow$ CardiacNet, $K=800$).',
        'tab:ablation', '@{}lcccc@{}', header, body,
        'With the class-presence score, $S_c$ is constant over the candidate pool, so every $\\alpha<1$ selects the same '
        'buffer as boundary-only replay; residual differences come from stochastic sampling. The per-patient cap has '
        'no effect because each CAMUS patient contributes exactly four frames. Mean $\\pm$ SD over 5 seeds.')


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='cl_runs')
    ap.add_argument('--check', default='cl_check')
    ap.add_argument('--out', default='revised_tables.tex')
    a = ap.parse_args()
    fwd = Folder(a.runs, 'camus-cardiacnet').use_tuned(a.runs)
    rev = Folder(a.runs, 'cardiacnet-camus').use_tuned(a.runs)
    parts = [
        '% =====================================================================================',
        '% Revised tables for EAAI-26-27622, generated by make_latex_tables.py',
        '% Requires \\usepackage{booktabs}. Wide tables use table* (two-column layouts).',
        '% =====================================================================================', '',
        t_config(), t_protocol(), t_datasets(a.check), t_codebook(),
        t_main(fwd, 'CAMUS $\\rightarrow$ CardiacNet', 'tab:forward', 'camus', 'cardiacnet', 'Table 5 (forward block)'),
        t_main(rev, 'CardiacNet $\\rightarrow$ CAMUS', 'tab:reverse', 'cardiacnet', 'camus', 'Table 5 (reverse block)'),
        t_structure(fwd, rev),
        t_paired(fwd, rev),
        t_tuning(a.runs),
        t_three(Folder(a.runs, 'camus-cardiacnet-echonet'), Folder(a.runs, 'echonet-cardiacnet-camus')),
        t_corruption(a.runs),
        t_ablation(a.runs),
        t_memory(a.runs),
    ]
    open(a.out, 'w', encoding='utf-8').write('\n'.join(parts))
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
