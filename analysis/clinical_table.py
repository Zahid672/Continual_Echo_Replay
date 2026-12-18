import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
# _s = importlib.util.spec_from_file_location('c', os.path.join(ROOT, 'continual_cardiac_seg.py'))
# C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RUNS = 'cl_runs/'
import json, numpy as np
D=json.load(open('analysis/clinical.json')); gt=D['gt']
names={'finetune':'Fine-tuning','replay_random':'Random replay','bbr':'BBR','bbr_ws':'BBR + WS','joint':'Joint training'}
rows=[];summ={}
for m,runs in D['out'].items():
    ae_ef=[];ae_fac=[];ae_a=[];r=[];mae_seed=[]
    for run in runs:
        p=run['per']; ks=[k for k in p if k in gt]
        e=np.array([p[k][0]-gt[k][0] for k in ks]); f=np.array([p[k][1]-gt[k][1] for k in ks]); a=np.array([100*(p[k][2]-gt[k][2])/gt[k][2] for k in ks])
        ae_ef+=list(np.abs(e)); ae_fac+=list(np.abs(f)); ae_a+=list(np.abs(a)); mae_seed.append(np.median(np.abs(e)))
        r.append(np.corrcoef([p[k][0] for k in ks],[gt[k][0] for k in ks])[0,1])
    q=lambda x:(np.median(x),np.percentile(x,25),np.percentile(x,75))
    E,Fc,A=q(ae_ef),q(ae_fac),q(ae_a)
    summ[m]=dict(ef=E,fac=Fc,area=A,r=(np.mean(r),np.std(r)),share10=float(np.mean(np.array(ae_ef)<=10)))
    rows.append(f"{names[m]} & {E[0]:.1f} [{E[1]:.1f}, {E[2]:.1f}] & {np.mean(r):.2f} $\\pm$ {np.std(r):.2f} & {100*np.mean(np.array(ae_ef)<=10):.0f} & {Fc[0]:.1f} [{Fc[1]:.1f}, {Fc[2]:.1f}] & {A[0]:.1f} [{A[1]:.1f}, {A[2]:.1f}] \\\\")
gef=[v[0] for v in gt.values()]
tab=r'''\begin{table*}[!t]
\centering
\caption{Clinically oriented indices on the CAMUS test set after the forward sequence (50 patients, two views, five seeds; 500 patient-views per method). Errors are absolute differences between indices computed from predicted and from reference masks, given as median [interquartile range]. EF: single-plane area--length ejection fraction (percentage points); FAC: fractional area change (percentage points); area: end-diastolic LV area (\% of reference). $r$: Pearson correlation between predicted and reference EF, mean $\pm$ SD over seeds.}
\label{tab:clinical}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}
\toprule
Method & EF error & $r$ (EF) & EF error $\le$10 points (\%) & FAC error & ED area error \\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule
\end{tabular*}
\end{table*}'''
json.dump({k:{kk:list(vv) if isinstance(vv,tuple) else vv for kk,vv in v.items()} for k,v in summ.items()},open('analysis/clin_summary.json','w'),indent=1)
open('analysis/clin_table.tex','w').write(tab); print(tab); print('gt EF mean',np.mean(gef),np.std(gef))
