import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
# _s = importlib.util.spec_from_file_location('c', os.path.join(ROOT, 'continual_cardiac_seg.py'))
# C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RUNS = 'cl_runs/'
import json
A=json.load(open('analysis/analyses.json')); M=json.load(open('analysis/more_stats.json')); S=json.load(open('analysis/asd.json'))
sc=A['scores']; T={}
f3=lambda x:f'{x:.3f}'; f4=lambda x:f'{x:.4f}'
# ---- score statistics
r=[]
r.append(('Training frames',[str(sc[d]['N']) for d in ('camus','cardiacnet','echonet')]))
r.append(('Annotated structures',['LV, MYO, LA','LV, LA','LV']))
r.append(('Frames containing each structure',['all','all','all']))
r.append(('Class weight $w_c=1/(n_c+1)$',[f"${1/(sc[d]['N']+1)*1e4:.1f}\\times10^{{-4}}$" for d in ('camus','cardiacnet','echonet')]))
r.append(('Distinct values of $S_c$',[str(sc[d]['Sc_presence_unique']) for d in ('camus','cardiacnet','echonet')]))
r.append(('$S_b$, median [IQR]',[f"{sc[d]['Sb'][2]:.4f} [{sc[d]['Sb'][1]:.4f}, {sc[d]['Sb'][3]:.4f}]" for d in ('camus','cardiacnet','echonet')]))
r.append(('$S_b$, range',[f"{sc[d]['Sb'][0]:.4f}--{sc[d]['Sb'][4]:.4f}" for d in ('camus','cardiacnet','echonet')]))
r.append(('Pearson $r$($S_b$, foreground area)',[f"{M[d]['r_fg']:.2f}" for d in ('camus','cardiacnet','echonet')]))
r.append(('Pearson $r$($S_b$, $S_c^{\\mathrm{pix}}$)',[f"{sc[d]['corr_sb_scpix']:.2f}" for d in ('camus','cardiacnet','echonet')]))
r.append(('Masks with a fragmented structure',['0','0','7 (0.35\\%)']))
body='\n'.join(f'{a} & '+' & '.join(b)+r' \\' for a,b in r)
T['scorestats']=r'''\begin{table}[!t]
\centering
\caption{Statistics of the training masks and of the two BBR scores in each dataset. Foreground area is the fraction of pixels labelled with an annotated structure. A fragmented structure has more than one connected component.}
\label{tab:scorestats}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}
\toprule
 & CAMUS & CardiacNet & EchoNet \\
\midrule
'''+body+r'''
\bottomrule
\end{tabular*}
\end{table}'''
# ---- buffer composition K=800
B=A['buffer']; pool=M['camus']['pool']
names=[('replay_random','Random (patient-stratified)'),('replay_herding','Herding'),('replay_kcenter','$k$-center'),('replay_loss','Highest loss'),('bbr','BBR / class presence'),('replay_boundary_bottom','Lowest $S_b$')]
rows=[]
pq=pool['q']
rows.append(f"Whole training set (1600) & 400 & 4 & 50.0 & 50.0 & {100*pq['Good']/1600:.1f} / {100*pq['Medium']/1600:.1f} / {100*pq['Poor']/1600:.1f} & {A['buffer_pool_sb_mean']:.4f} \\\\ \\midrule")
for k,n in names:
    v=B[k]; pat=v['pat'][0]; sd=v['pat'][1]
    pats=f"{pat:.0f}" if sd==0 else f"{pat:.1f}"
    rows.append(f"{n} & {pats} & {v['maxpp'][0]:.0f} & {100*v['ED'][0]/800:.1f} & {100*v['c2'][0]/800:.1f} & {100*v['good'][0]/800:.1f} / {100*v['med'][0]/800:.1f} / {100*v['poor'][0]/800:.1f} & {v['sb'][0]:.4f} \\\\")
T['buffercomp']=r'''\begin{table*}[!t]
\centering
\caption{Composition of the CAMUS replay buffer ($K=800$, half of the training set) after Stage 1 in the forward order, averaged over five seeds. Variants with the weighted sampler store the same buffer as the corresponding rule. Class presence stores the same frames as BBR because $S_c$ is constant and ties are broken by $S_b$.}
\label{tab:buffercomp}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
Selection rule & Patients & Max frames & ED (\%) & 2CH (\%) & Quality good / medium / poor (\%) & Mean $S_b$ \\
 & (of 400) & per patient & & & & \\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule
\end{tabular*}
\end{table*}'''
# ---- buffer size composition
mem=A['mem']; dice={25:(0.850,0.834),50:(0.871,0.842),100:(0.880,0.854),200:(0.878,0.864),400:(0.884,0.874),800:(0.881,0.876),1600:(0.884,0.875)}
rows=[]
for K in [25,50,100,200,400,800,1600]:
    v=mem[str(K)]
    if K==800:
        ed_r=100*B['replay_random']['ED'][0]/800; ed_b=100*B['bbr']['ED'][0]/800; c_b=100*B['bbr']['c2'][0]/800; c_r=100*B['replay_random']['c2'][0]/800
    else:
        ed_r=100*v['rand_ED']/K; ed_b=100*v['bbr_ED']/K; c_b=100*v['bbr_2ch']/K; c_r=100*v['rand_2ch']/K
    rows.append(f"{K} & {100*v['frac']:.1f} & {v['rand_pat']:.0f} / {v['bbr_pat']:.0f} & {ed_r:.0f} / {ed_b:.0f} & {c_r:.0f} / {c_b:.0f} & {dice[K][0]:.3f} / {dice[K][1]:.3f} \\\\")
T['buffersize']=r'''\begin{table}[!t]
\centering
\caption{Buffer composition and CAMUS retention for random selection and BBR at each buffer size (forward order). Each cell gives random / BBR; patient counts and percentages for random selection are means over five seeds, and the BBR buffer does not depend on the seed.}
\label{tab:buffersize}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}rccccc@{}}
\toprule
$K$ & Pool (\%) & Patients & ED (\%) & 2CH (\%) & CAMUS Dice \\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule
\end{tabular*}
\end{table}'''
# ---- ASD
meth=['Fine-tuning','EWC','LwF','POD','Random','BBR','BBR + WS','Joint']
rows=[]
for m in meth:
    f=S[f'fwd|{m}']; rv=S[f'rev|{m}']
    fg=rv.get('forg')
    a=lambda x:f"{x[0]:.3f} $\\pm$ {x[1]:.3f}"
    fo=f"{fg['ASD']:.3f} & {fg['Non-ASD']:.3f}" if fg else '-- & --'
    rows.append(f"{m} & {a(f['ASD'])} & {a(f['Non-ASD'])} & {a(rv['ASD'])} & {a(rv['Non-ASD'])} & {fo} \\\\")
T['asd']=r'''\begin{table*}[!t]
\centering
\caption{CardiacNet test Dice stratified by atrial septal defect (ASD; 10 patients, 50 frames) and non-ASD (17 patients, 85 frames), mean $\pm$ SD over five seeds. Forward: CardiacNet is the second task (final model). Reverse: CardiacNet is the first task and is evaluated after learning CAMUS; forgetting is the drop from the Stage-1 model. EWC, LwF and POD use the tuned strengths of Table~\ref{tab:tuning}.}
\label{tab:asd}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{Forward (CardiacNet learned second)} & \multicolumn{4}{c}{Reverse (CardiacNet retained)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}
Method & ASD & Non-ASD & ASD & Non-ASD & Forgetting ASD & Forgetting non-ASD \\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule
\end{tabular*}
\end{table*}'''
json.dump(T,open('analysis/new_tables.json','w'))
for k,v in T.items(): print(v[:1800],'\n')
