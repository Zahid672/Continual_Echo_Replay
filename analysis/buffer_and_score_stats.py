import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
_s = importlib.util.spec_from_file_location('c', os.path.join(ROOT, 'continual_cardiac_seg.py'))
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RUNS = 'cl_runs/'
import json, glob, csv, numpy as np, collections, os
R=RUNS
OUT={}
# ---- 1. buffer composition (forward, K=800)
def comp(f):
    b=json.load(open(f))['buffer'][0]; c=b['composition']['camus']; return b,c
rows={}
for m in ['replay_random','replay_random_ws','replay_herding','replay_kcenter','replay_loss','replay_class','replay_boundary_bottom','bbr','bbr_ws']:
    L=[]
    for sd in range(5):
        b,c=comp(R+f'camus-cardiacnet/{m}/seed_{sd}/results.json')
        L.append(dict(pat=c['unique_patients'],maxpp=c['max_per_patient'],ED=c['phases'].get('ED',0),c2=c['views'].get('2CH',0),good=c['quality'].get('Good',0),med=c['quality'].get('Medium',0),poor=c['quality'].get('Poor',0),sb=b['selection']['S_b']['selected_mean']))
    rows[m]={k:(float(np.mean([x[k] for x in L])),float(np.std([x[k] for x in L]))) for k in L[0]}
OUT['buffer']=rows
OUT['buffer_pool_sb_mean']=b['selection']['S_b']['mean']
mem={}
for K in [25,50,100,200,400,1600]:
    rr=[comp(R+f'camus-cardiacnet_mem{K}/replay_random/seed_{sd}/results.json')[1] for sd in (range(5) if K!=1600 else [0])]
    bb=comp(R+f'camus-cardiacnet_mem{K}/bbr/seed_0/results.json')[1]
    mem[K]=dict(frac=rr[0]['pool_fraction'],rand_pat=float(np.mean([c['unique_patients'] for c in rr])),bbr_pat=bb['unique_patients'],rand_ED=float(np.mean([c['phases'].get('ED',0) for c in rr])),bbr_ED=bb['phases'].get('ED',0),bbr_2ch=bb['views'].get('2CH',0),rand_2ch=float(np.mean([c['views'].get('2CH',0) for c in rr])), bbr_poor=bb['quality'].get('Poor',0), rand_poor=float(np.mean([c['quality'].get('Poor',0) for c in rr])))
mem[800]=dict(frac=0.5,rand_pat=rows['replay_random']['pat'][0],bbr_pat=rows['bbr']['pat'][0])
OUT['mem']=mem
# three-task buffers
for o in ['camus-cardiacnet-echonet','echonet-cardiacnet-camus']:
    for m in ['replay_random','bbr']:
        bl=json.load(open(R+f'{o}/{m}/seed_0/results.json'))['buffer']
        OUT.setdefault('three',{})[f'{o}/{m}']=[{k:{kk:vv for kk,vv in v.items() if kk in('n','unique_patients','pool_fraction')} for k,v in x['composition'].items()} for x in bl]
# ---- 2. score distributions per dataset
sc={}
for ds in ['camus','cardiacnet','echonet']:
    d=C.load_split('cl_cache',ds,'train'); m=d['masks']
    sb=C.boundary_density(m); scp=C.class_score(m,ds,'presence'); scx=C.class_score(m,ds,'pixel')
    cls=C.ANNOTATED[ds]; n_c={int(c):int((m==c).any(axis=(1,2)).sum()) for c in cls}
    q=lambda a:[float(np.min(a)),float(np.percentile(a,25)),float(np.median(a)),float(np.percentile(a,75)),float(np.max(a))]
    sc[ds]=dict(N=len(m),n_c=n_c,w_c={c:1/(v+1) for c,v in n_c.items()},Sb=q(sb),Sb_mean=float(sb.mean()),Sc_presence_unique=int(len(np.unique(np.round(scp,12)))),Sc_pix=q(scx),
                corr_sb_scpix=float(np.corrcoef(sb,scx)[0,1]))
    # dataset structural statistics on all splits
    st={}
    for sp in ['train','val','test']:
        dd=C.load_split('cl_cache',ds,sp); mm=dd['masks']
        if len(mm)==0: continue
        st[sp]=len(mm)
    frac={C.CLASS_NAMES[c] if hasattr(C,'CLASS_NAMES') else c: float((m==c).mean(axis=(1,2)).mean()) for c in cls}
    # GT plausibility & components (train)
    ncc=[];holes=[]
    import cv2
    for mk in m:
        for c in cls:
            b=(mk==c).astype(np.uint8)
            if b.sum()==0: continue
            n,_=cv2.connectedComponents(b); ncc.append(n-1)
    sc[ds].update(area_frac=frac,multi_cc_rate=float(np.mean(np.array(ncc)>1)),splits=st)
    if ds=='camus':
        qual=np.array([x['quality'] for x in d['meta']]); sc[ds]['sb_by_quality']={k:float(sb[qual==k].mean()) for k in np.unique(qual)}
        ph=np.array([x['phase'] for x in d['meta']]); vw=np.array([x['view'] for x in d['meta']])
        sc[ds]['sb_by_phase']={k:float(sb[ph==k].mean()) for k in np.unique(ph)}; sc[ds]['sb_by_view']={k:float(sb[vw==k].mean()) for k in np.unique(vw)}
        P=0.6*C.minmax01(sb); o=np.argsort(-P,kind='stable'); top=o[:800]
        sc[ds]['top800']=dict(ED=int((ph[top]=='ED').sum()),c2=int((vw[top]=='2CH').sum()))
        lvA=(m==1).mean(axis=(1,2)); sc[ds]['corr_sb_lvarea']=float(np.corrcoef(sb,lvA)[0,1])
    if ds=='cardiacnet':
        qual=np.array([x['quality'] for x in d['meta']]); sc[ds]['sb_by_group']={k:float(sb[qual==k].mean()) for k in np.unique(qual)}
OUT['scores']=sc
json.dump(OUT,open('analysis/analyses.json','w'),indent=1,default=str)
print(json.dumps(OUT,indent=1,default=str)[:6000])
