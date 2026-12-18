import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
# _s = importlib.util.spec_from_file_location('c', os.path.join(ROOT, 'continual_cardiac_seg.py'))
# C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RUNS = 'cl_runs/'
import csv, numpy as np, json, collections
R=RUNS
F={'fwd':{'Fine-tuning':'camus-cardiacnet/finetune','EWC':'camus-cardiacnet_tune_ewc1e7/ewc','LwF':'camus-cardiacnet_tune_lwf3/lwf','POD':'camus-cardiacnet_tune_pod3/pod','Random':'camus-cardiacnet/replay_random','BBR':'camus-cardiacnet/bbr','BBR + WS':'camus-cardiacnet/bbr_ws','Joint':'camus-cardiacnet/joint'},
   'rev':{'Fine-tuning':'cardiacnet-camus/finetune','EWC':'cardiacnet-camus_tune_ewc1e6/ewc','LwF':'cardiacnet-camus/lwf','POD':'cardiacnet-camus_tune_pod3/pod','Random':'cardiacnet-camus/replay_random','BBR':'cardiacnet-camus/bbr','BBR + WS':'cardiacnet-camus/bbr_ws','Joint':'cardiacnet-camus/joint'}}
final={'fwd':'cardiacnet','rev':'camus'}
res={}
for o,ms in F.items():
    for name,p in ms.items():
        per=collections.defaultdict(list); pl=collections.defaultdict(list); first=collections.defaultdict(list)
        for sd in range(5):
            rows=[r for r in csv.DictReader(open(R+p+f'/seed_{sd}/per_frame.csv')) if r['eval_task']=='cardiacnet']
            for stage_after,store in ((final[o] if name!='Joint' else 'joint',per),('cardiacnet',first)):
                fr=collections.defaultdict(list); fq={}
                for r in rows:
                    if r['after_task']!=stage_after: continue
                    fr[(r['index'])].append(float(r['dice'])); fq[r['index']]=r['quality']
                for g in ('ASD','Non-ASD'):
                    v=[np.mean(fr[i]) for i in fr if fq[i]==g]
                    if v: store[g].append(np.mean(v))
        res[(o,name)]={g:(np.mean(per[g]),np.std(per[g]),len(per[g])) for g in per}
        if o=='rev' and name!='Joint': res[(o,name)]['forg']={g:np.mean(first[g])-np.mean(per[g]) for g in per}
for k,v in res.items(): print(k,{g:(round(a[0],3),round(a[1],3)) if isinstance(a,tuple) else {gg:round(x,3) for gg,x in a.items()} for g,a in v.items()})
json.dump({f'{k[0]}|{k[1]}':{g:(list(a) if isinstance(a,tuple) else a) for g,a in v.items()} for k,v in res.items()},open('analysis/asd.json','w'),indent=1)
# number of test frames/patients per group
rows=[r for r in csv.DictReader(open(R+'cardiacnet-camus/bbr/seed_0/per_frame.csv')) if r['eval_task']=='cardiacnet' and r['after_task']=='camus' and r['structure']=='LV']
print(collections.Counter(r['quality'] for r in rows), {g:len(set(r['pid'] for r in rows if r['quality']==g)) for g in ('ASD','Non-ASD')})
