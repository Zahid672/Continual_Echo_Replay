import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
# _s = importlib.util.spec_from_file_location('c', os.path.join(ROOT, 'continual_cardiac_seg.py'))
# C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RUNS = 'cl_runs/'
import csv, collections, numpy as np
R=RUNS
F={'forward':(['camus','cardiacnet'],{'Fine-tuning':'camus-cardiacnet/finetune','EWC (1e7)':'camus-cardiacnet_tune_ewc1e7/ewc','LwF (3)':'camus-cardiacnet_tune_lwf3/lwf','POD (3)':'camus-cardiacnet_tune_pod3/pod','Random replay':'camus-cardiacnet/replay_random','BBR':'camus-cardiacnet/bbr','BBR + WS':'camus-cardiacnet/bbr_ws','Joint':'camus-cardiacnet/joint'}),
   'reverse':(['cardiacnet','camus'],{'Fine-tuning':'cardiacnet-camus/finetune','EWC (1e6)':'cardiacnet-camus_tune_ewc1e6/ewc','LwF (1)':'cardiacnet-camus/lwf','POD (3)':'cardiacnet-camus_tune_pod3/pod','Random replay':'cardiacnet-camus/replay_random','BBR':'cardiacnet-camus/bbr','BBR + WS':'cardiacnet-camus/bbr_ws','Joint':'cardiacnet-camus/joint'})}
out=[]
for o,(tasks,ms) in F.items():
    for name,p in ms.items():
        for sd in range(5):
            rows=list(csv.DictReader(open(R+p+f'/seed_{sd}/per_frame.csv')))
            def task_metric(after,ev,key='dice'):
                fr=collections.defaultdict(list)
                for r in rows:
                    if r['after_task']==after and r['eval_task']==ev and r[key] not in ('','nan'): fr[r['index']].append(float(r[key]))
                return np.mean([np.mean(v) for v in fr.values()]) if fr else float('nan')
            fin=tasks[1] if name!='Joint' else 'joint'
            d1s=task_metric(tasks[0],tasks[0]) if name!='Joint' else float('nan')
            d1=task_metric(fin,tasks[0]); d2=task_metric(fin,tasks[1]); h1=task_metric(fin,tasks[0],'hd95'); n1=task_metric(fin,tasks[0],'nsd')
            out.append(dict(order=o,method=name,seed=sd,first_task=tasks[0],first_after_stage1=d1s,first_final=d1,second_final=d2,forgetting=d1s-d1,ACC=(d1+d2)/2,first_final_hd95=h1,first_final_nsd=n1))
with open('analysis/Supplementary_per_seed_results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader()
    for r in out: w.writerow({k:(f'{v:.4f}' if isinstance(v,float) else v) for k,v in r.items()})
import pandas as pd
df=pd.read_csv('analysis/Supplementary_per_seed_results.csv'); print(df.groupby(['order','method'])[['first_final','second_final','forgetting','ACC']].mean().round(3))
