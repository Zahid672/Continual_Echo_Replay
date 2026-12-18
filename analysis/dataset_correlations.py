import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
_s = importlib.util.spec_from_file_location('c', os.path.join(ROOT, 'continual_cardiac_seg.py'))
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RUNS = 'cl_runs/'
import json, numpy as np, collections
o={}
for ds in ['camus','cardiacnet','echonet']:
    d=C.load_split('cl_cache',ds,'train'); m=d['masks']; sb=C.boundary_density(m)
    o[ds]=dict(r_fg=float(np.corrcoef(sb,(m>0).mean(axis=(1,2)))[0,1]))
    if ds=='camus':
        meta=d['meta']; o[ds]['pool']=dict(ED=sum(x['phase']=='ED' for x in meta),c2=sum(x['view']=='2CH' for x in meta),q=dict(collections.Counter(x['quality'] for x in meta)))
    for sp in ['val','test']:
        mm=C.load_split('cl_cache',ds,sp)['masks']; o[ds][sp]=len(mm)
print(o); json.dump(o,open('analysis/more_stats.json','w'))
