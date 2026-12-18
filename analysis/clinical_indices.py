import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
_s = importlib.util.spec_from_file_location('c', os.path.join(ROOT, 'continual_cardiac_seg.py'))
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RUNS = 'cl_runs/'
import json, numpy as np, torch, cv2, itertools
torch.set_num_threads(2)
R=RUNS+'camus-cardiacnet/'
d=C.load_split('cl_cache','camus','test'); meta=d['meta']
def lv_stats(mask):
    lv=(mask==1).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(lv)
    if n<=1: return 0.0,0.0
    k=1+np.argmax(st[1:,cv2.CC_STAT_AREA]); lv=(lab==k).astype(np.uint8)
    A=float(lv.sum()); cs,_=cv2.findContours(lv,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    p=cs[0][:,0,:].astype(float)
    if len(p)>400: p=p[::max(1,len(p)//400)]
    D=np.sqrt(((p[:,None]-p[None])**2).sum(-1)); return A,float(D.max())
def indices(masks):
    st=[lv_stats(m) for m in masks]
    out={}
    for i,m in enumerate(meta): out[(m['pid'],m['view'],m['phase'])]=st[i]
    res={}
    for (pid,view,ph),(A,L) in out.items():
        if ph!='ED': continue
        A2,L2=out.get((pid,view,'ES'),(None,None))
        if A2 is None or A==0 or L==0: continue
        V1=0.85*A*A/L; V2=0.85*A2*A2/L2 if L2>0 else 0
        res[(pid,view)]=dict(FAC=100*(A-A2)/A, EF=100*(V1-V2)/V1, A_ED=A, A_ES=A2)
    return res
gt=indices(d['masks'].astype(np.int16))
ann=torch.zeros(1,C.NUM_CLASSES,dtype=torch.bool); ann[0,:]=True
out={}
for m in ['finetune','replay_random','bbr','bbr_ws','joint']:
    for sd in range(5):
        st=torch.load(R+f'{m}/seed_{sd}/final_model.pt',map_location='cpu'); net=C.build_model(32,any(k.startswith('boundary_head') for k in st)); net.load_state_dict(st); net.eval()
        preds=[]
        with torch.no_grad():
            for i in range(0,len(meta),25):
                x=torch.from_numpy(d['images'][i:i+25]).float().div(255)[:,None]
                preds.append(C.marginal_probs(net(x)['seg'],ann.expand(len(x),-1)).argmax(1).numpy())
        pr=indices(np.concatenate(preds))
        keys=sorted(set(gt)&set(pr))
        e_ef=[pr[k]['EF']-gt[k]['EF'] for k in keys]; e_fac=[pr[k]['FAC']-gt[k]['FAC'] for k in keys]
        e_a=[100*(pr[k]['A_ED']-gt[k]['A_ED'])/gt[k]['A_ED'] for k in keys]
        r=np.corrcoef([pr[k]['EF'] for k in keys],[gt[k]['EF'] for k in keys])[0,1]
        out.setdefault(m,[]).append(dict(per={f'{k[0]}|{k[1]}':[pr[k]['EF'],pr[k]['FAC'],pr[k]['A_ED']] for k in keys},n=len(keys),missing=len(gt)-len(keys),mae_ef=float(np.mean(np.abs(e_ef))),bias_ef=float(np.mean(e_ef)),mae_fac=float(np.mean(np.abs(e_fac))),mae_area=float(np.mean(np.abs(e_a))),r_ef=float(r)))
        print(m,sd,{k:v for k,v in out[m][-1].items() if k!='per'},flush=True)
json.dump(dict(gt={f'{k[0]}|{k[1]}':[v['EF'],v['FAC'],v['A_ED']] for k,v in gt.items()},out=out,n_gt=len(gt),gt_ef_mean=float(np.mean([v['EF'] for v in gt.values()]))),open('analysis/clinical.json','w'),indent=1)
