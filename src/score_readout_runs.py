"""Readout and interior-flux scores for run folders holding preds.npz (three-seed reruns). Usage: python src/score_readout_runs.py <runs_dir> [...]"""
import sys, os, json, glob, numpy as np
R=os.path.expanduser('~/Desktop/sem8/ae646-extended'); sys.path.insert(0,R+'/src'); import drop
z=np.load(R+'/data/drop/test.npz'); K,G=z['kappa128'].astype(np.float64),z['u128'].astype(np.float64)
out=R+'/results/drop/readout_seeds.json'; res=json.load(open(out)) if os.path.exists(out) else {}
for d in sorted(sum((glob.glob(a+'/d_*') for a in sys.argv[1:]),[])):
    n=os.path.basename(d)
    if n in res or not os.path.exists(d+'/preds.npz') or 'deeponet' in n or 'mix' in n: continue
    r=drop.score_set(np.load(d+'/preds.npz')['pred'].astype(np.float64)[None],K,G)
    res[n]={k:v for k,v in r.items() if not isinstance(v,list)}; json.dump(res,open(out,'w'),indent=1); print(n,flush=True)
