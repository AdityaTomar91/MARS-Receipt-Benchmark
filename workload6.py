"""Supplementary ceiling diagnostics. Inputs remain private. Reports only weighted means."""
import sys
from pathlib import Path
import numpy as np
from study3 import dump

def ceilings(groups,feasible,correct,available,q=.1):
    ix=np.unique(groups,return_inverse=True)[1].ravel()
    w=1./np.bincount(ix)[ix]/(ix.max()+1)
    f,h,g=[min(1.,float(w@v)) for v in [feasible,correct,available]]
    if not h<=g+1e-10 or not g<=f+1e-10:raise ValueError('Inconsistent availability')
    return dict(feasible=f,correct=h,recall=g,candidate_cap=min(1.,g/(1-q)),
                fixed_cap=min(f,h/(1-q)),candidate_feasible_cap=min(f,g/(1-q)))
def run(root,out):
    obj={}
    for name,seed in [('portugal',41207),('japan',50173),('writers',61004)]:
        with np.load(root/('writer6.npz' if name=='writers' else name+'6.npz')) as z:
            groups=z['g']
            if name=='writers':
                score=z['score'];correct=z['error']==0;gold=np.ones(len(score))
            else:
                score=z['prediction'][:,0];correct=z['prediction'][:,1]==0;gold=z['gold']
        keys=np.unique(groups)
        m=(4*len(keys)//5 if name=='portugal' else 65*len(keys)//100)
        check=np.isin(groups,np.random.default_rng(seed).permutation(keys)[m:])
        obj[name]={}
        for k,ix in [('check',check),('all',np.ones(len(groups),bool))]:
            stats=ceilings(groups[ix],np.isfinite(score[ix]),correct[ix],gold[ix])
            eligible=ix&(score>=.9)
            stats.update(first_groups=len(np.unique(groups[eligible])),first_items=int(eligible.sum()),
                         first_wrong=int(sum(~correct[eligible])))
            obj[name][k]=stats
    dump(out/'workload.json',obj)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
