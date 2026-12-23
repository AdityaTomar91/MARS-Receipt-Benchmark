"""Exploratory text and currency cue sensitivity using the v3 private cache."""
import json,sys
from pathlib import Path
import numpy as np
from study3 import dataset,inner,objective,GRID
from areas3 import one,seller_draws,summarize
def run(root,dest):
    d=dataset(root,'paddle')
    with np.load(root/'paddle-v3.npz') as cache:ref=cache['choice']
    # Disable all six text/currency cue features. Keep candidate generation, confidence and geometry.
    d.X[:,6:12]=0.
    w=np.ones(d.n,int)
    stripped=[]
    for j,part in enumerate(d.folds):
        a=np.zeros((d.n,2))
        for f in range(5):
            ts=part==f
            train=~ts
            losses=np.zeros(2)
            for tr,val in inner(d,train,31200+10*j+f):
                for k,(pen,_,_) in enumerate(GRID):
                    p,q=d.fit(w*tr,tree=False,penalty=pen)
                    losses[k]+=objective(d.take(p),val.astype(int))
            p,q=d.fit(w*train,tree=False,penalty=GRID[losses.argmin()][0])
            a[ts]=d.take(p)[ts]
        stripped.append(a)
    arr=np.array([[one(d.gold,aa,wt) for aa in (ref,stripped)] for wt in seller_draws(d,2000)])
    r={'label':'Post hoc. Same candidate parser and OCR, six cue features removed at training and testing.','n':d.n,'sellers':int(d.ng),'draws':2000}
    for k,v in zip(('original','without_six_cues','difference'),[arr[:,0],arr[:,1],arr[:,1]-arr[:,0]]):
        r[k]=summarize(v[0],v[1:])
        print(k,r[k]['half_risk'],r[k]['aurc_risk'])
    dest.write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
