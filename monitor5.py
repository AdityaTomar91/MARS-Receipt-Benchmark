"""Separate post-selection harm alarm. Feed only new, independently sampled groups."""
import numpy as np
from pathlib import Path
import sys
from study3 import dump
def monitor(a,e,q):
    # Test E[e-q*a | past] <= 0. Unlike a certificate, crossing indicates evidence of harm.
    a,e=np.asarray(a,float),np.asarray(e,float)
    if a.shape!=e.shape or not 0<q<1 or not np.all((a>=e)&(e>=0)&(a<=1)):raise ValueError('inputs')
    return np.cumsum(np.log1p(.1*(e/q-a)),axis=0)
def simulate(p,seed,q=.1,reps=10000):
    rng=np.random.default_rng(seed)
    times=[]
    for j in range(reps//200):
        a=(rng.random((500,200))<.6).astype(float)
        e=a*(rng.random(a.shape)<p)
        x=monitor(a,e,q)>=np.log(20.)
        times.extend(np.where(x.any(0),x.argmax(0)+1,501).tolist())
    return {m:sum(x<=m for x in times)/len(times) for m in [100,250,500]}
if __name__=='__main__':
    dump(Path(sys.argv[1])/'alarm.json',dict(reps=10000,boundary=simulate(.1,50800),harm=simulate(.2,50801)))
