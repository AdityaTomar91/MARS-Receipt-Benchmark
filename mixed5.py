"""Four equal-size pages per seller with a mixture of shared and independent errors."""
import numpy as np
import sys
from pathlib import Path
from power5 import passes
from tests5 import exact
from study3 import dump

def run(rate,shared,seed,reps=10000):
    rng=np.random.default_rng(seed)
    count={}
    for k in range(reps//200):
        shape=(400,200)
        active=rng.random(shape)<.6
        first=rng.random(shape)<rate
        rest=rng.binomial(3,rate,size=shape)
        fail=active*np.where(rng.random(shape)<shared,4*first,first+rest)
        a=active.astype(float)
        e=fail/4
        decisions=passes(a,e,.05)
        # The first page is exchangeable with each of the other three.
        decisions['one']=exact(a.sum(0),(active&first).sum(0),.05)
        for key,flag in decisions.items():count[key]=count.get(key,0)+int(flag.sum())
    return {k:v/reps for k,v in count.items()}
if __name__=='__main__':
    d={}
    for j,c in enumerate([0.,.5,1.]):
        d[str(c)]={k:run(r,c,58301+10*j+i) for i,(k,r) in enumerate([('safe',.0125),('unsafe',.0525)])}
    dump(Path(sys.argv[1])/'correlation.json',dict(reps=10000,groups=400,targets=d))
