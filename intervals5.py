"""Paired rerun of v4 simulation and a separate seeded replication."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t
from simulation4 import area,target
from study3 import dump

def hull(point,se,draws,n):
    """Exploratory outer envelope of two multiplicity-adjusted intervals."""
    low,high=np.quantile(draws,[.025/12,1-.025/12],axis=0)
    half=t.ppf(1-.025/12,n-1)*se
    return np.maximum(0,np.minimum(low,point-half)),np.minimum(1,np.maximum(high,point+half))

def run(out,seed,reps,n=125,B=1000):
    rng=np.random.default_rng(seed)
    truth=target()
    methods=['percentile','jackknife','adjusted','envelope']
    totals=np.zeros((len(methods),3,4))
    width=np.zeros_like(totals)
    joint=np.zeros(len(methods))
    leave=1-np.eye(n,dtype=int)
    w0=np.ones((1,n),int)
    for j in range(reps):
        u=np.sort(rng.random(n)); r=rng.random(n)
        miss=np.where(u<.5,.1,.5)
        wrong=np.where(u<.5,.06,.2)
        m=np.where(r<miss,1,np.where(r<miss+wrong,2,0))
        w=rng.multinomial(n,np.ones(n)/n,size=B)
        draws=area(m,w,n)
        lo,hi=np.quantile(draws,[.025,.975],axis=0)
        point=area(m,w0,n)[0]
        vals=area(m,leave,n-1)
        se=vals.std(axis=0)*np.sqrt(n-1)
        limits=[(lo,hi)]
        for divisor in [1,12]:
            half=t.ppf(1-.025/divisor,n-1)*se
            limits.append((np.maximum(0,point-half),np.minimum(1,point+half)))
        limits.append(hull(point,se,draws,n))
        for i,(a,b) in enumerate(limits):
            covered=(a<=truth)&(truth<=b)
            totals[i]+=covered
            joint[i]+=np.all(covered)
            width[i]+=(b-a)
        if j%100==0:print(seed,j,flush=True)
    return dict(seed=seed,reps=reps,n=n,bootstrap=B,results={k:dict(coverage=(totals[i]/reps).tolist(),
        mean_width=(width[i]/reps).tolist(),joint=joint[i]/reps) for i,k in enumerate(methods)})
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    dump(out/'intervals.json',dict(rows=['AURC','AUGRC','80% risk'],columns=['total','floor','selection','choice'],
        original=run(out,82170,500),replication=run(out,55123,1000),fresh=run(out,875119,2000)))
