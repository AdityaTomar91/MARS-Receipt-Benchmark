"""Paired validity, power and grouping perturbations under known population laws."""
import sys
from pathlib import Path
import numpy as np
from tests5 import bet,exact,hb,LOG,GOALS
from risk4 import log_e
from study3 import dump

def passes(a,e,q):
    m=len(a)
    seq=bet(a,e,q)
    with np.errstate(divide='ignore'):
        z=(q*a-e)/(1-q)
        old=np.logaddexp(np.log1p(z).cumsum(0),np.log1p(.8*z).cumsum(0))
    return {'adaptive':seq.max(axis=0)>=LOG,'terminal':seq[-1]>=LOG,'mixture_peak':old.max(0)>=np.log(40.),
            'mixture':log_e(a,e,q)>=LOG,'hb':hb(m,(e+q*(1-a)).sum(0),q),
            'one':exact(a.sum(0),e.sum(0),q),'page':exact(4*a.sum(0),4*e.sum(0),q),
            'crc':(e.sum(0)+1)/(m+1)<=q}

def experiment(q,seed,reps=10000):
    # Four perfectly correlated pages per independent seller, equally sized.
    ns=[50,100,125,150,200,250,300,350,375,400,425,450,475,500,600,750,1000]
    rng=np.random.default_rng(seed)
    results={}
    for scenario,p in [('safe',q/4),('unsafe',1.05*q)]:
        # Use the same simulated sellers at all sample sizes.
        sums={}
        for _ in range(reps//200):
            a=(rng.random((max(ns),200))<.6).astype(float)
            e=a*(rng.random(a.shape)<p)
            path=bet(a,e,q)
            b=np.cumsum(a,axis=0);d=np.cumsum(e,axis=0)
            with np.errstate(divide='ignore'):
                z=(q*a-e)/(1-q)
                u=np.cumsum(np.log1p(z),0);v=np.cumsum(np.log1p(.8*z),0)
            peak=np.maximum.accumulate(np.logaddexp(u,v),axis=0)
            def add(n,key,flag):
                s=sums.setdefault(n,{})
                s[key]=s.get(key,0)+int(flag.sum())
            for n in ns:
                k=n-1
                add(n,'adaptive',path[:n].max(0)>=LOG)
                add(n,'terminal',path[k]>=LOG)
                add(n,'one',exact(b[k],d[k],q))
                add(n,'page',exact(4*b[k],4*d[k],q))
                add(n,'hb',hb(n,d[k]+q*(n-b[k]),q))
                add(n,'mixture',np.logaddexp(u[k],v[k])>=np.log(40.))
                add(n,'mixture_peak',peak[k]>=np.log(40.))
                add(n,'crc',(1+d[k])/(n+1)<=q)
            for n in (100,400):
                for key,x,y in [('split',np.repeat(a[:n],4,0),np.repeat(e[:n],4,0)),
                    ('merge',a[:n].reshape(n//2,2,-1).mean(1),e[:n].reshape(n//2,2,-1).mean(1))]:
                    add(n,key,bet(x,y,q).max(0)>=LOG)
        results[scenario]={n:{k:v/reps for k,v in t.items()} for n,t in sums.items()}
    # Two distinct nonempty cutoffs in fixed order. Second population risk is 1.35 q.
    sums={}
    for _ in range(reps//200):
        n=400
        a=(rng.random((n,200))<.6).astype(float)
        e=(rng.random(a.shape)<np.where(a>0,q/4,3*q)).astype(float)
        first=passes(a,a*e,q); second=passes(np.ones_like(a),e,q)
        for k,z in first.items():
            s=sums.setdefault(k,np.zeros(3))
            both=z&second[k]
            s+=np.array([z.sum(),both.sum(),.6*z.sum()+.4*both.sum()])
    results['sequence']={k:dict(zip(['any','unsafe','mean_coverage'],(s/reps).tolist())) for k,s in sums.items()}
    return results

if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    allq={}
    for i,q in enumerate(GOALS):
        allq[str(q)]=experiment(q,51234+i)
        print(q,flush=True)
    dump(out/'power.json',dict(reps=10000,targets=allq))
