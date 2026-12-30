"""Post-plan information diagnostics. Empirical populations are treated as specified finite laws."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import xlogy,logsumexp
from design7 import load,PRIMARY,LOG,prefix
from inputs3 import private
from study3 import dump
from allocations7 import summarize

def kl(p,q):
    p=np.asarray(p)
    return xlogy(p,p/q)+xlogy(1-p,(1-p)/(1-q))
def optimize(x):
    # Solve E[X/(1+bX)]=0. Handle nonpositive drift and boundary optimum.
    x=np.asarray(x,dtype=float)
    if x.ndim==1:x=x[:,None]
    low=np.zeros(x.shape[1]);high=np.ones_like(low)
    for _ in range(48):
        b=(low+high)/2
        rising=(x/(1+b*x)).sum(0)>0
        low=np.where(rising,b,low);high=np.where(rising,high,b)
    b=np.where((low>1-1e-12)&(x.min(0)>-1),1.,low)
    return np.where(x.mean(0)<=0,0.,b)
def information(a,e,q):
    a,e=np.asarray(a),np.asarray(e)
    x=np.maximum(-1.,(q*a-e)/(1-q))
    b=optimize(x);factor=1+b*x
    full=np.log(factor).mean(0)
    C=a.mean(0);J=e.mean(0)
    R=np.divide(J,C,out=np.ones_like(J),where=C>0)
    one=C*kl(np.minimum(q,R),q)
    if np.any(full<one-1e-10):raise ValueError('Information inequality failed')
    # Verify normalization and the mean constraint for the least favorable law.
    mass=1/factor
    left=1-mass.mean(0)
    if np.any(left< -1e-8) or np.any((x*mass).mean(0)-left>1e-8):
        raise ValueError('Projection failed')
    return full,one,b
def pilot_bet(d,q,sl):
    # Exploration after the fresh comparison. One half-event at each extreme.
    x=np.maximum(-1.,(q*d.a[d.pilot,sl]-d.e[d.pilot,sl])/(1-q))
    return optimize(np.vstack([x,x,np.full(x.shape[1],-1.),np.full(x.shape[1],q/(1-q))]))
def sample_limit(g):
    return int(np.ceil(float(kl(.8,.05))/g-1e-10)) if g>1e-12 else None

def sufficient(a,e,q,k):
    # Lower tail of a product at b=.8 via a finite grid of Chernoff exponents.
    # One uniform draw after a group has three possible factors.
    if k is None:return dict(all_records=None,one_draw=None)
    a=a[:,:k+1];e=e[:,:k+1]
    C=a.mean(0);J=e.mean(0)
    f=np.log1p(.8*(q*a-e)/(1-q))
    s=np.geomspace(.0001,64.,181)
    U=np.log1p(.8*q/(1-q));L=np.log(.2)
    all_records=np.stack([logsumexp(-t*f,axis=0)-np.log(len(a)) for t in s])
    one_draw=np.stack([np.log(1-C+(C-J)*np.exp(-t*U)+J*np.exp(-t*L)) for t in s])
    if np.any(all_records>one_draw+1e-8):raise ValueError('Moment comparison')
    def required(z):
        if np.any(z.min(0)>=0):return None
        def passes(n):
            log_upper=(np.log(40)*s[:,None]+n*z).min(0)
            return logsumexp(log_upper)<=np.log(.15)
        hi=1
        while hi<=10**7 and not passes(hi):hi*=2
        if hi>10**7 and not passes(10**7):return None
        hi=min(hi,10**7);lo=0
        while hi>lo+1:
            mid=(hi+lo)//2
            if passes(mid):hi=mid
            else:lo=mid
        return hi
    return dict(all_records=required(all_records),one_draw=required(one_draw))

def diagnose(d,q):
    sl=d.path(q)
    a=d.a[d.pool,sl];e=d.e[d.pool,sl]
    full,one,b=information(a,e,q)
    C=a.mean(0);J=e.mean(0)
    R=np.divide(J,C,out=np.ones_like(J),where=C>0)
    ids=np.flatnonzero(C>=.35-1e-12)
    k=int(ids[0]) if len(ids) else None
    profile=[]
    for i in range(len(C)):
        profile.append(dict(rank=i,coverage=float(C[i]),risk=float(R[i]) if C[i] else None,
                   information_all=float(full[i]),information_one=float(one[i]),
                   necessary_all=sample_limit(full[i]),necessary_one=sample_limit(one[i])))
    result=dict(reference=profile,first35=k,sufficient=sufficient(a,e,q,k))
    return result

def exploratory(d,q,reps=1000):
    sl=d.path(q)
    b=pilot_bet(d,q,sl)
    x=np.maximum(-1.,(q*d.a[:,sl]-d.e[:,sl])/(1-q))
    log=np.log1p(b*x)
    rng=np.random.default_rng(71003);obs=[]
    for _ in range(reps):
        p=rng.permutation(d.pool);c,t=p[:len(d.c)],p[len(d.c):]
        k=int(prefix(log[c].cumsum(0).max(0)>=LOG))
        obs.append([k>=0,d.a[t,k+sl.start].mean() if k>=0 else 0.,d.e[t,k+sl.start].mean() if k>=0 else 0.])
    return summarize(np.asarray(obs,float),q)
def run(root,out,name):
    d=load(root,name);q=PRIMARY[name]
    info=diagnose(d,q)
    info['post_plan_pilot_stake']=exploratory(d,q)
    dump(out/(name+'-information.json'),info)
    print(name,info['sufficient'],flush=True)
if __name__=='__main__':
    for name in sys.argv[3:]:run(private(Path(sys.argv[1])),Path(sys.argv[2]),name)
