"""Exploratory size-weighting analysis. No additional classifier or outcome selection."""
from pathlib import Path
import sys
import numpy as np
from design7 import load,PRIMARY,prefix,tails
from inputs3 import private
from study3 import dump
from power7 import SIZES,summarize

def risks(a,e):
    c=a.mean(0);j=e.mean(0)
    return c,np.divide(j,c,out=np.full_like(j,np.nan),where=c>0)
def gaps(g,v):
    # Open intervals where the limiting volume-weighted sequence selects
    # a cutoff whose uniform-group selective risk exceeds the budget.
    out=[];mx=0.
    for i,r in enumerate(v):
        mx=max(mx,r)
        next_r=v[i+1] if i+1<len(v) else 1.
        high=min(g[i],next_r)
        if high>mx+1e-12:
            out.append(dict(rank=i,lower=float(mx),upper=float(high)))
    return out
def iid_counts(rng,c,j,n,reps):
    p=np.r_[np.diff(np.r_[0,c-j]),np.diff(np.r_[0,j]),1-c[-1]]
    if min(p)<-1e-10:raise ValueError('Acceptance must be nested')
    p=np.maximum(p,0);p/=p.sum()
    z=rng.multinomial(n,p,size=reps)
    m=len(c)
    good=z[:,:m].cumsum(1);bad=z[:,m:2*m].cumsum(1)
    return good+bad,bad
def interval(d,k):
    a,e,A,E=[v[d.pool,k] for v in [d.a,d.e,d.A,d.E]]
    rng=np.random.default_rng(71151);draws=[]
    for _ in range(20):
        i=rng.integers(len(a),size=(100,len(a)))
        den=a[i].sum(1);m=A[i].sum(1)
        keep=den>0
        g=e[i].sum(1)[keep]/den[keep];v=E[i].sum(1)[keep]/m[keep]
        draws.extend(np.c_[g,v,g-v].tolist())
    return dict(defined=len(draws),conditional_percentiles=np.quantile(draws,[.025,.975],axis=0).T.tolist() if draws else None)
def analyse(d,q,reps=2000):
    sl=d.path(q);g=d.pool
    a,e,A,E=[z[g,sl] for z in (d.a,d.e,d.A,d.E)]
    n=d.n[g]
    c,r=risks(a,e);vc,v=risks(A/n.mean(),E/n.mean())
    assert np.all(np.isfinite(r)) and np.all(np.isfinite(v))
    signed=((n-n.mean())[:,None]*(e-a*r)).mean(0)/A.mean(0)
    assert np.allclose(signed,v-r)
    k=int(prefix(v<q))
    result=dict(q=q,limit_rank=k,mean_size=float(n.mean()),open_intervals=gaps(r,v),
        profile=[dict(rank=i,group_c=float(cc),volume_c=float(cv),group_r=float(gg),volume_r=float(vv),
                 signed_covariance_term=float(t)) for i,(cc,cv,gg,vv,t) in enumerate(zip(c,vc,r,v,signed))],
        knife_edge=bool(np.any(np.isclose(v,q,rtol=0,atol=1e-12))))
    if k>=0:
        result['diagnostic']=interval(d,k+sl.start)
    # Independent categorical draws, matching expected number of pages under whole-group resampling.
    rng=np.random.default_rng(71152)
    controls={}
    for mode,C,R in [('volume',vc,v),('balanced',c,r)]:
        series={}
        for m in SIZES:
            sample_size=round(m*n.mean())
            accepted,bad=iid_counts(rng,C,C*R,sample_size,reps)
            rank=prefix(tails(accepted,bad,q))
            cov=np.r_[c,0][rank];joint=np.r_[c*r,0][rank]
            z=summarize(cov,joint,q)
            z.update(items=sample_size,unsafe_own=int(sum(np.r_[R,0.][rank]>q+1e-12)),
                     above_by_one_point=int(sum(np.r_[r,0.][rank]>q+.01+1e-12)))
            series[str(m)]=z
        controls[mode]=series
    result['iid']=controls
    return result
def run(root,out,name):
    obj=analyse(load(root,name),PRIMARY[name])
    dump(out/(name+'-weighting.json'),obj)
    print(name,obj['limit_rank'],obj['iid']['volume']['1600']['unsafe'],flush=True)
if __name__=='__main__':
    for name in sys.argv[3:]:run(private(Path(sys.argv[1])),Path(sys.argv[2]),name)
