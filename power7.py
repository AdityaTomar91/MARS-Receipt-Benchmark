"""Paired simulations on finite laws of intact groups. Targets and estimands in PLAN-v7.md."""
import sys,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import betaincinv
from design7 import PRIMARY,load,LOG,LOG40,prefix,factors,tails
from study3 import dump
from inputs3 import private
SIZES=(50,100,200,400,800,1600)
B=2000

def bounds(x,n):
    lo=float(betaincinv(x,n-x+1,.025)) if x else 0.
    hi=float(betaincinv(x+1,n-x,.975)) if x<n else 1.
    return [lo,hi]
def upper(x,n):
    return float(betaincinv(x+1,n-x,.95)) if x<n else 1.
def attained(c,j,q):
    unsafe=j>q*c+1e-12
    ok=(c>=.35-1e-12)&~unsafe
    return unsafe,ok
def summarize(c,j,q):
    unsafe,ok=attained(c,j,q)
    x=int(unsafe.sum());k=int(ok.sum());m=len(c)
    return dict(trials=m,issued_nonempty=int(sum(c>0)),mean_coverage=float(c.mean()),
                mean_valid_coverage=float((c*(~unsafe)).mean()),unsafe=x,unsafe_upper=upper(x,m),
                safe35=k,safe35_interval=bounds(k,m),meets=bool(k/m>=.8 and upper(x,m)<=.05))
def diff(x):
    return [float(x.mean()),float(x.std(ddof=1)/np.sqrt(len(x)))]
def grouped_pair(a,e,q):
    return factors(a,e,q)
def paths(u,v,ends):
    # shape is independent trials, ordered arrivals, cutoffs.
    u=np.cumsum(u,axis=1);v=np.cumsum(v,axis=1)
    # A crossing of either component on its own suffices if its capital reaches 40.
    # Otherwise use the sum to decide. Nonpositive exponents avoid overflow.
    both=np.logaddexp(u,v)
    seen=np.maximum.accumulate(both,axis=1)
    return prefix(seen[:,ends,:]>=LOG40),prefix(both[:,ends,:]>=LOG40)
def halve(d,q,sl):
    # Deterministic alternating assignment within the frozen ordering. A missing second
    # half has a neutral factor. Keep the original customer-weighted evaluation law.
    odd=np.zeros(len(d.g),int)
    odd[d.idx]=(np.arange(len(odd))-d.start[d.g[d.idx]])%2
    result=[]
    for mask in [1-odd,odd]:
        n=np.maximum(d.count(mask),1)[:,None]
        a=d.count(mask[:,None]*d.hit[:,sl])/n
        e=d.count(mask[:,None]*d.bad[:,sl])/n
        result.append(factors(a,e,q))
    return tuple(np.stack(v,axis=1) for v in zip(*result))

def simulate(d,q,reps=B,sizes=SIZES,seed=71006):
    sl=d.path(q);g=d.pool
    a=d.a[:,sl];e=d.e[:,sl];A=d.A[:,sl];E=d.E[:,sl]
    u,v=grouped_pair(a,e,q);uh,vh=halve(d,q,sl)
    c=a[g].mean(0);j=e[g].mean(0)
    oracle=(j<=q*c+1e-12)
    info=dict(q=q,groups=len(g),trials=reps,reference_size_quantiles=np.quantile(d.n[g],[0,.25,.5,.75,.95,1]).tolist(),
              score_grid_length=len(c),grid_safe_ceiling=float(c[oracle].max(initial=0)),
              first_coverage=float(c[0]),first_risk=float(j[0]/c[0]) if c[0] else None)
    # The -1 convention for an empty sequence selects the final, zero, row.
    coverage=np.r_[c,0.];joint=np.r_[j,0.]
    pool_rng=np.random.default_rng(seed);draw_rng=np.random.default_rng(seed+1)
    ends=np.asarray(sizes)-1;pred=defaultdict(list);max_n=max(sizes)
    for b in range(0,reps,16):
        count=min(16,reps-b)
        sample=pool_rng.choice(g,size=(count,max_n))
        member=d.sample(sample,draw_rng)
        all_idx,terminal=paths(u[sample],v[sample],ends)
        assert np.all(all_idx>=terminal)
        pred['monitored'].append(all_idx);pred['terminal'].append(terminal)
        h=d.hit[member,sl];w=d.bad[member,sl]
        def counts(z):return z.cumsum(1)[:,ends,:]
        pred['pooled'].append(prefix(tails(counts(A[sample]),counts(E[sample]),q)))
        pred['exact'].append(prefix(tails(counts(h),counts(w),q)))
        one=paths(*factors(h,w,q),ends)[0]
        pred['matched'].append(one)
        # Each group yields at most two purported identifiers.
        def halves(x):return x[sample].reshape(count,2*max_n,-1)
        pred['split'].append(paths(halves(uh),halves(vh),2*ends+1)[0])
        if b%400==0:print('trials',b,flush=True)
    result={};raw={}
    for k,items in pred.items():
        ix=np.concatenate(items)
        raw[k]=(coverage[ix],joint[ix])
        series={str(n):summarize(coverage[ix[:,i]],joint[ix[:,i]],q) for i,n in enumerate(sizes)}
        result[k]=dict(required=next((n for n in sizes if series[str(n)]['meets']),None),by_n=series)
    pairs={}
    C,J=raw['monitored'];fail,success=attained(C,J,q)
    for k in ['exact','terminal','matched','pooled','split']:
        x,y=raw[k];f,s=attained(x,y,q)
        pairs[k]={str(n):dict(coverage=diff((C-x)[:,i]),safe35=diff((success.astype(int)-s)[:,i]),
                       unsafe=diff((fail.astype(int)-f)[:,i])) for i,n in enumerate(sizes)}
    info.update(rules=result,paired=pairs)
    return info
def run(root,out,name):
    if not (out/'retail-first.json').exists():raise ValueError('Freeze initial result first')
    data=load(root,name);q=PRIMARY[name]
    obj=simulate(data,q)
    dump(out/(name+'-power.json'),obj)
    print(name,{k:v['required'] for k,v in obj['rules'].items()},flush=True)
if __name__=='__main__':
    for name in sys.argv[3:]:run(private(Path(sys.argv[1])),Path(sys.argv[2]),name)
