"""Exact workload accounting and a limited three-amount review queue. No user study."""
from pathlib import Path
import sys,json
import numpy as np
from fit9 import STREAMS
from areas3 import split_curve,areas,LABELS
from study3 import dump
from inputs3 import private

def residual(k,a,b,c,d,swaps,checks):
    """a and b are top-one and top-three successes inside, c and d outside.
    Both top-three counts INCLUDE top-one successes. Swaps and checks are caps.
    """
    if not (0<=a<=b<=k and 0<=c<=d and min(swaps,checks)>=0):
        raise ValueError('Inconsistent shortlist counts')
    return int(k-min(k,a+min(c,swaps)+checks,b+min(d,swaps)))

def order(scores):
    valid=np.flatnonzero(np.isfinite(scores))
    return valid[np.argsort(-scores[valid],kind='stable')]

def route(first,mass,k,h):
    """Only model scores enter the routing decision. Return indices in batch order."""
    if not 0<=h<=k<=len(first) or len(first)!=len(mass):
        raise ValueError('Invalid budget or unpaired inputs')
    return np.argsort(-mass[:k],kind='stable')[:h],np.argsort(first[:k],kind='stable')[:h]

def trial(ids,p,mass,top,k):
    if k<1 or len(ids)<k:raise ValueError('Infeasible workload')
    h=k//10
    use=ids[:k]
    a,b=route(p[use,0],mass[use],k,h)
    recover=(p[use,1]>0)&top[use]
    z=int(recover.sum())
    hit_a=int(recover[a].sum());hit_b=int(recover[b].sum())
    return np.array([hit_a,hit_b,z,h*z/k,min(h,z),int(p[use,1].sum())])

def repetition(v,i):
    p=v['choice'][i];t=v['top'][i];m=v['mass'][i]
    n=len(t);k=n//2;idx=order(p[:,0])
    hi=idx[:k];low=idx[k:]
    one=p[:,1]==0
    a,b,c,d=map(int,(one[hi].sum(),t[hi].sum(),one[low].sum(),t[low].sum()))
    counts=trial(idx,p,m,t,k)
    cap=k//10
    frontier={str(f):residual(k,a,b,c,d,k*f//100,cap) for f in [0,1,5,10]}
    assert frontier['0']==counts[-1]-counts[4]
    info=dict(top1_in=a,top3_in=b,top1_out=c,top3_out=d,
              mass=int(counts[0]),low=int(counts[1]),opportunities=int(counts[2]),
              random=float(counts[3]),oracle=int(counts[4]),errors=int(counts[5]),
              residual_with_swaps=frontier)
    for method in ('choice','tree'):
        x=split_curve(v['gold'],v[method][i],np.ones(n,dtype=int))
        assert np.all(x[:,0]==x[:,1:].sum(axis=1))
        row={str(f):x[n*f//100-1].astype(int).tolist() for f in [25,50,80]}
        row['end']=x[-1].astype(int).tolist()
        row['areas']=dict(zip(LABELS,areas(x,n).tolist()))
        info[method]=row
    return info

def analyze(v,seed,B=5000):
    g=np.unique(v['g'],return_inverse=True)[1].ravel()
    G=int(g.max()+1);n=len(g)
    point=[repetition(v,i) for i in range(2)]
    rank=[order(a[:,0]) for a in v['choice']]
    rng=np.random.default_rng(seed)
    res=[]
    for _ in range(B):
        weights=np.bincount(rng.integers(G,size=G),minlength=G)[g]
        k=int(weights.sum())//2
        counts=np.mean([trial(np.repeat(idx,weights[idx]),v['choice'][i],
                              v['mass'][i],v['top'][i],k) for i,idx in enumerate(rank)],axis=0)
        res.append([(counts[0]-counts[1])/k,counts[2],(counts[0]-counts[3])/k])
    x=np.array(res)
    def limits(t):return np.quantile(x[:,0],[t,1-t]).tolist()
    return dict(pages=n,groups=G,singletons=int(sum(np.bincount(g)==1)),available=int(sum(v['gold'])),
                feasible=len(rank[0]),k=n//2,h=n//20,folds=v['settings'].tolist(),
                seed=seed,repetitions=point,bootstrap=B,
                advantage=float(np.mean([u['mass']-u['low'] for u in point])/(n//2)),
                interval=limits(.025),adjusted=limits(.025/3) if seed!=91004 else None,
                zero_opportunity=int(sum(x[:,1]==0)),vs_random_interval=np.quantile(x[:,2],[.025,.975]).tolist())

def run(root,out,name):
    with np.load(root/'private9'/(name+'.npz'),allow_pickle=False) as f:v=dict(f)
    summary=analyze(v,91001+STREAMS.index(name))
    dump(out/(name+'.json'),summary)
    print(name,summary['advantage'],summary['interval'],flush=True)

if __name__=='__main__':
    root=private(Path(sys.argv[1]));out=private(Path(sys.argv[2]))
    for name in sys.argv[3:] or STREAMS:run(root,out,name)
