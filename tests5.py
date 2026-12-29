"""Risk tests on seller clusters. Last axis indexes cutoffs for evaluate()."""
import numpy as np
from scipy.special import xlogy,bdtr
from risk4 import CUTS,aggregates,log_e
LOG=np.log(20.)
GOALS=(.05,.10,.20)
def bet(a,e,q):
    """First axis is time. Stakes depend only on strictly earlier clusters."""
    a,e=np.asarray(a,float),np.asarray(e,float)
    if a.shape!=e.shape or not np.all((e>=0)&(a>=e)&(a<=1)):raise ValueError('invalid counts')
    p=(10*q+np.cumsum(e,axis=0)-e)/(40+np.cumsum(a,axis=0)-a)
    b=np.clip(1-p/q,.05,.95)
    return np.cumsum(np.log1p(b*(q*a-e)/(1-q)),axis=0)
def exact(n,x,q):
    return (n>0)&(bdtr(x.astype(int),n.astype(int),q)<=.05)
def hb(n,s,q):
    # s is the sum of losses e + q*(1-a). Round the binomial cutoff upwards.
    z=np.clip(s/n,0,q)
    kl=xlogy(z,z/q)+xlogy(1-z,(1-z)/(1-q))
    return (n*kl>=LOG)|(np.e*bdtr(np.ceil(s).astype(int),n,q)<=.05)
def last(v):
    return int(np.cumprod(v).sum())-1
def decisions(n,A,E,U,V,q):
    """n is group size, A and E are counts, U and V the paired one-page indicators."""
    a=A/n[:,None];e=E/n[:,None]
    m=len(n)
    seq=bet(a,e,q)
    one=exact(U.sum(0),V.sum(0),q)
    res={'adaptive':last(seq.max(0)>=LOG),'terminal':last(seq[-1]>=LOG),
        'mixture':last(log_e(a,e,q)>=LOG),'page':last(exact(A.sum(0),E.sum(0),q)),
        'one':last(one),'hb':last(hb(m,(e+q*(1-a)).sum(0),q)),
        'crc':last((e.sum(0)+1)/(m+1)<=q)}
    old=last(one[1:])
    res['one_v3']=old+1 if old>=0 else -1
    return res,seq
def ceiling(g,q):
    return min(1.,float(g)/(1-q))
def evaluate(groups,score,err,available,cal,check,seed=5050):
    groups=np.asarray(groups)
    g,inv=np.unique(groups,return_inverse=True)
    inv=inv.ravel()
    if set(cal)&set(check) or not len(check) or not len(cal):raise ValueError('group split')
    n,A,E=aggregates(groups,score,err)
    rng=np.random.default_rng(seed)
    j=np.array([rng.choice(np.flatnonzero(inv==s)) for s in cal])
    U=(score[j,None]>=CUTS)
    V=U*err[j,None]
    m=np.bincount(inv,available,minlength=len(g))
    G=float((m[check]/n[check]).mean())
    res=dict(cal_groups=len(cal),check_groups=len(check),cal_pages=int(n[cal].sum()),
        check_pages=int(n[check].sum()),check_recall=G,targets={})
    for q in GOALS:
        decisions_q,seq=decisions(n[cal],A[cal],E[cal],U,V,q)
        cap=ceiling(G,q)
        r={}
        for mode,k in decisions_q.items():
            if k>=0:
                cov=(A[check,k]/n[check]).mean()
                joint=(E[check,k]/n[check]).mean()
                ac=int(A[check,k].sum());errors=int(E[check,k].sum())
                if cov-joint>G+1e-10:raise ValueError('candidate bound')
            else:cov=joint=0.;ac=errors=0
            crossing=np.flatnonzero(seq[:,k]>=LOG) if mode=='adaptive' and k>=0 else []
            r[mode]=dict(cut=float(CUTS[k]) if k>=0 else None,accept=ac,errors=errors,coverage=float(cov),
                joint=float(joint),risk=float(joint/cov) if cov>0 else None,share=float(cov/cap) if cap else None,
                first_crossing=int(crossing[0]+1) if len(crossing) else None)
        res['targets'][str(q)]={'ceiling':cap,'methods':r}
    return res
