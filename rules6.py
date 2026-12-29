"""Paired fixed-grid and continuous-score rules. See REPRODUCE-v6.md for distinct targets."""
import numpy as np
from scipy.special import bdtr
from tests5 import LOG,bet,hb,last
from risk4 import CUTS,log_e

def permissive(ok):
    return int(np.max(np.where(ok,np.arange(len(ok)),-1)))

def gurram(p):
    """Holm plus fixed sequence, each at 0.025, on a predeclared grid."""
    order=np.argsort(p,kind='stable')
    stop=last(p[order]<=.025/np.arange(len(p),0,-1))
    return max(last(p<=.025),int(np.max(order[:stop+1],initial=-1)))

def csa(u,v,q):
    """Khosravi & Huo, Algorithm 1, frozen scores and labels observed on all trials."""
    x=v-q*u
    n=np.cumsum(u,axis=0)-u
    past=np.cumsum(x,axis=0)-x
    stake=np.clip(-past/np.maximum(1,n)/(1-q)**2,0,.5/(1-q))
    path=np.log1p(-stake*x).cumsum(axis=0)
    return permissive(path.max(axis=0)>=np.log(2*len(CUTS)/.05))

def scrc(u,v,q):
    """Xu, Guo & Wei (17)-(22). One fixed singleton predictor, selection target 0.5."""
    n=len(u)
    ix=np.flatnonzero(u.mean(0)>=.5)
    if not len(ix):return -1
    j=int(ix[0])
    lower=max(0.,u[:,j].mean()-np.sqrt(np.log(4/.05)/(2*n)))
    upper=v[:,j].mean()+np.sqrt(np.log(4*len(CUTS)/.05)/(2*n))
    return j if upper<=q*lower else -1

def score_boundary(s,err,q):
    """Bai & Jin SCoRE-MDR, binary loss, gamma=q. Test score must strictly exceed boundary."""
    k=int(np.floor(q*(len(s)+1)+1e-10))
    if k==0:return np.inf
    scores=s[err>0]
    if len(scores)<k:return -np.inf
    return float(np.partition(scores,-k)[-k])

def hcp_threshold(sorted_loss,weights,m,q):
    """Lee et al. HCP. Another class scores s, the predicted class scores zero."""
    target=(1-q)*(m+1)
    if target>m:return np.inf
    j=np.searchsorted(np.cumsum(weights),target-1e-10)
    return float(sorted_loss[j]) if j<len(weights) else np.inf

def prefix(a,e,q):
    return last(bet(a,e,q).max(0)>=LOG)
def fixed(a,e,q):
    return last((np.log1p(.75*(q*a-e)/(1-q)).cumsum(0).max(0)>=LOG))

def grid(n,A,E,u,v,q):
    a=A/n[:,None];e=E/n[:,None]
    m=len(a)
    z=u.sum(0).astype(int);t=v.sum(0).astype(int)
    p=np.where(z>0,bdtr(t,z,q),1.)
    decisions=dict(adaptive=prefix(a,e,q),one=last(p<=.05),
        pooled=last(bdtr(E.sum(0),A.sum(0),q)<=.05),
        mixture=last(log_e(a,e,q)>=LOG),
        hb=last(hb(m,(e+q*(1-a)).sum(0),q)),
        fixed_all=fixed(a,e,q),fixed_one=fixed(u,v,q))
    if q==.10:
        # Comparator grid fixed in advance. Never optimize using check labels.
        count=(A>0).sum(0)
        macro=np.divide(E,A,out=np.zeros_like(a),where=A>0).sum(0)/np.maximum(count,1)
        macro_p=np.exp(-2*count*np.maximum(q-macro,0)**2)
        decisions.update(csa=csa(u,v,q),scrc=scrc(u,v,q),
            bonferroni=permissive(p<=.05/len(p)),
            empirical=permissive((z>0)&(t<=q*z)),
            mix_cp=gurram(p),mix_macro=gurram(macro_p),
            joint_bet=last(np.log1p(.75*(q-e)/(1-q)).cumsum(0).max(0)>=LOG),
            crc=last((e.sum(0)+1)/(m+1)<=q))
    return decisions

def correlation(k,x):
    """Equal-group ordered pair moment and percentile interval, with undefined counts."""
    valid=k>=2
    k=k[valid].astype(float);x=x[valid].astype(float)
    info=dict(groups=len(k),accepted=int(k.sum()),wrong=int(x.sum()),
              ordered_pairs=int((k*(k-1)).sum()),both_wrong_pairs=int((x*(x-1)).sum()))
    if not len(k):return dict(info,rho=None,interval=None,undefined=2000)
    p=x/k;r=x*(x-1)/(k*(k-1))
    def compute(a,b):
        with np.errstate(invalid='ignore',divide='ignore'):
            return (b-a*a)/(a*(1-a))
    est=compute(p.mean(),r.mean())
    rng=np.random.default_rng(61007)
    draws=[]
    for _ in range(20):
        ix=rng.integers(len(k),size=(100,len(k)))
        draws.extend(compute(p[ix].mean(1),r[ix].mean(1)))
    keep=np.asarray(draws)[np.isfinite(draws)]
    return dict(info,marginal=float(p.mean()),joint=float(r.mean()),
                rho=float(est) if np.isfinite(est) else None,undefined=2000-len(keep),
                interval=np.quantile(keep,[.025,.975]).tolist() if len(keep) else None)

def gain(n,A,E,q=.10,b=.75):
    """Within-group conditional Jensen gap for a fixed common stake."""
    low=1-b;high=1+b*q/(1-q)
    correct=(A-E)/n;wrong=E/n
    mean=1+correct*(high-1)+wrong*(low-1)
    var=correct*(high-mean)**2+wrong*(low-mean)**2+(1-A/n)*(1-mean)**2
    base=correct*np.log(high)+wrong*np.log(low)
    gap=np.log(mean)-base
    return dict(mean_gap=float(gap.mean()),lower=float(var.mean()/(2*high**2)),
                upper=float(var.mean()/(2*low**2)),diverse=int((var>1e-14).sum()),
                log_one=float(base.mean()),log_all=float(np.log(mean).mean()))
