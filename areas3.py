"""Empirical risk components. All methods use the same stable tie order per sample."""
import numpy as np
from cv2study import ranked
FIELDS=['risk','floor','selection','choice']
LABELS=[m+'_'+n for m in ('aurc','augrc','half') for n in FIELDS]
def split_curve(gold,proposals,w,limit=None):
    ids=ranked(proposals,w)
    if limit is not None:ids=ids[:limit]
    if not len(ids):raise ValueError('No feasible decisions')
    k=np.arange(1,len(ids)+1)
    err=proposals[ids,1].cumsum()
    miss=np.cumsum(~gold[ids])
    low=np.maximum(k-int(w@gold),0)
    raw=np.stack([err,low,miss-low,err-miss],axis=1)
    if np.any(raw<0):raise ValueError('A list-based answer cannot be correct when the target is absent')
    return raw

def areas(raw,n):
    """AURC over attainable prefixes, trapezoid partial AUGRC on [0,K/N] and 50% point."""
    k=len(raw)
    if k<n//2:raise ValueError('Half coverage unavailable')
    a=(raw/np.arange(1,k+1)[:,None]).mean(0)
    g=(raw.sum(0)-.5*raw[-1])/(n*n)
    half=raw[n//2-1]/(n//2)
    return np.concatenate([a,g,half])

def summarize(values,draws):
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return {key:[float(x) for x in abc] for key,abc in zip(LABELS,zip(values,lo,hi))}
def seller_draws(d,count,seed=316):
    rng=np.random.default_rng(seed)
    yield np.ones(d.n,dtype=int)
    for _ in range(count):
        yield rng.multinomial(d.ng,np.full(d.ng,1/d.ng))[d.g]
def one(gold,matrices,wt,limit=None):
    return np.mean([areas(split_curve(gold,a,wt,limit),int(wt.sum())) for a in matrices],axis=0)
def scores(d,methods,B):
    out={}
    draws=list(seller_draws(d,B))
    for m,pred in methods.items():
        if any(not np.array_equal(np.isfinite(a[:,0]),d.any) for a in pred):
            raise ValueError("Mismatch in attainable coverage")
        arr=np.stack([one(d.gold,pred,w) for w in draws])
        out[m]=arr
    res={m:summarize(a[0],a[1:]) for m,a in out.items()}
    for k,v in out.items():
        if k=='choice':continue
        diff=v-out['choice']
        res[k+'-choice']=summarize(diff[0],diff[1:])
    return res
def engines(d,t,a,b,B):
    if d.ids!=t.ids or not np.array_equal(d.g,t.g):raise ValueError('Unpaired pages')
    arr=[]
    for w in seller_draws(d,B):
        h=min(w@d.any,w@t.any)
        arr.append(one(d.gold,a,w,h)-one(t.gold,b,w,h))
    return dict(common_k=int(min(d.any.sum(),t.any.sum())),paddle_minus_tesseract=summarize(arr[0],arr[1:]))

def grounded(answer,reference,listed):
    """Cross-tabulate a generated scalar. Lack of an OCR match does not imply hallucination."""
    if answer is None:return 'invalid'
    return ('supported' if answer in listed else 'unsupported')+('_correct' if answer==reference else '_wrong')
