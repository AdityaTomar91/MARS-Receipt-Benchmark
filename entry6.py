"""Exploratory alternative initial cutoff after inspecting support at 0.9. No confirmatory claim."""
from pathlib import Path
import sys
import numpy as np
from risk4 import aggregates
from tests5 import bet,exact,last,LOG
from analysis6 import summary
from study3 import dump

def compare(root,name):
    with np.load(root/(name+'6.npz')) as z:
        groups=np.unique(z['g'],return_inverse=True)[1].ravel()
        s,err=z['prediction'].T
    n,A,E=aggregates(groups,s,err.astype(int))
    keys=len(n)
    nc=4*keys//5 if name=='portugal' else 65*keys//100
    perm=np.random.default_rng(61005);draw=np.random.default_rng(61006)
    obs={k:[] for k in ('adaptive','one')}
    sort=np.argsort(groups,kind='stable');starts=n.cumsum()-n
    for _ in range(1000):
        order=perm.permutation(keys);c,t=order[:nc],order[nc:]
        j=sort[starts[c]+(draw.random(nc)*n[c]).astype(int)]
        _,u,v=aggregates(np.arange(nc),s[j],err[j].astype(int))
        allpass=bet(A[c]/n[c,None],E[c]/n[c,None],.1).max(0)>=LOG
        onepass=exact(u.sum(0),v.sum(0),.1)
        for k,passed in [('adaptive',allpass),('one',onepass)]:
            ix=last(passed[1:])+1
            obs[k].append((int(ix>0),float((A[t,ix]/n[t]).mean()) if ix else 0.,
                          float((E[t,ix]/n[t]).mean()) if ix else 0.))
    return {k:summary(v,.1) for k,v in obs.items()}
def run(root,out):
    dump(out/'entry.json',{k:compare(root,k) for k in ['japan','portugal']})
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
