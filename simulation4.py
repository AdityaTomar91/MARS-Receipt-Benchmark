"""Known synthetic superpopulation. Four identical pages per seller, continuous latent order."""
import sys
from pathlib import Path
import numpy as np
from study3 import dump

def target():
    # For slope p below 1/2, q above, the cumulative curve is p*c+(q-p)*(c-.5)+.
    def x(p,q):
        return np.array([p+(q-p)*(.5+.5*np.log(.5)),.5*p+.125*(q-p),p+(q-p)*.3/.8])
    missing=x(.1,.5);wrong=x(.06,.2)
    b=np.array([.3+.7*np.log(.7),.3**2/2,.1/.8])
    return np.array([missing+wrong,b,missing-b,wrong]).T
def area(m,w,n):
    # Integrate within blocks of tied identical copies at page resolution.
    h=n*4
    kk=np.arange(1,h+1)
    tail=np.cumsum(1/kk[::-1])[::-1]/h
    end=(h-kk+.5)/h**2
    k=int(.8*h)
    design=np.column_stack([tail,end,(kk<=k)/k])
    cs=np.vstack([np.zeros(3),design.cumsum(0)])
    counts=np.cumsum(4*w,axis=1)
    v=cs[counts]
    v[:,1:]-=v[:,:-1].copy()
    miss=(v*(m==1)[None,:,None]).sum(1)
    wrong=(v*(m==2)[None,:,None]).sum(1)
    reach=4*(w@(m!=1).astype(int))
    low=cs[-1]-cs[reach]
    return np.stack([miss+wrong,low,miss-low,wrong],axis=2)
def run(out,R=500,B=1000,n=125):
    rng=np.random.default_rng(82170);truth=target()
    coverage=np.zeros((3,4))
    for j in range(R):
        u=np.sort(rng.random(n));r=rng.random(n)
        p=np.where(u<.5,.1,.5)
        q=np.where(u<.5,.06,.2)
        m=np.where(r<p,1,np.where(r<p+q,2,0))
        w=rng.multinomial(n,np.ones(n)/n,size=B)
        lo,hi=np.quantile(area(m,w,n),[.025,.975],axis=0)
        coverage+=((lo<=truth)&(truth<=hi))
        if j%50==0:print(j,flush=True)
    dump(out/'simulation.json',dict(reps=R,draws=B,sellers=n,pages_per_seller=4,rows=['AURC','AUGRC','80% risk'],
        columns=['total','floor','selection','choice'],target=truth.tolist(),coverage=(coverage/R).tolist()))
if __name__=='__main__':run(Path(sys.argv[1]))
