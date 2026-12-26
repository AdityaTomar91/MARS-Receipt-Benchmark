"""Independent-cluster stress test of the entire fixed sequence, including attempts at unsafe thresholds."""
from pathlib import Path
import sys
import numpy as np
from risk4 import GOALS,CUTS,log_e
from study3 import dump

def run(out,R=5000):
    # Groups have 1-8 pages, all copies of the same score and outcome. Bet once per seller.
    rng=np.random.default_rng(82417)
    result={}
    for t in GOALS:
        rows=[]
        for tag,p0,p1 in [('safe',t/4,t/4),('boundary',t,t),('unsafe',1.25*t,1.25*t),('mixed',t/4,3*t)]:
            for n in [100,250,500]:
                true_risk=(.6*p0+np.minimum(.4,np.arange(10)*.1)*p1)/(.6+np.minimum(.4,np.arange(10)*.1))
                # 60% clear the first cutoff. The next four score bands each contain 10%.
                nvalid=nfalse=0
                for offset in range(0,R,100):
                    batch=min(100,R-offset)
                    u=rng.random((batch,n))
                    fail=(rng.random(u.shape)<np.where(u<.6,p0,p1))
                    a=u[:,:,None] < (.6+np.minimum(.4,np.arange(len(CUTS))*.1))
                    val=log_e(a.astype(float),a*fail[:,:,None],t)
                    chosen=(val>=np.log(20)).cumprod(1).sum(1)-1
                    nvalid+=int((chosen>=0).sum())
                    nfalse+=int(((chosen>=0)&(true_risk[chosen]>t+1e-10)).sum())
                rows.append(dict(scenario=tag,sellers=n,any=nvalid,unsafe=nfalse))
        result[str(t)]=rows
    dump(out/'sequence-stress.json',dict(reps=R,targets=result))
if __name__=='__main__':run(Path(sys.argv[1]))
