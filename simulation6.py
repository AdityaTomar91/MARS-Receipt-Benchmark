"""Known-population Monte Carlo. Never label an observed check exceedance an unsafe certificate."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import bdtr
from tests5 import LOG,bet
from risk4 import log_e
from study3 import dump

def conditional(a,e,q):
    return bet(a,e,q).max(0)>=LOG
def experiments(rng,rho,risk,groups=400,size=100,q=.1):
    # Each column is a new independent calibration study. Four pages share eligibility.
    a=rng.binomial(1,.6,(groups,size))
    shared=rng.random((groups,size))<rho
    first=a*rng.binomial(1,risk,(groups,size))
    others=a[None,:,:]*rng.binomial(1,risk,(3,groups,size))
    allx=np.concatenate([first[None,:,:],np.where(shared,first,others)])
    e=allx.mean(0)
    def fixed(x):
        return np.log1p(.75*(q*a-x)/(1-q)).cumsum(0).max(0)>=LOG
    def cp(x,k):return bdtr(x.astype(int),k.astype(int),q)<=.05
    # Paired original, split and merged labels. Contiguous splits exaggerate the sample size.
    return dict(one=cp(first.sum(0),a.sum(0)),pooled=cp(allx.sum((0,1)),4*a.sum(0)),
        adaptive=conditional(a,e,q),adaptive_one=conditional(a,first,q),
        fixed_all=fixed(e),fixed_one=fixed(first),mixture=log_e(a,e,q)>=LOG,
        split=conditional(a.repeat(4,axis=0),allx.transpose(1,0,2).reshape(-1,size),q),
        merged=conditional((a[::2]+a[1::2])/2,(e[::2]+e[1::2])/2,q))
def simulate(rho,risk,seed,reps=10000,groups=400):
    rng=np.random.default_rng(seed)
    counts={};pairs={}
    for start in range(0,reps,100):
        results=experiments(rng,rho,risk,size=min(reps-start,100),groups=groups)
        for k,v in results.items():counts[k]=counts.get(k,0)+int(v.sum())
        for k,u,v in [('all_exact','adaptive','one'),('matched','fixed_all','fixed_one')]:
            d=pairs.setdefault(k,[0,0])
            d[0]+=int((results[u]&~results[v]).sum())
            d[1]+=int((~results[u]&results[v]).sum())
    return dict(rho=rho,risk=risk,reps=reps,counts=counts,paired_discordances=pairs)
def run(out):
    obs=json.loads((out/'portugal.json').read_text())['dependence']['0.0']['pair']['rho']
    anchor=None if obs is None else float(np.clip(obs,0,1))
    grid=sorted(set([0,.25,.5,.75,1]+([] if anchor is None else [anchor])))
    obj=dict(estimate=obs,anchor=anchor,groups=400,acceptance=.6,target=.1,rows=[])
    for i,rho in enumerate(grid):
        for j,p in enumerate([.025,.105]):
            row=simulate(rho,p,61008+2*i+j)
            print(rho,p,row['counts'],flush=True)
            obj['rows'].append(row)
    dump(out/'simulation.json',obj)
    sensitivity(out)
def sensitivity(out):
    # Exploratory smaller study after the near-saturation of power with 400 groups.
    obj=json.loads((out/'simulation.json').read_text())
    rows=[simulate(row['rho'],row['risk'],62000+i,groups=200) for i,row in enumerate(obj['rows'])]
    dump(out/'sensitivity.json',dict(obj,groups=200,rows=rows))
if __name__=='__main__':
    (sensitivity if '--sensitivity' in sys.argv else run)(Path(sys.argv[1]))
